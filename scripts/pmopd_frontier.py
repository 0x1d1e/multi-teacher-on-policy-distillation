"""Calibrate the base and SFT GGUF models on all v2 train fixtures."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from mopd import data, sandbox
from mopd.benchmarks import _sample_seed
from mopd.evaluation import task_pass_at_k
from mopd.gguf import GGUFBackend
from scripts import pmopd_equivalence as equivalence
from scripts.pmopd_equivalence import checked_hash, hash_json, json_bytes, present, publish, require, token_ids

REPO = Path(__file__).resolve().parents[1]
ARMS = ("base", "sft")
SEED = 37
ATTEMPTS = 3
GRADER_SECONDS = 30
BASE_PASS_AT_3_BAND = (0.20, 0.70)
OPEN_FENCE = "```python\n"
GRAMMAR = r'''root ::= "```python\n" line+ "```"
line ::= [^`\r\n]* "\n"'''
GENERATION = {"max_new_tokens": 512, "temperature": 0.45, "grammar": GRAMMAR}


def command_output(command, *, env=None):
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10, check=False)
    require(result.returncode == 0, f"{command[0]} failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout.strip()


def assets(assets_root):
    runs = assets_root / "runs"
    server = runs / "llama/build/bin/llama-server"
    require(server.is_file() and os.access(server, os.X_OK), f"expected executable llama-server at {server}")
    server_sha = checked_hash(server, equivalence.SERVER_SHA)
    cuda_libraries = {name: str(equivalence.CUDA_LIB / name) for name in equivalence.CUDA_RUNTIME}
    for path in cuda_libraries.values():
        require(Path(path).is_file(), f"expected CUDA runtime library at {path}")
    links = command_output(["ldd", str(server)], env={**os.environ, **equivalence.ENV, "LC_ALL": "C"})
    resolved = {}
    for line in links.splitlines():
        name, arrow, target = line.partition("=>")
        if arrow:
            resolved[name.strip()] = target.split(" (", 1)[0].strip()
    missing = [name for name, path in resolved.items() if path == "not found"]
    require(not missing, f"llama-server has unresolved dependencies: {', '.join(missing)}")
    for name, path in cuda_libraries.items():
        require(resolved.get(name) == path, f"expected ldd to resolve {name} to {path}, got {resolved.get(name)}")
    models = {}
    for arm, pin in (("base", equivalence.BASE_SHA), ("sft", equivalence.SFT_SHA)):
        path = runs / f"gguf-pilot/lfm3-{arm}-q8.gguf"
        models[arm] = {"path": str(path), "sha256": checked_hash(path, pin)}
    return {"path": str(server), "sha256": server_sha, "cuda_libraries": cuda_libraries}, models


def runtime():
    host = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
    require(host.startswith("unix:///"), "the private grader requires a local Docker Unix socket")
    reference = os.environ.get("MOPD_SANDBOX_IMAGE", sandbox.DEFAULT_IMAGE)
    with TemporaryDirectory(prefix="mopd-frontier-docker-") as config:
        inspected = command_output(["docker", "--config", config, "--host", host, "image", "inspect",
                                    "--format", "{{json .}}", "--", reference],
                                   env={"PATH": os.defpath, "LANG": "C.UTF-8"})
    image = json.loads(inspected)
    image_id = image["Id"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) and image["Os"] == "linux"
            and not image.get("Config", {}).get("Volumes"), "expected a trusted local Linux image with no volumes")
    devices = command_output(["nvidia-smi", "--query-gpu=pci.bus_id,name,driver_version", "--format=csv,noheader"])
    require(devices, "nvidia-smi reported no GPUs")
    # The selected CUDA ordinal uses PCI bus order.
    pci_bus_id, name, driver = (field.strip() for field in min(devices.splitlines()).split(",", 2))
    return {
        "cpu_ids": sorted(os.sched_getaffinity(0))[:equivalence.BACKEND["threads"]],
        "backend_options": dict(equivalence.BACKEND),
        "environment": {**equivalence.ENV, "DOCKER_HOST": host, "MOPD_SANDBOX_IMAGE": image_id},
        "sandbox_image": {"reference": reference, "id": image_id},
        "gpu": {"pci_bus_id": pci_bus_id, "name": name, "driver_version": driver},
        "python": sys.version,
    }


def describe_fixture(fixture):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", fixture.id), f"unsafe task ID {fixture.id!r}")
    require(fixture.split == "train" and fixture.domain in {"coding", "debugging"},
            f"{fixture.id}: calibration requires v2 train coding or debugging fixtures")
    edits = [action.path for action in fixture.reference_actions if action.kind == "edit"]
    require(len(edits) == 1, f"{fixture.id}: expected one reference edit")
    target, = edits
    require(target in fixture.files and target != data.SMOKE_FILE and target.endswith(".py"),
            f"{fixture.id}: expected an existing Python module as the edit target")
    original = fixture.files[target]
    if not original.endswith("\n"):
        original += "\n"
    prompt = (f"{fixture.prompt}\n\nCurrent contents of {target}:\n{OPEN_FENCE}{original}```\n\n"
              f"Return the complete replacement module for {target} in one Python code fence.")
    return {"id": fixture.id, "family": fixture.family, "domain": fixture.domain, "split": fixture.split,
            "target": target, "fixture_sha256": hash_json(asdict(fixture)),
            "messages": [{"role": "user", "content": prompt}]}


def preflight(assets_root):
    fixtures = data.load_split("train", catalog="v2")
    tasks = [describe_fixture(fixture) for fixture in fixtures]
    by_id = {fixture.id: fixture for fixture in fixtures}
    require(len(tasks) == len(by_id) == data.CATALOGS["v2"]["train"] and tasks,
            "expected every unique v2 train fixture")
    server, models = assets(assets_root)
    sources = [*sorted((REPO / "mopd").glob("*.py")), Path(__file__), Path(equivalence.__file__)]
    plan = {
        "version": 1, "catalog": "v2", "split": "train", "arms": list(ARMS), "tasks": tasks,
        "llama_server": server, "models": models, "runtime": runtime(),
        "source_sha256": {str(path.relative_to(REPO)): checked_hash(path) for path in sources},
        "generation": {**GENERATION, "attempts": ATTEMPTS, "seed": SEED},
        "grader": {"entrypoint": "mopd.data.grade_candidate", "max_seconds": GRADER_SECONDS},
        "base_pass_at_3_band": list(BASE_PASS_AT_3_BAND),
    }
    return plan, by_id


def parse_response(text):
    if not text.startswith(OPEN_FENCE):
        return ("incomplete" if OPEN_FENCE.startswith(text) else "invalid"), None
    body = text[len(OPEN_FENCE):]
    source, close, trailer = body.partition("```")
    if close and not trailer and source.endswith("\n") and source.strip() and not re.search(r"[`\r]", source):
        return "valid", source
    if not close and re.fullmatch(r"[^`\r]*(?:\n`{1,2})?", body):
        return "incomplete", None
    return "invalid", None


def sample_binding(plan_sha, arm, task, attempt):
    return {"plan_sha256": plan_sha, "pair_id": f"{task['id']}-{attempt}", "task_id": task["id"],
            "arm": arm, "attempt": attempt, "seed": _sample_seed(SEED, task["id"], attempt),
            "prompt_sha256": hash_json(task["messages"])}


def validate_generation(record, path):
    require(isinstance(record.get("response"), str) and token_ids(record.get("prompt_ids"))
            and bool(record["prompt_ids"]) and token_ids(record.get("completion_ids"))
            and len(record["completion_ids"]) <= GENERATION["max_new_tokens"], f"{path}: invalid generation evidence")
    return parse_response(record["response"])


def load_record(path, binding):
    record = json.loads(path.read_bytes())
    digest = record.pop("sha256", None)
    require(digest == hash_json(record) and record.get("identity") == binding, f"{path}: sample evidence changed")
    status, source = validate_generation(record, path)
    passed = record.get("private_passed")
    require(record.get("parsed_status") == status and "private_passed" in record
            and (type(passed) is bool if source is not None else passed is None), f"{path}: invalid grade evidence")
    return record


def generate_record(backend, task, fixture, binding, path):
    response = backend.generate(task["messages"], seed=binding["seed"], **GENERATION)
    record = {"identity": binding, "response": response.text, "prompt_ids": response.prompt_ids,
              "completion_ids": response.token_ids}
    status, source = validate_generation(record, path)
    passed = None
    if source is not None:
        files = {**fixture.files, task["target"]: source}
        passed = data.grade_candidate(fixture, files, max_seconds=GRADER_SECONDS)
        require(type(passed) is bool, f"{path}: private grader did not return a boolean")
    record.update(parsed_status=status, private_passed=passed)
    publish(path, {**record, "sha256": hash_json(record)})
    return record


def score(plan, samples):
    task_ids = [task["id"] for task in plan["tasks"]]
    families = {}
    for task in plan["tasks"]:
        families.setdefault(task["family"], []).append(task["id"])

    def summarize(task_ids):
        arms, any_pass = {}, {}
        for arm in ARMS:
            rows = {task_id: [samples[arm, task_id, i] for i in range(ATTEMPTS)] for task_id in task_ids}
            flat = [row for attempts in rows.values() for row in attempts]
            grades = {task_id: [row["private_passed"] is True for row in attempts] for task_id, attempts in rows.items()}
            pass_at_1 = task_pass_at_k(grades, 1)
            any_pass[arm] = task_pass_at_k(grades, ATTEMPTS)
            arms[arm] = {"tasks": len(rows), "samples": len(flat), "pass_at_3_count": int(sum(any_pass[arm].values())),
                         "pass_at_1": fmean(pass_at_1.values()), "pass_at_3": fmean(any_pass[arm].values()),
                         "valid_format": sum(row["parsed_status"] == "valid" for row in flat),
                         "incomplete": sum(row["parsed_status"] == "incomplete" for row in flat),
                         "invalid_format": sum(row["parsed_status"] == "invalid" for row in flat),
                         "cap_hits": sum(len(row["completion_ids"]) == GENERATION["max_new_tokens"] for row in flat),
                         "passing_samples": sum(row["private_passed"] is True for row in flat)}
        deltas = [any_pass["sft"][task_id] - any_pass["base"][task_id] for task_id in task_ids]
        return {"arms": arms, "paired_sft_minus_base_any_pass": {"gains": deltas.count(1), "losses": deltas.count(-1),
                                                                 "ties": deltas.count(0), "delta": sum(deltas) / len(deltas)}}

    overall = summarize(task_ids)
    base = overall["arms"]["base"]["pass_at_3"]
    low, high = plan["base_pass_at_3_band"]
    return {"overall": overall, "by_family": {family: summarize(ids) for family, ids in families.items()},
            "base_pass_at_3_band": {"minimum": low, "maximum": high, "observed": base, "within_band": low <= base <= high}}


@contextmanager
def pinned_runtime(protocol):
    affinity = os.sched_getaffinity(0)
    environment = protocol["environment"]
    previous = {key: os.environ.get(key) for key in environment}
    os.sched_setaffinity(0, protocol["cpu_ids"])
    try:
        os.environ.update(environment)
        yield
    finally:
        os.sched_setaffinity(0, affinity)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def evaluate(run_dir, plan, fixtures, backend_type):
    plan_path, report_path = run_dir / "plan.json", run_dir / "report.json"
    plan_exists = present(plan_path)
    if plan_exists:
        require(plan_path.read_bytes() == json_bytes(plan), f"{plan_path}: frozen plan differs from preflight")
    plan_sha = hash_json(plan)
    expected_files = {plan_path, report_path}
    samples = {}
    pending = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for task in plan["tasks"]:
            for attempt in range(ATTEMPTS):
                binding = sample_binding(plan_sha, arm, task, attempt)
                path = run_dir / f"{arm}-{binding['pair_id']}.json"
                expected_files.add(path)
                key = (arm, task["id"], attempt)
                if present(path):
                    samples[key] = load_record(path, binding)
                else:
                    pending[arm].append((key, task, binding, path))
    require(all(path in expected_files or path.name.startswith(".pending-") for path in run_dir.iterdir()),
            f"{run_dir}: unexpected files in evidence directory")
    report_exists = present(report_path)
    if not plan_exists:
        require(not samples and not report_exists, f"{run_dir}: evidence exists without a frozen plan")
        publish(plan_path, plan)
    if report_exists:
        require(not any(pending.values()), f"{report_path}: report exists with missing sample evidence")
    if any(pending.values()):
        protocol = plan["runtime"]
        with pinned_runtime(protocol):
            for arm, remaining in pending.items():
                if not remaining:
                    continue
                print(f"{arm}: generating {len(remaining)} of {len(plan['tasks']) * ATTEMPTS} samples",
                      file=sys.stderr, flush=True)
                with backend_type(plan["llama_server"]["path"], plan["models"][arm]["path"],
                                  **protocol["backend_options"]) as backend:
                    for key, task, binding, path in remaining:
                        samples[key] = generate_record(backend, task, fixtures[task["id"]], binding, path)
    report = {"plan_sha256": plan_sha, **score(plan, samples)}
    if report_exists:
        require(report_path.read_bytes() == json_bytes(report), f"{report_path}: report differs from sample evidence")
    else:
        publish(report_path, report)
    return report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", required=True, type=Path, help="directory containing the pinned runs/ assets")
    parser.add_argument("--run-dir", required=True, type=Path, help="absolute path to create or resume the evidence directory")
    parser.add_argument("--check", action="store_true", help="validate the frozen inputs without generating or writing evidence")
    args = parser.parse_args(argv)
    if not args.run_dir.is_absolute():
        parser.error("--run-dir must be absolute")
    try:
        plan, fixtures = preflight(args.assets_root.resolve(strict=True))
        if args.check:
            print(json.dumps({"status": "preflight_passed", "tasks": len(fixtures), "catalog": plan["catalog"],
                              "plan_sha256": hash_json(plan), "llama_server": plan["llama_server"],
                              "models": plan["models"], "runtime": plan["runtime"]}, indent=2))
            return 0
        args.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(args.run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("another calibration process holds the run directory lock") from error
            print(evaluate(args.run_dir, plan, fixtures, GGUFBackend), flush=True)
        finally:
            os.close(fd)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"pmopd-frontier: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "pmopd-frontier: interrupted; completed evidence is preserved\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
