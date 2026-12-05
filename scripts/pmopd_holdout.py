"""Freeze, run, and report the five fixed P-MOPD holdout evaluations."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

# Avoid bytecode writes from imports when the driver is executed as a script.
sys.dont_write_bytecode = True

from mopd import experiments
from mopd.agent import SYSTEM_PROMPT
from mopd.data import load_split
from mopd.pmopd_report import (
    SEEDS,
    _adapter_identity,
    _by_domain,
    _contrast,
    _evaluation,
    _evaluation_summary,
    _manifest,
    _read,
    _recorded_cache_pin,
    _rows,
    _signature,
    _training,
    _training_summary,
)
from mopd.sandbox import DEFAULT_IMAGE

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "runs/pmopd-v1"
HOLDOUT = PILOT / "holdout"
LOCK = REPO / "scripts/pmopd-pilot.bash"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
MODEL = REPO / "runs/models/snapshots" / REVISION
START = REPO / "runs/lfm3-sft-v1"
CACHE_PIN = "3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00"
TRAIN_PINS = {
    "mopd-s37": "4db1f6a177e6710adab4523d424f129fd173df42dd64f762d026f19615c32cb4",
    "mopd-s43": "3d3de4d1939501bf90566077d55f3d0dd4de629cd556d4c2a4e22a6035fedb7b",
    "combined-s37": "c009e1ad77405e2fc9b3ad71b606f7c48289b82a9229d830b2a720513dfffd5b",
    "combined-s43": "7bb708a57ee3368a1d84fb6ddf5014a35b5dd44bc27349428cdb20d08a24bb2d",
    "lfm3-sft-v1": "04f2a3b8eac1a779306fe875bbe10cf37fd30ebf9669a9b062040c8ed19dbf8a",
}
EVAL_SEED, TASK_COUNT, FAMILY_COUNT = 37, 24, 6
DRAWS, BOOTSTRAP_SEED = 10_000, 73043
EVAL_FLAGS = (
    "evaluate", "--model", str(MODEL), "--revision", REVISION, "--quantization", "4bit",
    "--device", "cuda", "--local-files-only", "--max-tokens", "768", "--max-turns", "8",
    "--max-seconds", "45", "--grader-seconds", "30", "--split", "test", "--limit", str(TASK_COUNT),
    "--seed", str(EVAL_SEED), "--temperature", "0", "--policy", "pass@1",
)
ENVIRONMENT = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0",
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
}
ATTEMPT_NAME = re.compile(r"attempt-([0-9]{4,})")
COMPLETION = "completion.json"
RECEIPT = "completion-receipt.json"
READY_STATES = {"complete", "receipt_only", "validated_uncommitted"}
REQUIRED_EVIDENCE = ("manifest.json", "selections.jsonl", "results.jsonl", "model_loads.jsonl")
OPTIONAL_EVIDENCE = ("candidates.jsonl", "private_grades.jsonl")
PUBLICATION = "Aggregate reporting starts after all five evaluations complete. Raw evidence remains accessible to the run user."
RECEIPT_SCOPE = (
    "The receipt and marker detect completion inconsistencies when at least one survives. "
    "This assumes ordinary storage failures. Adversarial changes to storage are outside its scope."
)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def exists(path):
    return path.exists() or path.is_symlink()


def local_path(path, *, directory=False):
    require(not path.is_symlink() and (path.is_dir() if directory else path.is_file()),
            f"expected a local {'directory' if directory else 'file'} at {path}")
    stat = path.stat()
    mode = 0o700 if directory else 0o600
    require(stat.st_uid == os.geteuid() and stat.st_mode & 0o777 == mode,
            f"{path}: expected run-user ownership and mode {mode:04o}")
    return path


def digests(paths):
    return {path.name: experiments._sha256(path) for path in paths}


def task_metadata(split, limit):
    # Use only the metadata projection in the evaluator's exact iteration order.
    return [{"id": task.id, "family": task.family, "domain": task.domain, "split": task.split}
            for task in load_split(split, seed=EVAL_SEED, limit=limit)]


def evaluation_flags(adapter):
    return [*EVAL_FLAGS, "--adapter", adapter["path"]]


def evaluation_arguments(flags):
    args = experiments._parser().parse_args([*flags, "--run-dir", str(HOLDOUT)])
    experiments._validate_args(args)
    require(experiments._model_source(args)["id"] == MODEL, "pilot model must be a local snapshot")
    return json.loads(experiments._json({key: value for key, value in vars(args).items() if key != "run_dir"}))


def source_run(root, stage):
    manifest_path = root / "manifest.json"
    sha = experiments._sha256(manifest_path)
    require(sha == TRAIN_PINS[root.name], f"{root}: source train manifest differs from the archived pin")
    manifest = _manifest(root, stage)
    require(manifest["model"] == {"id": str(MODEL), "revision": REVISION, "local_files_only": True}
            and manifest["arguments"]["quantization"] == "4bit", f"{root}: training model differs from the pilot")
    require(all(task["split"] == "train" for task in manifest["tasks"]), f"{root}: expected train-only provenance")
    adapter = _adapter_identity(root / "adapter")
    require(adapter == manifest["summary"]["adapter"], f"{root}: saved adapter differs from training evidence")
    spec = manifest["train_spec"]
    spec_sha = experiments._text_sha256(experiments._json(spec))
    require(spec_sha == manifest["train_spec_sha256"], f"{root}: training specification hash differs")
    return manifest, adapter, {"path": str(manifest_path), "sha256": sha, "train_spec_sha256": spec_sha,
                               "train_spec": spec}


def runtime():
    host = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
    require(host.startswith("unix:///"), "expected a local Docker Unix socket")
    inspection = subprocess.run([
        "docker", "--host", host, "image", "inspect", "--format", "{{json .}}", "--", DEFAULT_IMAGE,
    ], check=True, capture_output=True, timeout=15)
    image = json.loads(inspection.stdout)
    require(image["Os"] == "linux" and not image["Config"].get("Volumes"), "invalid local sandbox image")
    return {"python_version": sys.version, "dependencies": experiments._installed_versions(),
            "evaluator": [sys.executable, "-B", "-m", "mopd.experiments"],
            "cpus": sorted(os.sched_getaffinity(0))[:12], "sandbox_image_tag": DEFAULT_IMAGE,
            "environment": {**ENVIRONMENT, "DOCKER_HOST": host, "MOPD_SANDBOX_IMAGE": image["Id"]}}


def frozen_plan():
    runtime_config = runtime()
    tasks = task_metadata("test", TASK_COUNT)
    families = dict(Counter(task["family"] for task in tasks))
    require(len(tasks) == TASK_COUNT and len(families) == FAMILY_COUNT and set(families.values()) == {4},
            "expected 24 holdout tasks in six families of four")
    package = digests(sorted((REPO / "mopd").glob("*.py")))
    dev_tasks = task_metadata("dev", 16)
    prompt_sha = experiments._text_sha256(SYSTEM_PROMPT)
    grading = {"agent_prompt_sha256": prompt_sha, "tool_prompt_sha256": prompt_sha,
               "public_grading": "trusted_host", "private_grading": "selected"}
    sft_manifest, start, sft_source = source_run(START, "sft")
    references = sft_manifest["training_input"]
    reference_root = Path(references["path"])
    reference_manifest = _manifest(reference_root, "references")
    require(reference_manifest["arguments"]["split"] == "train"
            and experiments._sha256(reference_root / "manifest.json") == references["manifest_sha256"]
            and experiments._sha256(reference_root / "references.jsonl") == references["trace_sha256"],
            "SFT reference evidence differs from its train manifest")
    runs = {}
    schedules = {}
    cache_path = PILOT / "teacher-cache.json"
    require(experiments._sha256(cache_path) == CACHE_PIN, "training cache differs from the pilot pin")
    teachers = {domain: _adapter_identity(REPO / f"runs/lfm3-specialist-{domain}-v1/adapter")
                for domain in ("coding", "debugging", "commands")}
    for seed in SEEDS:
        for arm, stem in (("stock", "mopd"), ("combined", "combined")):
            root = PILOT / f"{stem}-s{seed}"
            train, adapter, source = source_run(root, "onpolicy-distill")
            expected_pin = CACHE_PIN if arm == "combined" else None
            weight = .05 if arm == "combined" else 0
            require(train["adapter"] == start and train["teachers"] == teachers,
                    f"{root}: expected the shared SFT start and specialist adapters")
            require(_recorded_cache_pin(root, train, required=bool(weight)) == expected_pin
                    and (not weight or (REPO / train["arguments"]["platonic_cache"]).resolve() == cache_path),
                    f"{root}: wrong training cache pin")
            require(train["arguments"]["seed"] == seed and train["summary"]["optimizer_steps"] == 12
                    and all(train["arguments"].get(key, 0) == value for key, value in {
                        "steps": 12, "limit": 12, "kl": "reverse", "teacher_routing": "domain",
                        "alignment_weight": weight, "jepa_weight": weight,
                        "shuffle_alignment": False, "shuffle_jepa": False,
                    }.items()), f"{root}: training does not match the fixed pilot arm")
            require(train["tasks"] == schedules.setdefault(seed, train["tasks"])
                    and train["source_sha256"]["data.py"] == package["data.py"],
                    f"{root}: training schedule or corpus differs from the pilot")
            flags = evaluation_flags(adapter)
            args = evaluation_arguments(flags)
            dev_root = root.with_name(f"{root.name}-dev")
            dev = _manifest(dev_root, "evaluate")
            expected_dev = {**args, "split": "dev", "limit": 16}
            require({key: value for key, value in dev["arguments"].items() if key != "run_dir"} == expected_dev
                    and dev["adapter"] == adapter and dev["model"] == train["model"]
                    and dev["tasks"] == dev_tasks and dev["source_sha256"]["data.py"] == package["data.py"]
                    and all(dev.get(key) == value for key, value in grading.items())
                    and dev["dependencies"] == runtime_config["dependencies"]
                    and dev["python"] == runtime_config["python_version"],
                    f"{dev_root}: evaluation arguments or protocol differ from the fixed pilot")
            runs[f"{arm}-s{seed}"] = {
                "arm": arm, "training_seed": seed, "adapter": adapter, "flags": flags, "arguments": args,
                "training": {**source, "stream_sha256": digests(root / name for name in
                                                                ("updates.jsonl", "candidates.jsonl"))},
                "dev": {"path": str(dev_root / "manifest.json"),
                        "sha256": experiments._sha256(dev_root / "manifest.json"), "protocol": _signature(dev),
                        "source_sha256": dev["source_sha256"],
                        "changed_sources": sorted(name for name in dev["source_sha256"].keys() | package.keys()
                                                  if dev["source_sha256"].get(name) != package.get(name))},
            }
    flags = evaluation_flags(start)
    runs["sft"] = {"arm": "sft", "training_seed": None, "adapter": start, "flags": flags,
                   "arguments": evaluation_arguments(flags), "training": sft_source}
    files = sorted(MODEL.iterdir())
    require({"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
            <= {path.name for path in files} and all(path.is_file() for path in files), "incomplete local model snapshot")
    return {
        "schema_version": 1, "runtime": runtime_config, "model": {"path": str(MODEL), "revision": REVISION,
                                                                  "sha256": digests(files)},
        "source_sha256": package, "protocol_sha256": digests((Path(__file__).resolve(), LOCK, REPO / "protocol.md",
                                                               REPO / "uv.lock")),
        "publication": PUBLICATION, "completion_integrity": RECEIPT_SCOPE, "grading": grading,
        "task_order": "evaluator iteration order", "tasks": tasks, "family_counts": families,
        "training_cache": {"path": str(cache_path), "sha256": CACHE_PIN}, "teachers": teachers,
        "run_order": list(runs), "runs": runs,
        "analysis": {
            "primary": "combined minus stock private pass@1 on identical tasks and training seeds",
            "training_seeds": list(SEEDS), "task_weighting": "equal tasks after averaging the two paired seed deltas",
            "interval": "95% percentile bootstrap of whole families", "bootstrap_draws": DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED, "test": "exact two-sided family sign flip", "sign_patterns": 2**FAMILY_COUNT,
            "retention": "descriptive trained adapter minus the same single SFT control for each seed and task",
            "missing": "Score no selection and unsubmitted as failures. Infrastructure errors fail the evaluation.",
        },
    }


def json_document(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def publish(path, value):
    # Commit a complete JSON document without replacing any existing evidence.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".pending-{path.name}-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(json_document(value))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(pending, path)
        finally:
            pending.unlink()


def attempt_identity(plan_sha, label, attempt, run):
    evidence = attempt / "evidence"
    return {"plan_sha256": plan_sha, "run": label, "attempt": attempt.name, "adapter": run["adapter"],
            "evidence_path": str(evidence), "flags": [*run["flags"], "--run-dir", str(evidence)]}


def completion_record(attempt, identity):
    local_path(attempt / "evidence", directory=True)
    required = ("identity.json", "evaluator.log", *(f"evidence/{name}" for name in REQUIRED_EVIDENCE))
    hashes = {name: experiments._sha256(local_path(attempt / name)) for name in required}
    for name in OPTIONAL_EVIDENCE:
        relative = f"evidence/{name}"
        path = attempt / relative
        hashes[relative] = experiments._sha256(local_path(path)) if exists(path) else None
    return {"schema_version": 1, "identity": identity, "sha256": hashes}


def read_receipt(arm_dir):
    path = arm_dir / RECEIPT
    if not exists(path):
        return None
    try:
        document = local_path(path).read_bytes()
        receipt = json.loads(document)
        require(document == json_document(receipt).encode("utf-8"), "receipt differs from its published encoding")
        require(isinstance(receipt["identity"]["attempt"], str), "attempt binding must be a string")
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: invalid completion receipt ({error})") from None
    return receipt


def verify_completion(attempt, identity, receipt):
    try:
        require(receipt is not None, "arm completion receipt is missing")
        require(receipt == completion_record(attempt, identity), "receipt identity or digest inventory differs")
        marker = attempt / COMPLETION
        if exists(marker):
            require(local_path(marker).read_bytes() == (attempt.parent / RECEIPT).read_bytes(),
                    "attempt completion marker differs from the arm receipt")
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{attempt}: committed completion evidence is missing or changed ({error})") from None


def attempt_status(attempt, identity, run, plan, *, receipt=None, commit=False):
    marker = attempt / COMPLETION
    marked = exists(marker)
    committed = marked or receipt is not None
    if committed:
        verify_completion(attempt, identity, receipt)
    identity_path = attempt / "identity.json"
    if not exists(identity_path):
        require(all(path.name.startswith(".pending-") for path in attempt.iterdir()),
                f"{attempt}: artifacts exist without an attempt identity")
        return "interrupted_before_identity"
    require(_read(local_path(identity_path)) == identity, f"{attempt}: attempt identity differs from the frozen plan")
    evidence = attempt / "evidence"
    if not exists(evidence):
        return "interrupted_before_evidence"
    local_path(evidence, directory=True)
    path = evidence / "manifest.json"
    if not exists(path):
        return "interrupted_before_manifest"
    manifest = _read(local_path(path))
    status = manifest["status"]
    require(status in {"running", "failed", "complete"} and manifest["schema_version"] == 1
            and manifest["stage"] == "evaluate"
            and manifest["arguments"] == {**run["arguments"], "run_dir": str(evidence)}
            and manifest["source_sha256"] == plan["source_sha256"]
            and manifest["dependencies"] == plan["runtime"]["dependencies"]
            and manifest["python"] == plan["runtime"]["python_version"],
            f"{attempt}: evaluator manifest differs from the attempt or frozen software")
    if status == "complete":
        tasks = plan["tasks"]
        require(manifest["tasks"] == tasks and manifest["task_ids"] == [task["id"] for task in tasks]
                and manifest["adapter"] == run["adapter"] and manifest["routes"] == {}
                and manifest["model"] == {"id": str(MODEL), "revision": REVISION, "local_files_only": True}
                and all(manifest.get(key) == value for key, value in plan["grading"].items()),
                f"{attempt}: completed evidence does not match the frozen test protocol")
        if marked:
            return "complete"
        if receipt is not None:
            if commit:
                publish(marker, receipt)
                return "complete"
            return "receipt_only"
        try:
            record = completion_record(attempt, identity)
            checked_evaluation(evidence, manifest)
        except (KeyError, OSError, TypeError, ValueError):
            return "incomplete_evidence"
        if commit:
            publish(attempt.parent / RECEIPT, record)
            publish(marker, record)
            return "complete"
        return "validated_uncommitted"
    require(not committed, f"{attempt}: committed completion has a non-complete evaluator manifest")
    return "interrupted" if status == "running" else status


def inventory(plan, plan_sha):
    result = {}
    for label in plan["run_order"]:
        arm_dir = HOLDOUT / label
        attempts = {}
        if exists(arm_dir):
            seen_complete = False
            paths = []
            for path in local_path(arm_dir, directory=True).iterdir():
                if path.name == RECEIPT:
                    continue
                if path.name.startswith(f".pending-{RECEIPT}-"):
                    local_path(path)
                    continue
                paths.append(path)
            paths.sort(key=lambda path: (len(path.name), path.name))
            receipt = read_receipt(arm_dir)
            if receipt is not None:
                require(paths and receipt["identity"]["attempt"] == paths[-1].name,
                        f"{arm_dir}: completion receipt must bind the latest attempt")
            for number, path in enumerate(paths, 1):
                require(ATTEMPT_NAME.fullmatch(path.name) and path.name == f"attempt-{number:04d}" and not seen_complete,
                        f"{arm_dir}: unexpected attempt layout")
                identity = attempt_identity(plan_sha, label, local_path(path, directory=True), plan["runs"][label])
                attempts[path] = attempt_status(path, identity, plan["runs"][label], plan,
                                                receipt=receipt if path == paths[-1] else None)
                seen_complete = attempts[path] in READY_STATES
        result[label] = attempts
    return result


def existing_plan(plan):
    if not exists(HOLDOUT):
        return None
    names = {p.name for p in local_path(HOLDOUT, directory=True).iterdir() if not p.name.startswith(".pending-")}
    path = HOLDOUT / "plan.json"
    if "plan.json" not in names:
        require(not names, f"{HOLDOUT}: found evidence without a frozen plan")
        return None
    require(names <= {"plan.json", "report.json", *plan["run_order"]}, f"{HOLDOUT}: unexpected entries in holdout root")
    require(experiments._json(_read(local_path(path))) == experiments._json(plan),
            f"{path}: existing plan differs from current inputs")
    return experiments._sha256(path)


def block_active_pilot_jobs():
    # Some archived runners predate the shared lock or wait for another phase before acquiring it.
    for job in ("standard", "matrix", "harbor-matched", "followups", "sft-matched"):
        pidfile = PILOT / f"{job}.pid"
        if not pidfile.is_file():
            continue
        pid = pidfile.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[1-9][0-9]*", pid):
            proc = Path("/proc") / pid / "stat"
            try:
                state = proc.read_text(encoding="utf-8").rpartition(") ")[2].split()[0]
            except FileNotFoundError:
                continue
            require(state in {"Z", "X"}, f"{job} job PID {pid} is active")


def status_line(message):
    print(message, file=sys.stderr, flush=True)


def run_attempt(label, prior, plan, plan_sha, lock_fd):
    run = plan["runs"][label]
    adapter = experiments._adapter_identity(Path(run["adapter"]["path"]))
    require(json.loads(experiments._json(adapter)) == run["adapter"], f"{label}: frozen adapter changed")
    attempt = HOLDOUT / label / f"attempt-{len(prior) + 1:04d}"
    attempt.parent.mkdir(mode=0o700, exist_ok=True)
    attempt.mkdir(mode=0o700)
    identity = attempt_identity(plan_sha, label, attempt, run)
    publish(attempt / "identity.json", identity)
    status_line(f"{label}: running {attempt.name} ({len(prior)} previous attempts preserved)")
    runtime_config = plan["runtime"]
    # The child keeps the GPU lock if the driver is killed before the evaluator exits.
    with (attempt / "evaluator.log").open("xb") as log:
        subprocess.run([*runtime_config["evaluator"], *identity["flags"]], cwd=REPO,
                       env={**os.environ, **runtime_config["environment"]}, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,), check=True)
    require(attempt_status(attempt, identity, run, plan, commit=True) == "complete",
            f"{label}: evaluator left incomplete evidence at {attempt}")
    prior[attempt] = "complete"
    status_line(f"{label}: complete")


def checked_evaluation(evidence, manifest):
    rows = _evaluation(evidence, manifest)
    results = _rows(evidence, "results")
    selections = _rows(evidence, "selections")
    expected = manifest["task_ids"]
    public_keys = selections[0].keys() if selections else ()
    require([row["task_id"] for row in selections] == expected == [row["task_id"] for row in results]
            and all(selection == {key: result[key] for key in public_keys}
                    for selection, result in zip(selections, results, strict=True)),
            f"{evidence}: frozen selections disagree with the ordered results")
    selected = [row["task_id"] for row in selections if row["selected"] == 0]
    grades = _rows(evidence, "private_grades", optional=True)
    require([row["task_id"] for row in grades] == selected
            and all(row["selected"] is True and row["candidate"] == 0 and row["policy"] == "pass@1"
                    and row["passed"] is (row["status"] == "pass") for row in grades)
            and all(row["private_passed"] is not None for row in rows.values())
            and all((row["selected"] is None) == (row["private_grade_status"] == "no_selection") for row in results),
            f"{evidence}: incomplete or inconsistent selected private grades")
    candidates = _rows(evidence, "candidates", optional=True)
    loads = _rows(evidence, "model_loads")
    require(len(loads) == 1 and loads[0]["adapter"] == manifest["adapter"] and not loads[0]["trainable"],
            f"{evidence}: expected a single frozen adapter load")
    summary = manifest["summary"]["policies"]["pass@1"]
    require(summary["task_count"] == len(rows) and summary["candidates"] == len(candidates)
            and summary["selected_private_pass_rate"] == sum(row["private_passed"] for row in rows.values()) / len(rows)
            and summary["selected_public_pass_rate"] == sum(row["public_passed"] for row in rows.values()) / len(rows),
            f"{evidence}: pass@1 summary disagrees with the evidence")
    return rows, {
        "manifest_elapsed_seconds": manifest["elapsed_seconds"],
        "evaluation_counts": {"selected": len(selected), "candidate_attempts": len(candidates),
                              "private_grade_records": len(grades),
                              **{key: summary[key] for key in ("budget_exhausted_tasks", "budget_exhausted_attempts",
                                                             "wall_overrun_tasks")}},
        "evaluation_queries": {"model_loads": 1, "model_load_seconds": loads[0]["seconds"],
                               "recorded_generation_metrics": sum(len(row["generation_metrics"]) for row in candidates),
                               "candidate_turns": sum(row["turns"] for row in candidates)},
    }


def flip_counts(deltas):
    return {"pairs": len(deltas), "gains": deltas.count(1), "losses": deltas.count(-1), "ties": deltas.count(0),
            "mean_private_pass_delta": statistics.mean(deltas)}


def retention(evaluations, arm, sft):
    by_seed, by_task = {}, {}
    for seed in SEEDS:
        rows = evaluations[arm, seed][1]
        deltas = {task: int(row["private_passed"]) - int(sft[task]["private_passed"]) for task, row in rows.items()}
        by_seed[seed] = flip_counts(list(deltas.values()))
        for task, delta in deltas.items():
            by_task.setdefault(task, {})[seed] = delta
    return {"comparison": arm, "baseline": "sft", "by_seed": by_seed, "task_seed_deltas": by_task,
            "distinct_sft_tasks": len(sft), "matched_task_seed_pairs": sum(row["pairs"] for row in by_seed.values()),
            "mean_private_pass_delta": statistics.mean(statistics.mean(values.values()) for values in by_task.values())}


def build_report(plan, plan_sha, attempts):
    require(all(list(prior.values())[-1:] == ["complete"] for prior in attempts.values()),
            "outcomes remain sealed until all five evaluations complete")
    arms, evaluations, signatures = {}, {}, []
    for label, prior in attempts.items():
        run = plan["runs"][label]
        attempt = next(reversed(prior))
        evidence = attempt / "evidence"
        receipt = read_receipt(attempt.parent)
        verify_completion(attempt, attempt_identity(plan_sha, label, attempt, run), receipt)
        hashes = receipt["sha256"]
        manifest = _manifest(evidence, "evaluate")
        rows, details = checked_evaluation(evidence, manifest)
        signature = _signature(manifest)
        signatures.append(signature)
        evaluations[run["arm"], run["training_seed"]] = (signature, rows)
        arms[label] = {**details, **_by_domain(rows.values(), _evaluation_summary), "evidence_path": str(evidence),
                       "adapter": run["adapter"], "completion_sha256": experiments._sha256(attempt / COMPLETION),
                       "evidence_sha256": {name: hashes[f"evidence/{name}"] for name in
                                           (*REQUIRED_EVIDENCE, *OPTIONAL_EVIDENCE) if hashes[f"evidence/{name}"]},
                       "evaluator_log_sha256": hashes["evaluator.log"],
                       "attempts": [{"directory": str(path), "status": status} for path, status in prior.items()]}
        if run["training_seed"] is not None:
            train_dir = Path(run["training"]["path"]).parent
            require(digests(train_dir / name for name in run["training"]["stream_sha256"])
                    == run["training"]["stream_sha256"], f"{train_dir}: training cost evidence changed")
            arms[label]["historical_training"] = _by_domain(_training(train_dir, _manifest(train_dir, "onpolicy-distill")),
                                                             _training_summary)
    require(all(signature == signatures[0] for signature in signatures), "evaluation protocols disagree")
    primary = _contrast(evaluations, "combined", "stock", draws=DRAWS, rng=random.Random(BOOTSTRAP_SEED))
    require(primary["private_outcome_pairs"] == TASK_COUNT * len(SEEDS) and primary["family_count"] == FAMILY_COUNT,
            "primary inference requires all matched seeds and all six families")
    primary["inference"].update(status="prespecified", alternative="two-sided", sign_patterns=2**FAMILY_COUNT)
    tasks = primary["tasks"]
    primary["by_seed"] = {seed: flip_counts([row["by_seed"][seed]["private_pass_delta"] for row in tasks.values()])
                          for seed in SEEDS}
    primary["leave_one_family_out"] = {
        family: statistics.mean(row["mean_private_pass_delta"] for row in tasks.values() if row["family"] != family)
        for family in sorted(plan["family_counts"])
    }
    cache = _read(Path(plan["training_cache"]["path"]))["metadata"]
    sft = evaluations["sft", None][1]
    return {"schema_version": 1, "plan_sha256": plan_sha, "protocol": signatures[0], "runs": arms,
            "primary_comparison": primary, "sft_retention_descriptive": [retention(evaluations, arm, sft)
                                                                         for arm in ("stock", "combined")],
            "shared_historical_cache_cost": {"teacher_queries": sum(row["queries"] for row in cache["teachers"]),
                                             "teacher_input_tokens": sum(row["text_tokens"] for row in cache["teachers"]),
                                             "seconds_before_serialization": cache["seconds_before_serialization"]},
            "methods": {**plan["analysis"], "publication": PUBLICATION, "completion_integrity": RECEIPT_SCOPE,
                        "generation_metrics": "Observed model generation measurements. Turns also include calls lacking a measured metric.",
                        "visible_recovery": "Later successful public test after the first observed command or test failure.",
                        "adapter_reuse": "Complete evaluations are reused. Interrupted or failed attempts are preserved and retried in a new directory."}}


def published_report(path, plan_sha, attempts):
    if not exists(path):
        return None
    report = _read(local_path(path))
    require(report.get("plan_sha256") == plan_sha and set(report["runs"]) == attempts.keys(),
            f"{path}: committed report differs from the frozen plan")
    for label, prior in attempts.items():
        require(next(reversed(prior.values()), None) in {"complete", "receipt_only"},
                f"{path}: committed report is missing a completion receipt for {label}")
        receipt_path = next(reversed(prior)).parent / RECEIPT
        require(report["runs"][label].get("completion_sha256") == experiments._sha256(receipt_path),
                f"{path}: committed report completion digest differs for {label}")
    return report


def drive(check, lock_fd):
    plan = frozen_plan()
    plan_sha = existing_plan(plan)
    attempts = inventory(plan, plan_sha)
    report_path = HOLDOUT / "report.json"
    existing_report = published_report(report_path, plan_sha, attempts)
    states = [next(reversed(prior.values()), None) for prior in attempts.values()]
    if check:
        retries = sum(state not in READY_STATES for prior in attempts.values() for state in prior.values())
        status_line(f"Preflight passed: 24 tasks, six families, five pinned adapters, CUDA device 0, "
                    f"{len(plan['runtime']['cpus'])} CPUs, {states.count('complete')}/5 with both completion records, "
                    f"{states.count('receipt_only')} awaiting marker recovery, "
                    f"{states.count('validated_uncommitted')} validated without a receipt, {retries} prior incomplete attempts.")
        return
    if any(state not in READY_STATES for state in states):
        block_active_pilot_jobs()
    os.umask(0o077)
    os.sched_setaffinity(0, plan["runtime"]["cpus"])
    if plan_sha is None:
        HOLDOUT.mkdir(mode=0o700, exist_ok=True)
        path = HOLDOUT / "plan.json"
        publish(path, plan)
        plan_sha = experiments._sha256(path)
    for label, prior in attempts.items():
        latest = next(reversed(prior), None)
        state = prior.get(latest)
        if state in {"receipt_only", "validated_uncommitted"}:
            run = plan["runs"][label]
            identity = attempt_identity(plan_sha, label, latest, run)
            receipt = read_receipt(latest.parent)
            require(state != "receipt_only" or receipt is not None, f"{latest}: completion receipt disappeared")
            require(attempt_status(latest, identity, run, plan, receipt=receipt, commit=True) == "complete",
                    f"{latest}: previously validated evidence became incomplete")
            prior[latest] = "complete"
            status_line(f"{label}: committed recovered evaluation")
        elif state == "complete":
            status_line(f"{label}: reusing complete evaluation")
        else:
            run_attempt(label, prior, plan, plan_sha, lock_fd)
    report = json.loads(experiments._json(build_report(plan, plan_sha, attempts)))
    if existing_report is None:
        publish(report_path, report)
    else:
        require(existing_report == report, f"{report_path}: existing report differs from the evidence")
    print(report_path, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"{PUBLICATION} {RECEIPT_SCOPE}")
    parser.add_argument("--check", action="store_true", help="preflight archives and metadata without writing files or evaluating")
    args = parser.parse_args(argv)
    try:
        if args.check:
            drive(check=True, lock_fd=None)
        else:
            with LOCK.open("rb") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError("another P-MOPD runner holds the GPU lock") from error
                drive(check=False, lock_fd=lock.fileno())
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"pmopd-holdout: subprocess exited with status {error.returncode}. "
                    "Evaluator logs, if created, remain in their attempt directories.\n")
    except (KeyError, OSError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"pmopd-holdout: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "pmopd-holdout: interrupted. Attempt evidence is preserved.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
