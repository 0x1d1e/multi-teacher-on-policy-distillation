"""Prepare public prompts, generate candidates, and exchange files with external graders."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any
from urllib.request import urlopen

from .evaluation import (
    CandidateUsage,
    paired_task_delta,
    selected_task_pass,
    summarize_usage,
    task_pass_at_k,
)

if TYPE_CHECKING:
    from .agent import Backend


@dataclass(frozen=True)
class CodeBenchmark:
    dataset: str
    release: str
    dataset_revision: str
    source_url: str
    source_sha256: str
    task_count: int
    grader: str
    grader_revision: str


_LCB_DATASET = "livecodebench/code_generation_lite"
_LCB_REV = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
_LCB_GRADER = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
_HE_RELEASE = "v0.1.10"
# EvalPlus can hash either the decompressed JSONL or the pinned gzip asset.
_HE_GRADER_MD5 = "fe585eb4df8c88d844eeb463ea4d0302"
_HE_GRADER_GZIP_MD5 = "924d06df44399bb3c99d9196cb43018f"
_SWE_REV = "78f471bf655a3137b2e8a75af1501690ec009ec3"
_SWE_GRADER = "4.0.4"
_SCHEMA = 1
_NATIVE_BACKEND = "mopd.model:ModelBackend"
_GGUF_BACKEND = "mopd.gguf:GGUFBackend"
_TIMEOUT_SOLUTION = "raise RuntimeError('generation timed out')"
_GGUF_SHARD = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", re.IGNORECASE)
_PIN = re.compile(r"(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})")
_CODE_BLOCK = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


class _BackendInfrastructureError(RuntimeError):
    pass


CODE_BENCHMARKS = {
    "humaneval-plus": CodeBenchmark(
        dataset="evalplus/humanevalplus_release", release=_HE_RELEASE, dataset_revision=_HE_RELEASE,
        source_url=f"https://github.com/evalplus/humanevalplus_release/releases/download/{_HE_RELEASE}/HumanEvalPlus.jsonl.gz",
        source_sha256="272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
        task_count=164, grader="evalplus", grader_revision="0.3.1",
    ),
    "livecodebench": CodeBenchmark(
        dataset=_LCB_DATASET, release="v6", dataset_revision=_LCB_REV,
        source_url=f"https://huggingface.co/datasets/{_LCB_DATASET}/resolve/{_LCB_REV}/test6.jsonl",
        source_sha256="bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
        task_count=175, grader="LiveCodeBench/LiveCodeBench", grader_revision=_LCB_GRADER,
    ),
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _jsonl_rows(lines: Iterable[str]) -> Iterable[dict[str, Any]]:
    for line in lines:
        if line.strip():
            yield json.loads(line)


def _write(path: Path, document: Any, *, jsonl: bool = False, compact: bool = False) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            if jsonl:
                for row in document:
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(document, file, indent=None if compact else 2, ensure_ascii=False, allow_nan=False)
                file.write("\n")
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _ident(name: str, revision: str) -> dict[str, str]:
    _text(name, "identity name")
    if not isinstance(revision, str) or not _PIN.fullmatch(revision):
        raise ValueError("revision must be a full lowercase Git SHA or sha256:<64 lowercase hex digits>")
    return {"name": name, "revision": revision}


def _project_public_rows(benchmark: str, rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    tasks = {}
    for row in rows:
        if benchmark == "humaneval-plus":
            task_id = _text(row["task_id"], "task ID")
            prompt = (
                "Implement the following Python function. Return the complete runnable Python solution, "
                "including the signature and imports, in a single Python code block.\n\n"
                f"```python\n{_text(row['prompt'], 'problem prompt').rstrip()}\n```"
            )
        else:
            task_id = _text(row["question_id"], "question ID")
            statement = _text(row["question_content"], "problem statement")
            starter = row["starter_code"]
            if not isinstance(starter, str):
                raise ValueError("starter_code must be a string")
            interface = (
                f"Follow the starter code interface.\n\n```python\n{starter.rstrip()}\n```" if starter.strip()
                else "Read input from standard input and write the answer to standard output."
            )
            prompt = (
                "Solve the following programming problem. Return the complete Python solution "
                f"in a single Python code block.\n\n{statement}\n\n{interface}"
            )
        if task_id in tasks:
            raise ValueError(f"duplicate task ID {task_id!r}")
        tasks[task_id] = prompt
    return dict(sorted(tasks.items()))


def _benchmark_identity(name: str) -> dict[str, Any]:
    spec = CODE_BENCHMARKS[name]
    return {
        "name": name,
        "dataset": spec.dataset,
        "release": spec.release,
        "dataset_revision": spec.dataset_revision,
        "source_sha256": spec.source_sha256,
        "grader": spec.grader,
        "grader_revision": spec.grader_revision,
    }


def prepare_public_tasks(name: str, source: Path | None = None) -> dict[str, Any]:
    """Verify the pinned release and project only the task identity and public prompt."""
    spec = CODE_BENCHMARKS[name]
    if source is None:
        with tempfile.TemporaryDirectory() as directory:
            downloaded = Path(directory) / "release"
            with urlopen(spec.source_url, timeout=60) as response, downloaded.open("wb") as file:
                shutil.copyfileobj(response, file)
            return prepare_public_tasks(name, downloaded)
    if file_sha256(source) != spec.source_sha256:
        raise ValueError(f"source SHA-256 differs from the pin for {name} {spec.release}")
    opener = gzip.open if name == "humaneval-plus" else open
    with opener(source, mode="rt", encoding="utf-8") as file:
        tasks = _project_public_rows(name, _jsonl_rows(file))
    _check_task_count(name, tasks)
    return {"schema": _SCHEMA, "benchmark": _benchmark_identity(name), "tasks": tasks}


def _check_task_count(name: str, tasks: Any) -> None:
    if not isinstance(tasks, dict) or len(tasks) != CODE_BENCHMARKS[name].task_count:
        raise ValueError(f"{name} requires {CODE_BENCHMARKS[name].task_count} tasks for official grading")


def _artifact_benchmark(document: dict[str, Any]) -> str:
    name = document["benchmark"]["name"]
    if (name not in CODE_BENCHMARKS or document["schema"] != _SCHEMA
            or document["benchmark"] != _benchmark_identity(name)):
        raise ValueError("unknown benchmark identity or artifact schema")
    _check_task_count(name, document["tasks"])
    return name


def _extract_code(text: str) -> str:
    final = text.strip()
    if final.startswith("<think>") and "</think>" in final:
        final = final.split("</think>", 1)[1].lstrip()
    else:
        boundary = re.search(r"(?m)^[ \t]*</think>[ \t]*\r?$", final)
        if boundary:
            final = final[boundary.end():].lstrip()
    block = _CODE_BLOCK.search(final)
    return (block.group(1) if block else final).rstrip()


def _sample_seed(seed: int, task_id: str, index: int) -> int:
    key = json.dumps([seed, task_id, index], ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def _check_max_seconds(max_seconds: float | None) -> None:
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")


def generate_candidates(
    public_tasks: dict[str, Any], backend: Backend, *, n: int, max_new_tokens: int,
    temperature: float, seed: int, max_seconds: float | None = None,
    restart_backend: Callable[[], None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Generate independent samples. Backends without cooperative cancellation may overrun.

    A restart callback can restore a backend after it raises TimeoutError. It runs
    before the next sample, outside sample timing. Backend failures abort the run.
    """
    _artifact_benchmark(public_tasks)
    if set(public_tasks) != {"schema", "benchmark", "tasks"}:
        raise ValueError("generation requires the public task artifact created by prepare")
    if n < 1 or max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0 or seed < 0:
        raise ValueError("require positive n and token budget, finite nonnegative temperature and seed >= 0")
    _check_max_seconds(max_seconds)
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in public_tasks["tasks"].values()):
        raise ValueError("public tasks must map task IDs to nonempty prompt strings")
    generate_until = getattr(backend, "generate_until", None) if max_seconds is not None else None
    candidates = {}
    backend_timed_out = False
    for task_id, prompt in sorted(public_tasks["tasks"].items()):
        samples = []
        for index in range(n):
            if backend_timed_out and restart_backend is not None:
                restart_backend()
                backend_timed_out = False
            sample_seed = _sample_seed(seed, task_id, index)
            messages = [{"role": "user", "content": prompt}]
            options = {"max_new_tokens": max_new_tokens, "temperature": temperature, "seed": sample_seed}
            previous_metrics = getattr(backend, "last_generation_metrics", None) if max_seconds is not None else None
            start = monotonic()
            deadline = start + max_seconds if max_seconds is not None else None
            try:
                if callable(generate_until):
                    generated = generate_until(messages, **options, deadline=deadline)
                else:
                    generated = backend.generate(messages, **options)
            except TimeoutError:
                if deadline is None:
                    raise
                generated = None
            except RuntimeError as error:
                if backend_timed_out:
                    raise _BackendInfrastructureError(
                        f"generation infrastructure failed for {task_id!r} sample {index} after a backend timeout: {error}"
                    ) from error
                raise
            else:
                if generated is None:
                    raise TypeError("backend returned no generation")
            finished = monotonic()
            backend_timed_out = generated is None
            timed_out = backend_timed_out or (deadline is not None and finished >= deadline)
            metrics = getattr(backend, "last_generation_metrics", None)
            if timed_out and metrics is previous_metrics:
                metrics = None
            if generated is None:
                text, prompt_ids, token_ids = "", [], []
                prompt_count = getattr(metrics, "prompt_tokens", 0)
                completion_count = getattr(metrics, "generated_tokens", 0)
            else:
                text = generated.text
                prompt_ids = list(generated.prompt_ids)
                token_ids = list(generated.token_ids)
                prompt_count, completion_count = len(prompt_ids), len(token_ids)
            usage = CandidateUsage(
                turns=1, prompt_tokens=prompt_count, completion_tokens=completion_count,
                wall_seconds=finished - start, peak_vram_bytes=getattr(metrics, "peak_allocated_bytes", None),
            )
            sample = {"seed": sample_seed, "text": text, "code": _extract_code(text),
                      "token_ids": token_ids, "prompt_ids": prompt_ids, "usage": asdict(usage)}
            if deadline is not None:
                sample["status"] = "timeout" if timed_out else "ok"
            samples.append(sample)
        candidates[task_id] = samples
    return candidates


def _software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "bitsandbytes", "peft"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _local_adapter_hash(path: Path) -> dict[str, str]:
    return {name: file_sha256(path / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def _gguf_hashes(options: dict[str, Any]) -> dict[str, Any]:
    model_path = Path(_text(options.get("model_path"), "GGUF model_path")).expanduser()
    server_path = Path(_text(options.get("server_path"), "GGUF server_path")).expanduser()
    shards = [model_path]
    if match := _GGUF_SHARD.fullmatch(model_path.name):
        prefix, first, total = match.groups()
        if first != "00001" or int(total) < 1:
            raise ValueError("GGUF model_path must point to the first shard")
        shards.extend(model_path.with_name(f"{prefix}-{index:05d}-of-{total}{model_path.suffix}")
                      for index in range(2, int(total) + 1))
    return {"server_sha256": file_sha256(server_path),
            "gguf_sha256": {path.name: file_sha256(path) for path in shards}}


def _read_run(path: Path) -> tuple[dict[str, Any], str]:
    # Read and fingerprint the same bytes, so downstream files bind to the data used here.
    data = path.read_bytes()
    run = json.loads(data)
    _artifact_benchmark(run)
    _ident(run["model"]["name"], run["model"]["revision"])
    n = run["generation"]["n"]
    if type(n) is not int or n < 1 or any(len(samples) != n for samples in run["tasks"].values()):
        raise ValueError("the run must include its declared number of candidates for every task")
    return run, hashlib.sha256(data).hexdigest()


def _official_solution(sample: dict[str, Any]) -> str:
    return _TIMEOUT_SOLUTION if sample.get("status") == "timeout" else sample["code"]


def export_candidates(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Preserve every sample and its original per-task index in the official format."""
    name = _artifact_benchmark(run)
    if name == "humaneval-plus":
        return [{"task_id": task_id, "solution": _official_solution(sample)}
                for task_id, samples in sorted(run["tasks"].items()) for sample in samples]
    return [{"question_id": task_id, "code_list": [_official_solution(sample) for sample in samples]}
            for task_id, samples in sorted(run["tasks"].items())]


def export_swe_predictions(patches: Iterable[dict[str, Any]], model: dict[str, str]) -> list[dict[str, str]]:
    """Convert one agent-produced patch per instance to the SWE-bench handoff."""
    model = _ident(model["name"], model["revision"])
    model_slug = f"{model['name']}@{model['revision']}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]*", model_slug):
        raise ValueError("SWE-bench model names must be safe report filename components")
    predictions = {}
    for patch in patches:
        task_id = _text(patch["instance_id"], "instance_id")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task_id) or task_id in predictions:
            raise ValueError(f"invalid or duplicate SWE-bench instance ID {task_id!r}")
        text = patch["model_patch"]
        if not isinstance(text, str):
            raise TypeError(f"instance {task_id!r} requires model_patch text (empty for no patch)")
        predictions[task_id] = {"instance_id": task_id, "model_name_or_path": model_slug, "model_patch": text}
    if not predictions:
        raise ValueError("at least one SWE-bench patch record is required")
    return [predictions[task_id] for task_id in sorted(predictions)]


def _official_grades(run: dict[str, Any], grades: Any) -> dict[str, list[bool]]:
    name = _artifact_benchmark(run)
    expected = {task_id: [_official_solution(sample) for sample in samples]
                for task_id, samples in run["tasks"].items()}
    results = {}
    if name == "humaneval-plus":
        if grades["hash"] not in (_HE_GRADER_MD5, _HE_GRADER_GZIP_MD5):
            raise ValueError("EvalPlus results do not match the full pinned HumanEval+ dataset")
        for task_id, entries in grades["eval"].items():
            codes = [entry["solution"] for entry in entries]
            if task_id not in expected or codes != expected[task_id]:
                raise ValueError(f"grader solutions differ from exported candidates for {task_id!r}")
            if any(entry["plus_status"] not in {"pass", "fail", "timeout"}
                   or entry["base_status"] not in {"pass", "fail", "timeout"} for entry in entries):
                raise ValueError(f"invalid or missing EvalPlus base/plus grade for {task_id!r}")
            results[task_id] = [entry["base_status"] == entry["plus_status"] == "pass" for entry in entries]
    else:
        for entry in grades:
            task_id = entry["question_id"]
            if task_id in results or task_id not in expected or entry["code_list"] != expected[task_id]:
                raise ValueError(f"duplicate task or grader code_list mismatch for {task_id!r}")
            results[task_id] = entry["graded_list"]
    if results.keys() != expected.keys() or any(len(values) != len(expected[task_id])
                                                 for task_id, values in results.items()):
        raise ValueError("grader results must cover every exported candidate exactly once")
    if any(type(outcome) is not bool for outcomes in results.values() for outcome in outcomes):
        raise ValueError("grader results must be boolean")
    return {task_id: [outcome and sample.get("status") != "timeout" for outcome, sample in zip(results[task_id], samples)]
            for task_id, samples in run["tasks"].items()}


def freeze_public_selection(run: dict[str, Any], run_sha: str, votes: dict[str, Any]) -> dict[str, Any]:
    """Select the first public pass per task, falling back to candidate zero."""
    verifier = _ident(votes["verifier"]["name"], votes["verifier"]["revision"])
    if "provenance" in votes["verifier"]:
        verifier["provenance"] = votes["verifier"]["provenance"]
    passed = votes["passed"]
    if votes["run_sha256"] != run_sha or passed.keys() != run["tasks"].keys():
        raise ValueError("public votes must bind to the candidate run and cover the same tasks")
    selections = {}
    tasks_with_pass = 0
    for task_id, outcomes in passed.items():
        if len(outcomes) != len(run["tasks"][task_id]) or any(type(outcome) is not bool for outcome in outcomes):
            raise ValueError(f"expected one boolean public verdict per candidate for {task_id!r}")
        first_pass = next((index for index, (outcome, sample) in enumerate(zip(outcomes, run["tasks"][task_id]))
                           if outcome and sample.get("status") != "timeout"), None)
        selections[task_id] = first_pass if first_pass is not None else 0
        tasks_with_pass += first_pass is not None
    return {"schema": _SCHEMA, "run_sha256": run_sha, "verifier": verifier,
            "policy": "first-public-pass-else-first", "selected": selections,
            "public_tasks_with_pass": tasks_with_pass}


def _score_run(
    run_path: Path, grades_path: Path, selection_path: Path | None, ks: list[int],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    run, run_sha = _read_run(run_path)
    grade_data = grades_path.read_bytes()
    grades = _official_grades(run, json.loads(grade_data))
    scores = {f"pass@{k}": task_pass_at_k(grades, k) for k in sorted(set(ks))}
    summary = {field: run[field] for field in (
        "benchmark", "public_tasks_sha256", "model", "model_load_wall_seconds", "generation",
    )}
    summary.update({"run_sha256": run_sha, "grades_sha256": hashlib.sha256(grade_data).hexdigest(), "tasks": len(grades)})
    if "model_restart_wall_seconds" in run:
        summary["model_restart_wall_seconds"] = run["model_restart_wall_seconds"]
    if selection_path is not None:
        selection_data = selection_path.read_bytes()
        selection = json.loads(selection_data)
        if (selection["schema"] != _SCHEMA or selection["run_sha256"] != run_sha
                or selection["policy"] != "first-public-pass-else-first"):
            raise ValueError("selection must be produced by select for this run")
        scores["selected_pass"] = selected_task_pass(grades, selection["selected"])
        summary["selection_sha256"] = hashlib.sha256(selection_data).hexdigest()
        summary["selection"] = {field: selection[field] for field in ("verifier", "policy", "public_tasks_with_pass")}
        summary["selection"]["public_pass_rate"] = selection["public_tasks_with_pass"] / len(grades)
        if "votes_sha256" in selection:
            summary["selection"]["votes_sha256"] = selection["votes_sha256"]
    summary["scores"] = {metric: fmean(task_scores.values()) for metric, task_scores in scores.items()}
    summary["usage"] = summarize_usage([CandidateUsage(**candidate["usage"])
                                        for samples in run["tasks"].values() for candidate in samples])
    return summary, scores


def _grader_contract(name: str) -> dict[str, Any]:
    if name == "humaneval-plus":
        return {
            **_benchmark_identity(name),
            "install": "evalplus==0.3.1",
            "grader_argv": ["evalplus.evaluate", "--dataset", "humaneval", "--samples", "samples.jsonl"],
            "output": "samples_eval_results.json",
            "score": "base_status == plus_status == 'pass'",
            "source": "https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/evaluate.py",
        }
    if name == "livecodebench":
        # Keep the official evaluator and pin the dataset call it makes without a revision argument.
        pinned_loader = (
            "import datasets, runpy; load = datasets.load_dataset; "
            f"datasets.load_dataset = lambda name, *args, **kw: load(name, *args, **"
            f"(kw | {{'revision': '{_LCB_REV}'}}) if name == '{_LCB_DATASET}' else kw); "
            "runpy.run_module('lcb_runner.runner.custom_evaluator', run_name='__main__')"
        )
        return {
            **_benchmark_identity(name),
            "scope": "Incremental v6 partition (175 tasks)",
            "install": f"Check out LiveCodeBench at {_LCB_GRADER}; install its dependencies with datasets<4.",
            "grader_argv": ["python", "-c", pinned_loader, "--scenario", "codegeneration",
                            "--release_version", "v6", "--custom_output_file", "samples.json"],
            "output": "samples_codegeneration_output_eval_all.json",
            "score": "graded_list, one boolean per candidate",
            "source": f"https://github.com/LiveCodeBench/LiveCodeBench/blob/{_LCB_GRADER}/lcb_runner/runner/custom_evaluator.py",
        }
    if name == "swe-verified":
        dataset = "SWE-bench/SWE-bench_Verified"
        dataset_export = (
            "from datasets import load_dataset; "
            f"load_dataset('{dataset}', revision='{_SWE_REV}', split='test').to_json('verified-test.jsonl')"
        )
        return {
            "dataset": dataset, "dataset_revision": _SWE_REV, "split": "test",
            "install": f"swebench=={_SWE_GRADER}", "dataset_export_argv": ["python", "-c", dataset_export],
            "grader_argv": ["python", "-m", "swebench.harness.run_evaluation", "--dataset_name",
                            "verified-test.jsonl", "--split", "test", "--predictions_path", "predictions.jsonl",
                            "--run_id", "mopd"],
            "dataset_input": "Materialize the pinned test split as verified-test.jsonl on the grader side.",
            "source": f"https://github.com/SWE-bench/SWE-bench/blob/v{_SWE_GRADER}/swebench/harness/run_evaluation.py",
        }
    harbor_datasets = {
        "deepswe": ("datacurve/deep-swe-1-1", "1.1", 1),
        "terminal-bench": ("terminal-bench/terminal-bench-2-1", "2.1", 6),
    }
    suite, version, revision = harbor_datasets[name]
    return {
        "dataset": suite, "benchmark_version": version, "harbor_revision": revision,
        "source": f"https://hub.harborframework.com/orgs/{suite.replace('/', '/datasets/', 1)}/{revision}",
        "integration": "Harbor accepts installed agents via BaseInstalledAgent and external agents via BaseAgent.",
        "agent_reference": "https://docs.harborframework.com/agents/custom-agents",
        "status": "Interface reference only. MOPD Harbor integration and execution unverified.",
    }


def _generate(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    model: dict[str, Any] = _ident(args.model, args.revision)
    native = args.backend == _NATIVE_BACKEND
    gguf = args.backend == _GGUF_BACKEND
    _check_max_seconds(args.max_seconds)
    if native and (len(args.revision) != 40 or Path(args.model).exists()
                   or not re.fullmatch(r"[\w.-]+/[\w.-]+", args.model, re.ASCII)):
        raise ValueError("ModelBackend requires an owner/repository Hub ID and full commit SHA")
    task_data = args.tasks.read_bytes()
    public_tasks = json.loads(task_data)
    _artifact_benchmark(public_tasks)
    options = json.loads(args.backend_options)
    if not isinstance(options, dict) or {"model_id", "revision"} & options.keys():
        raise ValueError("backend options must be a JSON object; model ID and revision have dedicated flags")
    if options.get("trainable"):
        raise ValueError("a frozen backend is required for generation")
    if native:
        options = {"quantize": True, "enable_thinking": False, "local_files_only": False, **options}
    if gguf and args.max_seconds is not None:
        request_timeout = options.setdefault("request_timeout", args.max_seconds)
        if request_timeout < args.max_seconds:
            raise ValueError("GGUF request_timeout must be at least --max-seconds")
    backend_metadata = dict(options)
    if gguf:
        backend_metadata.update(_gguf_hashes(options))
    if options.get("adapter_path") is not None:
        adapter = Path(options["adapter_path"]).expanduser().resolve()
        backend_metadata["adapter_sha256"] = _local_adapter_hash(adapter)
        del backend_metadata["adapter_path"]
        options["adapter_path"] = str(adapter)
    module, sep, factory = args.backend.partition(":")
    if not module or not sep or not factory:
        raise ValueError("backend factory must use module:attribute syntax")
    create_backend = getattr(importlib.import_module(module), factory)
    settings = {"n": args.n, "max_new_tokens": args.max_new_tokens, "temperature": args.temperature, "seed": args.seed}
    if args.max_seconds is not None:
        settings["max_seconds"] = args.max_seconds
    restarts = []
    with ExitStack() as stack:
        start = perf_counter()
        if gguf:
            backend = stack.enter_context(create_backend(**options))
        else:
            backend = create_backend(args.model, revision=args.revision, **options)
        load_seconds = perf_counter() - start
        model.update({"backend": args.backend, "backend_options": backend_metadata, "software": _software_versions(),
                      "device": str(getattr(backend, "device", "unknown"))})
        if native:
            import torch

            model.update({"gpu": torch.cuda.get_device_name(backend.device), "cuda": torch.version.cuda})

        def restart_gguf() -> None:
            started = perf_counter()
            try:
                stack.close()
                stack.enter_context(backend)
            except (OSError, ValueError, RuntimeError) as error:
                raise _BackendInfrastructureError(f"GGUF restart failed after a backend timeout: {error}") from error
            restarts.append(perf_counter() - started)

        candidates = generate_candidates(public_tasks, backend, restart_backend=restart_gguf if gguf else None,
                                         **settings)
    run = {
        "schema": _SCHEMA, "benchmark": public_tasks["benchmark"],
        "public_tasks_sha256": hashlib.sha256(task_data).hexdigest(),
        "model": model, "model_load_wall_seconds": load_seconds, "generation": settings, "tasks": candidates,
    }
    if gguf and args.max_seconds is not None:
        run["model_restart_wall_seconds"] = restarts
    _write(args.output, run, compact=True)


def _summarize(args: argparse.Namespace) -> dict[str, Any]:
    if bool(args.compare_run) != bool(args.compare_grades) or (args.compare_selection and not args.compare_run):
        raise ValueError("comparison requires both --compare-run and --compare-grades")
    baseline, baseline_scores = _score_run(args.run, args.grades, args.selection, args.k or [1])
    result = {"baseline": baseline, "usage_basis": "All generation attempts. VRAM is CUDA allocator peak allocated bytes when reported by the backend."}
    if args.compare_run is not None:
        comparison, comparison_scores = _score_run(
            args.compare_run, args.compare_grades, args.compare_selection, args.k or [1],
        )
        if (baseline["benchmark"] != comparison["benchmark"]
                or baseline["public_tasks_sha256"] != comparison["public_tasks_sha256"]
                or baseline["generation"]["n"] != comparison["generation"]["n"]):
            raise ValueError("comparison requires identical public task artifacts and candidate counts")
        result["comparison"] = comparison
        result["paired_task_bootstrap"] = {
            metric: paired_task_delta(scores, comparison_scores[metric], resamples=args.resamples, seed=args.bootstrap_seed)
            for metric, scores in baseline_scores.items() if metric in comparison_scores
        }
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use prepare, generate, and export in order. Print contract for the external grader, "
               "then pass its result file to summarize. For selected pass, freeze public verifier votes "
               "with select before exposing the held-out results.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="extract public prompts from a pinned release")
    prepare.add_argument("benchmark", choices=CODE_BENCHMARKS)
    prepare.add_argument("--source", type=Path, help="local copy of the pinned release (otherwise download it)")
    prepare.add_argument("--output", type=Path, required=True)
    generate = commands.add_parser("generate", help="generate unselected samples with a native or custom backend")
    generate.add_argument("--tasks", type=Path, required=True)
    generate.add_argument("--model", required=True, help="Hub checkpoint ID for the default backend")
    generate.add_argument("--revision", required=True, help="immutable model revision")
    generate.add_argument("--backend", default=_NATIVE_BACKEND,
                          help=f"trusted module:attribute backend factory. Use {_GGUF_BACKEND} with server_path "
                               "and model_path in --backend-options")
    generate.add_argument("--backend-options", default="{}",
                          help='JSON keyword arguments for the backend factory. GGUF accepts "code_prefix": true '
                               'for a Python fence charged to --max-new-tokens with thinking disabled')
    generate.add_argument("--n", type=int, default=1)
    generate.add_argument("--max-new-tokens", type=int, default=2048)
    generate.add_argument("--max-seconds", type=float,
                          help="per-sample wall time in seconds. Backends without cooperative deadlines can overrun. "
                               "Built-in GGUF restarts after a raised timeout if another sample remains")
    generate.add_argument("--temperature", type=float, default=0.2)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export", help="write all unselected samples in the official format")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    swe = commands.add_parser("export-swe", help="write SWE-bench Verified predictions from agent patch JSONL")
    swe.add_argument("--patches", type=Path, required=True, help="JSONL rows with instance_id and model_patch")
    swe.add_argument("--model", required=True)
    swe.add_argument("--revision", required=True)
    swe.add_argument("--output", type=Path, required=True)
    contract = commands.add_parser("contract", help="print grader input/command information without running a grader")
    contract.add_argument("benchmark", choices=(*CODE_BENCHMARKS, "swe-verified", "deepswe", "terminal-bench"))
    select = commands.add_parser("select", help="freeze choices from externally computed public verifier votes")
    select.add_argument("--run", type=Path, required=True)
    select.add_argument("--votes", type=Path, required=True,
                        help="JSON with run_sha256, verifier {name, revision}, and passed {task_id: [bool, ...]}")
    select.add_argument("--output", type=Path, required=True)
    summary = commands.add_parser("summarize", help="score official grades and optionally compare paired runs")
    summary.add_argument("--run", type=Path, required=True)
    summary.add_argument("--grades", type=Path, required=True)
    summary.add_argument("--selection", type=Path)
    summary.add_argument("--compare-run", type=Path)
    summary.add_argument("--compare-grades", type=Path)
    summary.add_argument("--compare-selection", type=Path)
    summary.add_argument("--k", type=int, action="append", help="repeat for multiple values (default: 1)")
    summary.add_argument("--resamples", type=int, default=10_000)
    summary.add_argument("--bootstrap-seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            _write(args.output, prepare_public_tasks(args.benchmark, args.source))
        elif args.command == "generate":
            _generate(args)
        elif args.command == "export":
            run, _ = _read_run(args.run)
            jsonl = run["benchmark"]["name"] == "humaneval-plus"
            required_suffix = ".jsonl" if jsonl else ".json"
            if args.output.suffix != required_suffix:
                raise ValueError(f"official sample filename must end in {required_suffix}")
            _write(args.output, export_candidates(run), jsonl=jsonl)
        elif args.command == "export-swe":
            if args.output.suffix != ".jsonl":
                raise ValueError("SWE-bench prediction filename must end in .jsonl")
            with args.patches.open(encoding="utf-8") as file:
                predictions = export_swe_predictions(_jsonl_rows(file), _ident(args.model, args.revision))
            _write(args.output, predictions, jsonl=True)
        elif args.command == "select":
            run, digest = _read_run(args.run)
            votes_data = args.votes.read_bytes()
            selection = freeze_public_selection(run, digest, json.loads(votes_data))
            selection["votes_sha256"] = hashlib.sha256(votes_data).hexdigest()
            _write(args.output, selection)
        elif args.command == "contract":
            json.dump(_grader_contract(args.benchmark), sys.stdout, indent=2)
            print()
        elif args.command == "summarize":
            json.dump(_summarize(args), sys.stdout, indent=2, allow_nan=False)
            print()
    except (OSError, ValueError, KeyError, TypeError, _BackendInfrastructureError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
