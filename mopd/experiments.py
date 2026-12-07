"""Run individual experiment stages and preserve their inputs and raw evidence."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import math
import re
import sys
from functools import cache, partial
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

SCHEMA_VERSION = 1
LIVE_TRAINING_STAGES = {"onpolicy-distill", "cross-onpolicy", "rl"}
PRE_EDIT_PROMPT_SHA256 = "b91f714eba5b6748b4acf54643254b714e770fcd4e6e9223b6ed385ee0414afc"
DEPENDENCIES = (
    "accelerate", "bitsandbytes", "datasets", "lm-format-enforcer", "peft", "torch",
    "transformers", "trl",
)


def _json_default(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__} as evidence")


def _json(value):
    return json.dumps(value, default=_json_default, allow_nan=False, sort_keys=True)


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _installed_versions():
    versions = {}
    for dependency in DEPENDENCIES:
        try:
            versions[dependency] = importlib.metadata.version(dependency)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


class Evidence:
    def __init__(self, args):
        self.path = args.run_dir.resolve()
        self.path.mkdir(parents=True, exist_ok=False)
        self.started = monotonic()
        source = Path(__file__).parent
        self.manifest = {
            "schema_version": SCHEMA_VERSION,
            "stage": args.stage,
            "status": "running",
            "arguments": vars(args),
            "python": sys.version,
            "dependencies": _installed_versions(),
            "source_sha256": {path.name: _sha256(path) for path in sorted(source.glob("*.py"))},
        }
        self.update()

    def update(self, **fields):
        self.manifest.update(fields)
        _write_json(self.path / "manifest.json", self.manifest)

    def append(self, name, row):
        with (self.path / (name + ".jsonl")).open("a", encoding="utf-8") as stream:
            stream.write(_json(row) + "\n")

    def finish(self, status, **fields):
        self.update(status=status, elapsed_seconds=monotonic() - self.started, **fields)


def _cuda_peak(reset=False):
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    if reset:
        for device in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device)
        return None
    return max(torch.cuda.max_memory_allocated(device) for device in range(torch.cuda.device_count()))


def _adapter_identity(adapter):
    path = adapter.resolve(strict=True)
    files = [path / name for name in ("adapter_model.safetensors", "adapter_config.json")]
    if not all(file.is_file() for file in files):
        raise ValueError(f"expected a saved PEFT safetensors adapter directory at {path}")
    return {"path": path, "sha256": {file.name: _sha256(file) for file in files}}


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def _nonnegative_float(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return value


def _seed(text):
    value = int(text)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError("expected a seed between 0 and 2^32 - 1")
    return value


def _domain_path(text):
    domain, separator, path = text.partition("=")
    if not separator or not domain or not path:
        raise argparse.ArgumentTypeError("expected DOMAIN=PATH")
    return domain, Path(path)


def _model_options(parser, *, adapters=False, action_grammar=False, native_tools=False):
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="model commit SHA or cached snapshot revision")
    parser.add_argument("--device", required=True, help="CUDA device, e.g. cuda:0")
    parser.add_argument("--quantization", choices=("none", "4bit"), required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    action_format = parser.add_mutually_exclusive_group() if native_tools else parser
    if action_grammar:
        action_format.add_argument("--constrain-actions", action="store_true", help="generate with the exact JSON action grammar")
    if native_tools:
        action_format.add_argument("--native-tools", action="store_true", help="use the checkpoint's native tool-call template")
    if adapters:
        parser.add_argument("--adapter", type=Path, help="local PEFT adapter directory")
        parser.add_argument("--lora-rank", type=_positive_int, default=None, help="LoRA rank when initializing a new adapter (default: 16)")
        parser.add_argument("--lora-alpha", type=_positive_int, default=None, help="LoRA alpha when initializing a new adapter (default: 32)")


def _task_options(parser):
    from .data import CATALOGS

    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--catalog", choices=CATALOGS, default=argparse.SUPPRESS,
                        help="fixture catalog (default: v1)")
    parser.add_argument("--limit", type=_positive_int, required=True, help="number of tasks per run")
    parser.add_argument("--domain", help="restrict the selected corpus to this domain")
    parser.add_argument("--seed", type=_seed, required=True)


def _budget_options(parser, *, sampling=True):
    parser.add_argument("--max-tokens", type=_positive_int, required=True)
    parser.add_argument("--max-turns", type=_positive_int, required=True)
    parser.add_argument("--max-seconds", type=_positive_float, required=True)
    if sampling:
        parser.add_argument("--temperature", type=_nonnegative_float, required=True)


def _grader_options(parser):
    parser.add_argument("--grader-seconds", type=_positive_float, default=30,
                        help="deadline for each private grade after candidate selection")
    parser.add_argument("--grade-all-attempts", action="store_true",
                        help="privately grade the other attempts after freezing all selected candidates")


def _training_options(parser):
    parser.add_argument("--steps", type=_positive_int, required=True)
    parser.add_argument("--learning-rate", type=_positive_float, required=True)
    parser.add_argument("--chunk-tokens", type=_positive_int, default=32)
    parser.add_argument("--seed", type=_seed, required=True)


def _specialist_options(parser, *, objectives=None):
    parser.add_argument("--teacher", type=_domain_path, action="append", required=True, help="DOMAIN=ADAPTER")
    if objectives is None:
        parser.add_argument("--kl", choices=("forward", "reverse"), required=True)
    else:
        objectives.add_argument("--kl", choices=("forward", "reverse"), default=argparse.SUPPRESS)
    parser.add_argument("--teacher-routing", choices=("domain", "feedback", "prefix-feedback"), default="domain",
                        help="use the debugging teacher if available for any episode with a command or test failure "
                             "(feedback) or only for actions whose prompt retains an earlier failure (prefix-feedback)")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)

    def stage(name, help_text):
        command = stages.add_parser(name, help=help_text)
        command.add_argument("--run-dir", type=Path, required=True, help="new evidence directory")
        return command

    baseline = stage("baseline", "evaluate the base model with one candidate per task")
    _model_options(baseline, action_grammar=True, native_tools=True)
    _task_options(baseline)
    _budget_options(baseline)
    _grader_options(baseline)

    references = stage("references", "verify and record deterministic reference traces")
    _task_options(references)
    _budget_options(references, sampling=False)

    evaluate = stage("evaluate", "compare inference policies using shared per-task limits")
    _model_options(evaluate, adapters=True, action_grammar=True, native_tools=True)
    _task_options(evaluate)
    _budget_options(evaluate)
    _grader_options(evaluate)
    evaluate.add_argument("--route", type=_domain_path, action="append", help="DOMAIN=ADAPTER")
    evaluate.add_argument("--policy", choices=("pass@1", "fixed", "adaptive", "all"), required=True)
    evaluate.add_argument("--k", type=_positive_int, help="candidate cap for fixed and adaptive policies")
    evaluate.add_argument("--retry-temperature", type=_nonnegative_float, default=argparse.SUPPRESS,
                          help="optional sampling temperature for candidate index >= 1 in fixed/adaptive policies")
    evaluate.add_argument("--record-sampled-logps", action="store_true", default=argparse.SUPPRESS,
                          help="record exact sampled-token log probabilities for the pinned LFM3 rollout")
    evaluate.add_argument("--recover-snapshot", action="store_true",
                          help="try trusted public grading on changed workspaces after turn, token or loop limits")

    sft = stage("sft", "train an action-only adapter on verified demonstrations")
    _model_options(sft, adapters=True)
    _training_options(sft)
    demos = sft.add_mutually_exclusive_group(required=True)
    demos.add_argument("--references", type=Path, help="completed references run directory")
    demos.add_argument("--external-actions", type=Path, help="lineage-qualified JSONL from mopd.swe_traces")
    demos.add_argument("--teacher-labels", type=Path, help="GGUF hard-action JSONL from mopd.teacher_labels")
    sft.add_argument("--use-trl-sft", action="store_true", help="use TRL selective log-softmax for action CE")
    sft.add_argument("--base-kl-weight", type=_nonnegative_float, default=argparse.SUPPRESS,
                     help="forward KL weight from the native base on the same reference action tokens (default: 0). "
                          "Positive weights require --references and fresh LoRA (omit --adapter).")

    specialists = stage("specialist", "continue SFT on a single domain from an existing adapter")
    _model_options(specialists, adapters=True)
    _training_options(specialists)
    specialists.add_argument("--references", type=Path, required=True, help="completed references run directory")
    specialists.add_argument("--domain", required=True)
    specialists.add_argument("--use-trl-sft", action="store_true", help="use TRL selective log-softmax for action CE")

    frozen = stage("offline-distill", "distill persisted student trajectories with frozen teachers")
    _model_options(frozen, adapters=True)
    _training_options(frozen)
    frozen.add_argument("--trajectories", type=Path, required=True, help="completed train-split rollout run directory")
    objectives = frozen.add_mutually_exclusive_group(required=True)
    _specialist_options(frozen, objectives=objectives)
    objectives.add_argument("--cached-opd", choices=("endpoint", "shift"), default=argparse.SUPPRESS,
                            help="cache sampled-token scores from v2 train pass@1 traces and apply clipped OPD")
    frozen.add_argument("--teacher-precursor", type=Path, default=argparse.SUPPRESS,
                        help="frozen historical starting adapter shared by the shift teachers")
    frozen.add_argument("--teacher-lineage", type=_domain_path, action="append", default=argparse.SUPPRESS,
                        help="DOMAIN=MANIFEST proving the shift teacher's output and starting adapter")
    frozen.add_argument("--require-sampled-logps", action="store_true", default=argparse.SUPPRESS,
                        help="require sampled-token log probabilities in the cached OPD source run")
    frozen.add_argument("--shift-anchor", type=Path, default=argparse.SUPPRESS,
                        help="frozen adapter onto which to transport the teacher logit shift")
    frozen.add_argument("--advantage-regulation", choices=("raw", "clip", "log"), default=argparse.SUPPRESS,
                        help="regulate cached OPD advantages (default: log)")
    frozen.add_argument("--prefix-tokens", type=_positive_int, default=argparse.SUPPRESS,
                        help="score at most this many recorded action tokens per rollout (default: all)")

    for name, help_text in (
        ("onpolicy-distill", "distill fresh student trajectories with frozen teachers"),
        ("cross-onpolicy", "distill fresh student trajectories with a frozen cross-tokenizer teacher"),
        ("rl", "train on fresh trajectories using task rewards"),
    ):
        command = stage(name, help_text)
        _model_options(command, adapters=True, action_grammar=name != "rl")
        _task_options(command)
        _budget_options(command)
        command.add_argument("--steps", type=_positive_int, required=True)
        command.add_argument("--learning-rate", type=_positive_float, required=True)
        command.add_argument("--chunk-tokens", type=_positive_int, default=32)
        if name == "onpolicy-distill":
            _specialist_options(command)
            command.add_argument("--platonic-cache", type=Path, default=argparse.SUPPRESS,
                                 help="verified train-view embeddings; with both weights zero, run a compute-matched control")
            command.add_argument("--platonic-cache-sha256", default=argparse.SUPPRESS,
                                 help="trusted SHA-256 digest required with --platonic-cache")
            command.add_argument("--alignment-weight", type=_nonnegative_float, default=argparse.SUPPRESS,
                                 help="weight for cached cross-teacher relational alignment (default: 0)")
            command.add_argument("--jepa-weight", type=_nonnegative_float, default=argparse.SUPPRESS,
                                 help="weight for live tool-observation prediction (default: 0)")
            command.add_argument("--shuffle-alignment", action="store_true", default=argparse.SUPPRESS,
                                 help="derange the target task groups while retaining their view pairs")
            command.add_argument("--shuffle-jepa", action="store_true", default=argparse.SUPPRESS,
                                 help="use a distinct tool observation as the target when available")
        elif name == "cross-onpolicy":
            command.add_argument("--teacher-model", required=True, help="Hugging Face model ID or local snapshot")
            command.add_argument("--teacher-revision", required=True, help="full Hugging Face commit SHA")
            command.add_argument("--teacher-quantization", choices=("none", "4bit"),
                                 help="frozen teacher quantization (defaults to --quantization)")
            command.add_argument("--teacher-local-files-only", action="store_true",
                                 help="load the teacher offline (also implied by --local-files-only)")
        else:
            command.add_argument("--group-size", type=_positive_int, required=True)
            command.add_argument("--leave-one-out", action="store_true", help="subtract the mean reward of other group members")
            command.add_argument("--token-cost", type=_nonnegative_float, default=0.02,
                                 help="cost of consuming the full completion token budget")
            command.add_argument("--turn-cost", type=_nonnegative_float, default=0.02,
                                 help="cost of consuming the full turn budget")
            command.add_argument("--loop-penalty", type=_nonnegative_float, default=0.05,
                                 help="one-time cost of repeating an exact action or terminating in a loop")
            command.add_argument("--token-level-loss", action="store_true",
                                 help="DAPO token-level PG normalization over total target tokens")
            command.add_argument("--clip-low", type=_positive_float, default=None,
                                 help="DAPO lower ratio clip epsilon (e.g. 0.20)")
            command.add_argument("--clip-high", type=_positive_float, default=None,
                                 help="DAPO upper ratio clip epsilon (Clip-Higher, e.g. 0.28)")
            command.add_argument("--dynamic-sampling", action="store_true",
                                 help="DAPO dynamic sampling: resample another task on zero-variance groups")
            command.add_argument("--max-resample-tasks", type=_positive_int, default=8,
                                 help="max tasks to probe per step under --dynamic-sampling")
            command.add_argument("--greso-streak", type=int, default=0,
                                 help="GRESO zero-variance streak threshold to stochastically skip tasks (0 disables)")
            command.add_argument("--greso-keep-prob", type=float, default=0.15,
                                 help="GRESO keep probability once a task hits --greso-streak")
            command.add_argument("--task-offset", type=int, default=0,
                                 help="starting fixture offset for resuming RL on unseen train tasks")

    report = stages.add_parser("report", help="print summaries for completed runs")
    report.add_argument("run_dirs", type=Path, nargs="+")
    return parser


def _routes(items, domains, *, optional=()):
    routes = dict(items)
    required = set(domains)
    if len(routes) != len(items) or not required <= routes.keys() <= required.union(optional):
        message = f"specify exactly one adapter for each selected domain: {sorted(required)}"
        if optional:
            message += f". Additional adapters allowed for {sorted(optional)}"
        raise ValueError(message)
    return {domain: _adapter_identity(path) for domain, path in routes.items()}


def _model_source(args, *, teacher=False):
    if not re.fullmatch(r"cuda(?::\d+)?", args.device):
        raise ValueError("--device must identify a CUDA device")
    model = args.teacher_model if teacher else args.model
    revision = args.teacher_revision if teacher else args.revision
    revision_option = "--teacher-revision" if teacher else "--revision"
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"{revision_option} must be a full Hugging Face model commit SHA")
    model_dir = Path(model).expanduser()
    source = {"id": model, "revision": revision,
              "local_files_only": args.local_files_only or (teacher and args.teacher_local_files_only)}
    if model_dir.is_dir():
        path = model_dir.resolve()
        if path.name != revision or path.parent.name != "snapshots":
            raise ValueError(f"a local model directory must be a Hugging Face snapshot matching {revision_option}")
        source["id"] = path
    return source


def _sampled_logps_protocol():
    from .model import SAMPLED_LOGPS_TRANSFORMERS

    return {"schema_version": 1, "method": "hf_sample_logits_fp32", "transformers": SAMPLED_LOGPS_TRANSFORMERS,
            "temperature": 1.0, "top_k": 0, "top_p": 1.0}


def _load_model(args, source, evidence, *, adapter=None, trainable=False):
    from .model import ModelBackend

    torch = sys.modules["torch"]
    if trainable:
        torch.manual_seed(args.seed)
    _cuda_peak(reset=True)
    started = monotonic()
    constrain_actions = getattr(args, "constrain_actions", False)
    native_tools = getattr(args, "native_tools", False)
    capture = {"record_sampled_logps": True} if getattr(args, "record_sampled_logps", False) else {}
    if getattr(args, "lora_rank", None) is not None:
        capture["lora_rank"] = int(args.lora_rank)
    if getattr(args, "lora_alpha", None) is not None:
        capture["lora_alpha"] = int(args.lora_alpha)
    backend = ModelBackend(
        source["id"], revision=source["revision"], local_files_only=source["local_files_only"],
        quantize=args.quantization == "4bit", device=args.device,
        enable_thinking=args.enable_thinking, trainable=trainable, constrain_actions=constrain_actions,
        native_tools=native_tools, adapter_path=adapter["path"] if adapter else None, **capture,
    )
    evidence.append("model_loads", {
        "model": source, "adapter": adapter, "trainable": trainable, "constrain_actions": constrain_actions,
        "native_tools": native_tools, "quantization": args.quantization, "device": args.device,
        "enable_thinking": args.enable_thinking, "seconds": monotonic() - started, "peak_vram_bytes": _cuda_peak(),
        **capture,
    })
    return backend


class MeasuredBackend:
    def __init__(self, backend, *, record_sampled_logps=False):
        self.backend = backend
        self.metrics = []
        self.sampled_logps = [] if record_sampled_logps else None
        self._lock = Lock()
        self._closed = False
        self._in_flight = False
        self.calls = 0
        generate_until = getattr(backend, "generate_until", None)
        if callable(generate_until):
            self.generate_until = partial(self._measure, generate_until)

    @property
    def native_tools(self):
        return getattr(self.backend, "native_tools", False)

    def generate(self, messages, *, max_new_tokens, temperature, seed):
        return self._measure(self.backend.generate, messages, max_new_tokens=max_new_tokens,
                             temperature=temperature, seed=seed)

    def _measure(self, generation, messages, **options):
        with self._lock:
            if self._closed:
                raise RuntimeError("episode already closed")
            self._in_flight = True
            self.calls += 1
        previous = getattr(self.backend, "last_generation_metrics", None)
        try:
            result = generation(messages, **options)
            if self.sampled_logps is not None:
                logps = getattr(self.backend, "last_sampled_logps", None)
                if logps is None or len(logps) != len(result.token_ids):
                    raise ValueError("Successful generation is missing aligned sampled log probabilities")
                with self._lock:
                    if not self._closed:
                        self.sampled_logps.append((list(result.prompt_ids), list(result.token_ids), list(logps)))
            return result
        finally:
            metric = getattr(self.backend, "last_generation_metrics", None)
            with self._lock:
                if metric is not None and metric is not previous:
                    self.metrics.append(metric)
                self._in_flight = False

    def close(self):
        with self._lock:
            self._closed = True
            return not self._in_flight


def _public_status(fixture, episode, intact, max_seconds, *, deadline=None):
    from .data import grade_public
    from .sandbox import SandboxTimeout

    if not (episode.submitted or episode.recovered_snapshot):
        return "unsubmitted"
    if not intact:
        return "smoke_file_changed"
    started = monotonic()
    if deadline is not None:
        max_seconds = deadline - started
    if max_seconds <= 0:
        return "budget_exhausted"
    try:
        passed = grade_public(fixture, episode.candidate_files, max_seconds=max_seconds,
                              executable_files=episode.candidate_executable_files)
    except SandboxTimeout:
        if monotonic() - started < max_seconds:
            raise
        return "budget_exhausted"
    finished = monotonic()
    if finished - started > max_seconds or (deadline is not None and finished >= deadline):
        return "budget_exhausted"
    return "pass" if passed else "fail"


def _public_feedback(row):
    status = row["public_grade_status"]
    episode = row["episode"]
    if status == "unsubmitted" or (episode.recovered_snapshot and status != "pass"):
        from .agent import unsubmitted_feedback

        return unsubmitted_feedback(episode)
    if status == "smoke_file_changed":
        return "The public test file was changed. Preserve the original test file."
    if status == "fail":
        public_message = "The submitted candidate failed the trusted public checks."
        if episode.public_passed is False and episode.public_feedback:
            public_message += "\n" + episode.public_feedback
        return public_message
    if status == "budget_exhausted":
        return "Public verification could not finish within the attempt budget."
    return ""


def _episode(backend, fixture, task, args, evidence, *, stream="candidates", feedback="", temperature=None, **context):
    from .agent import run_episode
    from .data import SMOKE_FILE
    from .sandbox import SandboxError

    budget = context["budget"]
    measured = MeasuredBackend(backend, record_sampled_logps=getattr(args, "record_sampled_logps", False))
    _cuda_peak(reset=True)
    started = monotonic()
    options = {"confirm_commands": True} if getattr(args, "platonic_cache", None) else {}
    effective_temperature = args.temperature if temperature is None else temperature
    try:
        episode = run_episode(measured, task, temperature=effective_temperature, feedback=feedback,
                              recover_snapshot=getattr(args, "recover_snapshot", False), **budget, **options)
    except BaseException as error:
        evidence.append(stream, {"task_id": task.id, "domain": task.domain, **context,
                                 "seconds": monotonic() - started, "peak_vram_bytes": _cuda_peak(),
                                 "generated_tokens": None, "prompt_tokens": None, "error": type(error).__name__})
        raise
    finally:
        backend_idle = measured.close()
    metrics = list(measured.metrics)
    prompt_tokens = max(sum(len(step.prompt_ids) for step in episode.steps), sum(metric.prompt_tokens for metric in metrics))
    generated_tokens = max(sum(len(step.token_ids) for step in episode.steps),
                           sum(metric.generated_tokens for metric in metrics))
    turns = max(len(episode.steps), measured.calls)
    peaks = [metric.peak_allocated_bytes for metric in metrics]
    if (peak := _cuda_peak()) is not None:
        peaks.append(peak)
    public_test_intact = episode.candidate_files.get(SMOKE_FILE) == task.files[SMOKE_FILE]
    runner_seconds = monotonic() - started
    row = {
        "task_id": task.id, "domain": task.domain, "episode": episode, **context,
        "public_test_intact": public_test_intact, "backend_idle": backend_idle,
        "runner_seconds": runner_seconds, "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens, "turns": turns, "action_turns": len(episode.steps),
        "peak_vram_bytes": max(peaks, default=None), "generation_metrics": metrics,
    }
    if measured.sampled_logps is not None:
        if len(measured.sampled_logps) != len(episode.steps):
            raise ValueError(f"{task.id}: sampled log probabilities do not align with episode turns")
        captured = []
        for turn, ((prompt, tokens, logps), step) in enumerate(zip(measured.sampled_logps, episode.steps, strict=True)):
            if prompt != step.prompt_ids or tokens != step.token_ids:
                raise ValueError(f"{task.id}: sampled log probabilities do not match turn {turn} token IDs")
            captured.append({"turn": turn, "prompt_ids": prompt, "token_ids": tokens, "logps": logps})
        row["sampled_logps"] = captured
    public_started = monotonic()
    deadline = started + budget["max_seconds"] if episode.recovered_snapshot else None
    try:
        status = _public_status(fixture, episode, public_test_intact, budget["max_seconds"] - runner_seconds,
                                deadline=deadline)
    except Exception as error:
        status = "infrastructure_error" if isinstance(error, SandboxError) else "grader_error"
        evidence.append(stream, {**row, "public_grade_status": status, "public_passed": False,
                                 "seconds": monotonic() - started, "error": type(error).__name__})
        raise
    row.update(public_grade_status=status, public_passed=status == "pass", seconds=monotonic() - started,
               public_grade_seconds=monotonic() - public_started,
               budget_exhausted=episode.termination in {"time_limit", "backend_timeout"}
               or "budget_exhausted" in {status, episode.recovery_status})
    evidence.append(stream, row)
    if episode.termination in {"backend_error", "sandbox_error"}:
        raise RuntimeError(f"{task.id}: {episode.termination}: {episode.error}")
    if episode.termination == "backend_timeout" and not backend_idle:
        raise RuntimeError(f"{task.id}: generation deadline expired while the backend was still active")
    if generated_tokens > budget["max_tokens"] or turns > budget["max_turns"]:
        raise RuntimeError(f"{task.id}: runner exceeded the generation budget")
    return row


def _full_budget(args, seed):
    return {
        "seed": seed, "max_tokens": args.max_tokens, "max_turns": args.max_turns,
        "max_seconds": args.max_seconds,
    }


def _episode_seed(seed, index):
    from .agent import MAX_TURNS

    return (seed + index * MAX_TURNS) % 2**32


def _selection(candidates):
    for index, row in enumerate(candidates):
        if row["public_passed"]:
            return index
    return next((index for index, row in enumerate(candidates) if row["episode"].submitted), None)


def _policy_candidates(backend, fixture, args, evidence, *, policy, k, seed):
    task = fixture.to_task()
    started = monotonic()
    remaining_tokens, remaining_turns = args.max_tokens, args.max_turns
    rows = []
    for index in range(k):
        remaining_seconds = args.max_seconds - (monotonic() - started)
        if remaining_seconds <= 0:
            break
        slots = k - index
        budget = {
            "seed": _episode_seed(seed, index),
            "max_tokens": remaining_tokens // slots,
            "max_turns": remaining_turns // slots,
            "max_seconds": remaining_seconds / slots,
        }
        feedback = _public_feedback(rows[-1]) if policy == "adaptive" and rows else ""
        retry_temp = getattr(args, "retry_temperature", None)
        attempt_temp = retry_temp if (index > 0 and retry_temp is not None) else args.temperature
        row = _episode(backend, fixture, task, args, evidence, feedback=feedback,
                       temperature=attempt_temp, budget=budget, policy=policy, candidate=index)
        rows.append(row)
        remaining_tokens -= row["generated_tokens"]
        remaining_turns -= row["turns"]
        if policy == "adaptive" and row["public_passed"]:
            break
    return rows, monotonic() - started


def _validate_args(args):
    from .agent import MAX_BRANCHES, MAX_SECONDS, MAX_TOKENS, MAX_TURNS

    if hasattr(args, "max_tokens") and (
        args.max_tokens > MAX_TOKENS or args.max_turns > MAX_TURNS or args.max_seconds > MAX_SECONDS
    ):
        raise ValueError(f"runtime caps are {MAX_TOKENS} tokens, {MAX_TURNS} turns and {MAX_SECONDS} seconds")
    if getattr(args, "grader_seconds", 0) > MAX_SECONDS:
        raise ValueError(f"--grader-seconds cannot exceed {MAX_SECONDS}")
    if (args.stage in LIVE_TRAINING_STAGES or args.stage == "references") and args.split != "train":
        raise ValueError(f"{args.stage} requires --split train")
    if (args.stage in LIVE_TRAINING_STAGES or args.stage in {"specialist", "offline-distill"}) and args.adapter is None:
        raise ValueError(f"{args.stage} requires --adapter")
    if args.stage == "sft" and getattr(args, "base_kl_weight", 0):
        if args.adapter is not None:
            raise ValueError("--base-kl-weight requires fresh LoRA when positive (omit --adapter)")
        if args.references is None:
            raise ValueError("--base-kl-weight requires --references when positive")
    if args.stage == "offline-distill":
        cached_opd = getattr(args, "cached_opd", None)
        if cached_opd and args.teacher_routing != "domain":
            raise ValueError("--cached-opd requires fixed domain teacher routing")
        shift_requested = cached_opd == "shift"
        if any(hasattr(args, option) != shift_requested for option in ("teacher_precursor", "shift_anchor", "teacher_lineage")):
            raise ValueError("--teacher-precursor, --shift-anchor and --teacher-lineage are required only for --cached-opd shift")
        if cached_opd is None and any(hasattr(args, name) for name in (
            "advantage_regulation", "prefix_tokens", "require_sampled_logps",
        )):
            raise ValueError("--advantage-regulation, --prefix-tokens and --require-sampled-logps require --cached-opd")
        if cached_opd is not None and not hasattr(args, "advantage_regulation"):
            args.advantage_regulation = "log"
    if args.stage == "onpolicy-distill":
        cache_path = getattr(args, "platonic_cache", None)
        cache_pin = getattr(args, "platonic_cache_sha256", None)
        if cache_path and getattr(args, "catalog", "v1") != "v1":
            raise ValueError("--platonic-cache requires the v1 fixture catalog")
        if cache_path and (not cache_pin or not re.fullmatch(r"[a-f0-9]{64}", cache_pin)):
            raise ValueError("--platonic-cache requires --platonic-cache-sha256 with a lowercase SHA-256 digest")
        if not cache_path and any(hasattr(args, name) for name in (
            "alignment_weight", "jepa_weight", "shuffle_alignment", "shuffle_jepa", "platonic_cache_sha256",
        )):
            raise ValueError("Platonic controls and cache digest require --platonic-cache")
    if args.stage == "rl":
        if args.temperature <= 0:
            raise ValueError("rl requires a positive sampling temperature")
        if args.leave_one_out and args.group_size < 2:
            raise ValueError("--leave-one-out requires --group-size of at least 2")
        if (getattr(args, "clip_low", None) is None) != (getattr(args, "clip_high", None) is None):
            raise ValueError("--clip-low and --clip-high must be supplied together")
        if getattr(args, "greso_streak", 0) < 0:
            raise ValueError("--greso-streak must be non-negative")
        if not (0.0 <= getattr(args, "greso_keep_prob", 0.15) <= 1.0):
            raise ValueError("--greso-keep-prob must be in [0, 1]")
    if args.stage == "evaluate":
        if args.adapter and args.route:
            raise ValueError("choose either --adapter or --route")
        if args.policy == "pass@1":
            if args.k is not None:
                raise ValueError("--k applies to fixed and adaptive policies")
        elif args.k is None or not 2 <= args.k <= min(MAX_BRANCHES, args.max_tokens, args.max_turns):
            raise ValueError("--k must be at least 2 and within the branch, token and turn caps")
        if getattr(args, "record_sampled_logps", False):
            from .model import _sampled_logps_model

            if (args.policy != "pass@1" or args.adapter is None or args.route or args.constrain_actions
                    or args.native_tools or args.temperature != 1.0 or not _sampled_logps_model(args.model, args.revision)):
                raise ValueError("--record-sampled-logps requires the pinned LFM3 checkpoint, one --adapter, "
                                 "--policy pass@1, --temperature 1 and unmasked JSON actions")


def _record_tasks(evidence, task_rows):
    evidence.update(tasks=task_rows, task_ids=[row["id"] for row in task_rows])


def _fixtures(args, evidence):
    from .data import load_split

    fixtures = load_split(args.split, seed=args.seed, limit=args.limit, domain=args.domain,
                          catalog=getattr(args, "catalog", "v1"))
    if len(fixtures) != args.limit:
        raise ValueError(f"requested {args.limit} {args.split} fixtures, found {len(fixtures)}")
    _record_tasks(evidence, [{"id": fixture.id, "family": fixture.family, "domain": fixture.domain,
                             "split": fixture.split} for fixture in fixtures])
    return fixtures


def _completed_run(path, *, stages):
    path = path.resolve(strict=True)
    manifest_bytes = (path / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["schema_version"] != SCHEMA_VERSION or manifest["status"] != "complete"
            or manifest["stage"] not in stages):
        raise ValueError(f"expected a completed {' or '.join(stages)} run at {path}")
    return path, manifest, hashlib.sha256(manifest_bytes).hexdigest()


def _teacher_lineage(items, teachers, precursor, model):
    manifests = dict(items)
    if len(manifests) != len(items) or manifests.keys() != teachers.keys():
        raise ValueError(f"specify one --teacher-lineage DOMAIN=MANIFEST for each teacher: {sorted(teachers)}")
    lineage = {}
    for domain, path in manifests.items():
        path = path.resolve(strict=True)
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("status") != "complete"
                or manifest.get("stage") not in LIVE_TRAINING_STAGES | {"specialist", "sft", "offline-distill"}):
            raise ValueError(f"Teacher lineage for {domain} requires a completed training manifest: {path}")
        arguments = manifest.get("arguments", {})
        domain_claims = {value for value in (manifest.get("domain"), arguments.get("domain")) if value is not None}
        domain_claims.update(task["domain"] for task in manifest.get("tasks", []) if "domain" in task)
        if domain_claims != {domain}:
            raise ValueError(f"Teacher lineage for {domain} does not match the manifest's training domain: {path}")
        recorded_model = manifest.get("model", {})
        pinned_model = {"id": str(model["id"]), "revision": model["revision"]}
        if any(recorded_model.get(key) != value for key, value in pinned_model.items()):
            raise ValueError(f"Teacher lineage for {domain} has a different base checkpoint or revision: {path}")

        identities = {}
        for role, recorded, actual in (
            ("endpoint", manifest.get("summary", {}).get("adapter"), teachers[domain]),
            ("precursor", manifest.get("adapter"), precursor),
        ):
            if not isinstance(recorded, dict) or recorded.get("sha256") != actual["sha256"]:
                raise ValueError(f"Teacher lineage for {domain} has a different {role} adapter SHA-256: {path}")
            recorded_path = recorded.get("path")
            available = isinstance(recorded_path, str) and all(
                (Path(recorded_path) / name).is_file() for name in recorded["sha256"]
            )
            identities[role] = {"path": recorded_path, "sha256": recorded["sha256"], "available": available}
        lineage[domain] = {"path": path, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                           "stage": manifest["stage"], "domain": domain, "model": pinned_model, **identities}
    return lineage


def _train_input(args, evidence, model, adapter):
    stages = ("baseline", "evaluate") if args.stage == "offline-distill" else ("references",)
    path, manifest, manifest_digest = _completed_run(
        args.trajectories if args.stage == "offline-distill" else args.references, stages=stages,
    )
    rollout_args = manifest["arguments"]
    cached_opd = getattr(args, "cached_opd", None)
    if rollout_args["split"] != "train":
        raise ValueError("training data must come from the train split")
    if args.stage == "offline-distill":
        if manifest.get("native_tools") or rollout_args.get("native_tools"):
            raise ValueError("offline distillation requires JSON action trajectories; recollect without --native-tools")
        if manifest["stage"] == "evaluate" and rollout_args["policy"] != "pass@1":
            raise ValueError("offline distillation requires an unselected pass@1 trajectory run")
        if cached_opd:
            if manifest["stage"] != "evaluate" or rollout_args.get("catalog") != "v2":
                raise ValueError("--cached-opd requires evaluate --catalog v2 --split train --policy pass@1")
            temperature = rollout_args.get("temperature")
            if (type(temperature) not in (int, float) or temperature != 1
                    or rollout_args.get("constrain_actions") is not False or manifest.get("constrain_actions")
                    or rollout_args.get("route") or manifest.get("routes")):
                raise ValueError("--cached-opd requires unmasked temperature-1 rollouts from one starting adapter")
        rollout_model = manifest["model"]
        rollout_adapter = manifest.get("adapter")
        if (rollout_model["id"] != str(model["id"]) or rollout_model["revision"] != model["revision"]
                or rollout_adapter is None or rollout_adapter["sha256"] != adapter["sha256"]):
            raise ValueError("offline trajectories must come from the same base revision and starting adapter")
        for option in ("enable_thinking", "quantization"):
            if rollout_args[option] != getattr(args, option):
                raise ValueError(f"offline trajectory input differs in {option}")
        stream = "candidates"
    else:
        stream = "references"
    source_file = path / (stream + ".jsonl")
    trace_digest = hashlib.sha256()
    rows = []
    with source_file.open("rb") as stream_file:
        for line in stream_file:
            trace_digest.update(line)
            rows.append(json.loads(line))
    provenance = {"path": path, "manifest_sha256": manifest_digest,
                  "trace_sha256": trace_digest.hexdigest(), "source_sha256": manifest["source_sha256"]}
    if [row["task_id"] for row in rows] != manifest["task_ids"]:
        raise ValueError("trajectory task IDs differ from the source manifest")
    if cached_opd:
        from .cached_opd import validate_sampled_logps
        from .data import load_split
        from .model import _sampled_logps_model

        recorded = "sampled_logps" in manifest or "record_sampled_logps" in rollout_args
        if recorded and (rollout_args.get("record_sampled_logps") is not True
                         or _json(manifest.get("sampled_logps")) != _json(_sampled_logps_protocol())
                         or not _sampled_logps_model(model["id"], model["revision"])):
            raise ValueError("Invalid sampled log probability provenance in the source manifest")
        require_sampled = getattr(args, "require_sampled_logps", False)
        validate_sampled_logps(rows, recorded=recorded, required=require_sampled)
        provenance["behavior_source"] = "sampled" if recorded else "recomputed"
        if recorded:
            provenance["sampled_logps"] = manifest["sampled_logps"]
        train_tasks = {(fixture.id, fixture.domain) for fixture in load_split("train", catalog="v2")}
        if len(set(manifest["task_ids"])) != len(rows) or any(
            (row["task_id"], row["domain"]) not in train_tasks or row["policy"] != "pass@1"
            or type(row["candidate"]) is not int or row["candidate"] != 0 or row["episode"]["task_id"] != row["task_id"]
            for row in rows
        ):
            raise ValueError("--cached-opd requires one unselected candidate per known v2 train task in its domain")
    if stream == "references":
        if any(not row["verified"] for row in rows):
            raise ValueError("reference input contains an unverified trace")
        provenance.update(_reference_protocol(rows, manifest.get("reference_prompt_sha256")))
    else:
        from .agent import SYSTEM_PROMPT

        if any(step["messages"][0]["content"] != SYSTEM_PROMPT for row in rows for step in row["episode"]["steps"]):
            raise ValueError("frozen trajectories use a different agent system prompt; recollect them")
        provenance.update(rollout_arguments=rollout_args, agent_prompt_sha256=_text_sha256(SYSTEM_PROMPT))
    evidence.update(training_input=provenance)
    if args.stage == "specialist":
        rows = [row for row in rows if row["domain"] == args.domain]
    if not rows:
        raise ValueError("no training trajectories for the selected stage")
    return rows


def _validate_sft_action(messages, target):
    from .agent import _parse_action

    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        raise ValueError("an SFT prefix requires a system message and complete user/action pairs")
    roles = ["system", "user"] + ["assistant", "user"] * ((len(messages) - 2) // 2)
    if any(message["role"] != role or not isinstance(message["content"], str)
           for message, role in zip(messages, roles, strict=True)):
        raise ValueError("SFT prefix contains invalid message roles or content")
    return _parse_action(target)


def _reference_protocol(rows, declared_hash):
    from .agent import MAX_CONTEXT_CHARS, SYSTEM_PROMPT

    pre_edit_prompt = SYSTEM_PROMPT.replace(
        '{"action":"edit","path":"relative/file","old":"exact text to replace","new":"replacement text"}\n', "",
    ).replace("Edit requires nonempty old text that occurs exactly once. Use empty new text to delete a match.\n", "")
    current_hash = _text_sha256(SYSTEM_PROMPT)
    source_hashes = set()
    for row in rows:
        episode = row["episode"]
        if not episode["submitted"] or episode["public_passed"] is not True or not episode["steps"]:
            raise ValueError(f"reference {row['task_id']} has no passing submitted trace")
        for step in episode["steps"]:
            messages = step["messages"]
            action = _validate_sft_action(messages, step["raw_response"])
            if action != step["action"]:
                raise ValueError(f"recorded action differs from the raw response for {row['task_id']}")
            prompt = messages[0]["content"]
            source_hash = _text_sha256(prompt)
            source_hashes.add(source_hash)
            if prompt != SYSTEM_PROMPT:
                if (prompt != pre_edit_prompt or source_hash != PRE_EDIT_PROMPT_SHA256
                        or action["action"] == "edit"):
                    raise ValueError("reference prompt is incompatible with the current action schema; rematerialize references")
                messages[0] = {"role": "system", "content": SYSTEM_PROMPT}
            if sum(len(message["content"]) for message in messages) > MAX_CONTEXT_CHARS:
                raise ValueError("reference prefix exceeds the current context cap; rematerialize references")
    if len(source_hashes) != 1 or (declared_hash is not None and declared_hash not in source_hashes):
        raise ValueError("reference prompt hashes are inconsistent; rematerialize references")
    source_hash = source_hashes.pop()
    return {"reference_prompt_sha256": source_hash, "training_prompt_sha256": current_hash,
            "prompt_compatibility": "add_exact_edit_schema" if source_hash != current_hash else "exact"}


def _external_input(args, evidence):
    from .agent import SYSTEM_PROMPT, _unique_fields
    from .swe_traces import GYM_TASKS, GYM_TRACES, SMITH_TASK_SHARDS, SMITH_TASKS, SMITH_TRACES, VERIFIED

    path = args.external_actions.resolve(strict=True)
    summary_path = path.with_suffix(".summary.json")
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes, object_pairs_hook=_unique_fields)
    pairs = (
        (GYM_TRACES.provenance(), GYM_TASKS.provenance()),
        (SMITH_TRACES.provenance(), SMITH_TASKS.provenance()),
        (SMITH_TRACES.provenance(), [shard.provenance() for shard in SMITH_TASK_SHARDS]),
    )
    trajectory_source = summary.get("trajectory_source")
    task_source = summary.get("task_source")
    deny_source = summary.get("deny_source")
    is_pi_local = (
        summary.get("source") == "LOCAL_PI_SESSIONS"
        and "--home-kosal-mopd--" in (summary.get("excluded_dirs") or [])
    )
    if not is_pi_local and ((trajectory_source, task_source) not in pairs or deny_source != VERIFIED.provenance()):
        raise ValueError("external actions require pinned SWE trace, task and evaluation-exclusion lineage")
    audit = summary.get("audit")
    rows, count = [], 0
    with path.open("rb") as stream:
        data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if isinstance(audit, dict) and "exported_sha256" in audit and audit["exported_sha256"] != data_hash:
            raise ValueError("external action SHA-256 disagrees with its import summary audit")
        stream.seek(0)
        for line in stream:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            provenance = row["provenance"]
            if is_pi_local:
                if (provenance.get("source") != "LOCAL_PI_SESSIONS"
                        or not isinstance(row["task_id"], str) or not row["task_id"].strip()):
                    raise ValueError(f"external action at line {count + 1} has inconsistent Pi lineage")
            elif (provenance["upstream_outcome"] != "resolved"
                    or provenance["trajectory_source"] != trajectory_source or provenance["task_source"] != task_source
                    or not isinstance(row["task_id"], str) or not row["task_id"].strip()
                    or any(type(provenance[key]) is not int or provenance[key] < 0 for key in ("source_row", "turn"))):
                raise ValueError(f"external action at line {count + 1} has inconsistent lineage")
            _validate_sft_action(row["messages"], row["target"])
            if row["messages"][0]["content"] != SYSTEM_PROMPT:
                raise ValueError(f"external action at line {count + 1} uses a different agent system prompt")
            if count < args.steps:
                rows.append(row)
            count += 1
    if not rows or count != summary["counts"]["exported_examples"]:
        raise ValueError("external action count disagrees with its import summary or is zero")
    evidence.update(training_input={
        "path": path, "trace_sha256": data_hash, "summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
        "trajectory_source": trajectory_source, "task_source": task_source, "deny_source": deny_source,
        "example_count": count, "training_prompt_sha256": _text_sha256(SYSTEM_PROMPT),
    })
    return rows


def _teacher_label_input(args, evidence):
    from .teacher_labels import validate_teacher_labels

    rows, provenance = validate_teacher_labels(args.teacher_labels)
    for row in rows:
        _validate_sft_action(row["messages"], row["target"])
    evidence.update(training_input=provenance)
    return rows[:args.steps]


def _training_action(examples, steps):
    actions = [examples(step["prompt_ids"], step["token_ids"]) for step in steps if step["token_ids"]]
    if any(not action.prompt_ids for action in actions):
        raise ValueError("sampled actions need exact prompt token IDs")
    return actions


def _is_command_failure(step):
    if (step["action"] or {}).get("action") not in {"exec", "test"}:
        return False
    first_line = step["observation"].partition("\n")[0]
    return (re.fullmatch(r"exit code -?[1-9][0-9]*", first_line) is not None
            or first_line.startswith("Action failed: ")
            or first_line in {"workspace time limit reached", "workspace operation exceeded its time limit"})


def _retains_failure_pair(messages, steps_back, failure):
    # The runtime trims completed pairs from the front. If the most recent
    # failure is outside this suffix, all earlier failures are outside it too.
    offset = len(messages) - 2 * steps_back
    return offset >= 2 and offset % 2 == 0 and messages[offset:offset + 2] == [
        {"role": "assistant", "content": failure["raw_response"]},
        {"role": "user", "content": "Tool observation:\n" + failure["observation"]},
    ]


def _prefix_teacher_routes(steps, domain, feedback_teacher):
    action_teachers = []
    latest_failure = None
    for index, step in enumerate(steps):
        if step["token_ids"]:
            route = {"step": index, "teacher": domain, "target_tokens": len(step["token_ids"])}
            if latest_failure is not None and _retains_failure_pair(
                step["messages"], index - latest_failure, steps[latest_failure],
            ):
                route.update(teacher=feedback_teacher, retained_failure_step=latest_failure)
            action_teachers.append(route)
        if _is_command_failure(step):
            latest_failure = index
    return action_teachers


def _distill_update(trainer, steps, domain, teachers, args, *, auxiliary=None):
    from .training import ActionExample

    routing = args.teacher_routing
    metadata = {"teacher_routing": routing, "teacher_reason": "task_domain"}
    teacher = domain
    if routing in {"feedback", "prefix-feedback"}:
        failure_step = next((index for index, step in enumerate(steps) if _is_command_failure(step)), None)
        metadata["teacher_reason"] = "no_visible_failure"
        if failure_step is not None:
            metadata["feedback_step"] = failure_step
            if "debugging" in teachers:
                teacher = "debugging"
                metadata["teacher_reason"] = "visible_command_or_test_failure"
            else:
                metadata["teacher_reason"] = "debugging_teacher_unavailable"
        if routing == "prefix-feedback":
            action_teachers = _prefix_teacher_routes(steps, domain, teacher)
            metadata.update(feedback_step=failure_step, action_teachers=action_teachers)
            teacher = tuple(route["teacher"] for route in action_teachers)
    if routing != "prefix-feedback":
        metadata["teacher"] = teacher
    actions = _training_action(ActionExample, steps)
    if not actions:
        return None, {**metadata, "skip_reason": "no_sampled_actions"}
    if auxiliary is None:
        return trainer.mopd_step(actions, teacher, direction=args.kl), metadata

    diagnostics = {}

    def backward():
        metadata["platonic"] = {**auxiliary(), "lora_gradient": diagnostics}

    metrics = trainer.mopd_step(actions, teacher, direction=args.kl, auxiliary_backward=backward,
                                auxiliary_diagnostics=diagnostics)
    return metrics, metadata


def _cross_update(trainer, student, load_teacher, steps, evidence, **context):
    from .training import ActionExample, CrossTokenizerAction, _byte_boundaries

    actions = []
    aligned_bytes = aligned_spans = 0
    for index, step in enumerate(steps):
        recorded_ids = step["token_ids"]
        row = {**context, "step": index, "sampled_tokens": len(recorded_ids)}
        if not recorded_ids:
            evidence.append("cross_alignment", {**row, "status": "skipped", "reason": "no_sampled_tokens"})
            continue
        terminal_eos = recorded_ids[-1] in student.eos_ids
        target_ids = recorded_ids[:-1] if terminal_eos else recorded_ids
        row.update(terminal_eos_excluded=terminal_eos, student_target_tokens=len(target_ids))
        if not target_ids:
            evidence.append("cross_alignment", {**row, "status": "skipped", "reason": "terminal_eos_only"})
            continue

        messages, prompt_ids = step["messages"], step["prompt_ids"]
        try:
            if not prompt_ids or student.prompt_ids(messages) != prompt_ids:
                raise ValueError("Recorded student prompt IDs and messages do not match")
            if any(token < 0 or token >= student.vocab_size for token in (*prompt_ids, *target_ids)):
                raise ValueError("Recorded token IDs are outside the student vocabulary")
            text_bytes, student_boundaries = _byte_boundaries(student.tokenizer, target_ids)
            if not text_bytes:
                raise ValueError("Sampled action contains no bytes to align")
        except ValueError as error:
            evidence.append("cross_alignment", {**row, "status": "skipped", "reason": str(error), "side": "student"})
            continue

        teacher = load_teacher()
        try:
            teacher_ids = teacher.action_ids(text_bytes.decode("utf-8"), append_eos=False)
            teacher_bytes, teacher_boundaries = _byte_boundaries(teacher.tokenizer, teacher_ids)
            if teacher_bytes != text_bytes:
                raise ValueError("Teacher retokenization changed the sampled action bytes")
            teacher_prompt = teacher.prompt_ids(messages)
            if not teacher_prompt:
                raise ValueError("Cross-tokenizer scoring requires a nonempty teacher prefix")
            if any(token < 0 or token >= teacher.vocab_size for token in (*teacher_prompt, *teacher_ids)):
                raise ValueError("Retokenized IDs are outside the teacher vocabulary")
        except ValueError as error:
            evidence.append("cross_alignment", {**row, "status": "skipped", "reason": str(error), "side": "teacher"})
            continue

        spans = len(student_boundaries.keys() & teacher_boundaries.keys())
        evidence.append("cross_alignment", {**row, "status": "aligned", "teacher_target_tokens": len(teacher_ids),
                                            "aligned_bytes": len(text_bytes), "aligned_spans": spans})
        aligned_bytes += len(text_bytes)
        aligned_spans += spans
        actions.append(CrossTokenizerAction(ActionExample(prompt_ids, recorded_ids), messages))

    metadata = {"aligned_actions": len(actions), "skipped_actions": len(steps) - len(actions),
                "aligned_bytes": aligned_bytes, "aligned_spans": aligned_spans}
    if not actions:
        reason = "no_supported_actions" if any(step["token_ids"] for step in steps) else "no_sampled_actions"
        return None, {**metadata, "skip_reason": reason}
    return trainer.cross_tokenizer_step(actions, load_teacher()), metadata


def _reward_components(row, args):
    episode = row["episode"]
    actions = [tuple(sorted(step.action.items())) if step.action is not None else step.raw_response
               for step in episode.steps]
    repeats = len(actions) - len(set(actions))
    loop_terminated = episode.termination.startswith("loop")
    public_reward = float(row["public_test_intact"] and episode.submitted and row["public_passed"])
    token_cost = args.token_cost * (row["generated_tokens"] / row["budget"]["max_tokens"])
    turn_cost = args.turn_cost * (row["turns"] / row["budget"]["max_turns"])
    loop_cost = args.loop_penalty if repeats or loop_terminated else 0.0
    return {
        "public_reward": public_reward, "original_smoke_file_intact": row["public_test_intact"],
        "repeated_exact_actions": repeats, "loop_terminated": loop_terminated,
        "token_cost": token_cost, "turn_cost": turn_cost, "loop_penalty": loop_cost,
        "reward": public_reward - token_cost - turn_cost - loop_cost,
    }


def _rl_update(trainer, rollouts, args):
    rewards = [rollout.reward for rollout in rollouts]
    equal = all(reward == rewards[0] for reward in rewards)
    if args.leave_one_out and equal:
        advantages = [0.0] * len(rewards)
    elif args.leave_one_out:
        centered = [reward - rewards[0] for reward in rewards]
        total = math.fsum(centered)
        advantages = [reward - (total - reward) / (len(centered) - 1) for reward in centered]
    else:
        advantages = rewards
    metadata = {"rewards": rewards, "advantages": advantages, "leave_one_out": args.leave_one_out,
                "equal_rewards": equal, "reward_mean": math.fsum(rewards) / len(rewards)}
    if not any(advantages):
        return None, {**metadata, "skip_reason": "zero_advantages"}
    if any(not rollout.actions for rollout in rollouts):
        return None, {**metadata, "skip_reason": "group_includes_empty_rollout"}
    rl_kwargs = {"temperature": args.temperature, "group_baseline": args.leave_one_out}
    if getattr(args, "token_level_loss", False):
        rl_kwargs["token_level_loss"] = True
    if getattr(args, "clip_low", None) is not None and getattr(args, "clip_high", None) is not None:
        rl_kwargs["clip_low"] = args.clip_low
        rl_kwargs["clip_high"] = args.clip_high
    return trainer.rl_step(rollouts, **rl_kwargs), metadata


def _platonic_input(args):
    from . import pmopd
    from .data import load_split
    from .pmopd_cache import load_cache

    path = args.platonic_cache.resolve(strict=True)
    digest = args.platonic_cache_sha256
    with TemporaryDirectory(prefix="mopd-platonic-") as directory:
        # Load the exact bytes verified below, even if the source path is replaced concurrently.
        snapshot = Path(directory) / path.name
        copyfile(path, snapshot)
        if _sha256(snapshot) != digest:
            raise ValueError("Platonic cache SHA-256 does not match the supplied pin")
        records = load_cache(snapshot)
        if _sha256(snapshot) != digest or _sha256(path) != digest:
            raise ValueError("Platonic cache changed while loading")
    families = {fixture.id: fixture.family for fixture in load_split("train")}
    if len(records) < pmopd.TASKS_PER_STEP or not records.keys() <= families.keys():
        raise ValueError("Platonic cache needs at least three known train tasks")
    config = {
        "alignment_weight": getattr(args, "alignment_weight", 0.0),
        "jepa_weight": getattr(args, "jepa_weight", 0.0),
        "shuffle_alignment": getattr(args, "shuffle_alignment", False),
        "shuffle_jepa": getattr(args, "shuffle_jepa", False),
    }
    provenance = {
        "cache_path": path, "cache_sha256": digest, "cache_task_count": len(records), **config,
        "tasks_per_step": pmopd.TASKS_PER_STEP, "views_per_task": pmopd.VIEWS_PER_TASK,
        "aux_sequence_token_cap": pmopd.MAX_TOKENS, "jepa_action_token_cap": pmopd.MAX_ACTION_TOKENS,
        "projection_dim": pmopd.PROJECTION_DIM, "alignment_std_floor": pmopd.RELATION_STD_FLOOR,
        "jepa_shuffle_bank_capacity": pmopd.BANK_SIZE,
        "jepa_target_encoder": "frozen_student_base", "jepa_target_projection": "seeded_fixed_random",
        "jepa_command_status": "confirmed_shell_exit", "jepa_requires_distinct_shuffle_target": True,
    }
    return provenance, partial(pmopd.PlatonicAuxiliary, records=records, families=families, seed=args.seed, **config)


def _platonic_summary(rows):
    alignments = [row["alignment"] for row in rows]
    predictions = [row["jepa"] for row in rows]
    return {
        "alignment_student_queries": sum(row["student_queries"] for row in alignments),
        "alignment_student_tokens": sum(row["student_tokens"] for row in alignments),
        "alignment_cached_teacher_examples": sum(row["cached_teacher_examples"] for row in alignments),
        "alignment_live_teacher_queries": sum(row["live_teacher_queries"] for row in alignments),
        "jepa_student_queries": sum(row["student_queries"] for row in predictions),
        "jepa_student_tokens": sum(row["student_tokens"] for row in predictions),
        "jepa_frozen_base_queries": sum(row["frozen_base_queries"] for row in predictions),
        "jepa_frozen_base_tokens": sum(row["frozen_base_tokens"] for row in predictions),
        "jepa_eligible_transitions": sum(row["eligible_transitions"] for row in predictions),
        "jepa_confirmed_commands": sum(row["confirmed_commands"] for row in predictions),
        "jepa_unconfirmed_commands": sum(row["unconfirmed_commands"] for row in predictions),
        "jepa_covered_updates": sum(row["student_queries"] > 0 for row in predictions),
        "jepa_same_rollout_shuffle_updates": sum(row["shuffle_source"] == "same_rollout" for row in predictions),
        "jepa_prior_rollout_shuffle_updates": sum(row["shuffle_source"] == "prior_rollout_same_tool" for row in predictions),
        "jepa_loss_examples": sum(row["loss_examples"] for row in predictions),
        "jepa_pre_action_deadlines": sum(row["pre_action_deadlines"] for row in predictions),
        "jepa_command_docker_launch_timeouts": sum(row["command_docker_launch_timeouts"] for row in predictions),
        "jepa_other_docker_launch_timeouts": sum(row["other_docker_launch_timeouts"] for row in predictions),
        "auxiliary_seconds": sum(row["seconds"] for row in rows),
    }


def _training(args, evidence):
    from .agent import MAX_BRANCHES, SYSTEM_PROMPT
    from .training import ActionExample, ActionTrainer, RewardedRollout

    source = _model_source(args)
    adapter_path = getattr(args, "adapter", None)
    adapter = _adapter_identity(adapter_path) if adapter_path else None
    base_kl_weight = getattr(args, "base_kl_weight", 0)
    live = args.stage in LIVE_TRAINING_STAGES
    cross = args.stage == "cross-onpolicy"
    cached_opd = getattr(args, "cached_opd", None)
    external = args.stage == "sft" and args.external_actions is not None
    hard_labels = args.stage == "sft" and args.teacher_labels is not None
    if cross:
        teacher_source = _model_source(args, teacher=True)
        teacher_options = argparse.Namespace(device=args.device, quantization=args.teacher_quantization or args.quantization,
                                             enable_thinking=args.enable_thinking)

        @cache
        def load_cross_teacher():
            return _load_model(teacher_options, teacher_source, evidence)
    if live:
        fixtures = _fixtures(args, evidence)
        domains = {fixture.domain for fixture in fixtures}
    elif external or hard_labels:
        if external:
            rows = _external_input(args, evidence)
            task_domains = dict.fromkeys((row["task_id"] for row in rows), "external")
        else:
            from .data import load_split

            rows = _teacher_label_input(args, evidence)
            fixture_domains = {fixture.id: fixture.domain for fixture in load_split("train")}
            task_domains = {row["task_id"]: fixture_domains[row["task_id"]] for row in rows}
        _record_tasks(evidence, [{"id": task_id, "domain": domain, "split": "train"}
                                 for task_id, domain in task_domains.items()])
        domains = set(task_domains.values())
    else:
        rows = _train_input(args, evidence, source, adapter)
        _record_tasks(evidence, [{"id": row["task_id"], "domain": row["domain"], "split": "train"} for row in rows])
        domains = {row["domain"] for row in rows}
    teachers = {}
    if hasattr(args, "teacher"):
        optional = {"debugging"} if args.teacher_routing in {"feedback", "prefix-feedback"} else ()
        teachers = _routes(args.teacher, domains, optional=optional)
    train_spec = {
        "arguments": {key: value for key, value in vars(args).items()
                      if key != "run_dir" and (key != "base_kl_weight" or base_kl_weight)},
        "tasks": evidence.manifest["tasks"], "source_sha256": evidence.manifest["source_sha256"],
        "agent_prompt_sha256": _text_sha256(SYSTEM_PROMPT), "training_input": evidence.manifest.get("training_input"),
        "model": source, "adapter": adapter, "teachers": teachers,
        "max_grad_norm": 1.0, "optimizer": "AdamW", "use_trl_sft": getattr(args, "use_trl_sft", False),
        "constrain_actions": getattr(args, "constrain_actions", False),
        "public_grading": "trusted_host" if live else None,
    }
    if base_kl_weight:
        train_spec["base_kl"] = {
            "weight": base_kl_weight, "direction": "forward", "teacher": "native_base",
            "scope": "same_reference_action_tokens",
        }
    details = {}
    shift = None
    if cached_opd:
        from .training import OPD_MAX_LOG_RATIO, OPD_RATIO_BOUNDS

        cached_spec = {
            "objective": cached_opd, "advantage_regulation": args.advantage_regulation,
            "prefix_tokens": getattr(args, "prefix_tokens", None), "ratio_clip": OPD_RATIO_BOUNDS,
            "max_log_ratio": OPD_MAX_LOG_RATIO, "score_dtype": "float32", "behavior_temperature": 1,
            "student_mode": "eval", "teacher_routing": "domain",
            "behavior_source": train_spec["training_input"]["behavior_source"],
            "ratio_diagnostics": {"min_max_log_ratio_cap": OPD_MAX_LOG_RATIO, "kish_ess_weights": "uncapped_max_scaled"},
        }
        if cached_opd == "shift":
            anchor_name, precursor_name = "_cached_opd_anchor", "_cached_opd_precursor"
            if anchor_name in teachers or precursor_name in teachers:
                raise ValueError("Cached OPD shift adapter names collide with a domain teacher")
            shift = (anchor_name, precursor_name)
            cached_spec.update(
                shift_anchor={**_adapter_identity(args.shift_anchor), "name": anchor_name},
                teacher_precursor={**_adapter_identity(args.teacher_precursor), "name": precursor_name},
            )
            cached_spec["teacher_lineage"] = _teacher_lineage(args.teacher_lineage, teachers,
                                                              cached_spec["teacher_precursor"], source)
        train_spec["cached_opd"] = cached_spec
    if cross:
        details["cross_teacher"] = {"model": teacher_source, **vars(teacher_options), "trainable": False}
        train_spec.update(details)
    auxiliary_factory = None
    if getattr(args, "platonic_cache", None) is not None:
        details["platonic"], auxiliary_factory = _platonic_input(args)
        train_spec.update(details)
    evidence.update(model=source, adapter=adapter, teachers=teachers, train_spec=train_spec,
                    train_spec_sha256=_text_sha256(_json(train_spec)), **details)
    backend = _load_model(args, source, evidence, adapter=adapter, trainable=True)
    for domain, teacher in teachers.items():
        backend.load_teacher_adapter(domain, teacher["path"])
    if shift is not None:
        for key in ("shift_anchor", "teacher_precursor"):
            frozen_adapter = cached_spec[key]
            backend.load_teacher_adapter(frozen_adapter["name"], frozen_adapter["path"])
    auxiliary = auxiliary_factory(backend) if auxiliary_factory is not None else None
    trainer_options = {"auxiliary_parameters": auxiliary.parameters} if auxiliary is not None else {}
    trainer = ActionTrainer(backend, learning_rate=args.learning_rate, chunk_tokens=args.chunk_tokens,
                            max_grad_norm=train_spec["max_grad_norm"], use_trl_sft=train_spec["use_trl_sft"],
                            **trainer_options)
    if cached_opd:
        from .cached_opd import prepare_cache

        cached_episodes, cache_stats = prepare_cache(args, evidence, trainer, rows, shift=shift,
                                                    behavior_source=cached_spec["behavior_source"])
    updates, auxiliary_updates = [], []
    from .strategy import GresoStreakFilter

    greso = (
        GresoStreakFilter(
            streak_threshold=getattr(args, "greso_streak", 0),
            keep_prob=getattr(args, "greso_keep_prob", 0.15),
            seed=args.seed,
        )
        if args.stage == "rl"
        else None
    )
    rl_cursor = max(0, int(getattr(args, "task_offset", 0)))
    for index in range(args.steps):
        metadata = {}
        if live:
            if args.stage == "rl" and (getattr(args, "dynamic_sampling", False) or getattr(args, "greso_streak", 0) > 0):
                max_probes = getattr(args, "max_resample_tasks", 8) if getattr(args, "dynamic_sampling", False) else 1
                group_size = args.group_size
                metrics, metadata = None, {}
                probed = 0
                greso_skipped = 0
                for probe in range(max_probes):
                    # Advance cursor past GRESO-filtered tasks (bounded by len(fixtures))
                    for _ in range(len(fixtures)):
                        cand = fixtures[rl_cursor % len(fixtures)]
                        rl_cursor += 1
                        if greso is not None and greso.should_skip(cand.id):
                            greso_skipped += 1
                            continue
                        fixture = cand
                        break
                    else:
                        fixture = fixtures[rl_cursor % len(fixtures)]
                        rl_cursor += 1
                    task, domain = fixture.to_task(), fixture.domain
                    rollouts = []
                    for member in range(group_size):
                        seed = _episode_seed(args.seed, (index * max_probes + probe) * max(MAX_BRANCHES, group_size) + member)
                        row = _episode(backend, fixture, task, args, evidence, budget=_full_budget(args, seed),
                                       update=index, candidate=member)
                        steps = [dataclasses.asdict(step) for step in row["episode"].steps]
                        components = _reward_components(row, args)
                        evidence.append("rewards", {"update": index, "candidate": member, "task_id": task.id,
                                                    "domain": domain, **components})
                        rollouts.append(RewardedRollout(_training_action(ActionExample, steps), components["reward"]))
                    probed += 1
                    metrics, metadata = _rl_update(trainer, rollouts, args)
                    zero_var = bool(metadata.get("equal_rewards") or metadata.get("skip_reason") == "zero_advantages")
                    if greso is not None:
                        greso.record(task.id, zero_variance=zero_var)
                    if metrics is not None:
                        break
                metadata = {**metadata, "dynamic_probes": probed, "greso_skipped": greso_skipped}
            else:
                fixture = fixtures[index % len(fixtures)]
                task, domain = fixture.to_task(), fixture.domain
                group_size = args.group_size if args.stage == "rl" else 1
                rollouts = []
                for member in range(group_size):
                    seed = _episode_seed(args.seed, index * max(MAX_BRANCHES, group_size) + member)
                    row = _episode(backend, fixture, task, args, evidence, budget=_full_budget(args, seed),
                                   update=index, candidate=member)
                    steps = [dataclasses.asdict(step) for step in row["episode"].steps]
                    if args.stage == "rl":
                        components = _reward_components(row, args)
                        evidence.append("rewards", {"update": index, "candidate": member, "task_id": task.id,
                                                    "domain": domain, **components})
                        rollouts.append(RewardedRollout(_training_action(ActionExample, steps), components["reward"]))
                if args.stage == "rl":
                    metrics, metadata = _rl_update(trainer, rollouts, args)
                elif cross:
                    metrics, metadata = _cross_update(trainer, backend, load_cross_teacher, steps, evidence,
                                                      update=index, candidate=0, task_id=task.id, domain=domain)
                else:
                    options = {"auxiliary": partial(auxiliary.backward, index, task.id, steps)} if auxiliary else {}
                    metrics, metadata = _distill_update(trainer, steps, domain, teachers, args, **options)
                    if "platonic" in metadata:
                        auxiliary_updates.append(metadata["platonic"])
            task_id = task.id
        elif external or hard_labels:
            row = rows[index % len(rows)]
            task_id = row["task_id"]
            domain = task_domains[task_id]
            metrics = trainer.sft_step([ActionExample.from_text(backend, row["messages"], row["target"])])
            provenance_key = "external_provenance" if external else "teacher_label_provenance"
            metadata = {provenance_key: row["provenance"]}
        else:
            row = rows[index % len(rows)]
            domain, task_id = row["domain"], row["task_id"]
            steps = row["episode"]["steps"]
            if cached_opd:
                samples = cached_episodes[index]
                metadata = {"teacher": domain, "teacher_routing": "domain", "teacher_reason": "task_domain",
                            "cache_source_row": index % len(rows), "cached_actions": len(samples),
                            "behavior_source": cached_spec["behavior_source"], "ratio_diagnostics": None}
                if samples:
                    diagnostics = {}
                    metrics = trainer.cached_opd_step(samples, regulation=args.advantage_regulation,
                                                      ratio_diagnostics=diagnostics)
                    metadata["ratio_diagnostics"] = diagnostics
                else:
                    metrics = None
                    metadata["skip_reason"] = "no_sampled_actions"
            elif args.stage == "offline-distill":
                if any(backend.prompt_ids(step["messages"]) != step["prompt_ids"] for step in steps):
                    raise ValueError(f"frozen prompt token IDs differ from the current template for {task_id}")
                metrics, metadata = _distill_update(trainer, steps, domain, teachers, args)
            else:
                actions = [ActionExample.from_text(backend, step["messages"], step["raw_response"]) for step in steps]
                metrics = (trainer.sft_step(actions, base_kl_weight=base_kl_weight) if base_kl_weight
                           else trainer.sft_step(actions))
        applied = metrics is not None
        evidence.append("updates", {"update": index, "task_id": task_id, "domain": domain, "metrics": metrics,
                                    "gradients_computed": applied, "optimizer_step": applied, **metadata})
        if applied:
            updates.append(metrics)
    if cross and not updates:
        raise ValueError("cross-onpolicy applied zero optimizer updates")
    if cached_opd and not updates:
        raise ValueError("cached OPD applied zero optimizer updates")
    output = evidence.path / "adapter"
    backend.save_adapter(output)
    summary = {
        "steps": args.steps, "optimizer_steps": len(updates), "skipped_steps": args.steps - len(updates),
        "adapter": _adapter_identity(output),
        "prompt_tokens": sum(metric.prompt_tokens for metric in updates),
        "target_tokens": sum(metric.target_tokens for metric in updates),
        "training_seconds": sum(metric.seconds for metric in updates),
        "peak_vram_bytes": max((metric.peak_allocated_bytes for metric in updates), default=None),
    }
    if base_kl_weight:
        summary["base_kl"] = {
            "loss": sum(metric.base_kl_loss * metric.target_tokens for metric in updates) / summary["target_tokens"],
            "teacher_seconds": sum(metric.base_kl_teacher_seconds for metric in updates),
        }
    if cached_opd:
        summary["cached_opd"] = cache_stats
    if cross:
        summary.update(aligned_bytes=sum(metric.aligned_bytes for metric in updates),
                       aligned_spans=sum(metric.aligned_spans for metric in updates))
    if auxiliary is not None:
        summary["platonic"] = _platonic_summary(auxiliary_updates)
    return summary


def _references(args, evidence):
    from .agent import SYSTEM_PROMPT
    from .data import materialize_reference

    evidence.update(reference_prompt_sha256=_text_sha256(SYSTEM_PROMPT))
    fixtures = _fixtures(args, evidence)
    started = monotonic()
    for index, fixture in enumerate(fixtures):
        budget = _full_budget(args, _episode_seed(args.seed, index))
        reference_started = monotonic()
        row = {"task_id": fixture.id, "domain": fixture.domain, "budget": budget,
               "generated_tokens": None, "prompt_tokens": None, "peak_vram_bytes": None}
        try:
            episode = materialize_reference(fixture, **budget)
        except Exception as error:
            evidence.append("references", {**row, "verified": False, "error": str(error),
                                           "seconds": monotonic() - reference_started})
            raise
        evidence.append("references", {**row, "episode": episode, "verified": True,
                                       "seconds": monotonic() - reference_started})
    return {"verified": len(fixtures), "seconds": monotonic() - started}


def _grade(fixture, episode, args, evidence, *, public_status=None, **context):
    from .data import grade_candidate, grade_episode
    from .sandbox import SandboxError

    started = monotonic()
    row = {"task_id": fixture.id, "domain": fixture.domain, **context}
    try:
        if episode.submitted:
            status = "pass" if grade_episode(fixture, episode, max_seconds=args.grader_seconds) else "fail"
        elif episode.recovered_snapshot and public_status == "pass":
            passed = grade_candidate(fixture, episode.candidate_files, max_seconds=args.grader_seconds,
                                     executable_files=episode.candidate_executable_files)
            status = "pass" if passed else "fail"
        else:
            status = "unverified_snapshot" if episode.recovered_snapshot else "unsubmitted"
    except Exception as error:
        status = "infrastructure_error" if isinstance(error, SandboxError) else "grader_error"
        evidence.append("private_grades", {**row, "status": status, "error": type(error).__name__,
                                           "seconds": monotonic() - started})
        raise
    evidence.append("private_grades", {**row, "status": status, "passed": status == "pass",
                                       "seconds": monotonic() - started})
    return status


def _policy_summary(tasks):
    return {
        "task_count": len(tasks),
        "selected_private_pass_rate": sum(task["private_passed"] for task in tasks) / len(tasks),
        "selected_public_pass_rate": sum(task["public_passed"] for task in tasks) / len(tasks),
        "candidates": sum(task["attempts"] for task in tasks),
        "budget_exhausted_tasks": sum(task["budget_exhausted"] for task in tasks),
        "budget_exhausted_attempts": sum(task["budget_exhausted_attempts"] for task in tasks),
        "wall_overrun_tasks": sum(task["wall_overrun"] for task in tasks),
        "seconds": sum(task["seconds"] for task in tasks),
        "generated_tokens": sum(task["generated_tokens"] for task in tasks),
        "prompt_tokens": sum(task["prompt_tokens"] for task in tasks),
        "peak_vram_bytes": max((task["peak_vram_bytes"] for task in tasks if task["peak_vram_bytes"] is not None),
                               default=None),
    }


def _evaluate(args, evidence):
    from .agent import MAX_BRANCHES, SYSTEM_PROMPT

    fixtures = _fixtures(args, evidence)
    source = _model_source(args)
    adapter_path = getattr(args, "adapter", None)
    adapter = _adapter_identity(adapter_path) if adapter_path else None
    route_specs = getattr(args, "route", None)
    routes = _routes(route_specs, {fixture.domain for fixture in fixtures}) if route_specs else {}
    tool_prompt = SYSTEM_PROMPT
    if args.native_tools:
        from .native_tools import NATIVE_SYSTEM_PROMPT

        tool_prompt = NATIVE_SYSTEM_PROMPT
    evidence.update(model=source, adapter=adapter, routes=routes, agent_prompt_sha256=_text_sha256(SYSTEM_PROMPT),
                    tool_prompt_sha256=_text_sha256(tool_prompt), native_tools=args.native_tools,
                    constrain_actions=args.constrain_actions, public_grading="trusted_host",
                    private_grading="all" if args.grade_all_attempts else "selected")
    if getattr(args, "record_sampled_logps", False):
        evidence.update(sampled_logps=_sampled_logps_protocol())
    policy = args.policy if args.stage == "evaluate" else "pass@1"
    policies = ("pass@1", "fixed", "adaptive") if policy == "all" else (policy,)
    results = {policy: [] for policy in policies}
    pending_grades = []
    indexed = list(enumerate(fixtures))
    groups = {
        domain: [(index, fixture) for index, fixture in indexed if fixture.domain == domain]
        for domain in routes
    } if routes else {None: indexed}
    for domain, members in groups.items():
        backend = _load_model(args, source, evidence, adapter=routes[domain] if routes else adapter)
        for index, fixture in members:
            for policy in policies:
                k = 1 if policy == "pass@1" else args.k
                rows, seconds = _policy_candidates(
                    backend, fixture, args, evidence, policy=policy, k=k,
                    seed=_episode_seed(args.seed, index * MAX_BRANCHES),
                )
                selected = _selection(rows)
                early_stop = policy == "adaptive" and selected is not None and rows[selected]["public_passed"]
                selection = {
                    "task_id": fixture.id, "domain": fixture.domain, "policy": policy,
                    "selected": selected, "attempts": len(rows), "requested_candidates": k,
                    "public_passed": selected is not None and rows[selected]["public_passed"],
                    "budget_exhausted": (len(rows) < k and not early_stop) or any(row["budget_exhausted"] for row in rows),
                    "budget_exhausted_attempts": sum(row["budget_exhausted"] for row in rows),
                    "wall_overrun": seconds > args.max_seconds,
                    "seconds": seconds, "generated_tokens": sum(row["generated_tokens"] for row in rows),
                    "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
                    "peak_vram_bytes": max((row["peak_vram_bytes"] for row in rows
                                            if row["peak_vram_bytes"] is not None), default=None),
                }
                evidence.append("selections", selection)
                pending_grades.append((fixture, selection, [(row["episode"], row["public_grade_status"]) for row in rows]))
        del backend
        gc.collect()
        if (torch := sys.modules.get("torch")) is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    for fixture, selection, candidates in pending_grades:
        policy, selected = selection["policy"], selection["selected"]
        indices = range(len(candidates)) if args.grade_all_attempts else (() if selected is None else (selected,))
        grades = {}
        for index in indices:
            episode, public_status = candidates[index]
            grades[index] = _grade(fixture, episode, args, evidence, public_status=public_status, policy=policy,
                                   candidate=index, selected=index == selected)
        selected_status = grades.get(selected, "no_selection")
        result = {**selection, "private_grade_status": selected_status, "private_passed": selected_status == "pass"}
        evidence.append("results", result)
        results[policy].append(result)
    return {"policies": {policy: _policy_summary(tasks) for policy, tasks in results.items()}}


def _report(run_dirs):
    from .evaluation import paired_task_delta

    reports, measurements = [], []
    for run_dir in run_dirs:
        manifest = _read_json(run_dir / "manifest.json")
        if manifest["status"] != "complete":
            raise ValueError(f"run is {manifest['status']}: {run_dir}")
        reports.append({"run_dir": run_dir, "stage": manifest["stage"], "summary": manifest["summary"]})
        if manifest["stage"] not in {"baseline", "evaluate"}:
            continue
        by_policy = {}
        for result in _read_rows(run_dir / "results.jsonl"):
            by_policy.setdefault(result["policy"], {})[result["task_id"]] = float(result["private_passed"])
        options = manifest["arguments"]
        caps = tuple(options[name] for name in ("split", "seed", "max_tokens", "max_turns", "max_seconds", "temperature"))
        catalog = options.get("catalog", "v1")
        sources = manifest["source_sha256"]
        corpus_and_prompt = (catalog, sources["data.py"], sources.get("frontier_data.py") if catalog == "v2" else None,
                             manifest.get("agent_prompt_sha256"), manifest.get("public_grading"))
        for policy, outcomes in by_policy.items():
            measurements.append((f"{run_dir}:{policy}", caps, corpus_and_prompt, outcomes))
    comparisons = []
    if measurements:
        base, caps, corpus, outcomes = measurements[0]
        for label, other_caps, other_corpus, other in measurements[1:]:
            if caps == other_caps and corpus == other_corpus and outcomes.keys() == other.keys():
                comparisons.append({"baseline": base, "comparison": label, **paired_task_delta(outcomes, other)})
    return {"runs": reports, "paired_selected_private_pass_deltas": comparisons}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.stage == "report":
        try:
            print(_json(_report(args.run_dirs)))
        except (KeyError, OSError, ValueError) as error:
            parser.exit(1, f"report: {error}\n")
        return 0
    evidence = None
    try:
        evidence = Evidence(args)
        _validate_args(args)
        if args.stage == "references":
            summary = _references(args, evidence)
        elif args.stage in {"baseline", "evaluate"}:
            summary = _evaluate(args, evidence)
        else:
            summary = _training(args, evidence)
        evidence.finish("complete", summary=summary)
    except (Exception, KeyboardInterrupt) as error:
        detail = f"{type(error).__name__}: {error}"
        if evidence is not None:
            evidence.finish("failed", error=detail)
        parser.exit(130 if isinstance(error, KeyboardInterrupt) else 1, f"{args.stage}: {detail}\n")
    print(_json({"run_dir": evidence.path, "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
