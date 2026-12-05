"""Collect offline GGUF hard-action transfer labels on recorded train prefixes.

The teacher predicts one action per selected student state. The collector does
not execute those actions or use teacher logits. A separate SFT run can train
on the original student messages and the teacher's action text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from typing import Any

from .agent import MAX_TOKENS, SYSTEM_PROMPT, _parse_action, render_prompt
from .benchmarks import _gguf_hashes, _ident, _write, file_sha256
from .data import SPLIT_SIZES, load_split
from .gguf import GGUFBackend

_SCHEMA_VERSION = 1
_PROTOCOL = {
    "method": "hard_action_transfer",
    "conditioning": "teacher_forced_student_prefix",
    "teacher_actions_executed": False,
    "teacher_logits_used": False,
    "action_validation": "schema_only",
}
_TEACHER_PROMPT = SYSTEM_PROMPT + (
    "\n\nContinue the recorded student interaction. Use the task and the visible tool observations "
    "to choose the next action. Output exactly one JSON action object without prose or Markdown."
)
_OUTCOMES = ("labeled", "timeout", "rejected", "backend_error")
_FAILED_EXIT = re.compile(r"exit code -?[1-9][0-9]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _prompt_digest(messages: list[dict[str, str]]) -> str:
    return _digest(json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _teacher_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"role": "system", "content": _TEACHER_PROMPT}, *(message.copy() for message in messages[1:])]


def _jsonl(data: bytes) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected JSON objects in the JSONL artifact")
    return rows


def _select_prefix(task, steps: list, source: dict) -> dict | None:
    history = []
    chosen_turn = None
    previous_failed = False
    for turn, step in enumerate(steps):
        messages = step.get("messages")
        # Rebuild the runtime prefix to check the current system/user prompts,
        # role ordering, and exact suffix of complete action/observation pairs.
        if messages != render_prompt(task, history):
            raise ValueError(f"{task.id} turn {turn} does not match the recorded student prompt contract")
        response, observation = step.get("raw_response"), step.get("observation")
        if not isinstance(response, str) or not isinstance(observation, str):
            raise ValueError(f"{task.id} turn {turn} lacks a recorded response or observation")
        action = step.get("action")
        # The final sample can precede a deadline or token-budget stop, before
        # the runtime has parsed or executed its response.
        if action is not None or turn + 1 < len(steps):
            try:
                parsed = _parse_action(response)
            except ValueError:
                parsed = None
            if parsed != action:
                raise ValueError(f"{task.id} turn {turn} action differs from its recorded response")
        if chosen_turn is None and previous_failed and len(messages) > 2:
            chosen_turn = turn
        previous_failed = (
            action is not None and action["action"] in ("exec", "test")
            and (_FAILED_EXIT.fullmatch(observation.partition("\n")[0]) is not None
                 or observation.startswith("Action failed: "))
        )
        history.append((response, observation))
    if not steps:
        return None

    turn = len(steps) - 1 if chosen_turn is None else chosen_turn
    messages = steps[turn]["messages"]
    return {
        "task_id": task.id,
        "messages": messages,
        "provenance": {
            "source_trace_sha256": source["trace_sha256"],
            "source_manifest_sha256": source["manifest_sha256"],
            "turn": turn,
            "selection_reason": "last_sampled_prefix" if chosen_turn is None else "after_first_visible_failure",
            "student_prompt_sha256": _prompt_digest(messages),
            "teacher_prompt_sha256": _prompt_digest(_teacher_messages(messages)),
        },
    }


def _source_prefixes(path: Path) -> tuple[dict, list[dict]]:
    path = path.expanduser().resolve(strict=True)
    manifest_bytes = (path / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    stage = manifest.get("stage")
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete" or stage not in {"baseline", "evaluate"}:
        raise ValueError("expected a completed baseline or evaluate run")
    args = manifest["arguments"]
    if manifest.get("routes") or args.get("route"):
        raise ValueError("routed manifests are unsupported for teacher label collection")
    if args.get("split") != "train" or args.get("stage", stage) != stage:
        raise ValueError("expected train-only trajectory arguments matching the manifest stage")
    if args.get("policy", "pass@1" if stage == "baseline" else None) != "pass@1":
        raise ValueError("expected a pass@1 trajectory run")
    if manifest.get("native_tools") or args.get("native_tools"):
        raise ValueError("expected JSON action trajectories")
    prompt_sha256 = _digest(SYSTEM_PROMPT.encode())
    if any(manifest.get(key, prompt_sha256) != prompt_sha256 for key in ("agent_prompt_sha256", "tool_prompt_sha256")):
        raise ValueError("manifest prompt differs from the current agent system prompt")

    fixtures = {fixture.id: fixture for fixture in load_split("train") if fixture.split == "train"}
    task_ids = manifest["task_ids"]
    tasks = manifest["tasks"]
    if (not isinstance(task_ids, list) or not task_ids or any(not isinstance(task_id, str) for task_id in task_ids)
            or len(task_ids) != len(set(task_ids)) or any(task_id not in fixtures for task_id in task_ids)
            or [task["id"] for task in tasks] != task_ids or any(task.get("split") != "train" for task in tasks)):
        raise ValueError("manifest task IDs must be unique and match live train fixtures")

    # Read only the original candidate stream. Hash the bytes being validated.
    trace = (path / "candidates.jsonl").read_bytes()
    rows = _jsonl(trace)
    if [row.get("task_id") for row in rows] != task_ids:
        raise ValueError("candidate task IDs differ from the source manifest")
    model = manifest["model"]
    _ident(model["id"], model["revision"])
    adapter = manifest.get("adapter")
    adapter_hashes = adapter["sha256"] if adapter is not None else None
    if adapter is not None and (not isinstance(adapter_hashes, dict)
            or adapter_hashes.keys() != {"adapter_config.json", "adapter_model.safetensors"}
            or not all(map(_is_sha256, adapter_hashes.values()))):
        raise ValueError("invalid source student adapter hashes")
    source = {
        "path": str(path), "stage": stage, "split": "train", "policy": "pass@1",
        "manifest_sha256": _digest(manifest_bytes), "trace_sha256": _digest(trace),
        "agent_prompt_sha256": prompt_sha256, "task_count": len(task_ids),
        "model": {"id": model["id"], "revision": model["revision"]}, "adapter_sha256": adapter_hashes,
    }
    prefixes = []
    for row in rows:
        task_id = row["task_id"]
        episode = row["episode"]
        if (row.get("policy") != "pass@1" or type(row.get("candidate")) is not int or row["candidate"] != 0
                or row.get("split", "train") != "train" or episode.get("task_id") != task_id):
            raise ValueError(f"{task_id} is not the original pass@1 train candidate")
        steps = episode["steps"]
        if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
            raise ValueError(f"{task_id} has an invalid episode step list")
        if prefix := _select_prefix(fixtures[task_id].to_task(), steps, source):
            prefixes.append(prefix)
    return source, prefixes


def _check_limit(limit: int) -> int:
    if type(limit) is not int or not 1 <= limit <= SPLIT_SIZES["train"]:
        raise ValueError(f"limit must be an integer between 1 and {SPLIT_SIZES['train']}")
    return limit


def _attempt(prefix: dict, status: str) -> dict:
    return {"task_id": prefix["task_id"], **prefix["provenance"], "status": status}


def _counts(attempts: list[dict]) -> dict[str, int]:
    statuses = Counter(attempt["status"] for attempt in attempts)
    return {status: statuses[status] for status in _OUTCOMES}


def _collect(args: argparse.Namespace) -> None:
    limit = _check_limit(args.limit)
    if not 1 <= args.max_tokens <= MAX_TOKENS:
        raise ValueError(f"max-tokens must be between 1 and {MAX_TOKENS}")
    output = args.output.expanduser().absolute()
    summary_path = output.with_suffix(".summary.json")
    if output.suffix != ".jsonl":
        raise ValueError("output must be a new .jsonl file")
    for path in (output, summary_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    source, prefixes = _source_prefixes(args.trajectories)
    paths = {key: str(getattr(args, key).expanduser().absolute()) for key in ("server_path", "model_path")}
    model = _ident(Path(paths["model_path"]).name, args.teacher_revision)
    options = {
        "ctx_size": args.ctx_size, "gpu_layers": args.gpu_layers, "cpu_moe_layers": args.cpu_moe_layers,
        "startup_timeout": args.startup_timeout, "request_timeout": args.deadline_seconds, "enable_thinking": False,
    }
    server = GGUFBackend(**paths, **options)
    teacher = {**model, **_gguf_hashes(paths), "backend": "mopd.gguf:GGUFBackend", "options": options,
               "max_new_tokens": args.max_tokens, "temperature": 0.0, "seed": 0}

    labels, attempts = [], []
    with ExitStack() as stack:
        backend = None
        for prefix in prefixes[:limit]:
            if backend is None:
                try:
                    backend = stack.enter_context(server)
                except TimeoutError as error:
                    raise RuntimeError(f"teacher model startup timed out: {error}") from error
            try:
                result = backend.generate_until(
                    _teacher_messages(prefix["messages"]), max_new_tokens=args.max_tokens,
                    temperature=teacher["temperature"], seed=teacher["seed"],
                    deadline=monotonic() + args.deadline_seconds,
                )
            except (TimeoutError, RuntimeError) as error:
                status = "timeout" if isinstance(error, TimeoutError) else "backend_error"
                attempts.append(_attempt(prefix, status))
                stack.close()
                backend = None
                continue
            try:
                _parse_action(result.text)
            except ValueError:
                attempts.append(_attempt(prefix, "rejected"))
                continue
            labels.append({**prefix, "target": result.text})
            attempts.append(_attempt(prefix, "labeled"))

    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, labels, jsonl=True)
    try:
        _write(summary_path, {
            "schema_version": _SCHEMA_VERSION, **_PROTOCOL, "source": source, "teacher": teacher,
            "teacher_system_prompt_sha256": _digest(_TEACHER_PROMPT.encode()), "limit": limit,
            "eligible_prefixes": len(prefixes), "labels_sha256": file_sha256(output),
            "counts": _counts(attempts), "attempts": attempts,
        })
    except BaseException:
        output.unlink()
        raise


def _validate_teacher_runtime(teacher: dict) -> None:
    options = teacher.get("options")
    if not isinstance(options, dict) or options.keys() != {
        "ctx_size", "gpu_layers", "cpu_moe_layers", "startup_timeout", "request_timeout", "enable_thinking",
    }:
        raise ValueError("invalid teacher GGUF runtime options: expected the collector's exact option keys")
    ctx_size = options["ctx_size"]
    if type(ctx_size) is not int or ctx_size < 1:
        raise ValueError("invalid teacher GGUF runtime: ctx_size must be a positive integer")
    gpu_layers = options["gpu_layers"]
    if gpu_layers not in ("auto", "all") and (type(gpu_layers) is not int or gpu_layers < 0):
        raise ValueError("invalid teacher GGUF runtime: gpu_layers must be a nonnegative integer, 'auto' or 'all'")
    cpu_moe_layers = options["cpu_moe_layers"]
    if type(cpu_moe_layers) is not int or cpu_moe_layers < 0:
        raise ValueError("invalid teacher GGUF runtime: cpu_moe_layers must be a nonnegative integer")
    for key in ("startup_timeout", "request_timeout"):
        timeout = options[key]
        if type(timeout) is not float or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"invalid teacher GGUF runtime: {key} must be a finite positive float")
    if options["enable_thinking"] is not False:
        raise ValueError("invalid teacher GGUF runtime: enable_thinking must be false")

    temperature = teacher.get("temperature")
    if type(temperature) is not float or temperature != 0.0:
        raise ValueError("invalid teacher GGUF runtime: temperature must be 0.0")
    seed = teacher.get("seed")
    if type(seed) is not int or seed != 0:
        raise ValueError("invalid teacher GGUF runtime: seed must be integer 0")
    max_new_tokens = teacher.get("max_new_tokens")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_TOKENS:
        raise ValueError(f"invalid teacher GGUF runtime: max_new_tokens must be an integer between 1 and {MAX_TOKENS}")


def validate_teacher_labels(path: str | Path, *, trajectories: str | Path | None = None) -> tuple[list[dict], dict]:
    """Return nonempty SFT rows and evidence after checking the original run.

    Pass `trajectories` to verify a relocated source run with identical contents.
    Turns in row provenance are zero-based indices into the recorded episode.
    """
    path = Path(path).expanduser().resolve(strict=True)
    summary_bytes = path.with_suffix(".summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    if (summary.get("schema_version") != _SCHEMA_VERSION or any(summary.get(key) != value for key, value in _PROTOCOL.items())
            or summary.get("teacher_system_prompt_sha256") != _digest(_TEACHER_PROMPT.encode())):
        raise ValueError("invalid teacher labels protocol or system prompt digest")
    teacher = summary["teacher"]
    _ident(teacher["name"], teacher["revision"])
    shards = teacher["gguf_sha256"]
    if (teacher.get("backend") != "mopd.gguf:GGUFBackend" or not isinstance(shards, dict)
            or teacher["name"] not in shards or not _is_sha256(teacher["server_sha256"])
            or not all(map(_is_sha256, shards.values()))):
        raise ValueError("invalid teacher GGUF artifact identity")
    _validate_teacher_runtime(teacher)

    data = path.read_bytes()
    label_hash = _digest(data)
    if label_hash != summary.get("labels_sha256"):
        raise ValueError("teacher labels digest differs from the summary")
    declared_source = summary["source"]
    source, prefixes = _source_prefixes(Path(declared_source["path"] if trajectories is None else trajectories))
    if source != {**declared_source, "path": source["path"]}:
        raise ValueError("teacher labels source lineage differs from the original run")
    selected = prefixes[:_check_limit(summary["limit"])]
    attempts = summary["attempts"]
    if len(prefixes) != summary["eligible_prefixes"] or len(selected) != len(attempts):
        raise ValueError("teacher label attempt count differs from the source selection")
    expected = []
    for prefix, attempt in zip(selected, attempts, strict=True):
        status = attempt.get("status")
        if status not in _OUTCOMES or attempt != _attempt(prefix, status):
            raise ValueError("teacher label attempt differs from the source selection")
        if status == "labeled":
            expected.append(prefix)
    rows = _jsonl(data)
    if not rows or len(rows) != len(expected) or _counts(attempts) != summary.get("counts"):
        raise ValueError("teacher label counts disagree with the summary, or there are no valid labels")
    for row, prefix in zip(rows, expected, strict=True):
        if {key: value for key, value in row.items() if key != "target"} != prefix:
            raise ValueError("teacher label does not match its original student prefix")
        if not isinstance(row.get("target"), str):
            raise ValueError("teacher label target must be action text")
        _parse_action(row["target"])
    return rows, {
        "path": str(path), "trace_sha256": label_hash, "summary_sha256": _digest(summary_bytes), "source": source,
        "teacher": teacher, "example_count": len(rows), "training_prompt_sha256": source["agent_prompt_sha256"],
        **_PROTOCOL,
    }


def _gpu_layers(value: str) -> str | int:
    return value if value in ("auto", "all") else int(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True, help="completed train run directory")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL path with an adjacent .summary.json")
    parser.add_argument("--server-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="local GGUF file or first shard")
    parser.add_argument("--teacher-revision", required=True, help="full model revision")
    parser.add_argument("--limit", type=int, default=12, help="maximum teacher requests in source task order")
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--deadline-seconds", type=float, default=120.0, help="per-request wall-clock deadline")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--gpu-layers", type=_gpu_layers, default="auto")
    parser.add_argument("--cpu-moe-layers", type=int, default=0)
    args = parser.parse_args(argv)
    if not all(math.isfinite(value) and value > 0 for value in (args.deadline_seconds, args.startup_timeout)):
        parser.error("deadlines must be finite and positive")
    try:
        _collect(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
