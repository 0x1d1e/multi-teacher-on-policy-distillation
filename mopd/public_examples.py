"""Verify frozen HumanEval+ samples against doctests in their pinned public prompts."""

from __future__ import annotations

import argparse
import ast
import doctest
import hashlib
import json
import math
import re
from pathlib import Path
from time import monotonic

from . import sandbox
from .benchmarks import _artifact_benchmark, _read_run, _write, file_sha256
from .sandbox import (
    MAX_COMMAND_SECONDS,
    MAX_OUTPUT,
    MAX_SECONDS,
    Sandbox,
    SandboxError,
    SandboxTimeout,
)

_PYTHON_FENCE = re.compile(r"^```python[ \t]*\r?\n(.*?)^```[ \t]*\r?$", re.MULTILINE | re.DOTALL)
_EXAMPLE_START = re.compile(r"(?m)(?=^[ \t]*>>>)")
# SHA-256 of the canonical tasks mapping produced from the pinned v0.1.10 release.
_PUBLIC_PROJECTION_SHA256 = "cf6f7faad2f7cdc9ba5c36d2e596a3953564c72e8724673907dfc2f322799340"
_CANDIDATE_SECONDS = 2
# The four Docker operations each have their own command cap.
_WORKSPACE_SECONDS = min(MAX_SECONDS, 4 * MAX_COMMAND_SECONDS)
_COMMAND = ["python3", "-I", "-B", "runner.py", str(_CANDIDATE_SECONDS), str(MAX_OUTPUT)]
_NO_LITERAL = object()
_COLLECTIONS = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}

# The runner shares the candidate's trust boundary. Its entire response is untrusted.
_RUNNER = r'''
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import signal
import sys


class ExampleOutput(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > limit:
            raise ValueError("public example output limit exceeded")
        return super().write(text)


def literal(value):
    kind = type(value)
    if value is None or kind in (str, bool, int) or kind is float and math.isfinite(value):
        return value
    if kind in (list, tuple, set, frozenset):
        return [kind.__name__, *(literal(item) for item in value)]
    if kind is dict:
        return ["dict", *([literal(key), literal(item)] for key, item in value.items())]
    if kind is bytes:
        return ["bytes", value.hex()]
    if kind is complex and math.isfinite(value.real) and math.isfinite(value.imag):
        return ["complex", value.real, value.imag]
    return ["unsupported"]


seconds, limit = map(int, sys.argv[1:])
signal.setitimer(signal.ITIMER_REAL, seconds)
entry_point, calls = json.loads(Path("calls.json").read_bytes())
namespace = {"__name__": "candidate", "__file__": "candidate.py"}
with redirect_stdout(ExampleOutput()):
    exec(compile(Path("candidate.py").read_bytes(), "candidate.py", "exec"), namespace)
entry = namespace[entry_point]
records = []
for source in calls:
    with redirect_stdout(ExampleOutput()) as output:
        actual = eval(compile(source, "<public example>", "eval"),
                      {entry_point: entry, "__builtins__": {}})
        rendered = repr(actual) if actual is not None else None
    records.append([output.getvalue(), rendered, literal(actual)])
wire = json.dumps(records, allow_nan=False, separators=(",", ":"))
if len(wire) >= limit:
    raise ValueError("public example output limit exceeded")
print(wire)
'''


def _projection_sha256(tasks: dict[str, str]) -> str:
    canonical = json.dumps(tasks, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _expected_literal(want: str) -> object:
    try:
        return ast.literal_eval(want.strip())
    except (ValueError, SyntaxError, RecursionError):
        return _NO_LITERAL


def _read_literal(wire: object, depth: int = 0) -> object:
    if depth > 32:
        raise ValueError("excess literal nesting")
    kind = type(wire)
    if wire is None or kind in (bool, int, str) or kind is float and math.isfinite(wire):
        return wire
    if kind is not list or not wire or type(wire[0]) is not str:
        raise ValueError("invalid literal data")
    tag, *items = wire
    if tag in _COLLECTIONS:
        value = _COLLECTIONS[tag](_read_literal(item, depth + 1) for item in items)
        if len(value) == len(items):
            return value
    elif tag == "dict":
        if all(type(pair) is list and len(pair) == 2 for pair in items):
            mapping = {_read_literal(key, depth + 1): _read_literal(value, depth + 1) for key, value in items}
            if len(mapping) == len(items):
                return mapping
    elif tag == "bytes" and len(items) == 1 and type(items[0]) is str:
        return bytes.fromhex(items[0])
    elif tag == "complex" and len(items) == 2 and all(type(part) is float and math.isfinite(part) for part in items):
        return complex(*items)
    elif tag == "unsupported" and not items:
        return _NO_LITERAL
    raise ValueError("invalid literal data")


def _matches_outputs(output: str, expectations: list[tuple[str, int, object]]) -> bool:
    if len(output) > MAX_OUTPUT or not output.startswith("[") or not output.endswith("]\n") or output.count("\n") != 1:
        return False
    try:
        records = json.loads(output)
        if type(records) is not list or len(records) != len(expectations):
            return False
        checker = doctest.OutputChecker()
        for record, (want, flags, expected) in zip(records, expectations):
            if type(record) is not list or len(record) != 3:
                return False
            printed, rendered, wire = record
            if type(printed) is not str or (rendered is not None and type(rendered) is not str):
                return False
            value = _read_literal(wire)
            if (rendered is None) != (value is None):
                return False
            displayed = printed if rendered is None else printed + rendered + "\n"
            if not (checker.check_output(want, displayed, flags)
                    or (not printed and expected is not _NO_LITERAL and value == expected)):
                return False
    except (ValueError, TypeError, RecursionError, OverflowError):
        return False
    return bool(expectations)


def _literal_argument(node: ast.expr) -> bool:
    # literal_eval also accepts set(), which would put a second call in the example.
    if any(isinstance(child, ast.Call) for child in ast.walk(node)):
        return False
    ast.literal_eval(node)
    return True


def _public_examples(prompt: str) -> tuple[str, list[tuple[str, str, int]]]:
    fence = _PYTHON_FENCE.search(prompt)
    if fence is None:
        raise ValueError("expected a Python fence in the public prompt")
    module = ast.parse(fence[1])
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    if not functions:
        raise ValueError("expected a top-level function in the public prompt")
    # HumanEval prompts place the requested function after any helper definitions.
    function = functions[-1]
    docstring = ast.get_docstring(function) or ""
    parser = doctest.DocTestParser()
    examples = []
    # Parse each example independently so malformed examples do not discard their neighbors.
    for block in _EXAMPLE_START.split(docstring):
        try:
            for example in parser.get_examples(block):
                if not example.want or example.exc_msg or example.options.get(doctest.SKIP):
                    continue
                call = ast.parse(example.source, mode="eval").body
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == function.name
                        and all(_literal_argument(arg) for arg in call.args)
                        and len({kw.arg for kw in call.keywords}) == len(call.keywords)
                        and all(kw.arg is not None and _literal_argument(kw.value) for kw in call.keywords)):
                    continue
                flags = sum(flag for flag, enabled in example.options.items() if enabled)
                examples.append((example.source, example.want, flags))
        except (SyntaxError, ValueError, RecursionError):
            continue
    return function.name, examples


def _candidate_passes(code: str, calls_json: str, expectations: list[tuple[str, int, object]],
                      image_id: str | None) -> tuple[bool, str]:
    files = {"candidate.py": code, "runner.py": _RUNNER, "calls.json": calls_json}
    with Sandbox(files, deadline=monotonic() + _WORKSPACE_SECONDS, image=image_id) as workspace:
        resolved_image_id = workspace.image_id
        if resolved_image_id is None or (image_id is not None and image_id != resolved_image_id):
            raise SandboxError("workspace did not use the expected immutable image")
        started = monotonic()
        try:
            result = workspace.execute_supervised(_COMMAND)
        except SandboxTimeout:
            return False, resolved_image_id
        # Check the host clock even if the candidate changed its own timer.
        timely = monotonic() - started < _CANDIDATE_SECONDS
    return (timely and result.returncode == 0 and not result.truncated
            and _matches_outputs(result.output, expectations)), resolved_image_id


def public_votes(tasks_path: Path, run_path: Path) -> dict:
    tasks_data = tasks_path.read_bytes()
    public = json.loads(tasks_data)
    if set(public) != {"schema", "benchmark", "tasks"} or _artifact_benchmark(public) != "humaneval-plus":
        raise ValueError("expected a pinned HumanEval+ public task artifact")
    projection_sha = _projection_sha256(public["tasks"])
    if projection_sha != _PUBLIC_PROJECTION_SHA256:
        raise ValueError("public tasks do not match the pinned HumanEval+ public projection SHA-256")
    run, run_sha = _read_run(run_path)
    if run["benchmark"] != public["benchmark"]:
        raise ValueError("run and public task artifacts must use the same benchmark")
    if run["public_tasks_sha256"] != hashlib.sha256(tasks_data).hexdigest():
        raise ValueError("public_tasks_sha256 must match the public task artifact")
    if run["tasks"].keys() != public["tasks"].keys():
        raise ValueError("run and public artifacts must cover the same task IDs")

    cases = {}
    for task_id, prompt in sorted(public["tasks"].items()):
        try:
            entry_point, examples = _public_examples(prompt)
        except (TypeError, SyntaxError, ValueError) as error:
            raise ValueError(f"invalid public prompt for {task_id!r}: {error}") from error
        samples = run["tasks"][task_id]
        if not isinstance(samples, list) or any(
            not isinstance(sample, dict) or sample.get("status", "ok") not in ("ok", "timeout")
            or (sample.get("status") != "timeout" and not isinstance(sample.get("code"), str))
            for sample in samples
        ):
            raise ValueError(f"invalid frozen candidates for {task_id!r}")
        cases[task_id] = entry_point, examples

    passed = {}
    elapsed = {}
    image_id = None
    for task_id, (entry_point, examples) in cases.items():
        started = monotonic()
        calls = json.dumps([entry_point, [source for source, _, _ in examples]])
        expectations = [(want, flags, _expected_literal(want)) for _, want, flags in examples]
        outcomes = []
        for sample in run["tasks"][task_id]:
            if expectations and sample.get("status") != "timeout":
                outcome, image_id = _candidate_passes(sample["code"], calls, expectations, image_id)
                outcomes.append(outcome)
            else:
                outcomes.append(False)
        passed[task_id] = outcomes
        elapsed[task_id] = monotonic() - started
    return {
        "run_sha256": run_sha,
        "verifier": {
            "name": "humaneval-plus-public-examples",
            "revision": f"sha256:{file_sha256(Path(__file__))}",
            "provenance": {
                "public_projection_sha256": projection_sha,
                "sandbox_image_id": image_id,
                "sandbox_source_sha256": file_sha256(Path(sandbox.__file__)),
                "candidate_timeout_seconds": _CANDIDATE_SECONDS,
                "docker_command_timeout_seconds": MAX_COMMAND_SECONDS,
                "workspace_timeout_seconds": _WORKSPACE_SECONDS,
            },
        },
        "passed": passed,
        "example_counts": {task_id: len(examples) for task_id, (_, examples) in cases.items()},
        "verifier_wall_seconds_by_task": elapsed,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="pinned public tasks JSON from benchmarks prepare")
    parser.add_argument("--run", type=Path, required=True, help="frozen candidate run from benchmarks generate")
    parser.add_argument("--output", type=Path, required=True, help="new verifier votes JSON for benchmarks select")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        _write(args.output, public_votes(args.tasks, args.run))
    except (OSError, ValueError, KeyError, TypeError, SandboxError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
