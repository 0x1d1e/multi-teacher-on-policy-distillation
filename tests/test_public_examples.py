import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from mopd import benchmarks, public_examples
from mopd.sandbox import DEFAULT_IMAGE, CommandResult, SandboxError, SandboxTimeout

BENCHMARK = "humaneval-plus"
TASK = "HumanEval/0"
IMAGE_ID = "sha256:" + "a" * 64
GOOD_OUTPUT = json.dumps([
    ["", "7", 7],
    ["", "{'first': 1, 'second': 2}", ["dict", ["first", 1], ["second", 2]]],
    ["seven\n", None, None],
    ["", None, None],
]) + "\n"
SOURCE = '''def helper():
    """Helper example.
    >>> helper()
    100
    """


def answer(value, *, offset=0):
    """Return the public answer.

    >>> answer(1)
    7
    >>> answer(
    ...     {'points': [2, -1], 'values': {1, 2}}, offset=2)
    {'second': 2, 'first': 1}
    >>> answer('print')
    seven
    >>> answer('none')
    None
    >>> answer(1) # doctest: +SKIP
    8
    >>> answer(1) == 7
    True
    >>> helper()
    0
    >>> other.answer(1)
    0
    >>> answer(helper())
    0
    >>> print(answer(1))
    0
    >>> answer(*[1])
    0
    >>> answer(**{'value': 1})
    0
    >>> answer(1, offset=2, offset=3)
    0
    >>> answer({'nested': set()})
    0
    >>>answer(1)
    0
    >>> answer('raises')
    Traceback (most recent call last):
    ValueError: unsupported expected exception
    >>> answer(1)
    """
'''
GOOD = '''def answer(value, *, offset=0):
    if value == 'print':
        print('seven')
    elif value == 'none':
        return None
    elif isinstance(value, dict):
        return {'first': 1, 'second': offset}
    else:
        return 7
'''


def _inputs(tmp_path, monkeypatch, candidates, *, include_empty=False):
    prompts = {TASK: SOURCE}
    if include_empty:
        prompts["HumanEval/1"] = 'def answer():\n    """No runnable examples.\n    >>> answer() == 7\n    True\n    """'
    _limit_tasks(monkeypatch, BENCHMARK, len(prompts))
    tasks = benchmarks._project_public_rows(BENCHMARK, (
        {"task_id": task_id, "prompt": source} for task_id, source in prompts.items()
    ))
    public = {"schema": 1, "benchmark": benchmarks._benchmark_identity(BENCHMARK), "tasks": tasks}
    canonical = json.dumps(tasks, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    monkeypatch.setattr(public_examples, "_PUBLIC_PROJECTION_SHA256", hashlib.sha256(canonical).hexdigest())
    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(json.dumps(public), encoding="utf-8")
    run = {
        "schema": 1, "benchmark": public["benchmark"], "public_tasks_sha256": benchmarks.file_sha256(tasks_path),
        "model": {"name": "synthetic", "revision": "a" * 40}, "generation": {"n": len(candidates)},
        "tasks": dict.fromkeys(tasks, candidates),
    }
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    return tasks_path, run_path


def _limit_tasks(monkeypatch, name, count):
    monkeypatch.setitem(benchmarks.CODE_BENCHMARKS, name, replace(benchmarks.CODE_BENCHMARKS[name], task_count=count))


def _verify(tasks, run, output):
    public_examples.main(["--tasks", str(tasks), "--run", str(run), "--output", str(output)])


def test_public_votes_cli_feed_existing_selector(tmp_path, monkeypatch):
    candidates = [{"code": GOOD, "status": "timeout"}, {"code": "first"}, {"code": "second", "status": "ok"},
                  {"code": "third"}, {"code": "fourth"}]
    tasks, run = _inputs(tmp_path, monkeypatch, candidates, include_empty=True)
    # Only the task data is canonicalized. The run still binds the exact file bytes.
    public = json.loads(tasks.read_bytes())
    public["tasks"] = dict(reversed(list(public["tasks"].items())))
    tasks.write_text(json.dumps(public, indent=2), encoding="utf-8")
    frozen = json.loads(run.read_bytes())
    frozen["public_tasks_sha256"] = benchmarks.file_sha256(tasks)
    run.write_text(json.dumps(frozen), encoding="utf-8")
    votes = tmp_path / "votes.json"
    with patch.object(public_examples, "Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.image_id = IMAGE_ID
        workspace.execute_supervised.side_effect = [
            CommandResult(0, GOOD_OUTPUT.replace('"7", 7', '"8", 8'), False),
            CommandResult(0, GOOD_OUTPUT, False),
            SandboxTimeout("workspace command expired"),
            CommandResult(0, GOOD_OUTPUT, False),
        ]
        _verify(tasks, run, votes)
        assert sandbox.call_count == workspace.execute_supervised.call_count == 4
        assert [call.kwargs["image"] for call in sandbox.call_args_list] == [None, IMAGE_ID, IMAGE_ID, IMAGE_ID]
        seeded = [call.args[0] for call in sandbox.call_args_list]
        assert [files["candidate.py"] for files in seeded] == ["first", "second", "third", "fourth"]
        assert all(set(files) == {"candidate.py", "runner.py", "calls.json"} for files in seeded)
        entry, calls = json.loads(seeded[0]["calls.json"])
        assert entry == "answer"
        assert all(isinstance(source, str) for source in calls)
        assert [source.splitlines()[0].split(" #")[0] for source in calls] == [
            "answer(1)", "answer(", "answer('print')", "answer('none')",
        ]
        with pytest.raises(SystemExit, match="2"):
            _verify(tasks, run, votes)
        assert sandbox.call_count == 4

    document = json.loads(votes.read_bytes())
    assert document["run_sha256"] == hashlib.sha256(run.read_bytes()).hexdigest()
    assert document["verifier"]["revision"] == f"sha256:{benchmarks.file_sha256(Path(public_examples.__file__))}"
    provenance = document["verifier"]["provenance"]
    assert provenance == {
        "public_projection_sha256": public_examples._PUBLIC_PROJECTION_SHA256,
        "sandbox_image_id": IMAGE_ID,
        "sandbox_source_sha256": benchmarks.file_sha256(Path(public_examples.sandbox.__file__)),
        "candidate_timeout_seconds": 2,
        "docker_command_timeout_seconds": 15,
        "workspace_timeout_seconds": 60,
    }
    assert document["passed"] == {TASK: [False, False, True, False, True], "HumanEval/1": [False] * 5}
    assert document["example_counts"] == {TASK: 4, "HumanEval/1": 0}
    assert document["verifier_wall_seconds_by_task"].keys() == document["passed"].keys()
    assert all(elapsed >= 0 for elapsed in document["verifier_wall_seconds_by_task"].values())
    selection = tmp_path / "selection.json"
    benchmarks.main(["select", "--run", str(run), "--votes", str(votes), "--output", str(selection)])
    selected = json.loads(selection.read_bytes())
    assert selected["selected"] == {TASK: 2, "HumanEval/1": 0}
    assert selected["votes_sha256"] == benchmarks.file_sha256(votes)
    assert selected["verifier"]["provenance"] == provenance


@pytest.mark.parametrize(("corruption", "message"), [
    ("digest", "public_tasks_sha256"),
    ("task ID", "same task IDs"),
    ("benchmark", "same benchmark"),
    ("benchmark identity", "unknown benchmark identity"),
    ("extra public field", "pinned HumanEval+ public task artifact"),
    ("candidate shape", "invalid frozen candidates"),
    ("projection", "public projection SHA-256"),
])
def test_rejects_incompatible_inputs_before_opening_sandbox(tmp_path, monkeypatch, capsys, corruption, message):
    tasks_path, run_path = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    run = json.loads(run_path.read_bytes())
    if corruption == "digest":
        tasks_path.write_bytes(tasks_path.read_bytes() + b"\n")
    elif corruption == "task ID":
        run["tasks"]["HumanEval/2"] = run["tasks"].pop(TASK)
    elif corruption == "benchmark":
        _limit_tasks(monkeypatch, "livecodebench", 1)
        run["benchmark"] = benchmarks._benchmark_identity("livecodebench")
    elif corruption == "benchmark identity":
        run["benchmark"]["release"] = "other"
    elif corruption in {"extra public field", "projection"}:
        prompts = json.loads(tasks_path.read_bytes())
        if corruption == "extra public field":
            prompts["grader_results"] = {}
        else:
            prompts["tasks"][TASK] = prompts["tasks"][TASK].replace("    7\n", "    8\n", 1)
        tasks_path.write_text(json.dumps(prompts), encoding="utf-8")
        run["public_tasks_sha256"] = benchmarks.file_sha256(tasks_path)
    else:
        run["tasks"][TASK] = [{"code": False}]
    run_path.write_text(json.dumps(run), encoding="utf-8")
    output = tmp_path / "votes.json"
    with patch.object(public_examples, "Sandbox") as sandbox:
        with pytest.raises(SystemExit, match="2"):
            _verify(tasks_path, run_path, output)
        sandbox.assert_not_called()
    assert not output.exists()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("startup", "failure", "message"), [
    (True, SandboxTimeout("setup expired"), "setup expired"),
    (False, SandboxError("transport unavailable"), "transport unavailable"),
])
def test_infrastructure_failure_does_not_write_votes(tmp_path, monkeypatch, capsys, startup, failure, message):
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    output = tmp_path / "votes.json"
    with patch.object(public_examples, "Sandbox") as sandbox:
        if startup:
            sandbox.return_value.__enter__.side_effect = failure
        else:
            workspace = sandbox.return_value.__enter__.return_value
            workspace.image_id = IMAGE_ID
            workspace.execute_supervised.side_effect = failure
        with pytest.raises(SystemExit, match="2"):
            _verify(tasks, run, output)
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("result", [
    CommandResult(0, "", False),
    CommandResult(0, "pass\n", False),
    CommandResult(0, "[]\n", False),
    CommandResult(0, GOOD_OUTPUT + "[]\n", False),
    CommandResult(0, json.dumps([*json.loads(GOOD_OUTPUT), ["", None, None]]) + "\n", False),
    CommandResult(0, GOOD_OUTPUT.replace('"7", 7', '"7", {"value": 7}'), False),
    CommandResult(0, GOOD_OUTPUT, True),
    CommandResult(1, GOOD_OUTPUT, False),
])
def test_rejects_invalid_candidate_output(tmp_path, monkeypatch, result):
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    with patch.object(public_examples, "Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.image_id = IMAGE_ID
        workspace.execute_supervised.return_value = result
        assert public_examples.public_votes(tasks, run)["passed"] == {TASK: [False]}


def test_rejects_late_valid_output(tmp_path, monkeypatch):
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    now = 10.0

    def execute(command):
        nonlocal now
        now += public_examples._CANDIDATE_SECONDS
        return CommandResult(0, GOOD_OUTPUT, False)

    monkeypatch.setattr(public_examples, "monotonic", lambda: now)
    with patch.object(public_examples, "Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.image_id = IMAGE_ID
        workspace.execute_supervised.side_effect = execute
        votes = public_examples.public_votes(tasks, run)
    assert votes["passed"] == {TASK: [False]}
    assert votes["verifier_wall_seconds_by_task"] == {TASK: public_examples._CANDIDATE_SECONDS}


def _local_image_id():
    image = os.environ.get("MOPD_SANDBOX_IMAGE", DEFAULT_IMAGE)
    try:
        inspect = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                                 capture_output=True, timeout=5, check=False, text=True)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("local Docker unavailable")
    if inspect.returncode:
        pytest.skip("configured local Docker image unavailable")
    return inspect.stdout.strip()


def test_docker_exec_returncode_does_not_write_votes(tmp_path, monkeypatch, capsys):
    _local_image_id()
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    output = tmp_path / "votes.json"
    sandbox = public_examples.Sandbox

    class MissingContainer(sandbox):
        def _helper_checked(self, operation, *args, **kwargs):
            result = super()._helper_checked(operation, *args, **kwargs)
            if operation == "seed":
                self._checked(["rm", "-f", self._name])
            return result

    monkeypatch.setattr(public_examples, "Sandbox", MissingContainer)
    with pytest.raises(SystemExit, match="2"):
        _verify(tasks, run, output)
    assert "No such container" in capsys.readouterr().err
    assert not output.exists()


def test_docker_exec_silent_failure_after_child_status_does_not_write_votes(tmp_path, monkeypatch, capsys):
    _local_image_id()
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": GOOD}])
    output = tmp_path / "votes.json"
    popen = subprocess.Popen

    def fail_after_exec(argv, **kwargs):
        if argv[0] == "docker" and "exec-supervised" in argv:
            argv = ["/bin/sh", "-c", '"$@" && exit 255', "docker-test", *argv]
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fail_after_exec)
    with pytest.raises(SystemExit, match="2"):
        _verify(tasks, run, output)
    assert "Docker exit 255" in capsys.readouterr().err
    assert not output.exists()


def test_public_checker_in_local_sandbox(tmp_path, monkeypatch):
    image_id = _local_image_id()
    invalid = [GOOD.replace("return 7", "return 8"), "def answer(:", "def other(): return 7",
               "import sys\nsys.exit(0)", "def answer(value, **kwargs):\n    while True: pass",
               f"import os\nos.write(1, {GOOD_OUTPUT.encode()!r})\nos._exit(255)",
               "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)",
               "import os\nos.write(1, b'x' * 100_000)\n" + GOOD]
    protected_status = """import os
try:
    fd = os.open(f'/proc/{os.getppid()}/fd/2', os.O_WRONLY)
except PermissionError:
    os.write(2, b'Error response from daemon: No such container')
else:
    raise AssertionError('candidate can open the supervisor status channel')
""" + GOOD
    samples = [GOOD, protected_status, *invalid]
    tasks, run = _inputs(tmp_path, monkeypatch, [{"code": code} for code in samples])
    votes = public_examples.public_votes(tasks, run)
    assert votes["passed"] == {TASK: [True, True, *([False] * len(invalid))]}
    assert votes["verifier"]["provenance"]["sandbox_image_id"] == image_id
