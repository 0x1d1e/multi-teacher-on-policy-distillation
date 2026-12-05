import hashlib
import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mopd import agent, experiments, swe_traces as swe


GYM_ROOT = "/workspace/owner__project__1.0"
SMITH_ROOT = "/testbed"
PATCH = "--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-old\n+new\n"


def gym_task(**changes):
    return {"instance_id": "owner__project-1", "repo": "owner/project", "version": "1.0",
            "problem_statement": "A problem\n", "base_commit": "a" * 40, "patch": PATCH, **changes}


def smith_task(**changes):
    return {"instance_id": "owner__project.123abcd.func__sample", "repo": "swesmith/owner__project.123abcd",
            "problem_statement": "A problem\n", "patch": PATCH, **changes}


def prompt(workspace, problem):
    return f"<uploaded_files>\n{workspace}\n</uploaded_files>\n\n<pr_description>\n{problem}\n</pr_description>"


def message(role, content):
    return {"role": role, "content": content}


def gym_call(name, **arguments):
    body = "".join(f"<parameter={key}>{value}</parameter>\n" for key, value in arguments.items())
    return message("assistant", f"<function={name}>\n{body}</function>")


def gym_observation(name, text):
    return message("user", f"EXECUTION RESULT of [{name}]:\n{text}")


def smith_call(name, identifier, **arguments):
    return {"role": "assistant", "content": "Reasoning accompanies the source action.", "tool_calls": [{
        "id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def smith_observation(identifier, text):
    return {"role": "tool", "content": [{"type": "text", "text": text}], "tool_call_ids": [identifier]}


def gym_trace(task, *steps):
    return {"messages": [message("system", "Upstream system"),
                         message("user", prompt(GYM_ROOT, task["problem_statement"])), *steps]}


def smith_trace(task, *steps, **changes):
    messages = [message("system", "Upstream system"), message("user", [{
        "type": "text", "text": prompt(SMITH_ROOT, task["problem_statement"]),
    }]), *steps]
    return {"instance_id": task["instance_id"], "resolved": True, "model": "teacher", "traj_id": "trajectory-1",
            "messages": json.dumps(messages), **changes}


def convert(rows, tasks, *, gym=True, deny=lambda task: None):
    counts, excluded, skipped, actions = Counter(), Counter(), Counter(), Counter()
    index = swe.TaskIndex(tasks, gym=gym)
    windows = list(swe.import_windows(rows, index, deny, {"shard": "pinned"}, counts, excluded, skipped, actions))
    return windows, counts, excluded, skipped, actions


def test_gym_requires_exact_description_and_workspace_and_rejects_ambiguity():
    task = gym_task()
    index = swe.TaskIndex([task, gym_task(instance_id="another", version="2.0")], gym=True)
    assert index.match(GYM_ROOT, "A problem\n") is task
    with pytest.raises(swe.Rejected, match="source_task_not_found"):
        index.match(GYM_ROOT, "A problem")
    with pytest.raises(swe.Rejected, match="source_task_not_found"):
        index.match("/workspace/unknown", "A problem\n")
    ambiguous = swe.TaskIndex([task, gym_task(instance_id="owner__project-2")], gym=True)
    with pytest.raises(swe.Rejected, match="ambiguous_source_task"):
        ambiguous.match(GYM_ROOT, "A problem\n")
    duplicated = prompt(GYM_ROOT, "<pr_description>\nsecond\n</pr_description>")
    with pytest.raises(swe.Rejected, match="malformed_problem_description"):
        swe._problem(duplicated)


def test_gym_windows_preserve_failed_and_upstream_only_observations():
    task = gym_task()
    script = f"{GYM_ROOT}/test_case.py"
    trace = gym_trace(
        task,
        gym_call("str_replace_editor", command="create", path=script, file_text="\nassert True\n\n"),
        gym_observation("str_replace_editor", f"File created successfully at: {script}"),
        gym_call("execute_bash", command=f"python {script}"),
        gym_observation("execute_bash", f"AssertionError[Python Interpreter: /opt/bin/python]\n"
                        f"root@machine:{GYM_ROOT} # \n[Command finished with exit code 1]"),
        gym_call("str_replace_editor", command="view", path=script, view_range="[2, 10]"),
        gym_observation("str_replace_editor", "ERROR:\nInvalid range"),
        message("assistant", "I finished the first attempt."), message("user", swe._GYM_CONTINUE),
        gym_call("finish"),
    )
    rows, counts, excluded, skipped, actions = convert([trace], [task])
    targets = [agent._parse_action(row["target"]) for row in rows]
    assert targets == [
        {"action": "write", "path": "test_case.py", "content": "assert True\n"},
        {"action": "exec", "command": "python test_case.py", "cwd": "."},
        {"action": "submit"},
    ]
    assert rows[0]["messages"] == [message("system", agent.SYSTEM_PROMPT), message("user", "A problem\n")]
    assert "exit code 1" in rows[-1]["messages"][5]["content"]
    assert "Invalid range" in rows[-1]["messages"][7]["content"]
    assert rows[-1]["messages"][9]["content"].endswith(swe._GYM_CONTINUE)
    assert rows[-1]["provenance"]["turn"] == 4
    assert rows[-1]["provenance"]["context_start_turn"] == 0
    assert counts["partial_traces"] == 1 and excluded == {}
    assert skipped == {"ranged_view": 1, "upstream_continuation": 1}
    assert actions == {"write": 1, "exec": 1, "submit": 1}


def test_smith_requires_resolved_id_and_paired_observations():
    task = smith_task()
    file = f"{SMITH_ROOT}/src.py"
    edit = smith_call("str_replace_editor", "edit", command="str_replace", path=file,
                      old_str="    old()", new_str="    new()")
    result = smith_observation("edit", f"OBSERVATION:\nThe file {file} has been edited. Updated snippet.")
    final = smith_call("submit", "last")
    valid = smith_trace(task, edit, result, final)
    unresolved = smith_trace(task, final, resolved=False)
    wrong_id = smith_trace(task, final, instance_id="other")
    unpaired = smith_trace(task, edit, smith_observation("wrong", "Edited"), final, traj_id="unpaired")
    wrong_problem = smith_trace(smith_task(problem_statement="Different"), final, traj_id="mismatch")
    rows, counts, excluded, skipped, _ = convert(
        [unresolved, wrong_id, unpaired, wrong_problem, valid], [task], gym=False,
    )
    assert [agent._parse_action(row["target"]) for row in rows] == [
        {"action": "edit", "path": "src.py", "old": "    old()", "new": "    new()"},
        {"action": "submit"},
    ]
    assert rows[-1]["provenance"]["trajectory_id"] == "trajectory-1"
    assert rows[-1]["provenance"]["source_row"] == 4
    assert counts["fully_mapped_traces"] == 1 and not skipped
    assert excluded == {"not_resolved": 1, "source_task_not_found": 1, "unpaired_observation": 1,
                        "source_problem_mismatch": 1}


def test_smith_accepts_the_xml_encoding_in_the_tool_shard():
    task = smith_task()
    path = f"{SMITH_ROOT}/src.py"
    messages = [
        message("system", "Upstream system"),
        message("user", prompt(SMITH_ROOT, task["problem_statement"])),
        gym_call("str_replace_editor", command="view", path=path),
        message("user", f"OBSERVATION:\nHere's the result of running `cat -n` on {path}:\n     1\tpass"),
        gym_call("submit"),
    ]
    trace = smith_trace(task, messages=json.dumps(messages))
    rows, _, excluded, _, _ = convert([trace], [task, smith_task(instance_id="other", problem_statement="")],
                                      gym=False)
    assert [agent._parse_action(row["target"]) for row in rows] == [
        {"action": "read", "path": "src.py"}, {"action": "submit"},
    ]
    assert not excluded


def test_smith_retains_interim_submit_and_tests_with_unavailable_exit_code():
    task = smith_task()
    trace = smith_trace(
        task,
        smith_call("submit", "preflight"),
        smith_observation("preflight", "OBSERVATION:\nReview the diff before submitting."),
        smith_call("bash", "test", command="cd /testbed && python -m pytest -q tests/test_src.py"),
        smith_observation("test", "OBSERVATION:\nFAILED tests/test_src.py::test_input"),
        smith_call("submit", "final"),
    )
    rows, _, excluded, skipped, _ = convert([trace], [task], gym=False)
    assert [agent._parse_action(row["target"])["action"] for row in rows] == ["exec", "submit"]
    assert rows[-1]["messages"][3]["content"].endswith("Review the diff before submitting.")
    assert rows[-1]["messages"][5]["content"].endswith("FAILED tests/test_src.py::test_input")
    assert skipped == {"nonterminal_submit": 1} and not excluded


@pytest.mark.parametrize("command", ["python -c 'print(1)'", "python repro.py | head -n 5", "find . -delete",
                                     "pytest --override-ini addopts=--pdb", "cat /etc/passwd", "ls ../sibling",
                                     "grep -f /testbed/patterns /testbed/data", "cat /testbed/.git/config"])
def test_exec_allowlist_rejects_outside_paths_and_unsupported_commands(command):
    with pytest.raises(swe.Rejected):
        swe._safe_exec(command, SMITH_ROOT, ".")


def test_exec_normalizes_paths_without_turning_them_into_options():
    assert swe._safe_exec("ls /testbed/-a", SMITH_ROOT, ".")["command"] == "ls ./-a"
    assert swe._safe_exec("cd /testbed/src && grep -n 'one two' /testbed/file.py", SMITH_ROOT, None) == {
        "action": "exec", "command": "grep -n 'one two' ../file.py", "cwd": "src",
    }


def test_oversized_immediate_context_cannot_be_silently_dropped(monkeypatch):
    monkeypatch.setattr(agent, "MAX_CONTEXT_CHARS", len(agent.SYSTEM_PROMPT) + 500)
    task = gym_task()
    trace = gym_trace(task,
                      gym_call("unknown"), gym_observation("unknown", "X" * 500),
                      gym_call("finish"))
    rows, _, excluded, skipped, _ = convert([trace], [task])
    assert not rows
    assert excluded == {"no_usable_action_windows": 1}
    assert skipped == {"unsupported_tool": 1, "prior_context_too_long": 1}


def test_denies_repository_task_problem_and_patch_fingerprints():
    deny = swe._deny_filter([{"repo": "Other/Repo", "instance_id": "Heldout-1", "problem_statement": "Heldout task",
                             "patch": PATCH}], gym=True)
    unrelated = PATCH.replace("+new", "+different")
    assert deny(gym_task(instance_id="HELDOUT-1", patch=unrelated)) == "evaluation_task_id"
    assert deny(gym_task(repo="other/repo", patch=unrelated)) == "evaluation_repository"
    assert deny(gym_task(problem_statement="HELDOUT  TASK", patch=unrelated)) == "evaluation_problem"
    assert deny(gym_task()) == "evaluation_patch"
    assert deny(gym_task(patch=unrelated)) is None
    assert swe._deny_filter([{"repo": "Owner/Project", "instance_id": "other", "problem_statement": "Heldout task",
                             "patch": PATCH}], gym=False)(smith_task()) == "evaluation_repository"


def test_smith_cli_authenticates_all_optional_task_shards(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    from pyarrow.parquet import write_table

    def write_shard(shard, rows):
        path = tmp_path / shard.path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_table(arrow.Table.from_pylist(rows), path)
        return replace(shard, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    first = smith_task(problem_statement="First shard task")
    later = smith_task(instance_id="owner__project.123abcd.func__later", problem_statement="Later shard task")
    heldout = smith_task(instance_id="heldout__project.123abcd.func__sample",
                         repo="swesmith/heldout__project.123abcd", problem_statement="Task in a heldout repo")
    task_shards = swe.SMITH_TASK_SHARDS
    assert len(task_shards) == 11
    first_shard = write_shard(task_shards[0], [first])
    traces = [smith_trace(task, smith_call("submit", "last"), traj_id=f"trace-{index}")
              for index, task in enumerate((first, later, heldout))]
    trajectory_shard = write_shard(swe.SMITH_TRACES, traces)
    verified = write_shard(swe.VERIFIED, [{"repo": "Heldout/Project", "instance_id": "heldout__project-1",
                                          "problem_statement": "Benchmark-only description",
                                          "patch": PATCH.replace("+new", "+benchmark"),
                                          "test_patch": "Benchmark-only test data"}])
    monkeypatch.setattr(swe, "SMITH_TRACES", trajectory_shard)
    monkeypatch.setattr(swe, "SMITH_TASKS", first_shard)
    monkeypatch.setattr(swe, "VERIFIED", verified)
    options = ["smith", "--lineage", str(tmp_path), "--output"]

    default_path = tmp_path / "default.jsonl"
    swe.main([*options, str(default_path)])
    default_row = json.loads(default_path.read_text())
    default_summary = json.loads(default_path.with_suffix(".summary.json").read_text())
    assert default_row["task_id"] == first["instance_id"]
    assert default_row["provenance"]["task_source"] == default_summary["task_source"] == first_shard.provenance()
    assert default_summary["excluded_traces"] == {"source_task_not_found": 2}

    later_shards = tuple(write_shard(shard, [smith_task(instance_id=f"unused-{index}")])
                         for index, shard in enumerate(task_shards[1:-1]))
    all_shards = (first_shard, *later_shards, write_shard(task_shards[-1], [later, heldout]))
    monkeypatch.setattr(swe, "SMITH_TASK_SHARDS", all_shards)
    all_path = tmp_path / "all.jsonl"
    swe.main([*options, str(all_path), "--all-smith-tasks"])
    output = all_path.read_text()
    rows = [json.loads(line) for line in output.splitlines()]
    summary = json.loads(all_path.with_suffix(".summary.json").read_text())
    task_source = [shard.provenance() for shard in all_shards]
    assert [row["task_id"] for row in rows] == [first["instance_id"], later["instance_id"]]
    assert [row["messages"][-1]["content"] for row in rows] == [first["problem_statement"], later["problem_statement"]]
    assert all(row["provenance"]["task_source"] == task_source for row in rows)
    assert all(row["provenance"]["trajectory_source"] == trajectory_shard.provenance() for row in rows)
    assert summary["task_source"] == task_source and summary["deny_source"] == verified.provenance()
    assert summary["excluded_traces"] == {"evaluation_repository": 1}
    assert "Benchmark-only" not in output
    args = SimpleNamespace(external_actions=all_path, steps=len(rows))
    evidence = {}
    assert experiments._external_input(args, evidence) == rows
    assert evidence["training_input"]["task_source"] == task_source

    unused_shard_path = tmp_path / all_shards[1].path
    unused_shard_path.write_bytes(unused_shard_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        swe.main([*options, str(all_path), "--all-smith-tasks"])
    assert all_path.read_text() == output
