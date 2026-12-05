"""Import action-only training windows from pinned upstream successful SWE traces.

Run ``python -m mopd.swe_traces {gym,smith} --lineage runs/lineage --output FILE``.
Each JSONL row supplies ``messages`` and ``target`` to ActionExample.from_text.
The prefix uses the local system prompt and canonical problem. Prior upstream
calls and observations remain as context where their output differs from the
runtime. Only the target is supervised. These are offline windows, not local
replays of the upstream workspaces or grades.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import shlex
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import agent, data
from .sandbox import repo_path


@dataclass(frozen=True)
class Shard:
    dataset: str
    revision: str
    path: str
    sha256: str

    def provenance(self) -> dict[str, str]:
        return dict(dataset=self.dataset, revision=self.revision, path=self.path, sha256=self.sha256)


GYM_TRACES = Shard(
    "SWE-Gym/OpenHands-SFT-Trajectories", "4aaa5a4a4b5861f4799d2336908760c190ac3b17",
    "swe-gym-trajectories/data/train.success.oss-00000-of-00001.parquet",
    "ea4bf37de020e165c5210bedddeef523d8834a89a35a8c65fec24f76f0eae4f1",
)
GYM_TASKS = Shard(
    "SWE-Gym/SWE-Gym", "bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb",
    "swe-gym/data/train-00000-of-00001.parquet",
    "60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97",
)
SMITH_TRACES = Shard(
    "SWE-bench/SWE-smith-trajectories", "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
    "swe-smith-trajectories/data/tool-00000-of-00008.parquet",
    "ac76e9efe75978f83d4daec98a55604587dd58b0f1509364893b8778cbf5b487",
)
SMITH_TASK_SHARDS = tuple(
    Shard(data.SWE_SMITH_PIN.repo, data.SWE_SMITH_PIN.revision,
          f"swe-smith/data/{data.SWE_SMITH_PIN.split}-{index:05d}-of-{len(data.SWE_SMITH_PIN.shard_sha256):05d}.parquet",
          sha256)
    for index, sha256 in enumerate(data.SWE_SMITH_PIN.shard_sha256)
)
SMITH_TASKS = SMITH_TASK_SHARDS[0]
VERIFIED = Shard(
    "SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3",
    "verified/data/test-00000-of-00001.parquet",
    "030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25",
)
_TASK_FIELDS = ("instance_id", "repo", "problem_statement")


class Rejected(ValueError):
    """An input that cannot be used at the current conversion boundary."""


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]
    raw: str
    observation: str | None
    message_index: int


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise Rejected("invalid_text")
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise Rejected("invalid_text") from error
    return value


def _json_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, str):
        raise Rejected("malformed_json")
    try:
        obj = json.loads(value, object_pairs_hook=agent._unique_fields)
    except (ValueError, RecursionError) as error:
        raise Rejected("malformed_json") from error
    if not isinstance(obj, dict):
        raise Rejected("malformed_json")
    return obj


def _messages(value: Any, *, encoded: bool) -> list[dict[str, Any]]:
    if encoded:
        try:
            value = json.loads(_text(value), object_pairs_hook=agent._unique_fields)
        except (ValueError, RecursionError) as error:
            raise Rejected("malformed_messages") from error
    if not isinstance(value, list) or len(value) < 3 or any(not isinstance(m, dict) for m in value):
        raise Rejected("malformed_messages")
    if [m.get("role") for m in value[:2]] != ["system", "user"]:
        raise Rejected("malformed_messages")
    return value


def _problem(prompt: str) -> tuple[str, str]:
    header = re.match(r"<uploaded_files>\n([^\n]+)\n</uploaded_files>\n", prompt)
    if header is None or prompt.count("<uploaded_files>") != 1 or prompt.count("</uploaded_files>") != 1:
        raise Rejected("malformed_workspace_header")
    description = re.search(r"(?m)^<pr_description>\n([\s\S]*?)\n</pr_description>$", prompt)
    if description is None or prompt.count("\n<pr_description>\n") != 1 or prompt.count("\n</pr_description>") != 1:
        raise Rejected("malformed_problem_description")
    return header[1], description[1]


class TaskIndex:
    def __init__(self, rows: Iterable[dict[str, Any]], *, gym: bool):
        self.gym = gym
        self.by_key: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            instance = _text(row.get("instance_id"))
            if gym:
                repo, version = _text(row.get("repo")), _text(row.get("version"))
                key = (f"/workspace/{repo.replace('/', '__')}__{version}", _text(row.get("problem_statement")))
            else:
                key = (instance,)
            self.by_key[key].append(row)

    def match(self, workspace: str, problem: str, instance: str = "") -> dict[str, Any]:
        if not self.gym and workspace != "/testbed":
            raise Rejected("unknown_workspace")
        matches = self.by_key.get((workspace, problem) if self.gym else (instance,), ())
        if not matches:
            raise Rejected("source_task_not_found")
        if len(matches) != 1:
            raise Rejected("ambiguous_source_task")
        row = matches[0]
        try:
            _text(row.get("repo"))
            canonical_problem = _text(row.get("problem_statement"))
        except Rejected as error:
            raise Rejected("invalid_source_task_metadata") from error
        if canonical_problem != problem:
            raise Rejected("source_problem_mismatch")
        return row


_GYM_CALL = re.compile(r"<function=([a-z_]+)>\s*([\s\S]*?)</function>\s*\Z")
_GYM_ARG = re.compile(r"\s*<parameter=([a-z_]+)>([\s\S]*?)</parameter>")
_GYM_CONTINUE = (
    "Please continue working on the task on whatever approach you think is suitable.\n"
    "If you think you have solved the task, please first send your answer to user through message "
    "and then finish the interaction.\nIMPORTANT: YOU SHOULD NEVER ASK FOR HUMAN HELP.\n"
)


def _text_calls(messages: list[dict[str, Any]], *, gym: bool) -> list[Call]:
    calls = []
    for index in range(2, len(messages), 2):
        message = messages[index]
        if message.get("role") != "assistant":
            raise Rejected("unpaired_message")
        content = _text(message.get("content"))
        result = messages[index + 1] if index + 1 < len(messages) else None
        if "<function=" not in content and "</function>" not in content:
            if result is None:
                break
            if gym and result.get("role") == "user" and result.get("content") == _GYM_CONTINUE:
                calls.append(Call("", {}, content, _GYM_CONTINUE, index))
                continue
        match = _GYM_CALL.search(content)
        if match is None or content.count("<function=") != 1 or content.count("</function>") != 1:
            raise Rejected("malformed_tool_call")
        name, body = match.groups()
        remaining = body.strip()
        args = {}
        while remaining:
            param = _GYM_ARG.match(remaining)
            if param is None or param[1] in args or "<parameter=" in param[2]:
                raise Rejected("malformed_tool_arguments")
            value = param[2]
            # The multiline envelope contributes one line break on each side.
            args[param[1]] = value[1:-1] if value.startswith("\n") and value.endswith("\n") else value
            remaining = remaining[param.end():].lstrip()
        observation = None
        if result is not None:
            if result.get("role") != "user":
                raise Rejected("unpaired_message")
            observation = _text(result.get("content"))
            if gym:
                paired = observation.startswith(f"EXECUTION RESULT of [{name}]:\n")
            else:
                paired = observation.startswith(("OBSERVATION:\n", "Observation: ")) or observation == (
                    "Your command ran successfully and did not produce any output."
                )
            if not paired:
                raise Rejected("unpaired_observation")
        calls.append(Call(name, args, match[0].rstrip(), observation, index))
    return calls


def _smith_text(value: Any) -> str:
    if isinstance(value, str):
        return _text(value)
    if (not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict)
            or value[0].get("type") != "text"):
        raise Rejected("unexpected_content_blocks")
    return _text(value[0].get("text"))


def _smith_calls(messages: list[dict[str, Any]]) -> list[Call]:
    if isinstance(messages[1].get("content"), str):
        return _text_calls(messages, gym=False)
    calls = []
    for index in range(2, len(messages), 2):
        message = messages[index]
        tool_calls = message.get("tool_calls")
        if message.get("role") != "assistant":
            raise Rejected("unpaired_message")
        if not isinstance(tool_calls, list) or len(tool_calls) != 1 or not isinstance(tool_calls[0], dict):
            raise Rejected("malformed_tool_call")
        tool = tool_calls[0]
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise Rejected("malformed_tool_call")
        tool_id = _text(tool.get("id"))
        name = _text(function.get("name"))
        args = _json_object(function.get("arguments"))
        observation = None
        if index + 1 < len(messages):
            result = messages[index + 1]
            if result.get("role") != "tool" or result.get("tool_call_ids") != [tool_id]:
                raise Rejected("unpaired_observation")
            observation = _smith_text(result.get("content"))
        raw = json.dumps({"name": name, "arguments": args})
        calls.append(Call(name, args, raw, observation, index))
    return calls


def _path(path: Any, workspace: str, *, directory: bool = False) -> str:
    path = _text(path)
    if path == workspace:
        path = "."
    elif path.startswith(workspace + "/"):
        path = path[len(workspace) + 1:]
    elif path.startswith("/"):
        raise Rejected("outside_workspace")
    while path.startswith("./"):
        path = path[2:]
    if any(part == ".git" for part in path.split("/")):
        raise Rejected("outside_workspace")
    try:
        return repo_path(path, directory=directory)
    except ValueError as error:
        raise Rejected("invalid_repository_path") from error


_CD_PREFIX = re.compile(r"cd[ \t]+([A-Za-z0-9_./-]+)[ \t]*&&[ \t]*(.+)\Z")
_SHELL_OPERATORS = re.compile(r"[\x00\r\n;&|<>`$]")
_SHELL_PATH = re.compile(r"[A-Za-z0-9_.:/-]+\Z")
_PYTHON = {"python", "python3"}
_TEST_FLAGS = {"-q", "-v", "-vv", "-x", "-s", "--disable-warnings", "--tb=short", "--tb=long"}


def _test_script(path: str) -> bool:
    parent = PurePosixPath(path)
    name = parent.name
    return name.endswith(".py") and (
        name.startswith(("repro", "test_")) or name in {"test.py", "tests.py"}
        or name.endswith("_test.py") or bool({"tests", "test", "testing"} & set(parent.parts[:-1]))
    )


def _safe_exec(command: str, workspace: str, cwd: str | None) -> dict[str, str]:
    def arg_path(arg: str) -> str:
        if not _SHELL_PATH.fullmatch(arg) or arg.startswith("-"):
            raise Rejected("unsupported_command_arguments")
        path = _path(arg, workspace, directory=True)
        if arg.startswith("/"):
            path = posixpath.relpath(path, cwd)
        return "./" + path if path.startswith("-") else path

    def path_args(flags: set[str], values: list[str]) -> list[str]:
        return [arg if arg in flags else arg_path(arg) for arg in values]

    command = _text(command).strip()
    prefix = _CD_PREFIX.fullmatch(command)
    if prefix is not None:
        path, command = prefix.groups()
        if not path.startswith("/"):
            raise Rejected("unknown_command_cwd")
        cwd = _path(path, workspace, directory=True)
    if cwd is None:
        raise Rejected("unknown_command_cwd")
    if _SHELL_OPERATORS.search(command):
        raise Rejected("compound_shell_command")
    try:
        words = shlex.split(command)
    except ValueError as error:
        raise Rejected("malformed_shell_command") from error
    if not words:
        raise Rejected("malformed_shell_command")
    program, *args = words
    if program in _PYTHON and args[:2] in (["-m", "pytest"], ["-m", "unittest"]):
        args = args[:2] + path_args(_TEST_FLAGS, args[2:])
    elif program in _PYTHON and len(args) == 1 and _test_script(args[0]):
        args = [arg_path(args[0])]
    elif program == "pytest":
        args = path_args(_TEST_FLAGS, args)
    elif program == "ls":
        args = path_args({"-1", "-a", "-l", "-la", "-al", "-R", "-d", "-h", "-lah"}, args)
    elif program == "cat" and args and any(not arg.startswith("-") for arg in args):
        args = path_args({"-n", "-b"}, args)
    elif program in {"head", "tail"} and len(args) == 3 and args[0] == "-n" and args[1].isascii() and args[1].isdigit():
        args = [*args[:2], arg_path(args[2])]
    elif program == "grep":
        flag_count = 0
        while flag_count < len(args) and re.fullmatch(r"-[nrRiIlHhvoFEw]+", args[flag_count]):
            flag_count += 1
        if len(args) < flag_count + 2 or args[flag_count].startswith("-"):
            raise Rejected("unsupported_command_arguments")
        args = args[:flag_count + 1] + path_args(set(), args[flag_count + 1:])
    elif program != "pwd" or args:
        raise Rejected("unsupported_command")
    return {"action": "exec", "command": shlex.join([program, *args]), "cwd": cwd}


_GYM_SHELL = re.compile(
    r"\[Python Interpreter: [^\r\n]*\][\s\f]*[^\r\n]*?:([^\r\n]+) [#$][ \t]*\r?\n"
    r"\[Command finished with exit code (-?\d+)\]\s*\Z"
)


def _editor_action(call: Call, workspace: str, observation: str) -> dict[str, str]:
    args = call.arguments
    operation = args.get("command")
    source_path = _text(args.get("path"))
    fields = args.keys() - {"command", "path"}
    # The upstream editor reports the input path verbatim for successful calls.
    if operation == "view" and fields <= {"view_range"}:
        if args.get("view_range") not in (None, [1, -1], "[1, -1]", "[1,-1]"):
            raise Rejected("ranged_view")
        if observation.startswith(f"Here's the result of running `cat -n` on {source_path}:"):
            return {"action": "read", "path": _path(source_path, workspace)}
        if observation.startswith(f"Here's the files and directories up to 2 levels deep in {source_path},"):
            return {"action": "list", "path": _path(source_path, workspace, directory=True)}
    elif operation == "create" and fields == {"file_text"} and isinstance(args["file_text"], str):
        if observation.rstrip() == f"File created successfully at: {source_path}":
            return {"action": "write", "path": _path(source_path, workspace), "content": args["file_text"]}
    elif operation == "str_replace" and {"old_str"} <= fields <= {"old_str", "new_str"}:
        if "edit" not in agent._SCHEMAS:
            raise Rejected("runtime_edit_unavailable")
        old, new = args["old_str"], args.get("new_str", "")
        if not isinstance(old, str) or not isinstance(new, str) or not old or "\t" in old + new:
            raise Rejected("incompatible_edit_text")
        if observation.startswith(f"The file {source_path} has been edited."):
            return {"action": "edit", "path": _path(source_path, workspace), "old": old, "new": new}
    else:
        raise Rejected("unsupported_editor_call")
    raise Rejected("incompatible_editor_observation")


def _target(call: Call, workspace: str, cwd: str | None, *, final: bool) -> str:
    if not call.name:
        raise Rejected("upstream_continuation")
    if call.name in {"finish", "submit"}:
        if call.arguments or not final or call.observation is not None:
            raise Rejected("nonterminal_submit")
        action = {"action": "submit"}
    elif call.observation is None:
        raise Rejected("missing_observation")
    elif call.name == "str_replace_editor":
        prefix = "EXECUTION RESULT of [str_replace_editor]:\n" if workspace != "/testbed" else "OBSERVATION:\n"
        action = _editor_action(call, workspace, call.observation.removeprefix(prefix))
    elif call.name in {"bash", "execute_bash"} and call.arguments.keys() == {"command"}:
        if call.name == "execute_bash":
            shell = _GYM_SHELL.search(call.observation)
            if shell is None:
                raise Rejected("incompatible_shell_observation")
            cwd = _path(shell[1], workspace, directory=True)
        action = _safe_exec(call.arguments["command"], workspace, cwd)
        if call.name == "execute_bash" and action["cwd"] != cwd:
            raise Rejected("incompatible_shell_observation")
    else:
        raise Rejected("unsupported_tool")
    target = json.dumps(action, ensure_ascii=False, sort_keys=True)
    try:
        if "\x00" in "".join(action.values()):
            raise ValueError("NUL in action")
        target.encode("utf-8")
        agent._parse_action(target)
    except ValueError as error:
        raise Rejected("invalid_runtime_action") from error
    return target


def _smith_cwd(call: Call, workspace: str, previous: str | None) -> str | None:
    if call.name != "bash" or not isinstance(call.arguments.get("command"), str):
        return previous
    command = call.arguments["command"].strip()
    if not re.search(r"(?:^|[\s;&|(])(?:cd|pushd|popd|source|eval|\.)(?:\s|$)|[`$]", command):
        return previous
    prefix = _CD_PREFIX.fullmatch(command)
    if prefix and not _SHELL_OPERATORS.search(prefix[2]):
        result = call.observation or ""
        if prefix[1] == workspace and not re.search(r"(?:cd:|No such file or directory)", result):
            return "."
    return None


def action_windows(
    calls: list[Call], task: dict[str, Any], workspace: str, provenance: dict[str, Any],
    skipped: Counter[str], actions: Counter[str], *, gym: bool,
) -> Iterator[dict[str, Any]]:
    system = getattr(agent, "SYSTEM_PROMPT", None) or agent._SYSTEM
    prompt = task["problem_statement"]
    if len(prompt) > agent.MAX_TASK_CHARS:
        raise Rejected("runtime_prompt_too_long")
    initial = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    budget = agent.MAX_CONTEXT_CHARS - len(system) - len(prompt)
    pairs: deque[tuple[str, str]] = deque()
    context_size = 0
    cwd = "."
    for index, call in enumerate(calls):
        final = index == len(calls) - 1
        try:
            target = _target(call, workspace, cwd, final=final)
        except Rejected as error:
            skipped[str(error)] += 1
            target = None
        if target is not None:
            if index and not pairs:
                skipped["prior_context_too_long"] += 1
            else:
                messages = initial + [
                    {"role": role, "content": content}
                    for pair in pairs for role, content in zip(("assistant", "user"), pair, strict=True)
                ]
                action_name = json.loads(target)["action"]
                actions[action_name] += 1
                yield {"task_id": task["instance_id"], "messages": messages, "target": target, "provenance": {
                    **provenance, "repo": task["repo"], "upstream_outcome": "resolved",
                    "message_index": call.message_index, "turn": index, "context_start_turn": index - len(pairs),
                    "history": "upstream_observations" if pairs else "initial_prompt",
                }}
        if call.observation is not None:
            # Keep the actual upstream action and result paired, including failures.
            response_label = "Upstream tool call:\n" if call.name else "Upstream assistant message:\n"
            result_label = "Tool observation:\n" if call.name else "Upstream user message:\n"
            response = response_label + call.raw
            observation = result_label + call.observation
            pairs.append((response, observation))
            context_size += len(response) + len(observation)
            while context_size > budget:
                removed_response, removed_observation = pairs.popleft()
                context_size -= len(removed_response) + len(removed_observation)
        if not gym:
            cwd = _smith_cwd(call, workspace, cwd)


def import_windows(
    trace_rows: Iterable[dict[str, Any]], index: TaskIndex, deny: Callable[[dict[str, Any]], str | None],
    provenance: dict[str, Any], counts: Counter[str], excluded: Counter[str],
    skipped: Counter[str], actions: Counter[str],
) -> Iterator[dict[str, Any]]:
    gym = index.gym
    instances = set()
    trace_ids = set()
    for row_number, trace in enumerate(trace_rows):
        counts["input_traces"] += 1
        try:
            if not gym and trace.get("resolved") is not True:
                raise Rejected("not_resolved")
            counts["upstream_resolved"] += 1
            info = {**provenance, "source_row": row_number}
            if not gym:
                trace_id = _text(trace.get("traj_id"))
                if trace_id in trace_ids:
                    raise Rejected("duplicate_trajectory_id")
                info.update(trajectory_id=trace_id, model=_text(trace.get("model")))
            messages = _messages(trace.get("messages"), encoded=not gym)
            prompt = _text(messages[1].get("content")) if gym else _smith_text(messages[1].get("content"))
            workspace, problem = _problem(prompt)
            task = index.match(workspace, problem, "" if gym else _text(trace.get("instance_id")))
            reason = deny(task)
            if reason:
                raise Rejected(reason)
            calls = _text_calls(messages, gym=True) if gym else _smith_calls(messages)
            if not gym:
                trace_ids.add(trace_id)
            exported = False
            before = sum(skipped.values())
            for example in action_windows(calls, task, workspace, info, skipped, actions, gym=gym):
                exported = True
                yield example
            if not exported:
                raise Rejected("no_usable_action_windows")
            counts["exported_traces"] += 1
            completed = calls[-1].name == ("finish" if gym else "submit")
            fully_mapped = completed and sum(skipped.values()) == before
            counts["fully_mapped_traces" if fully_mapped else "partial_traces"] += 1
            instances.add(task["instance_id"])
        except Rejected as error:
            excluded[str(error)] += 1
    counts["distinct_exported_instances"] = len(instances)
    counts["excluded_traces"] = sum(excluded.values())
    counts["exported_examples"] = sum(actions.values())


def _shard_rows(lineage: Path, shard: Shard, columns: tuple[str, ...]) -> Iterator[dict[str, Any]]:
    from pyarrow.parquet import ParquetFile

    path = lineage / shard.path
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != shard.sha256:
            raise ValueError(f"SHA-256 mismatch for pinned input {path}")
        source.seek(0)
        parquet = ParquetFile(source)
        if missing := set(columns) - set(parquet.schema_arrow.names):
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=16, columns=list(columns)):
            yield from batch.to_pylist()


def _deny_filter(rows: Iterable[dict[str, Any]], *, gym: bool) -> Callable[[dict[str, Any]], str | None]:
    # This Verified artifact predates the pin used by data.load_verified_index.
    # Read its patch column exclusively to build deny fingerprints.
    repos, task_ids, problems, patches = set(), set(), set(), set()
    for row in rows:
        repos.add(data.canonical_repository(row["repo"]))
        task_ids.add(row["instance_id"].casefold())
        problems.add(data.canonical_problem_hash(row["problem_statement"]))
        patches.add(data.canonical_patch_hash(row["patch"]))
    evaluation = data.EvaluationIndex(frozenset(repos), frozenset(task_ids), frozenset(problems), frozenset(patches))
    pin = data.SWE_GYM_PIN if gym else data.SWE_SMITH_PIN

    def deny(row: dict[str, Any]) -> str | None:
        if row["instance_id"].casefold() in evaluation.task_ids:
            return "evaluation_task_id"
        try:
            repo, _ = data._origin(row, pin)
            if repo in evaluation.repos:
                return "evaluation_repository"
            if data.canonical_problem_hash(row["problem_statement"]) in evaluation.problem_hashes:
                return "evaluation_problem"
            if data.canonical_patch_hash(row["patch"]) in evaluation.patch_hashes:
                return "evaluation_patch"
        except ValueError:
            return "invalid_source_fingerprint"
        return None

    return deny


def _atomic_output(path: Path, write: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("gym", "smith"))
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-smith-tasks", action="store_true",
                        help="Use all 11 pinned SWE-smith task shards with the first trajectory shard")
    args = parser.parse_args(argv)
    if args.output.suffix != ".jsonl":
        parser.error("--output requires a .jsonl path")
    gym = args.dataset == "gym"
    if gym and args.all_smith_tasks:
        parser.error("--all-smith-tasks requires the smith dataset")
    traces, tasks = (GYM_TRACES, GYM_TASKS) if gym else (SMITH_TRACES, SMITH_TASKS)
    task_shards = SMITH_TASK_SHARDS if args.all_smith_tasks else (tasks,)
    fingerprint_columns = (*_TASK_FIELDS, "patch")
    task_columns = (*fingerprint_columns, "version", "base_commit") if gym else fingerprint_columns
    trace_columns = ("messages",) if gym else ("messages", "instance_id", "resolved", "traj_id", "model")
    task_rows = (row for shard in task_shards for row in _shard_rows(args.lineage, shard, task_columns))
    index = TaskIndex(task_rows, gym=gym)
    deny = _deny_filter(_shard_rows(args.lineage, VERIFIED, fingerprint_columns), gym=gym)
    counts, excluded, skipped, actions = Counter(), Counter(), Counter(), Counter()
    task_sources = [shard.provenance() for shard in task_shards]
    provenance = {"trajectory_source": traces.provenance(),
                  "task_source": task_sources if args.all_smith_tasks else task_sources[0]}
    rows = import_windows(_shard_rows(args.lineage, traces, trace_columns), index, deny,
                          provenance, counts, excluded, skipped, actions)

    def write_examples(stream: Any) -> None:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    _atomic_output(args.output, write_examples)
    report = {**provenance, "deny_source": VERIFIED.provenance(), "counts": dict(counts),
              "excluded_traces": dict(excluded), "skipped_turns": dict(skipped), "actions": dict(actions),
              "qualification": "Offline windows with upstream observations. Upstream resolution only."
                               " No imported commands were executed."}
    _atomic_output(args.output.with_suffix(".summary.json"),
                   lambda stream: json.dump(report, stream, indent=2, sort_keys=True))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
