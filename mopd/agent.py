"""Run a local coding episode or retry it using its public test feedback.

The caller supplies a synchronous generation backend. The runtime owns the
Docker workspace. Every retry starts from Task.files, and every submission
with a public test is verified in a fresh workspace seeded from the candidate.
Set MOPD_SANDBOX_IMAGE to use another locally installed, trusted Linux image
with python3 and /bin/sh. The default is python:3.12-slim.
"""

from __future__ import annotations

import json
import math
import queue
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .sandbox import MAX_SECONDS, CommandResult, Sandbox, SandboxError, SandboxTimeout, validate_files

MAX_CONTEXT_CHARS = 24_000
MAX_TASK_CHARS = 12_000
MAX_RESPONSE_CHARS = 16_000
MAX_COMMAND_CHARS = 4_096
MAX_FEEDBACK_CHARS = 2_000
MAX_TURNS = 32
MAX_TOKENS = 32_768
MAX_BRANCHES = 8

SYSTEM_PROMPT = """You are a local coding agent. Work only on the supplied repository in /workspace.
Respond with one JSON object per turn, using one of these actions:
{"action":"list","path":"."}
{"action":"read","path":"relative/file"}
{"action":"write","path":"relative/file","content":"entire new file contents"}
{"action":"edit","path":"relative/file","old":"exact text to replace","new":"replacement text"}
{"action":"exec","command":"a shell command","cwd":"."}
{"action":"test"}
{"action":"submit"}
The exec cwd is optional and defaults to the repository root. Use relative paths.
Edit requires nonempty old text that occurs exactly once. Use empty new text to delete a match.
Test runs the task's public command, when available. Submit captures the current
text files and ends the episode. An episode without submit has no candidate."""

_SCHEMAS = {
    "list": ({"path"}, set()),
    "read": ({"path"}, set()),
    "write": ({"path", "content"}, set()),
    "edit": ({"path", "old", "new"}, set()),
    "exec": ({"command"}, {"cwd"}),
    "test": (set(), set()),
    "submit": (set(), set()),
}


@dataclass
class Task:
    id: str
    prompt: str
    files: dict[str, str]
    public_test: str
    domain: str = "coding"


@dataclass
class Generation:
    text: str
    token_ids: list[int]
    prompt_ids: list[int] = field(default_factory=list)


class Backend(Protocol):
    """Synchronous generation with optional cooperative timeout support.

    A backend may also implement ``generate_until`` with the same arguments
    plus a keyword-only ``deadline``. This absolute ``time.monotonic()`` value
    limits the entire call. Raise ``TimeoutError`` when the deadline expires.
    Backends can opt into native tool calls by setting ``native_tools = True``.
    """

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int,
                 temperature: float, seed: int) -> Generation: ...


@dataclass
class Step:
    """Store the actual prefix messages and, when supplied, their token IDs."""

    messages: list[dict[str, str]]
    raw_response: str
    token_ids: list[int]
    prompt_ids: list[int]
    action: dict[str, str] | None = None
    observation: str = ""
    score: float = 0.0
    action_failed: bool = False
    command_exit_code: int | None = None


@dataclass
class Episode:
    task_id: str
    seed: int
    steps: list[Step] = field(default_factory=list)
    candidate_files: dict[str, str] = field(default_factory=dict)
    candidate_executable_files: list[str] = field(default_factory=list)
    submitted: bool = False
    score: float = 0.0
    public_passed: bool | None = None
    public_feedback: str = ""
    termination: str = "turn_limit"
    error: str = ""
    recovered_snapshot: bool = False
    recovery_status: str = "disabled"


@dataclass
class AdaptiveResult:
    episodes: list[Episode]
    accepted_index: int | None


def run_episode(backend: Backend, task: Task, *, seed: int = 0, max_tokens: int = 1024,
                max_turns: int = 8, max_seconds: float = 120,
                temperature: float = 0.0, feedback: str = "", recover_snapshot: bool = False,
                confirm_commands: bool = False) -> Episode:
    """Run with a total generation token budget and a shared wall-clock deadline.

    A backend with ``generate_until`` is responsible for returning by the
    deadline. With ``generate`` alone, the episode stops waiting at the deadline
    and tears down its workspace while the detached call can keep running.
    Docker teardown has a separate five-second limit in either case.
    Three consecutive identical reads or listings with matching observations
    end the episode early. A candidate scores 1.0 only on a successful public
    test after submission. Pass feedback from the previous attempt only when
    running a feedback-guided retry. With ``recover_snapshot``, capture a
    changed workspace on a turn limit, token limit, or inspection loop for
    the caller to verify. With ``confirm_commands``, record the shell exit
    status separately from the model-visible tool observation.
    """
    _validate(task, max_tokens, max_turns, max_seconds, temperature)
    return _run_episode(backend, task, seed, max_tokens, max_turns, max_seconds, temperature, feedback,
                        recover_snapshot=recover_snapshot, confirm_commands=confirm_commands)


def run_adaptive(backend: Backend, task: Task, *, branches: int = 3, seed: int = 0,
                 max_tokens: int = 1024, max_turns: int = 8, max_seconds: float = 120,
                 temperature: float = 0.0) -> AdaptiveResult:
    """Try fresh episodes until Task.public_test passes or the branches run out.

    Each branch has its own limits and uses seed + branch index. The next
    branch receives up to 2000 characters of public verification feedback or
    a diagnosis of the previous unsubmitted attempt. accepted_index is a
    zero-based index, or None if no public test passed.
    """
    _validate(task, max_tokens, max_turns, max_seconds, temperature)
    if not task.public_test.strip():
        raise ValueError("adaptive execution requires a public test command")
    if type(branches) is not int or not 1 <= branches <= MAX_BRANCHES:
        raise ValueError(f"branches must be an integer between 1 and {MAX_BRANCHES}")

    result = AdaptiveResult(episodes=[], accepted_index=None)
    feedback = ""
    for index in range(branches):
        episode = _run_episode(
            backend, task, seed + index, max_tokens, max_turns, max_seconds, temperature, feedback,
        )
        result.episodes.append(episode)
        if episode.public_passed:
            result.accepted_index = index
            break
        if episode.termination in {"backend_timeout", "backend_error", "sandbox_error"}:
            break
        feedback = episode.public_feedback if episode.submitted else unsubmitted_feedback(episode)
    return result


REDUNDANT_TEST_OBSERVATION = (
    "Action failed: no files changed since the previous test run. "
    "Edit a file or run a command before running test again."
)


def unsubmitted_feedback(episode: Episode) -> str:
    """Diagnose an unsubmitted attempt from its visible tool observations."""
    for step in reversed(episode.steps):
        action = step.action["action"] if step.action is not None else None
        if step.observation == REDUNDANT_TEST_OBSERVATION:
            continue
        if not step.action_failed and not (
            action in {"test", "exec"}
            and re.fullmatch(r"exit code -?[1-9][0-9]*", step.observation.partition("\n")[0])
        ):
            continue
        tool = {"test": "public test", "exec": "command"}.get(action, "action")
        return (f"The previous attempt ended without submitting. Latest failed {tool}:\n"
                f"{step.observation}")[:MAX_FEEDBACK_CHARS]

    reason = {
        "turn_limit": "reached the turn limit",
        "token_limit": "reached the token limit",
        "time_limit": "ran out of time",
        "backend_timeout": "ran out of time",
        "loop_detected": "repeated the same inspection or test action without progress",
    }.get(episode.termination, "ended")
    return f"The previous attempt {reason} without submitting. Prioritize the essential changes and call submit."


def _validate(task: Task, max_tokens: int, max_turns: int, max_seconds: float,
              temperature: float) -> None:
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS:
        raise ValueError(f"max_tokens must be an integer between 1 and {MAX_TOKENS}")
    if type(max_turns) is not int or not 1 <= max_turns <= MAX_TURNS:
        raise ValueError(f"max_turns must be an integer between 1 and {MAX_TURNS}")
    if not 0 < max_seconds <= MAX_SECONDS:
        raise ValueError(f"max_seconds must be greater than 0 and at most {MAX_SECONDS}")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if len(task.prompt) > MAX_TASK_CHARS:
        raise ValueError(f"task prompt exceeds {MAX_TASK_CHARS} characters")
    _validate_command(task.public_test)
    validate_files(task.files)


def _validate_command(command: str) -> None:
    if "\x00" in command or len(command) > MAX_COMMAND_CHARS:
        raise ValueError(f"commands must contain at most {MAX_COMMAND_CHARS} characters and no NUL")
    command.encode("utf-8")


def _run_episode(backend: Backend, task: Task, seed: int, max_tokens: int,
                 max_turns: int, max_seconds: float, temperature: float,
                 feedback: str, *, recover_snapshot: bool = False, confirm_commands: bool = False) -> Episode:
    deadline = time.monotonic() + max_seconds
    episode = Episode(task.id, seed, recovery_status="ineligible" if recover_snapshot else "disabled")
    snapshot = None
    try:
        with Sandbox(task.files, deadline=deadline) as workspace:
            _play(backend, task, episode, workspace, feedback, deadline, max_tokens, max_turns, temperature,
                  confirm_commands=confirm_commands)
            if recover_snapshot and episode.termination in {"turn_limit", "token_limit", "loop_detected"}:
                snapshot = _recover_snapshot(task, episode, workspace, deadline)
    except SandboxTimeout as error:
        episode.termination = "time_limit"
        episode.error = str(error)
    except SandboxError as error:
        episode.termination = "sandbox_error"
        episode.error = str(error)
    else:
        if snapshot is not None:
            episode.candidate_files, episode.candidate_executable_files = snapshot
            episode.recovered_snapshot = True
            episode.recovery_status = "captured"
        if episode.submitted and task.public_test.strip():
            _verify(task, episode, deadline)
    return episode


def _recover_snapshot(task: Task, episode: Episode, workspace: Sandbox,
                      deadline: float) -> tuple[dict[str, str], list[str]] | None:
    if time.monotonic() >= deadline:
        episode.recovery_status = "budget_exhausted"
        return None
    try:
        files, executable_files, _ = workspace.snapshot()
    except SandboxTimeout:
        episode.recovery_status = "budget_exhausted" if time.monotonic() >= deadline else "snapshot_timeout"
        return None
    except SandboxError:
        episode.recovery_status = "snapshot_error"
        return None
    if time.monotonic() >= deadline:
        episode.recovery_status = "budget_exhausted"
        return None
    # Episode workspaces are seeded with all files non-executable.
    if files == task.files and not executable_files:
        episode.recovery_status = "unchanged"
        return None
    return files, executable_files


def _play(backend: Backend, task: Task, episode: Episode, workspace: Sandbox,
          feedback: str, deadline: float, remaining: int, max_turns: int,
          temperature: float, *, confirm_commands: bool) -> None:
    parse_action = _parse_action
    if getattr(backend, "native_tools", False):
        from .native_tools import parse_native_action

        parse_action = parse_native_action
    history: list[tuple[str, str]] = []
    workspace_changed_since_test = True
    redundant_tests = 0
    for turn in range(max_turns):
        messages = render_prompt(task, history, feedback=feedback)
        try:
            generation = _generate(backend, messages, remaining, temperature, episode.seed + turn, deadline)
        except _GenerationTimeout:
            episode.termination = "backend_timeout"
            episode.error = "generation exceeded the episode deadline"
            return
        except Exception as error:
            episode.termination = "backend_error"
            episode.error = f"generation failed ({type(error).__name__})"
            return

        step = Step(messages, generation.text, list(generation.token_ids), list(generation.prompt_ids))
        episode.steps.append(step)
        remaining -= len(step.token_ids)
        if remaining < 0:
            step.observation = "Backend returned more tokens than the remaining episode budget."
            episode.termination = "token_limit"
            return
        if time.monotonic() >= deadline:
            step.observation = "Episode deadline reached before the action could run."
            episode.termination = "time_limit"
            return

        try:
            step.action = parse_action(step.raw_response)
            name = step.action["action"]
            if name == "test" and not workspace_changed_since_test and task.public_test.strip():
                step.observation = REDUNDANT_TEST_OBSERVATION
                step.action_failed = True
                redundant_tests += 1
            else:
                step.observation = _act(task, episode, workspace, step, confirm_commands=confirm_commands)
                if name == "test" and task.public_test.strip():
                    workspace_changed_since_test = False
                    redundant_tests = 0
                elif name in {"write", "edit", "exec"}:
                    workspace_changed_since_test = True
                    redundant_tests = 0
        except SandboxTimeout as error:
            step.observation = str(error)
            step.action_failed = True
            raise
        except (ValueError, SandboxError) as error:
            step.observation = f"Action failed: {error}"
            step.action_failed = True
        history.append((step.raw_response, step.observation))

        if episode.submitted:
            episode.termination = "submitted"
            return
        if remaining == 0:
            episode.termination = "token_limit"
            return
        if redundant_tests >= 2:
            episode.termination = "loop_detected"
            return
        # Commands and mutations can make progress with identical output.
        if (
            step.action is not None
            and step.action["action"] in {"read", "list"}
            and len(episode.steps) >= 3
            and all(
                (previous.action, previous.observation) == (step.action, step.observation)
                for previous in episode.steps[-3:-1]
            )
        ):
            episode.termination = "loop_detected"
            return


def render_prompt(task: Task, history: Sequence[tuple[str, str]] = (), *,
                  feedback: str = "") -> list[dict[str, str]]:
    """Render the runtime prefix without executing any actions.

    Pass completed (raw_response, observation) pairs in chronological order.
    Feedback is optional public information from the previous attempt.
    """
    user_prompt = task.prompt
    if task.public_test.strip():
        user_prompt += f"\n\nPublic test command:\n{task.public_test}"
    if feedback:
        user_prompt += "\n\nPrevious attempt's feedback:\n" + feedback[:MAX_FEEDBACK_CHARS]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    available = MAX_CONTEXT_CHARS - len(SYSTEM_PROMPT) - len(user_prompt)
    pairs = []
    for response, observation in reversed(history):
        observation = "Tool observation:\n" + observation
        available -= len(response) + len(observation)
        if available < 0:
            break
        pairs.append((response, observation))
    for response, observation in reversed(pairs):
        messages.extend([{"role": "assistant", "content": response}, {"role": "user", "content": observation}])
    return messages


class _GenerationTimeout(TimeoutError):
    pass


def _generate(backend: Backend, messages: list[dict[str, str]], remaining: int,
              temperature: float, seed: int, deadline: float) -> Generation:
    if time.monotonic() >= deadline:
        raise _GenerationTimeout
    prompt = [message.copy() for message in messages]
    generate_until = getattr(backend, "generate_until", None)
    if callable(generate_until):
        try:
            return generate_until(
                prompt, max_new_tokens=remaining, temperature=temperature, seed=seed, deadline=deadline,
            )
        except TimeoutError as error:
            raise _GenerationTimeout from error

    response: queue.Queue[Generation | Exception] = queue.Queue(maxsize=1)

    def call() -> None:
        try:
            if time.monotonic() >= deadline:
                raise _GenerationTimeout
            generation = backend.generate(prompt, max_new_tokens=remaining, temperature=temperature, seed=seed)
        except Exception as error:
            response.put(error)
        else:
            response.put(generation)

    threading.Thread(target=call, daemon=True).start()
    try:
        result = response.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty as error:
        raise _GenerationTimeout from error
    if isinstance(result, queue.Empty):
        raise RuntimeError("backend raised queue.Empty") from result
    if isinstance(result, Exception):
        raise result
    return result


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate field {key!r}")
        fields[key] = value
    return fields


def _parse_action(text: str) -> dict[str, str]:
    if len(text) > MAX_RESPONSE_CHARS:
        raise ValueError(f"response exceeds {MAX_RESPONSE_CHARS} characters")
    try:
        action = json.loads(text, object_pairs_hook=_unique_fields)
    except RecursionError as error:
        raise ValueError("expected a flat action object") from error
    if not isinstance(action, dict) or any(not isinstance(value, str) for value in action.values()):
        raise ValueError("expected a JSON action object with string values")
    name = action.get("action")
    if name not in _SCHEMAS:
        raise ValueError("unknown action")
    required, optional = _SCHEMAS[name]
    fields = action.keys() - {"action"}
    if not required <= fields <= required | optional:
        raise ValueError(f"invalid fields for {name!r} action")
    if name == "exec":
        _validate_command(action["command"])
        if not action["command"].strip():
            raise ValueError("command is empty")
    return action


def _act(task: Task, episode: Episode, workspace: Sandbox, step: Step, *, confirm_commands: bool) -> str:
    action = step.action
    assert action is not None
    name = action["action"]
    if name == "list":
        return workspace.list(action["path"]) or "Directory is empty."
    if name == "read":
        return workspace.read(action["path"]) or "File is empty."
    if name == "write":
        workspace.write(action["path"], action["content"])
        return "File written."
    if name == "edit":
        workspace.edit(action["path"], action["old"], action["new"])
        return "File edited."
    if name in {"exec", "test"}:
        if name == "test" and not task.public_test.strip():
            return "No public test command was supplied."
        command = (action["command"], action.get("cwd", ".")) if name == "exec" else (task.public_test,)
        if confirm_commands:
            result = workspace.execute(*command, confirm_child=True)
            step.command_exit_code = result.child_returncode
        else:
            result = workspace.execute(*command)
        return _observe(result)

    files, executable_files, skipped = workspace.snapshot()
    episode.candidate_files = files
    episode.candidate_executable_files = executable_files
    episode.submitted = True
    note = f"Submitted {len(episode.candidate_files)} text files."
    if skipped:
        note += f" Skipped {skipped} non-text or non-regular entries."
    return note


def _verify(task: Task, episode: Episode, deadline: float) -> None:
    try:
        with Sandbox(episode.candidate_files, deadline=deadline,
                     executable_files=episode.candidate_executable_files) as verifier:
            result = verifier.execute(task.public_test)
    except SandboxTimeout as error:
        episode.public_feedback = f"Public test timed out: {error}"
        episode.public_passed = False
    except SandboxError as error:
        episode.public_feedback = f"Public test workspace failed: {error}"
        episode.error = str(error)
    else:
        episode.public_feedback = "Public test " + _observe(result)
        episode.public_passed = result.returncode == 0

    episode.score = float(episode.public_passed is True)
    step = episode.steps[-1]
    step.score = episode.score
    step.observation += "\n" + episode.public_feedback


def _observe(result: CommandResult) -> str:
    observation = f"exit code {result.returncode}"
    if result.output:
        observation += "\n" + result.output
    if result.truncated:
        observation += "\n[output truncated]"
    return observation
