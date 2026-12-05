r"""MOPD's compact action agent for Harbor 0.28.0 Linux Docker tasks.

Install ``harbor==0.28.0`` alongside MOPD. Use a pinned Harbor dataset or a
local directory of DeepSWE, Terminal-Bench, or Harbor SWE Verified tasks::

    harbor run -p /path/to/harbor/tasks -e docker -n 1 \
        -a mopd.harbor_agent:MOPDHarborAgentV1 \
        --ak model_id=/models/checkpoint --ak max_tokens=8192 --ak max_seconds=300

For GGUF, replace ``model_id`` with ``gguf_model_path=/models/model.gguf`` and
``llama_server_path=/bin/llama-server`` agent kwargs. ``backend_options`` is
an optional JSON object of constructor kwargs, such as an ``adapter_path``
for ModelBackend or ``threads`` for GGUFBackend. Model files are local by
default. Harbor applies its own trial limits in addition to the agent caps.

Task commands run as Harbor's agent user and use Bash and GNU coreutils.
Use task images that keep private tests and grader outputs out of the agent environment. The path
checks reject direct grader access, while Harbor controls the isolation for
arbitrary shell commands. Submit leaves the environment ready for Harbor's
verifier. ``mopd-actions.jsonl`` records model turns and command feedback in
Harbor's agent log directory.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import math
import posixpath
import re
import shlex
import threading
import time
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

try:
    from harbor.agents.base import BaseAgent
except ModuleNotFoundError as error:
    if error.name != "harbor":
        raise
    raise ImportError("Install harbor==0.28.0 to use mopd.harbor_agent") from error

from harbor.models.trial.paths import EnvironmentPaths

from .agent import (
    MAX_CONTEXT_CHARS,
    MAX_TOKENS,
    MAX_TURNS,
    SYSTEM_PROMPT,
    Task,
    _GenerationTimeout,
    _parse_action,
    render_prompt,
)
from .sandbox import MAX_FILE_BYTES, MAX_OUTPUT, repo_path

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment, ExecResult
    from harbor.models.agent.context import AgentContext

    from .agent import Backend, Generation


_HARBOR_PROMPT = SYSTEM_PROMPT.replace(
    "You are a local coding agent. Work only on the supplied repository in /workspace.",
    "You are a coding agent in a Harbor task container. Do normal development work for the task.",
).replace(
    "Test runs the task's public command, when available. Submit captures the current\n"
    "text files and ends the episode. An episode without submit has no candidate.",
    "Use exec for public checks. The test action has no configured command. "
    "Keep clear of grader inputs, reference solutions and Harbor logs. "
    "Submit ends the episode and leaves the task environment in place for Harbor verification.",
)
_RESERVED_ROOTS = tuple(str(path) for path in (
    EnvironmentPaths.tests_dir, EnvironmentPaths.solution_dir, EnvironmentPaths.logs_dir,
))
_SHELL_PATH = re.compile(r"[\w./+~@%-]+")
_INFERENCE_LOCK = threading.Lock()
_MODEL_LIFETIME = ExitStack()
atexit.register(_MODEL_LIFETIME.close)
_active_model: tuple[str, Backend] | None = None

# Harbor's Linux Docker main service uses Bash. File arguments travel as quoted
# positional parameters and all filesystem operations happen in the task container.
_FILE_ACTION = r'''
set -eu
export LC_ALL=C
operation=$1
root=$2
path=$3
shift 3
fail() { printf '%s\n' "$1" >&2; exit 1; }
target=$(realpath -m -- "$path")
case "$target" in
    /tests|/tests/*|/solution|/solution/*|/logs|/logs/*) fail 'Harbor harness path is reserved' ;;
esac
case "$target" in
    "$root"|"${root%/}/"*) ;;
    *) fail 'path resolves outside the task working directory' ;;
esac
case "$operation" in
    exec)
        cd -- "$target"
        exec bash -c "$1"
        ;;
    list)
        if [[ $target == / ]]; then
            exec ls -1A -I tests -I solution -I logs -- "$target"
        fi
        exec ls -1A -- "$target"
        ;;
    read)
        [[ -f $target ]] || fail 'expected a regular file'
        exec head -c "$1" -- "$target"
        ;;
esac
limit=$1
shift
if [[ $operation == edit ]]; then
    [[ -f $target ]] || fail 'expected a regular file'
    # Bash read with a NUL delimiter preserves trailing newlines in text files.
    IFS= read -r -d '' text < <(head -c "$((limit + 1))" -- "$target") \
        && fail 'expected a text file'
    ((${#text} <= limit)) || fail 'file exceeds the edit size limit'
    old=$1 new=$2
    [[ $text == *"$old"* ]] || fail 'old text was not found'
    prefix=${text%%"$old"*}
    [[ ${text:${#prefix}+1} != *"$old"* ]] || fail 'old text has multiple matches'
    content=$prefix$new${text#*"$old"}
else
    content=$1
    mkdir -p -- "${target%/*}/"
fi
((${#content} <= limit)) || fail 'file exceeds the write size limit'
[[ ! -e $target || -f $target ]] || fail 'expected a regular file'
temporary=$(mktemp -- "${target%/*}/.mopd.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
printf '%s' "$content" > "$temporary"
if [[ -e $target ]]; then
    chmod --reference="$target" -- "$temporary"
fi
mv -fT -- "$temporary" "$target"
'''


class MOPDHarborAgentV1(BaseAgent):
    """Run the compact action protocol in a Harbor-managed environment."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        model_id: str | None = None,
        gguf_model_path: str | None = None,
        llama_server_path: str | None = None,
        backend_options: dict[str, Any] | None = None,
        backend: Backend | None = None,
        max_tokens: int = 8192,
        max_turns: int = MAX_TURNS,
        max_seconds: float = 300,
        temperature: float = 0.0,
        seed: int = 0,
        **kwargs: Any,
    ) -> None:
        if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS:
            raise ValueError(f"max_tokens must be an integer between 1 and {MAX_TOKENS}")
        if type(max_turns) is not int or not 1 <= max_turns <= MAX_TURNS:
            raise ValueError(f"max_turns must be an integer between 1 and {MAX_TURNS}")
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if bool(gguf_model_path) != bool(llama_server_path) or (gguf_model_path and model_id):
            raise ValueError("Use model_id or both gguf_model_path and llama_server_path")
        if not gguf_model_path:
            model_id = model_id or model_name
        if backend is None and not (model_id or gguf_model_path):
            raise ValueError("Set model_id for ModelBackend or supply both GGUF paths")
        kwargs.pop("skip_model_parsing", None)
        super().__init__(logs_dir=logs_dir, model_name=model_name or model_id or gguf_model_path,
                         skip_model_parsing=True, **kwargs)
        if backend_options is not None and not isinstance(backend_options, dict):
            raise ValueError("backend_options must be a JSON object")
        self._backend = backend
        self._model_id = model_id
        self._gguf_model_path = gguf_model_path
        self._llama_server_path = llama_server_path
        self._backend_options = dict(backend_options or {})
        if model_id is not None:
            self._backend_options.setdefault("local_files_only", True)
        self._model_key = json.dumps(
            [model_id, gguf_model_path, llama_server_path, self._backend_options], sort_keys=True,
        )
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._max_seconds = max_seconds
        self._temperature = temperature
        self._seed = seed

    @staticmethod
    def name() -> str:
        return "mopd-compact"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        deadline = asyncio.get_running_loop().time() + self._max_seconds
        context.n_input_tokens = context.n_output_tokens = 0
        metadata = {"termination": "turn_limit", "turns": 0, "submitted": False}
        context.metadata = {**(context.metadata or {}), "mopd": metadata}
        timer = asyncio.timeout_at(deadline)
        with (self.logs_dir / "mopd-actions.jsonl").open("a", encoding="utf-8") as log:
            def record(event: dict) -> None:
                log.write(json.dumps(event) + "\n")
                log.flush()

            try:
                async with timer:
                    result = await _exec(environment, "pwd -P", deadline)
                    root = (result.stdout or "").removesuffix("\r\n").removesuffix("\n")
                    if result.return_code or not root.startswith("/") or _is_reserved(root):
                        raise RuntimeError("Harbor did not provide a usable task working directory")
                    remaining = self._max_tokens
                    history: list[tuple[str, str]] = []
                    for turn in range(self._max_turns):
                        messages = _messages(instruction, history)
                        seed = self._seed + turn
                        generation = await self._generate(messages, remaining, seed, deadline)
                        context.n_input_tokens += len(generation.prompt_ids)
                        context.n_output_tokens += len(generation.token_ids)
                        metadata["turns"] = turn + 1
                        remaining -= len(generation.token_ids)
                        action = None
                        observation = "Action interrupted before completion."
                        try:
                            if remaining < 0:
                                metadata["termination"] = "token_limit"
                                observation = "Backend exceeded the remaining token budget."
                                break
                            action = _parse_action(generation.text)
                            if action["action"] == "submit":
                                metadata.update(termination="submitted", submitted=True)
                                observation = "Submitted the current task environment."
                                break
                            observation = await _act(environment, root, action, deadline)
                        except ValueError as error:
                            observation = f"Action failed: {error}"
                        finally:
                            record({"event": "turn", "turn": turn + 1, "seed": seed,
                                    "messages": messages, "raw_response": generation.text,
                                    "prompt_ids": generation.prompt_ids, "token_ids": generation.token_ids,
                                    "action": action, "observation": observation})
                        history.append((generation.text, observation))
                        if remaining == 0:
                            metadata["termination"] = "token_limit"
                            break
            except TimeoutError as error:
                if not isinstance(error, _GenerationTimeout) and not timer.expired() and _seconds_left(deadline) > 0:
                    metadata["termination"] = "error"
                    raise
                metadata["termination"] = "time_limit"
            except asyncio.CancelledError:
                metadata["termination"] = "cancelled"
                raise
            except Exception:
                metadata["termination"] = "error"
                raise
            finally:
                record({"event": "end", **metadata, "n_input_tokens": context.n_input_tokens,
                        "n_output_tokens": context.n_output_tokens})

    async def _generate(self, messages: list[dict[str, str]], remaining: int,
                        seed: int, deadline: float) -> Generation:
        stopped = threading.Event()
        worker_deadline = time.monotonic() + _seconds_left(deadline)

        def generate() -> Generation:
            global _active_model
            if not _INFERENCE_LOCK.acquire(timeout=max(0, worker_deadline - time.monotonic())):
                raise _GenerationTimeout("model did not become available before the deadline")
            try:
                if stopped.is_set() or time.monotonic() >= worker_deadline:
                    raise _GenerationTimeout("generation deadline reached before model load")
                model = self._backend if self._backend is not None else self._load_model()
                if stopped.is_set() or time.monotonic() >= worker_deadline:
                    raise _GenerationTimeout("generation deadline reached before inference")
                prompt = [message.copy() for message in messages]
                generate_until = getattr(model, "generate_until", None)
                if not callable(generate_until):
                    return model.generate(prompt, max_new_tokens=remaining, temperature=self._temperature, seed=seed)
                try:
                    return generate_until(prompt, max_new_tokens=remaining, temperature=self._temperature,
                                          seed=seed, deadline=worker_deadline)
                except TimeoutError as error:
                    if self._backend is None and self._gguf_model_path is not None:
                        from .gguf import _TransportTimeout

                        if isinstance(error, _TransportTimeout):
                            # The transport already reaped the cached server under this worker's lock.
                            _active_model = None
                            _MODEL_LIFETIME.close()
                    raise _GenerationTimeout(str(error)) from error
            finally:
                # A cancelled to_thread await cannot stop a synchronous backend.
                # Keep the lock until the underlying work actually completes.
                _INFERENCE_LOCK.release()

        try:
            return await asyncio.to_thread(generate)
        finally:
            stopped.set()

    def _load_model(self) -> Backend:
        global _active_model
        if _active_model is None or _active_model[0] != self._model_key:
            _active_model = None
            _MODEL_LIFETIME.close()
            if self._gguf_model_path is not None:
                from .gguf import GGUFBackend

                model = _MODEL_LIFETIME.enter_context(GGUFBackend(
                    self._llama_server_path, self._gguf_model_path, **self._backend_options,
                ))
            else:
                from .model import ModelBackend

                model = ModelBackend(self._model_id, **self._backend_options)
            _active_model = (self._model_key, model)
        return _active_model[1]


def _messages(instruction: str, history: list[tuple[str, str]]) -> list[dict[str, str]]:
    limit = MAX_CONTEXT_CHARS - len(_HARBOR_PROMPT)
    if len(instruction) > limit:
        marker = "\n[instruction truncated]"
        instruction = instruction[:limit - len(marker)] + marker
    messages = render_prompt(Task("harbor", instruction, {}, ""), history)
    messages[0]["content"] = _HARBOR_PROMPT
    size = sum(len(message["content"]) for message in messages)
    while size > MAX_CONTEXT_CHARS:
        size -= len(messages[2]["content"]) + len(messages[3]["content"])
        del messages[2:4]
    return messages


def _seconds_left(deadline: float) -> float:
    return deadline - asyncio.get_running_loop().time()


async def _exec(environment: BaseEnvironment, command: str, deadline: float) -> ExecResult:
    seconds = _seconds_left(deadline)
    if seconds <= 0:
        raise TimeoutError("action deadline reached before command execution")
    # Bound the process inside the task container as well as Harbor's request.
    # Drain excess output so a cap does not change the command's exit status.
    cap = MAX_OUTPUT + 1
    bounded = (
        f"{command} > >(head -c {cap}; cat >/dev/null) "
        f"2> >(head -c {cap} >&2; cat >/dev/null)"
    )
    command = f"timeout --signal=KILL {seconds:.6f}s bash -c {shlex.quote(bounded)}"
    return await environment.exec(command, timeout_sec=math.ceil(seconds))


def _is_reserved(path: str) -> bool:
    return any(path == root or path.startswith(root + "/") for root in _RESERVED_ROOTS)


async def _act(environment: BaseEnvironment, root: str, action: dict[str, str], deadline: float) -> str:
    operation = action["action"]
    if operation == "test":
        return "No public test command was supplied. Use exec for normal project tests."
    path = repo_path(action.get("cwd", ".") if operation == "exec" else action["path"],
                     directory=operation in {"exec", "list"})
    target = str(PurePosixPath(root, path))
    if _is_reserved(target):
        raise ValueError("Harbor harness path is reserved")
    arguments = [operation, root, target]
    if operation == "exec":
        command = action["command"]
        for candidate in _SHELL_PATH.findall(command):
            if _is_reserved(posixpath.normpath("/" + posixpath.join(target, candidate).lstrip("/"))):
                raise ValueError("Harbor harness path is reserved")
        arguments.append(command)
    elif operation == "read":
        arguments.append(str(MAX_OUTPUT + 1))
    elif operation in {"write", "edit"}:
        text = [action["content"]] if operation == "write" else [action["old"], action["new"]]
        if any("\x00" in value for value in text):
            raise ValueError("file action text must contain no NUL")
        if operation == "edit" and not text[0]:
            raise ValueError("edit old text must be nonempty")
        arguments.extend([str(MAX_FILE_BYTES), *text])

    command = shlex.join(["bash", "-c", _FILE_ACTION, "mopd", *arguments])
    result = await _exec(environment, command, deadline)
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    truncated = any(len(stream.encode("utf-8")) > MAX_OUTPUT for stream in (stdout, stderr))
    if operation != "exec" and result.return_code == 0 and not stderr:
        observation = {"write": "File written.", "edit": "File edited."}.get(operation, stdout)
        if not observation:
            observation = "File is empty." if operation == "read" else "Directory is empty."
    else:
        observation = f"exit code {result.return_code}"
        if stdout:
            if stderr and len(stdout) > MAX_OUTPUT // 2:
                stdout = stdout[:MAX_OUTPUT // 2]
                truncated = True
            observation += "\n" + stdout
        if stderr:
            observation += "\nstderr:\n" + stderr
    if truncated or len(observation) > MAX_OUTPUT:
        return observation[:MAX_OUTPUT] + "\n[output truncated]"
    return observation
