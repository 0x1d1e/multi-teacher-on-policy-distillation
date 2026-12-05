"""Local llama.cpp generation for a pre-pinned Qwen4-35B-A3B GGUF.

Pass the llama-server executable and the first Q4_K_M shard from
`ggml-org/Qwen4-35B-A3B-GGUF` revision `06c1bf24df22f0045948928730f4ac8169a81f30`.
Keep the other shards beside it. Paths identify artifacts supplied by the caller.
This backend uses the llama.cpp v1.1.1 server API and Linux `taskset`.
"""

from __future__ import annotations

from contextlib import suppress
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import re
from secrets import token_urlsafe
from shutil import which
import socket
import subprocess
from tempfile import TemporaryFile
from threading import Lock, Timer
from time import monotonic, sleep

from .agent import Generation
from .native_tools import strip_empty_thinking

_HOST = "127.0.0.1"
_LISTENING = re.compile(rb"listening on http://127\.0\.0\.1:([0-9]{1,5})\r?\n")
_END_THINKING = "</think>"
_PYTHON_CODE_PREFIX = "\n```python\n"


class _TransportTimeout(TimeoutError):
    """The server may still be handling a request when the transport expires."""


class GGUFBackend:
    """Own a loopback llama-server for the lifetime of a `with` block.

    `threads` selects up to 12 CPUs from the caller's allowed affinity and
    limits both llama.cpp inference and prompt-processing threads. `gpu_layers`
    caps layer offload (`"auto"` fits to available memory). `cpu_moe_layers`
    keeps the experts in the first N layers in host RAM. Pair explicit expert
    placement with a GPU layer count that fits the available VRAM.
    `startup_timeout` bounds readiness and `request_timeout` bounds a full
    generation call, including template rendering and tokenization.
    `generate_until` also accepts an absolute `time.monotonic()` deadline.
    A transport timeout reaps the server. Reenter the context to generate again.

    The embedded model chat template runs with `enable_thinking=False` by
    default. Set `enable_thinking=True` for Qwen4's thinking variant. Reasoning
    through `</think>` is removed from action text and still counts toward the
    token budget. If the budget expires during reasoning, action text is empty.
    With `code_prefix=True` and thinking disabled, append a Python fence to the
    assistant prompt and return it as part of the completion. Charge its IDs to
    the completion budget while reporting the original prompt IDs separately.
    The returned IDs use the GGUF vocabulary. Offline imitation across models
    should use `Generation.text` and the student's tokenizer. The backend
    exposes generation only.
    """

    def __init__(
        self,
        server_path: str | Path,
        model_path: str | Path,
        *,
        threads: int = 12,
        ctx_size: int = 8192,
        gpu_layers: int | str = "auto",
        cpu_moe_layers: int = 0,
        enable_thinking: bool = False,
        code_prefix: bool = False,
        startup_timeout: float = 300,
        request_timeout: float = 120,
    ) -> None:
        if type(threads) is not int or not 1 <= threads <= 12:
            raise ValueError("threads must be an integer between 1 and 12")
        if type(ctx_size) is not int or ctx_size < 1:
            raise ValueError("ctx_size must be a positive integer")
        if gpu_layers not in ("auto", "all") and (type(gpu_layers) is not int or gpu_layers < 0):
            raise ValueError("gpu_layers must be a nonnegative integer, 'auto' or 'all'")
        if type(cpu_moe_layers) is not int or cpu_moe_layers < 0:
            raise ValueError("cpu_moe_layers must be a nonnegative integer")
        if type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean")
        if type(code_prefix) is not bool:
            raise ValueError("code_prefix must be a boolean")
        if code_prefix and enable_thinking:
            raise ValueError("code_prefix requires enable_thinking=False")
        if not all(math.isfinite(value) and value > 0 for value in (startup_timeout, request_timeout)):
            raise ValueError("startup_timeout and request_timeout must be finite and positive")

        self.server_path = Path(server_path).expanduser().absolute()
        # Keep the shard's filename even if it points to a content-addressed blob.
        self.model_path = Path(model_path).expanduser().absolute()
        self.enable_thinking = enable_thinking
        self._code_prefix = code_prefix
        self._threads = threads
        self._ctx_size = ctx_size
        self._gpu_layers = gpu_layers
        self._cpu_moe_layers = cpu_moe_layers
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._process: subprocess.Popen | None = None
        self._address: tuple[int, str] | None = None
        self._close_lock = Lock()

    def __enter__(self) -> GGUFBackend:
        if self._process is not None:
            raise RuntimeError("GGUFBackend is already active")
        if not self.server_path.is_file() or not os.access(self.server_path, os.X_OK):
            raise ValueError(f"expected an executable llama-server path: {self.server_path}")
        if self.model_path.suffix.lower() != ".gguf" or not self.model_path.is_file():
            raise ValueError(f"expected a local GGUF file or first shard: {self.model_path}")
        taskset = which("taskset")
        if taskset is None or not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("GGUFBackend requires Linux taskset and CPU affinity support")

        cpu_ids = sorted(os.sched_getaffinity(0))[:self._threads]
        threads = str(len(cpu_ids))
        command = [
            taskset, "--cpu-list", ",".join(map(str, cpu_ids)), str(self.server_path),
            "--model", str(self.model_path), "--offline", "--host", _HOST, "--port", "0",
            "--jinja", "--no-mmproj", "--no-ui", "--no-context-shift", "--parallel", "1",
            "--log-colors", "off", "--threads", threads, "--threads-batch", threads,
            "--ctx-size", str(self._ctx_size), "--cache-ram", "0",
            "--n-gpu-layers", str(self._gpu_layers),
        ]
        if self._cpu_moe_layers:
            command.extend(("--n-cpu-moe", str(self._cpu_moe_layers)))

        # Prevent ambient llama.cpp options from enabling downloads, RPC or MCP.
        key = token_urlsafe(32)
        env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_")}
        env["LLAMA_API_KEY"] = key
        deadline = monotonic() + self._startup_timeout
        with TemporaryFile() as log:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
            )
            self._process = process
            try:
                port = _wait_port(process, log.fileno(), deadline)
                address = (port, key)
                if _request(address, "/health", deadline).get("status") != "ok":
                    raise RuntimeError("llama-server health check did not report readiness")
                self._address = address
            except BaseException:
                self._close()
                raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._close()

    def _close(self, *, timed_out_address: tuple[int, str] | None = None) -> None:
        with self._close_lock:
            # A timed-out caller can outlive its context. Close only its own server.
            if timed_out_address is not None and self._address is not timed_out_address:
                return
            self._address = None
            process = self._process
            if process is not None and process.poll() is None:
                if timed_out_address is not None:
                    process.kill()
                    process.wait(timeout=2)
                else:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2)
            self._process = None

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
        grammar: str | None = None,
    ) -> Generation:
        """Render the embedded template and return normalized text and GGUF IDs."""
        return self.generate_until(
            messages, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed, deadline=None,
            grammar=grammar,
        )

    def generate_until(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
        deadline: float | None = None,
        grammar: str | None = None,
    ) -> Generation:
        """Generate within the request timeout and optional monotonic deadline."""
        address = self._address
        if address is None:
            raise RuntimeError("use GGUFBackend inside its context manager")
        if type(max_new_tokens) is not int or not 0 < max_new_tokens < 2**31:
            raise ValueError("max_new_tokens must be a positive 32-bit integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if grammar is not None and (type(grammar) is not str or not grammar):
            raise ValueError("grammar must be a nonempty string")

        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        request_deadline = monotonic() + self._request_timeout
        deadline = request_deadline if deadline is None else min(request_deadline, deadline)
        template = self._generation_request(address, "/apply-template", deadline, {
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }).get("prompt")
        if not isinstance(template, str) or not template:
            raise RuntimeError("llama-server returned an empty or invalid chat prompt")
        template = strip_empty_thinking(template, enable_thinking=self.enable_thinking)
        prefix = _PYTHON_CODE_PREFIX if self._code_prefix else ""
        if prefix and template.rstrip().endswith("<think>"):
            raise ValueError("code_prefix requires a rendered assistant prompt outside thinking")

        # Match raw completion's string tokenization, then submit these exact IDs.
        tokenize_options = {"add_special": True, "parse_special": True}
        prompt_ids = _token_ids(self._generation_request(address, "/tokenize", deadline, {
            "content": template, **tokenize_options,
        }))
        if not prompt_ids:
            raise RuntimeError("llama-server returned no prompt token IDs")

        prefix_ids = []
        total_prompt_ids = prompt_ids
        if prefix:
            total_prompt_ids = _token_ids(self._generation_request(address, "/tokenize", deadline, {
                "content": template + prefix, **tokenize_options,
            }))
            prefix_ids = total_prompt_ids[len(prompt_ids):]
            if not prefix_ids or total_prompt_ids[:len(prompt_ids)] != prompt_ids:
                # The tokenizer can merge the fence's first newline into the assistant prompt.
                prefix_ids = _token_ids(self._generation_request(address, "/tokenize", deadline, {
                    "content": prefix, "add_special": False, "parse_special": tokenize_options["parse_special"],
                }))
                total_prompt_ids = prompt_ids + prefix_ids
            if not prefix_ids:
                raise ValueError("code_prefix must tokenize to at least one token")
            if len(prefix_ids) >= max_new_tokens:
                raise ValueError(f"max_new_tokens must exceed the {len(prefix_ids)} code_prefix tokens")
            if len(prompt_ids) + max_new_tokens > self._ctx_size:
                raise ValueError("prompt and max_new_tokens exceed the context size")
            decoded = self._generation_request(address, "/detokenize", deadline, {"tokens": prefix_ids})
            if decoded.get("content") != prefix:
                raise ValueError("code_prefix token IDs do not decode to the exact Python fence")

        sample_budget = max_new_tokens - len(prefix_ids)
        payload = {
            "prompt": total_prompt_ids,
            "n_predict": sample_budget,
            "temperature": temperature,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": seed % (2**32 - 1),  # UINT32_MAX is llama.cpp's random-seed sentinel.
            "cache_prompt": False,
            "stream": False,
            "return_tokens": True,
            "response_fields": ["content", "tokens", "tokens_predicted", "tokens_evaluated"],
        }
        if self.enable_thinking:
            payload["preserved_tokens"] = [_END_THINKING]
        if grammar is not None:
            payload["grammar"] = grammar
        result = self._generation_request(address, "/completion", deadline, payload)
        token_ids = _token_ids(result)
        predicted = result.get("tokens_predicted")
        evaluated = result.get("tokens_evaluated")
        if type(predicted) is not int or type(evaluated) is not int:
            raise RuntimeError("llama-server returned invalid token counts")
        if predicted > sample_budget or len(token_ids) > sample_budget:
            raise RuntimeError("llama-server completion exceeded max_new_tokens")
        if predicted != len(token_ids) or evaluated != len(total_prompt_ids):
            raise RuntimeError("llama-server token counts did not match the returned IDs")
        text = result.get("content")
        if not isinstance(text, str):
            raise RuntimeError("llama-server returned invalid completion text")
        if self.enable_thinking:
            text = text.partition(_END_THINKING)[2]
        text = prefix + text if prefix else text.strip()
        if monotonic() >= deadline:
            raise TimeoutError("llama-server deadline reached before returning generation")
        return Generation(text=text, token_ids=prefix_ids + token_ids, prompt_ids=prompt_ids)

    def _generation_request(self, address: tuple[int, str], path: str, deadline: float, body: dict) -> dict:
        try:
            return _request(address, path, deadline, body)
        except _TransportTimeout:
            self._close(timed_out_address=address)
            raise


def _wait_port(process: subprocess.Popen, log_fd: int, deadline: float) -> int:
    while (remaining := deadline - monotonic()) > 0:
        returncode = process.poll()
        size = os.fstat(log_fd).st_size
        # pread leaves the child process's shared write offset untouched.
        output = os.pread(log_fd, 65536, max(0, size - 65536))
        if returncode is not None:
            detail = output[-2000:].decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"llama-server exited during startup ({returncode})\n{detail}")
        if match := _LISTENING.search(output):
            return int(match[1])
        sleep(min(0.05, remaining))
    raise TimeoutError("llama-server did not start before the startup deadline")


def _token_ids(result: dict) -> list[int]:
    ids = result.get("tokens")
    if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
        raise RuntimeError("llama-server returned invalid token IDs")
    return ids


def _request(address: tuple[int, str], path: str, deadline: float, body: dict | None = None) -> dict:
    port, key = address
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError(f"llama-server deadline reached before {path}")

    # Direct HTTP has no proxy or redirect handling. Shut down the socket at
    # the absolute deadline even if the peer sends bytes periodically.
    connection = HTTPConnection(_HOST, port, timeout=remaining)
    try:
        connection.connect()
        sock = connection.sock

        def interrupt() -> None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        timer = Timer(max(0, deadline - monotonic()), interrupt)
        timer.daemon = True
        timer.start()
        try:
            connection.request("GET" if body is None else "POST", path, body=data, headers=headers)
            with connection.getresponse() as response:
                status = response.status
                result = json.loads(response.read()) if status == 200 else None
        finally:
            timer.cancel()
    except (OSError, HTTPException, ValueError) as error:
        if isinstance(error, TimeoutError) or monotonic() >= deadline:
            raise _TransportTimeout(f"llama-server deadline reached during {path}") from error
        raise RuntimeError(f"llama-server request failed for {path}: {error}") from error
    finally:
        connection.close()
    if monotonic() >= deadline:
        raise _TransportTimeout(f"llama-server deadline reached during {path}")
    if status != 200:
        raise RuntimeError(f"llama-server {path} returned HTTP {status}")
    if not isinstance(result, dict):
        raise RuntimeError(f"llama-server {path} returned an invalid response")
    return result
