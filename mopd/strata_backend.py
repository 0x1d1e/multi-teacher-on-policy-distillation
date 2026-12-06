"""Local Strata HTTP backend for Qwen4-35B-A3B (and looped adapters)."""

from __future__ import annotations

from contextlib import suppress
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from typing import Any

from .agent import Generation

_HOST = "127.0.0.1"
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _strip_json_fence(text: str) -> str:
    m = _FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((_HOST, 0))
        return int(s.getsockname()[1])


class StrataBackend:
    """Own a loopback Strata `server.py` instance for the lifetime of a `with` block."""

    def __init__(
        self,
        server_script: str | Path,
        config_path: str | Path,
        *,
        python_exe: str | Path | None = None,
        enable_thinking: bool = False,
        strip_fences: bool = True,
        loop_passes: int | None = None,
        startup_timeout: float = 180.0,
        request_timeout: float = 120.0,
    ) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (startup_timeout, request_timeout)):
            raise ValueError("startup_timeout and request_timeout must be finite and positive")
        self.server_script = Path(server_script).expanduser().resolve()
        self.config_path = Path(config_path).expanduser().resolve()
        self.python_exe = Path(python_exe).expanduser().resolve() if python_exe else Path(sys.executable)
        self.enable_thinking = bool(enable_thinking)
        self.strip_fences = bool(strip_fences)
        self.loop_passes = loop_passes
        self._startup_timeout = float(startup_timeout)
        self._request_timeout = float(request_timeout)
        self._process: subprocess.Popen | None = None
        self._tmpdir: TemporaryDirectory | None = None
        self._port: int | None = None
        self._model_id: str = "qwen4-35b-a3b"
        self._lock = Lock()

    def __enter__(self) -> StrataBackend:
        if self._process is not None:
            raise RuntimeError("StrataBackend is already active")
        if not self.server_script.is_file():
            raise ValueError(f"missing Strata server.py: {self.server_script}")
        if not self.config_path.is_file():
            raise ValueError(f"missing Strata config JSON: {self.config_path}")

        cfg = json.loads(self.config_path.read_text())
        self._model_id = str(cfg.get("model_name") or "qwen4-35b-a3b")
        port = _free_port()
        self._tmpdir = TemporaryDirectory(prefix="mopd-strata-")
        ready_file = Path(self._tmpdir.name) / "ready.json"
        log_file = Path(self._tmpdir.name) / "server.log"

        env = os.environ.copy()
        for k, v in (cfg.get("env") or {}).items():
            if k == "LD_LIBRARY_PATH" and env.get("LD_LIBRARY_PATH"):
                env[k] = f"{v}:{env['LD_LIBRARY_PATH']}"
            else:
                env[k] = str(v)

        cmd = [
            str(self.python_exe),
            str(self.server_script),
            "--engine", "strata",
            "--config", str(self.config_path),
            "--offline",
            "--no-api-key",
            "--port", str(port),
            "--ready-file", str(ready_file),
        ]
        self._log_fh = open(log_file, "wb")
        self._process = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = monotonic() + self._startup_timeout
        while monotonic() < deadline:
            if self._process.poll() is not None:
                self._log_fh.flush()
                tail = log_file.read_text(errors="replace")[-1200:]
                self.close()
                raise RuntimeError(f"Strata server exited during startup:\n{tail}")
            if ready_file.is_file():
                try:
                    info = json.loads(ready_file.read_text())
                    if info.get("model_state") == "ready":
                        self._port = int(info.get("bound_port") or port)
                        return self
                except Exception:
                    pass
            sleep(0.25)

        self.close()
        raise TimeoutError(f"Strata server did not become ready within {self._startup_timeout}s")

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            proc = self._process
            self._process = None
            self._port = None
            if proc is not None:
                with suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=5)
                if proc.poll() is None:
                    with suppress(Exception):
                        proc.kill()
                        proc.wait(timeout=5)
            if hasattr(self, "_log_fh") and self._log_fh is not None:
                with suppress(Exception):
                    self._log_fh.close()
                self._log_fh = None
            if self._tmpdir is not None:
                with suppress(Exception):
                    self._tmpdir.cleanup()
                self._tmpdir = None

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> Generation:
        return self.generate_until(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            deadline=None,
        )

    def generate_until(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
        deadline: float | None,
    ) -> Generation:
        if self._port is None:
            raise RuntimeError("StrataBackend is not active")
        req_deadline = monotonic() + self._request_timeout
        eff_deadline = req_deadline if deadline is None else min(req_deadline, deadline)
        timeout = max(0.1, eff_deadline - monotonic())

        body: dict[str, Any] = {
            "model": self._model_id,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if self.loop_passes is not None:
            body["loop_passes"] = int(self.loop_passes)

        payload = json.dumps(body).encode("utf-8")
        conn = HTTPConnection(_HOST, self._port, timeout=timeout)
        try:
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
        except TimeoutError as err:
            raise TimeoutError("Strata request timed out") from err
        finally:
            conn.close()

        if resp.status != 200:
            raise RuntimeError(f"Strata HTTP {resp.status}: {raw.decode(errors='replace')[:400]}")
        data = json.loads(raw.decode("utf-8"))
        content = data["choices"][0]["message"].get("content") or ""
        if self.strip_fences:
            content = _strip_json_fence(content)
        usage = data.get("usage") or {}
        prompt_n = int(usage.get("prompt_tokens") or 0)
        comp_n = int(usage.get("completion_tokens") or 0)
        return Generation(
            text=content,
            token_ids=[0] * max(0, comp_n),
            prompt_ids=[0] * max(0, prompt_n),
        )
