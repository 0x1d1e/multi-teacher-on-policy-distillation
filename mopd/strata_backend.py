"""Local Strata HTTP backend for Qwen4-35B-A3B (and looped adapters)."""

from __future__ import annotations

from contextlib import suppress
from http.client import HTTPConnection
import json
import urllib.error
import urllib.request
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


def parse_strata_logpos(raw_tsv: str, prompt_len: int, target_ids: list[int]) -> list[float]:
    """Extract exact teacher-forced logprobs for target_ids from STRATA_LOGPOS TSV rows."""
    expected_start = prompt_len - 1
    expected_end = expected_start + len(target_ids)
    matched: list[tuple[int, int, float]] = []
    for line in raw_tsv.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        pos = int(parts[0])
        if expected_start <= pos < expected_end:
            matched.append((pos, int(parts[1]), float(parts[2])))
    matched.sort(key=lambda r: r[0])
    if len(matched) != len(target_ids):
        raise ValueError(f"expected {len(target_ids)} STRATA_LOGPOS rows in [{expected_start}, {expected_end}), got {len(matched)}")
    got_ids = [r[1] for r in matched]
    if got_ids != list(target_ids):
        raise ValueError(f"STRATA_LOGPOS token ID mismatch: got {got_ids[:8]} != expected {list(target_ids)[:8]}")
    return [r[2] for r in matched]


class StrataLogprobScorer:
    """Score exact teacher-forced action logprobs via resident `bin/strata --serve` + STRATA_LOGPOS."""

    def __init__(
        self,
        config_path: str | Path,
        *,
        short_read: int = 1024,
        startup_timeout: float = 180.0,
    ) -> None:
        self.config_path = Path(config_path).expanduser().resolve()
        self.short_read = int(short_read)
        self.startup_timeout = float(startup_timeout)
        self._proc: subprocess.Popen | None = None
        self._tmpdir: TemporaryDirectory | None = None
        self._logpos_path: Path | None = None
        self._stderr_path: Path | None = None
        self._stderr_file = None

    def __enter__(self) -> StrataLogprobScorer:
        cfg = json.loads(self.config_path.read_text())
        self._tmpdir = TemporaryDirectory(prefix="mopd-strata-lp-")
        self._logpos_path = Path(self._tmpdir.name) / "logpos.tsv"
        self._logpos_path.touch()
        self._stderr_path = Path(self._tmpdir.name) / "strata.stderr.log"
        self._stderr_file = open(self._stderr_path, "wb")

        env = os.environ.copy()
        for k, v in (cfg.get("env") or {}).items():
            env[k] = f"{v}:{env[k]}" if (k == "LD_LIBRARY_PATH" and env.get(k)) else str(v)
        env["STRATA_LOGPOS"] = str(self._logpos_path)
        env["STRATA_LOGPOS_TOPK"] = "0"

        args = [str(cfg["exe"]), *(str(a) for a in cfg.get("args", [])), "--serve", "--short-read", str(self.short_read)]
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            cwd=cfg.get("cwd") or str(self.config_path.parent),
            env=env,
        )
        assert self._proc.stdout is not None
        deadline = monotonic() + self.startup_timeout
        while monotonic() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                if self._stderr_file is not None:
                    with suppress(Exception):
                        self._stderr_file.flush()
                err = self._stderr_path.read_text(encoding="utf-8", errors="replace") if self._stderr_path and self._stderr_path.exists() else ""
                self.close()
                raise RuntimeError(f"strata --serve exited before READY:\n{err[-1000:]}")
            if line.strip().startswith("READY"):
                return self
        self.close()
        raise TimeoutError(f"strata --serve did not emit READY within {self.startup_timeout}s")

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc is not None:
            with suppress(Exception):
                self._proc.terminate()
                self._proc.wait(timeout=5)
            if self._proc.poll() is None:
                with suppress(Exception):
                    self._proc.kill()
            self._proc = None
        if self._stderr_file is not None:
            with suppress(Exception):
                self._stderr_file.close()
            self._stderr_file = None
        if self._tmpdir is not None:
            with suppress(Exception):
                self._tmpdir.cleanup()
            self._tmpdir = None
            self._logpos_path = None
            self._stderr_path = None

    def _send_gen(self, line: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        while True:
            out = self._proc.stdout.readline()
            if not out:
                raise RuntimeError("strata --serve closed stdout unexpectedly")
            s = out.strip()
            if s.startswith("DONE"):
                return
            if s.startswith("ERR"):
                raise RuntimeError(f"strata --serve error: {s}")

    def score_action(self, prompt_ids: list[int], target_ids: list[int]) -> list[float]:
        if not prompt_ids or not target_ids:
            raise ValueError("prompt_ids and target_ids must be non-empty")
        assert self._logpos_path is not None
        if len(prompt_ids) > 1:
            warm = ",".join(str(x) for x in prompt_ids[:-1])
            self._send_gen(f"GEN 0 prefill=1 {warm}")
        off = self._logpos_path.stat().st_size
        full = ",".join(str(x) for x in (prompt_ids + target_ids))
        self._send_gen(f"GEN 0 prefill=1 ckpt=0 {full}")
        with open(self._logpos_path, "rb") as f:
            f.seek(off)
            raw = f.read().decode("utf-8", errors="replace")
        return parse_strata_logpos(raw, len(prompt_ids), target_ids)



class RemoteOpenAILogprobScorer:
    """Score exact teacher-forced action logprobs via an OpenAI-compatible /completions echo endpoint."""

    def __init__(
        self,
        model_id: str,
        *,
        models_json: str | Path = "~/.pi/agent/models.json",
        timeout: float = 180.0,
        max_retries: int = 6,
    ) -> None:
        self.model_id = str(model_id)
        self.models_json = Path(models_json).expanduser().resolve()
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        cfg = json.loads(self.models_json.read_text())
        base_url = None
        api_key = None
        for pval in (cfg.get("providers") or {}).values():
            for m in (pval.get("models") or []):
                if m.get("id") == self.model_id:
                    base_url = pval.get("baseUrl")
                    api_key = pval.get("apiKey")
                    break
            if base_url is not None:
                break
        if not base_url:
            raise ValueError(f"Model {self.model_id!r} not found in {self.models_json}")
        self._endpoint = str(base_url).rstrip("/") + "/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def __enter__(self) -> RemoteOpenAILogprobScorer:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def score_action(self, prompt_ids: list[int], target_ids: list[int]) -> list[float]:
        if not prompt_ids or not target_ids:
            raise ValueError("prompt_ids and target_ids must be non-empty")
        payload = json.dumps(
            {
                "model": self.model_id,
                "prompt": list(prompt_ids) + list(target_ids),
                "max_tokens": 1,
                "echo": True,
                "logprobs": 1,
                "temperature": 0,
            }
        ).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(self._endpoint, data=payload, headers=self._headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                lp = body["choices"][0]["logprobs"]["token_logprobs"]
                start = len(prompt_ids)
                stop = start + len(target_ids)
                if len(lp) < stop:
                    raise RuntimeError(f"Remote echo returned {len(lp)} logprobs, expected >= {stop}")
                out = [float(x) for x in lp[start:stop]]
                if any(not math.isfinite(x) or x > 1e-4 for x in out):
                    raise RuntimeError("Remote echo returned invalid non-finite or positive logprobs")
                return [min(0.0, x) for x in out]
            except urllib.error.HTTPError as err:
                try:
                    err_body = err.read().decode("utf-8", errors="replace").strip()[:400]
                except Exception:
                    err_body = ""
                last_err = RuntimeError(f"HTTP Error {err.code}: {err.reason}" + (f" | {err_body}" if err_body else ""))
                if attempt + 1 < self.max_retries:
                    sleep(min(45.0, 3.0 * (2 ** attempt)))
            except Exception as err:
                last_err = err
                if attempt + 1 < self.max_retries:
                    sleep(min(45.0, 3.0 * (2 ** attempt)))
        raise RuntimeError(f"RemoteOpenAILogprobScorer failed after {self.max_retries} attempts: {last_err}") from last_err
