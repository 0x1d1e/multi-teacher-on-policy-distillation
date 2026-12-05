"""Disposable workspace for ordinary local development commands."""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath

DEFAULT_IMAGE = "python:3.12-slim"
MAX_SECONDS = 300
MAX_COMMAND_SECONDS = 15
MAX_OUTPUT = 8_192
MAX_FILES = 256
MAX_FILE_BYTES = 512 * 1024
MAX_PATH = 512
_WIRE_LIMIT = 6 * MAX_FILE_BYTES + 12 * MAX_PATH * MAX_FILES + 8192
_EXEC_STATUS_PREFIX = "mopd-exit:"


class SandboxError(RuntimeError):
    """A workspace operation failed."""


class SandboxTimeout(SandboxError):
    """The workspace must be discarded after an operation times out."""


@dataclass
class CommandResult:
    returncode: int
    output: str
    truncated: bool
    child_returncode: int | None = None


def repo_path(path: str, *, directory: bool = False) -> str:
    if directory and path == ".":
        return path
    parts = path.split("/")
    if (len(path.encode("utf-8")) > MAX_PATH or "\x00" in path
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("expected a relative repository path without '.' or '..' components")
    return path


def validate_files(files: dict[str, str]) -> None:
    if len(files) > MAX_FILES:
        raise ValueError(f"workspace supports up to {MAX_FILES} text files")
    size = 0
    for path, text in files.items():
        repo_path(path)
        size += len(text.encode("utf-8"))
        if size > MAX_FILE_BYTES:
            raise ValueError(f"workspace text files exceed {MAX_FILE_BYTES} bytes")
        if any(str(parent) in files for parent in PurePosixPath(path).parents):
            raise ValueError(f"workspace contains conflicting paths for {path!r}")


# Runs inside the container. Directory descriptors and O_NOFOLLOW prevent
# symlinks or a concurrent rename from redirecting an operation outside the repo.
_WORKSPACE_HELPER = r'''
import json
import os
import secrets
import stat
import sys
from contextlib import contextmanager

operation = sys.argv[1]
root = os.open('/workspace', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
file_flags = os.O_NONBLOCK | os.O_NOFOLLOW

@contextmanager
def directory(path, create=False):
    fd = os.dup(root)
    try:
        for name in path:
            if create:
                try:
                    os.mkdir(name, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(name, directory_flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)

def open_file(parent, name, flags):
    fd = os.open(name, flags | file_flags, 0o600, dir_fd=parent)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError('expected a regular file')
    return fd

def replace_file(parent, name, data, mode, expected=None):
    temporary = '.mopd-' + secrets.token_hex(16)
    fd = open_file(parent, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(fd, 'wb') as file:
            file.write(data)
            os.fchmod(file.fileno(), mode & 0o777)
        if expected is not None:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if (current.st_dev, current.st_ino, current.st_ctime_ns) != (
                    expected.st_dev, expected.st_ino, expected.st_ctime_ns):
                raise ValueError('file changed during edit')
        os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
    finally:
        try:
            os.unlink(temporary, dir_fd=parent)
        except FileNotFoundError:
            pass

def write(path, text, executable=False):
    *parents, name = path.split('/')
    with directory(parents, create=True) as parent:
        try:
            mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        except FileNotFoundError:
            mode = 0o700 if executable else 0o600
        else:
            if not stat.S_ISREG(mode):
                raise ValueError('expected a regular file')
        replace_file(parent, name, text.encode('utf-8'), mode)

def edit(path, old, new, limit):
    *parents, name = path.split('/')
    with directory(parents) as parent:
        fd = open_file(parent, name, os.O_RDONLY)
        with os.fdopen(fd, 'rb') as file:
            before = os.fstat(file.fileno())
            data = file.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f'file exceeds {limit} bytes')
        text = data.decode('utf-8')
        index = text.find(old)
        if index < 0:
            raise ValueError('old text was not found')
        if text.find(old, index + 1) >= 0:
            raise ValueError('old text has multiple matches')
        updated = (text[:index] + new + text[index + len(old):]).encode('utf-8')
        if len(updated) > limit:
            raise ValueError(f'edited file exceeds {limit} bytes')
        replace_file(parent, name, updated, before.st_mode, expected=before)

def snapshot():
    max_files, max_bytes, max_path = map(int, sys.argv[2:])
    files = {}
    executable = []
    pending = [()]
    size = 0
    visited = 0
    skipped = 0
    while pending:
        path = pending.pop()
        with directory(path) as parent, os.scandir(parent) as entries:
            for entry in entries:
                visited += 1
                if visited > 4 * max_files:
                    raise ValueError('candidate tree contains too many entries')
                parts = (*path, entry.name)
                relative = '/'.join(parts)
                if len(os.fsencode(relative)) > max_path:
                    raise ValueError('candidate path is too long')
                if entry.is_dir(follow_symlinks=False):
                    pending.append(parts)
                    continue
                if not entry.is_file(follow_symlinks=False):
                    skipped += 1
                    continue
                if len(files) >= max_files:
                    raise ValueError('candidate contains too many text files')
                fd = open_file(parent, entry.name, os.O_RDONLY)
                with os.fdopen(fd, 'rb') as file:
                    mode = os.fstat(file.fileno()).st_mode
                    data = file.read(max_bytes + 1)
                try:
                    relative.encode('utf-8')
                    text = data.decode('utf-8')
                except UnicodeError:
                    skipped += 1
                    continue
                size += len(data)
                if size > max_bytes:
                    raise ValueError('candidate text files exceed the size limit')
                files[relative] = text
                if mode & stat.S_IXUSR:
                    executable.append(relative)
    print(json.dumps([files, sorted(executable), skipped], sort_keys=True))

try:
    if operation == 'seed':
        files, executable = json.load(sys.stdin)
        executable = set(executable)
        for path, text in files.items():
            write(path, text, path in executable)
    elif operation == 'write':
        write(sys.argv[2], sys.stdin.buffer.read().decode('utf-8'))
    elif operation == 'edit':
        old, new = json.load(sys.stdin)
        edit(sys.argv[2], old, new, int(sys.argv[3]))
    elif operation == 'read':
        *parents, name = sys.argv[2].split('/')
        limit = int(sys.argv[3])
        with directory(parents) as parent:
            fd = open_file(parent, name, os.O_RDONLY)
            with os.fdopen(fd, 'rb') as file:
                sys.stdout.buffer.write(file.read(limit + 1))
    elif operation == 'list':
        path = () if sys.argv[2] == '.' else sys.argv[2].split('/')
        limit = int(sys.argv[3])
        with directory(path) as parent, os.scandir(parent) as entries:
            names = []
            for entry in entries:
                names.append((entry.name, entry.is_dir(follow_symlinks=False)))
                if len(names) > limit:
                    break
        for name, is_directory in sorted(names[:limit]):
            print(json.dumps(name) + ('/' if is_directory else ''))
        if len(names) > limit:
            print('[directory listing limited to %d entries]' % limit)
    elif operation == 'snapshot':
        snapshot()
    elif operation == 'exec':
        path = () if sys.argv[2] == '.' else sys.argv[2].split('/')
        with directory(path) as parent:
            os.fchdir(parent)
            os.execl('/bin/sh', 'sh', '-c', sys.argv[3])
    elif operation in ('exec-supervised', 'exec-confirmed'):
        import ctypes
        import subprocess

        # Keep same-UID children from opening the supervisor's stderr via /proc.
        pr_set_dumpable = 4
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(pr_set_dumpable, 0, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        prefix = sys.argv[2].encode('ascii')
        if operation == 'exec-confirmed':
            path = () if sys.argv[3] == '.' else sys.argv[3].split('/')
            with directory(path) as parent:
                os.fchdir(parent)
                child = subprocess.run(['sh', '-c', sys.argv[4]], executable='/bin/sh',
                                       stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        else:
            child = subprocess.run(sys.argv[3:], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.write(2, prefix + child.returncode.to_bytes(2, 'big', signed=True))
except (OSError, ValueError) as error:
    name = 'exec' if operation == 'exec-confirmed' else operation
    print(f'{name}: {error}', file=sys.stderr)
    sys.exit(1)
'''


class Sandbox:
    """Run in an installed, trusted Linux image with python3 and /bin/sh."""

    def __init__(self, files: dict[str, str], *, deadline: float,
                 executable_files: list[str] | None = None, image: str | None = None):
        validate_files(files)
        self._seed = json.dumps([files, executable_files or []]).encode("ascii")
        self._deadline = deadline
        self._image = os.environ.get("MOPD_SANDBOX_IMAGE", DEFAULT_IMAGE) if image is None else image
        self.image_id: str | None = None
        self._host = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
        if not self._host.startswith("unix:///"):
            raise SandboxError("the workspace requires a local Docker Unix socket")
        self._name = f"mopd-{uuid.uuid4().hex}"
        self._config: tempfile.TemporaryDirectory[str] | None = None
        self._started = False
        self._usable = False

    def __enter__(self) -> Sandbox:
        self._config = tempfile.TemporaryDirectory(prefix="mopd-docker-")
        try:
            image = self._checked([
                "image", "inspect", "--format", "{{json .}}", "--", self._image,
            ], limit=MAX_FILE_BYTES)
            metadata = json.loads(image)
            if metadata["Os"] != "linux" or metadata.get("Config", {}).get("Volumes"):
                raise SandboxError("workspace image must be Linux and declare no volumes")
            affinity = []
            if hasattr(os, "sched_getaffinity"):
                cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))))
                affinity = [f"--cpuset-cpus={cpus}"]
            self._started = True
            self._checked([
                "run", "--detach", "--rm", "--pull=never", "--name", self._name,
                "--runtime=runc", "--network=none", "--ipc=none", "--cgroupns=private",
                "--init", "--no-healthcheck", "--log-driver=none", "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--memory=256m", "--memory-swap=256m", "--cpus=1", *affinity, "--pids-limit=64",
                "--ulimit=nofile=256:256", "--ulimit=core=0:0", "--ulimit=fsize=16777216:16777216",
                "--user=65534:65534", "--workdir=/workspace", "--entrypoint=python3",
                "--tmpfs=/workspace:rw,exec,nosuid,nodev,size=32m,uid=65534,gid=65534,mode=0700",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,uid=65534,gid=65534,mode=0700",
                "--env=HOME=/tmp", "--env=PYTHONDONTWRITEBYTECODE=1",
                "--env=NVIDIA_VISIBLE_DEVICES=void", "--env=TMPDIR=/tmp", "--", metadata["Id"],
                "-I", "-c", f"import time; time.sleep({MAX_SECONDS + 30})",
            ])
            self._usable = True
            self._helper_checked("seed", data=self._seed)
            self.image_id = metadata["Id"]
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if self._started:
                result = self._docker(["rm", "-f", "-v", self._name], deadline=time.monotonic() + 5)
                if result.returncode != 0 and "No such container" not in result.output:
                    raise SandboxError(f"workspace cleanup failed: {result.output.strip()}")
        except SandboxError as error:
            if exc_value is None:
                raise
            exc_value.add_note(str(error))
        finally:
            self._usable = self._started = False
            if self._config is not None:
                self._config.cleanup()
                self._config = None

    def list(self, path: str = ".") -> str:
        return self._helper_checked("list", repo_path(path, directory=True), str(MAX_FILES))

    def read(self, path: str) -> str:
        result = self._helper("read", repo_path(path), str(MAX_OUTPUT))
        return self._output(result)

    def write(self, path: str, content: str) -> None:
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds {MAX_FILE_BYTES} bytes")
        self._helper_checked("write", repo_path(path), data=data)

    def edit(self, path: str, old: str, new: str) -> None:
        if not old:
            raise ValueError("old text must be nonempty")
        if len(old.encode("utf-8")) + len(new.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError(f"combined edit text exceeds {MAX_FILE_BYTES} bytes")
        self._helper_checked(
            "edit", repo_path(path), str(MAX_FILE_BYTES), data=json.dumps([old, new]).encode("ascii"),
        )

    def execute(self, command: str, cwd: str = ".", *, confirm_child: bool = False) -> CommandResult:
        path = repo_path(cwd, directory=True)
        if confirm_child:
            return self._helper("exec-confirmed", _EXEC_STATUS_PREFIX, path, command)
        return self._helper("exec", path, command)

    def execute_supervised(self, argv: list[str]) -> CommandResult:
        """Run in a fresh workspace with stdout and a separately reported child status."""
        return self._helper("exec-supervised", _EXEC_STATUS_PREFIX, *argv)

    def snapshot(self) -> tuple[dict[str, str], list[str], int]:
        output = self._helper_checked(
            "snapshot", str(MAX_FILES), str(MAX_FILE_BYTES), str(MAX_PATH), limit=_WIRE_LIMIT,
        )
        files, executable_files, skipped = json.loads(output)
        return files, executable_files, skipped

    def _helper(self, operation: str, *args: str, data: bytes = b"",
                limit: int = MAX_OUTPUT) -> CommandResult:
        if not self._usable:
            raise SandboxError("workspace is unavailable")
        try:
            return self._docker([
                "exec", "-i", self._name, "python3", "-I", "-c", _WORKSPACE_HELPER, operation, *args,
            ], data=data, limit=limit, supervised=operation in {"exec-supervised", "exec-confirmed"},
                preserve_unconfirmed=operation == "exec-confirmed")
        except SandboxTimeout:
            self._usable = False
            raise

    def _helper_checked(self, operation: str, *args: str, data: bytes = b"",
                        limit: int = MAX_OUTPUT) -> str:
        result = self._helper(operation, *args, data=data, limit=limit)
        if limit > MAX_OUTPUT and result.truncated:
            raise SandboxError("workspace response exceeds its size limit")
        return self._output(result)

    def _checked(self, args: list[str], *, limit: int = MAX_OUTPUT) -> str:
        result = self._docker(args, limit=limit)
        if result.truncated:
            raise SandboxError("Docker response exceeds its size limit")
        return self._output(result)

    @staticmethod
    def _output(result: CommandResult) -> str:
        output = result.output
        if result.truncated:
            output += "\n[output truncated]"
        if result.returncode != 0:
            raise SandboxError(output.strip() or f"workspace exited with code {result.returncode}")
        return output

    def _docker(self, args: list[str], *, data: bytes = b"", limit: int = MAX_OUTPUT,
                deadline: float | None = None, supervised: bool = False,
                preserve_unconfirmed: bool = False) -> CommandResult:
        if deadline is None:
            deadline = min(self._deadline, time.monotonic() + MAX_COMMAND_SECONDS)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxTimeout("workspace time limit reached")
        assert self._config is not None
        try:
            process = subprocess.Popen(
                ["docker", "--config", self._config.name, "--host", self._host, *args],
                env={"PATH": os.defpath, "LANG": "C.UTF-8"},
                stdin=subprocess.PIPE if data else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE if supervised else subprocess.STDOUT,
            )
        except OSError as error:
            raise SandboxError(f"cannot launch Docker: {error}") from error
        with process:
            try:
                output, truncated, diagnostics = _collect(process, data, limit, deadline)
                returncode = process.wait(timeout=max(0, deadline - time.monotonic()))
            except (TimeoutError, subprocess.TimeoutExpired) as error:
                process.kill()
                raise SandboxTimeout("workspace operation exceeded its time limit") from error
            except BaseException:
                process.kill()
                raise
        child_returncode = None
        if supervised:
            prefix = _EXEC_STATUS_PREFIX.encode("ascii")
            has_status = diagnostics.startswith(prefix) and len(diagnostics) == len(prefix) + 2
            if returncode == 0 and has_status:
                child_returncode = int.from_bytes(diagnostics[len(prefix):], "big", signed=True)
                returncode = child_returncode
                if preserve_unconfirmed and returncode < 0:
                    returncode = 128 - returncode  # Docker's visible exit status for a signaled shell.
            elif preserve_unconfirmed:
                if not has_status:
                    available = limit - len(output)
                    output.extend(diagnostics[:available])
                    truncated |= len(diagnostics) > available
            else:
                detail = "" if has_status else diagnostics.decode("utf-8", errors="replace").strip()
                message = f"Docker exec did not confirm the child status (Docker exit {returncode})"
                raise SandboxError(f"{message}: {detail}" if detail else message)
        return CommandResult(returncode, output.decode("utf-8", errors="replace"), truncated, child_returncode)


def _collect(process: subprocess.Popen[bytes], data: bytes, limit: int,
             deadline: float) -> tuple[bytearray, bool, bytearray]:
    output = bytearray()
    diagnostics = bytearray()
    truncated = False
    unread = memoryview(data)
    with selectors.DefaultSelector() as selector:
        assert process.stdout is not None
        selector.register(process.stdout, selectors.EVENT_READ)
        if process.stderr is not None:
            selector.register(process.stderr, selectors.EVENT_READ)
        if process.stdin is not None:
            os.set_blocking(process.stdin.fileno(), False)
            selector.register(process.stdin, selectors.EVENT_WRITE)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            for key, event in selector.select(remaining):
                if event == selectors.EVENT_READ:
                    chunk = os.read(key.fd, 65_536)
                    if key.fileobj is process.stderr:
                        diagnostics.extend(chunk[:MAX_OUTPUT - len(diagnostics)])
                    else:
                        available = limit - len(output)
                        output.extend(chunk[:available])
                        truncated |= len(chunk) > available
                    if chunk:
                        continue
                else:
                    try:
                        unread = unread[os.write(key.fd, unread[:65_536]):]
                    except BrokenPipeError:
                        pass
                    except BlockingIOError:
                        continue
                    else:
                        if unread:
                            continue
                selector.unregister(key.fileobj)
                key.fileobj.close()
    return output, truncated, diagnostics
