"""Mine secret-scrubbed failure-recovery trajectories from local Pi sessions into mopd JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from mopd.agent import MAX_COMMAND_CHARS, MAX_CONTEXT_CHARS, MAX_RESPONSE_CHARS, SYSTEM_PROMPT, _parse_action

_SECRET_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}"
    r"|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
)
_DENY_RE = re.compile(r"(?:SWE-bench_Verified|eval_holdout|sealed[_-]?holdout|private_tests)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![A-Za-z0-9._%+-])")
_FAIL_OBS_RE = re.compile(
    r"(?:Command exited with code [1-9]|exit code -?[1-9]|Traceback \(most recent call last\)"
    r"|FAILED|AssertionError|SyntaxError|ImportError|ModuleNotFoundError|error\[E\d+\]|FAIL\s+)",
    re.MULTILINE,
)
_PASS_OBS_RE = re.compile(
    r"(?:\b[1-9]\d*\s+passed\b|test result:\s*ok\b|^OK(?:\s|\(|$)|Command exited with code 0\b|exit code 0\b|\b0 failed\b|^\s*PASS(?:\s|$))",
    re.MULTILINE,
)
_REPO_PREFIX_RE = re.compile(r"^(/home/kosal/[A-Za-z0-9._-]+)(?:/|$)")


def _scrub(text: str, repo_root: str) -> str:
    if repo_root:
        text = text.replace(repo_root, "/workspace")
    text = text.replace("/home/kosal", "/workspace")
    def _mask_email(m: re.Match[str]) -> str:
        val = m.group(1)
        if val.startswith(("pytest.", "dataclass", "staticmethod", "classmethod")):
            return val
        return "<REDACTED_EMAIL>"
    return _EMAIL_RE.sub(_mask_email, text)


def _truncate_obs(text: str, limit: int = 3000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 20
    return text[:half] + "\n... [truncated] ...\n" + text[-half:]


def _rel_path(path: str, repo_root: str) -> str | None:
    p = path.strip()
    if not p:
        return None
    if p.startswith("/"):
        if repo_root and (p == repo_root or p.startswith(repo_root + "/")):
            rel = p[len(repo_root):].lstrip("/")
            return rel or "."
        return None
    if p.startswith(".."):
        return None
    return p


def _map_call(name: str, args: dict[str, Any], repo_root: str) -> list[dict[str, str]]:
    if name == "read":
        rel = _rel_path(str(args.get("path", "")), repo_root)
        if not rel:
            return []
        if args.get("offset") is not None or args.get("limit") is not None:
            start = max(1, int(args.get("offset") or 1))
            end = start + max(1, int(args.get("limit") or 200)) - 1
            return [{"action": "exec", "command": f"sed -n '{start},{end}p' {rel}", "cwd": "."}]
        return [{"action": "read", "path": rel}]
    if name == "ls":
        rel = _rel_path(str(args.get("path", ".")), repo_root) or "."
        return [{"action": "list", "path": rel}]
    if name == "write":
        rel = _rel_path(str(args.get("path", "")), repo_root)
        content = args.get("content")
        if not rel or not isinstance(content, str) or "\x00" in content:
            return []
        act = {"action": "write", "path": rel, "content": _scrub(content, repo_root)}
        return [act] if len(json.dumps(act)) <= MAX_RESPONSE_CHARS else []
    if name == "edit":
        rel = _rel_path(str(args.get("path", "")), repo_root)
        if not rel:
            return []
        edits = args.get("edits")
        if isinstance(edits, list) and edits:
            out = []
            for e in edits:
                if isinstance(e, dict) and isinstance(e.get("oldText"), str) and isinstance(e.get("newText"), str):
                    act = {"action": "edit", "path": rel, "old": _scrub(e["oldText"], repo_root), "new": _scrub(e["newText"], repo_root)}
                    if len(json.dumps(act)) <= MAX_RESPONSE_CHARS:
                        out.append(act)
            return out
        if isinstance(args.get("oldText"), str) and isinstance(args.get("newText"), str):
            act = {"action": "edit", "path": rel, "old": _scrub(args["oldText"], repo_root), "new": _scrub(args["newText"], repo_root)}
            return [act] if len(json.dumps(act)) <= MAX_RESPONSE_CHARS else []
        return []
    if name == "bash":
        cmd = args.get("command")
        if not isinstance(cmd, str) or "\x00" in cmd:
            return []
        cmd = _scrub(cmd.strip(), repo_root)
        if not cmd or len(cmd) > MAX_COMMAND_CHARS:
            return []
        return [{"action": "exec", "command": cmd, "cwd": "."}]
    return []


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


def _mine_session(path: Path, stats: Counter) -> list[dict[str, Any]]:
    cwd = ""
    first_user = ""
    calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    paired: list[tuple[str, dict[str, Any], str, bool]] = []
    repo_votes: Counter[str] = Counter()

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            t = obj.get("type")
            if t == "session":
                cwd = str(obj.get("cwd") or "")
            elif t == "message":
                msg = obj.get("message") or {}
                role = msg.get("role")
                content = msg.get("content")
                if role == "user" and not first_user:
                    first_user = _extract_text(content).strip()
                elif role == "assistant" and isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("type") == "toolCall":
                            cid = str(c.get("id") or "")
                            name = str(c.get("name") or "")
                            args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
                            if cid:
                                calls_by_id[cid] = (name, args)
                            p = str(args.get("path") or "")
                            m = _REPO_PREFIX_RE.match(p)
                            if m:
                                repo_votes[m.group(1)] += 1
                elif role == "toolResult":
                    cid = str(msg.get("toolCallId") or "")
                    if cid in calls_by_id:
                        name, args = calls_by_id.pop(cid)
                        obs = _extract_text(content).strip()
                        paired.append((name, args, obs, bool(msg.get("isError"))))

    if not paired or not first_user:
        return []
    repo_root = repo_votes.most_common(1)[0][0] if repo_votes else cwd

    # Linearize mapped turns and find fail -> (edit/write/bash) -> pass self-repair windows
    turns: list[tuple[str, str, str, bool]] = []  # (kind, raw_json, obs, failed)
    for name, args, obs, is_err in paired:
        mapped = _map_call(name, args, repo_root)
        if not mapped:
            continue
        obs_clean = _truncate_obs(_scrub(obs, repo_root))
        failed = is_err or bool(_FAIL_OBS_RE.search(obs))
        for j, act in enumerate(mapped):
            raw = json.dumps(act, ensure_ascii=False, separators=(",", ":"))
            try:
                _parse_action(raw)
            except ValueError:
                continue
            step_obs = "File edited." if j + 1 < len(mapped) else obs_clean
            step_fail = False if j + 1 < len(mapped) else failed
            turns.append((act["action"], raw, step_obs, step_fail))

    examples: list[dict[str, Any]] = []
    prompt_user = _truncate_obs(_scrub(first_user, repo_root), 4000)
    if _SECRET_RE.search(prompt_user) or _DENY_RE.search(prompt_user):
        stats["dropped_secret_or_deny"] += 1
        return []

    i = 0
    while i < len(turns):
        kind, _, _, failed = turns[i]
        if not failed:
            i += 1
            continue
        # Look ahead up to 8 turns for a recovery edit/write/exec followed by a passing verification
        end = min(len(turns), i + 9)
        fix_idx = None
        pass_idx = None
        for j in range(i + 1, end):
            jk, _, jobs, jfail = turns[j]
            if jk in ("edit", "write") and not jfail and fix_idx is None:
                fix_idx = j
            elif fix_idx is not None and jk == "exec" and not jfail and not _FAIL_OBS_RE.search(jobs) and _PASS_OBS_RE.search(jobs):
                pass_idx = j
                break
        if fix_idx is not None and pass_idx is not None:
            win_start = max(0, i - 2)
            window = turns[win_start : pass_idx + 1]
            # Emit supervised examples on the repair action(s) after the failure
            for target_pos in range(i - win_start + 1, len(window)):
                msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_user}]
                for wk, wraw, wobs, _ in window[:target_pos]:
                    msgs.append({"role": "assistant", "content": wraw})
                    msgs.append({"role": "user", "content": wobs})
                target_raw = window[target_pos][1]
                blob = json.dumps(msgs) + target_raw
                if _SECRET_RE.search(blob) or _DENY_RE.search(blob):
                    stats["dropped_secret_or_deny"] += 1
                    continue
                if len(blob) > MAX_CONTEXT_CHARS:
                    stats["dropped_context_len"] += 1
                    continue
                examples.append({
                    "task_id": f"pi-{path.stem[-12:]}-w{i}-t{target_pos}",
                    "messages": msgs,
                    "target": target_raw,
                    "provenance": {"source": "LOCAL_PI_SESSIONS", "session_dir": path.parent.name, "repair_window": [i, fix_idx, pass_idx]},
                })
                stats["emitted"] += 1
            i = pass_idx + 1
        else:
            i += 1
    return examples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", type=Path, default=Path("/home/kosal/.pi/agent/sessions"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exclude-dirs", nargs="*", default=["--home-kosal-mopd--"])
    args = ap.parse_args()

    stats: Counter[str] = Counter()
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    excluded = set(args.exclude_dirs)

    for sub in sorted(args.sessions_root.iterdir()):
        if not sub.is_dir() or sub.name in excluded:
            continue
        for jf in sorted(sub.glob("*.jsonl")):
            stats["sessions_scanned"] += 1
            for ex in _mine_session(jf, stats):
                key = hashlib.sha256((json.dumps(ex["messages"][-2:], sort_keys=True) + ex["target"]).encode()).hexdigest()
                if key in seen:
                    stats["deduped"] += 1
                    continue
                seen.add(key)
                rows.append(ex)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    args.output.write_bytes(payload)
    summary = {
        "source": "LOCAL_PI_SESSIONS",
        "excluded_dirs": sorted(excluded),
        "counts": {"exported_examples": len(rows), **dict(stats)},
        "audit": {"exported_sha256": hashlib.sha256(payload).hexdigest()},
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
