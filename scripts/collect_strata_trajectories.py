"""Collect execution-verified Qwen4-35B-A3B trajectories via StrataBackend."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from mopd.agent import run_episode
from mopd.data import grade_candidate, load_split
from mopd.strata_backend import StrataBackend


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-script", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--catalog", default="v2", choices=("v1", "v2"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=240)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    fixtures = load_split(args.split, catalog=args.catalog)[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    refs_path = args.out_dir / "references.jsonl"
    all_path = args.out_dir / "episodes.jsonl"

    verified = []
    passed_pub = 0
    passed_priv = 0
    started = monotonic()

    with StrataBackend(args.server_script, args.config, request_timeout=args.max_seconds) as backend:
        with open(refs_path, "w") as rf, open(all_path, "w") as af:
            for idx, fixture in enumerate(fixtures):
                task = fixture.to_task()
                ep = run_episode(
                    backend,
                    task,
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                    max_turns=args.max_turns,
                    max_seconds=args.max_seconds,
                    temperature=args.temperature,
                )
                pub = bool(ep.public_passed)
                priv = False
                if ep.submitted and pub:
                    priv = bool(grade_candidate(
                        fixture,
                        ep.candidate_files,
                        max_seconds=30.0,
                        executable_files=ep.candidate_executable_files,
                    ))
                if pub:
                    passed_pub += 1
                if priv:
                    passed_priv += 1
                steps_out = [
                    {
                        "action": s.action,
                        "action_failed": s.action_failed,
                        "messages": s.messages,
                        "observation": s.observation,
                        "raw_response": s.raw_response,
                    }
                    for s in ep.steps
                ]
                row = {
                    "task_id": task.id,
                    "domain": task.domain,
                    "family": getattr(fixture, "family", task.id.rsplit("-", 1)[0]),
                    "public_passed": pub,
                    "private_passed": priv,
                    "termination": ep.termination,
                    "episode": {"steps": steps_out, "submitted": ep.submitted, "termination": ep.termination},
                }
                af.write(json.dumps(row, sort_keys=True) + "\n")
                af.flush()
                if priv:
                    rf.write(json.dumps(row, sort_keys=True) + "\n")
                    rf.flush()
                    verified.append(task.id)
                if (idx + 1) % 20 == 0 or idx + 1 == len(fixtures):
                    print(
                        f"[{idx+1}/{len(fixtures)}] pub={passed_pub} priv={passed_priv} elapsed={monotonic()-started:.1f}s",
                        flush=True,
                    )

    manifest = {
        "schema_version": 1,
        "stage": "references",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((Path(__file__).resolve().parent.parent / "mopd").glob("*.py"))},
        "status": "complete",
        "arguments": {
            "catalog": args.catalog,
            "split": args.split,
            "limit": len(fixtures),
            "seed": args.seed,
            "teacher": "qwen4-35b-a3b-strata-q4-lite",
        },
        "summary": {"verified": passed_priv, "public_passed": passed_pub, "seconds": monotonic() - started},
        "task_ids": verified,
        "tasks": [
            {"id": f.id, "domain": f.domain, "family": getattr(f, "family", f.id.rsplit("-", 1)[0]), "split": args.split}
            for f in fixtures
            if f.id in set(verified)
        ],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    print(f"DONE: {passed_priv}/{len(fixtures)} private-verified Qwen4 trajectories in {monotonic()-started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
