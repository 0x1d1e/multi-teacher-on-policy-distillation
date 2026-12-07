"""Promotion gate runner: sealed v2 test + external benchmark handoff verification."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mopd.experiments import _adapter_identity

PINNED_LFM3_REV = "f382538cba9c99c6706a608e91c567c7b530b751"


def build_v2_test_commands(
    *,
    python_bin: str,
    model_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    seed: int = 37,
) -> list[list[str]]:
    base = [
        "taskset", "-c", "0-11", python_bin, "-uB", "-m", "mopd.experiments", "evaluate",
        "--model", str(model_dir), "--revision", PINNED_LFM3_REV,
        "--device", "cuda", "--quantization", "4bit", "--local-files-only",
        "--adapter", str(adapter_dir), "--catalog", "v2", "--split", "test",
        "--seed", str(seed), "--temperature", "0",
    ]
    return [
        [*base, "--run-dir", str(out_dir / "v2-test-pass1"),
         "--policy", "pass@1", "--max-tokens", "1024", "--max-turns", "8", "--max-seconds", "45"],
        [*base, "--run-dir", str(out_dir / "v2-test-adaptive2"),
         "--policy", "adaptive", "--k", "2", "--max-tokens", "2048", "--max-turns", "16", "--max-seconds", "90"],
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="candidate PEFT adapter directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory for gate runs")
    parser.add_argument("--model-dir", type=Path, default=Path(f"/home/kosal/mopd/runs/models/snapshots/{PINNED_LFM3_REV}"))
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--dry-run", action="store_true", help="print verified commands without executing GPU evals")
    args = parser.parse_args(argv)

    identity = _adapter_identity(args.adapter)
    cmds = build_v2_test_commands(
        python_bin=sys.executable,
        model_dir=args.model_dir,
        adapter_dir=args.adapter,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    payload = {
        "adapter": identity,
        "v2_test_commands": cmds,
        "external_contracts": ["humaneval-plus", "livecodebench", "swe-verified", "deepswe", "terminal-bench"],
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cmd in cmds:
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
