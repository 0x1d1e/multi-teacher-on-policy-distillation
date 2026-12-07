"""Enforced promotion gate: sealed v2 test + 8 external SWE/coding/tool benchmarks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from mopd.experiments import _adapter_identity

PINNED_LFM3_REV = "f382538cba9c99c6706a608e91c567c7b530b751"

REQUIRED_EXTERNAL_SUITES: tuple[str, ...] = (
    "deepswe",
    "swe-bench-verified",
    "terminal-bench",
    "livecodebench",
    "bigcodebench",
    "humanbench",
    "bfcl",
    "repobench",
)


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


def evaluate_promotion_gate(
    candidate_scores: dict[str, Any],
    *,
    baseline_scores: dict[str, Any] | None = None,
    min_scores: dict[str, float] | None = None,
    max_regression: float = 0.0,
    required_suites: tuple[str, ...] = REQUIRED_EXTERNAL_SUITES,
) -> dict[str, Any]:
    """Enforce non-regression and completeness across all required external benchmarks."""
    reasons: list[str] = []
    suite_verdicts: dict[str, dict[str, Any]] = {}
    baseline = baseline_scores or {}
    floors = min_scores or {}

    for suite in required_suites:
        entry = candidate_scores.get(suite)
        if not isinstance(entry, dict) or "score" not in entry or entry["score"] is None:
            reasons.append(f"missing_required_suite:{suite}")
            suite_verdicts[suite] = {"status": "FAIL", "reason": "missing"}
            continue
        score = float(entry["score"])
        verdict: dict[str, Any] = {"status": "PASS", "score": score}
        if suite in floors and score < float(floors[suite]):
            verdict["status"] = "FAIL"
            verdict["reason"] = f"below_floor:{score:.4f}<{float(floors[suite]):.4f}"
            reasons.append(f"{suite}:{verdict['reason']}")
        base_entry = baseline.get(suite)
        if isinstance(base_entry, dict) and base_entry.get("score") is not None:
            base_score = float(base_entry["score"])
            delta = score - base_score
            verdict["baseline_score"] = base_score
            verdict["delta"] = round(delta, 6)
            if delta < -abs(max_regression):
                verdict["status"] = "FAIL"
                verdict["reason"] = f"regression:{delta:.4f}<-{abs(max_regression):.4f}"
                reasons.append(f"{suite}:{verdict['reason']}")
        suite_verdicts[suite] = verdict

    return {
        "promoted": len(reasons) == 0,
        "required_suites": list(required_suites),
        "suites": suite_verdicts,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="candidate PEFT adapter directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory for gate runs")
    parser.add_argument("--model-dir", type=Path, default=Path(f"/home/kosal/mopd/runs/models/snapshots/{PINNED_LFM3_REV}"))
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--results-json", type=Path, default=None, help="JSON mapping each required external suite to {score, ...}")
    parser.add_argument("--baseline-json", type=Path, default=None, help="optional baseline JSON for non-regression check")
    parser.add_argument("--max-regression", type=float, default=0.0, help="maximum tolerated score drop per suite (default: 0.0)")
    parser.add_argument("--skip-v2-test", action="store_true", help="skip running sealed v2 test commands (verify external JSON only)")
    parser.add_argument("--dry-run", action="store_true", help="print verified commands and required suites without executing")
    args = parser.parse_args(argv)

    identity = _adapter_identity(args.adapter)
    cmds = build_v2_test_commands(
        python_bin=sys.executable,
        model_dir=args.model_dir,
        adapter_dir=args.adapter,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    payload: dict[str, Any] = {
        "adapter": identity,
        "v2_test_commands": cmds,
        "required_external_suites": list(REQUIRED_EXTERNAL_SUITES),
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if not args.skip_v2_test:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for cmd in cmds:
            subprocess.run(cmd, check=True)

    if args.results_json is None:
        print(json.dumps({"promoted": False, "reasons": ["missing_results_json"], **payload}, indent=2, default=str))
        return 2

    cand = json.loads(args.results_json.read_text(encoding="utf-8"))
    base = json.loads(args.baseline_json.read_text(encoding="utf-8")) if args.baseline_json else None
    gate = evaluate_promotion_gate(cand, baseline_scores=base, max_regression=args.max_regression)
    report = {**payload, "gate": gate}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "promotion_gate_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0 if gate["promoted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
