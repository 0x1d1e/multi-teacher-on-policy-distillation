"""Offline benchmark statistics over already graded candidates."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class CandidateUsage:
    turns: int
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    peak_vram_bytes: int | None = None

    def __post_init__(self) -> None:
        counts = [self.turns, self.prompt_tokens, self.completion_tokens]
        if self.peak_vram_bytes is not None:
            counts.append(self.peak_vram_bytes)
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("turns, token counts and peak VRAM must be nonnegative integers")
        if self.turns < 1 or not math.isfinite(self.wall_seconds) or self.wall_seconds < 0:
            raise ValueError("usage requires at least one turn and finite nonnegative wall time")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimate pass@k from n unselected samples, c of which passed."""
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("pass@k requires 1 <= k <= n and 0 <= c <= n")
    total = math.comb(n, k)
    return (total - math.comb(n - c, k)) / total


def task_pass_at_k(grades: Mapping[str, Sequence[bool]], k: int) -> dict[str, float]:
    if not grades:
        raise ValueError("at least one graded task is required")
    estimates = {}
    for task_id, outcomes in grades.items():
        if any(type(outcome) is not bool for outcome in outcomes):
            raise ValueError(f"task {task_id!r} requires boolean grades")
        estimates[task_id] = pass_at_k(len(outcomes), sum(outcomes), k)
    return estimates


def selected_task_pass(
    grades: Mapping[str, Sequence[bool]], selections: Mapping[str, int]
) -> dict[str, float]:
    if not grades or grades.keys() != selections.keys():
        raise ValueError("selected candidates must cover exactly the graded task IDs")
    scores = {}
    for task_id, outcomes in grades.items():
        index = selections[task_id]
        if type(index) is not int or not 0 <= index < len(outcomes):
            raise ValueError(f"invalid selected candidate for {task_id!r}")
        if type(outcomes[index]) is not bool:
            raise ValueError(f"task {task_id!r} requires a boolean selected grade")
        scores[task_id] = float(outcomes[index])
    return scores


def _quantile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    below = math.floor(position)
    above = math.ceil(position)
    return sorted_values[below] + (position - below) * (sorted_values[above] - sorted_values[below])


def paired_task_delta(
    baseline: Mapping[str, float], comparison: Mapping[str, float], *,
    resamples: int = 10_000, seed: int = 0, confidence: float = 0.95,
) -> dict[str, float | int]:
    """Percentile bootstrap of comparison minus baseline, resampling paired tasks."""
    if not baseline or baseline.keys() != comparison.keys():
        raise ValueError("paired comparison requires identical, nonempty task ID sets")
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("bootstrap requires a positive resample count and 0 < confidence < 1")
    deltas = [comparison[task_id] - baseline[task_id] for task_id in sorted(baseline)]
    if not all(map(math.isfinite, deltas)):
        raise ValueError("paired differences must be finite")
    rng = random.Random(seed)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(resamples))
    tail = (1 - confidence) / 2
    return {
        "delta": fmean(deltas),
        "low": _quantile(samples, tail),
        "high": _quantile(samples, 1 - tail),
        "confidence": confidence,
        "task_count": len(deltas),
        "resamples": resamples,
        "seed": seed,
    }


def summarize_usage(usages: Sequence[CandidateUsage]) -> dict[str, float | int | None]:
    if not usages:
        raise ValueError("at least one candidate is required for usage statistics")
    peaks = [usage.peak_vram_bytes for usage in usages if usage.peak_vram_bytes is not None]
    return {
        "candidate_count": len(usages),
        "mean_turns": fmean(u.turns for u in usages),
        "mean_prompt_tokens": fmean(u.prompt_tokens for u in usages),
        "mean_completion_tokens": fmean(u.completion_tokens for u in usages),
        "mean_wall_seconds": fmean(u.wall_seconds for u in usages),
        "total_wall_seconds": sum(u.wall_seconds for u in usages),
        "peak_vram_bytes": max(peaks, default=None),
        "vram_measured_candidates": len(peaks),
    }
