"""Pre-turn strategy selection (StraTA) and rolling zero-variance filtering (GRESO)."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Sequence

STRATEGY_OPEN = "<strategy>"
STRATEGY_CLOSE = "</strategy>"
JUDGMENT_OPEN = "<judgment>"
JUDGMENT_CLOSE = "</judgment>"
DEFAULT_STRATEGY_MAX_TOKENS = 160

_STRATEGY_RE = re.compile(r"<strategy>(.*?)</strategy>", re.DOTALL)


def extract_strategy(text: str) -> str | None:
    """Return the first non-empty <strategy>...</strategy> block, or None."""
    match = _STRATEGY_RE.search(text)
    if match is None:
        return None
    body = match.group(1).strip()
    return body or None


def strip_strategy(text: str) -> str:
    """Remove all <strategy>...</strategy> blocks from text."""
    return _STRATEGY_RE.sub("", text).strip()


def strategy_prompt(
    messages: Sequence[dict[str, str]],
    *,
    max_tokens: int = DEFAULT_STRATEGY_MAX_TOKENS,
) -> list[dict[str, str]]:
    """Append a concise StraTA pre-turn strategy instruction to chat messages."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    out = [dict(m) for m in messages]
    out.append(
        {
            "role": "user",
            "content": (
                f"Before taking any action, write a concise tactical plan inside "
                f"{STRATEGY_OPEN}...{STRATEGY_CLOSE} in at most {max_tokens} tokens. "
                "State your hypothesis, exact files/commands to inspect, and how you will verify the fix."
            ),
        }
    )
    return out


def _trigram_vector(text: str) -> dict[str, float]:
    normalized = " ".join(text.lower().split())
    if not normalized:
        return {}
    counts: Counter[str] = Counter()
    words = normalized.split(" ")
    for word in words:
        counts[f"w:{word}"] += 1.0
    padded = f"  {normalized}  "
    for i in range(len(padded) - 2):
        counts[f"c:{padded[i:i + 3]}"] += 1.0
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 0.0:
        return {}
    return {k: v / norm for k, v in counts.items()}


def cosine_distance(
    a: Sequence[float] | dict[str, float],
    b: Sequence[float] | dict[str, float],
) -> float:
    """Cosine distance in [0, 2] for either dense float sequences or sparse unit-norm dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        if not a or not b:
            return 1.0
        small, large = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(v * large.get(k, 0.0) for k, v in small.items())
        return max(0.0, 1.0 - dot)
    if isinstance(a, dict) or isinstance(b, dict):
        raise TypeError("Cannot mix dense and sparse vectors in cosine_distance")
    if len(a) != len(b):
        raise ValueError("Dense vectors must have matching dimensions")
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 1.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True)) / (na * nb)
    return max(0.0, 1.0 - max(-1.0, min(1.0, dot)))


def farthest_point_select(
    candidates: Sequence[str],
    k: int,
    *,
    embeddings: Sequence[Sequence[float]] | None = None,
    seed_index: int = 0,
) -> list[int]:
    """Deterministic Farthest Point Sampling (FPS) returning k diverse candidate indices."""
    n = len(candidates)
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= len(candidates), got k={k}, n={n}")
    if not 0 <= seed_index < n:
        raise ValueError(f"seed_index out of range: {seed_index}")
    if embeddings is not None and len(embeddings) != n:
        raise ValueError("embeddings length must match candidates length")

    vecs = list(embeddings) if embeddings is not None else [_trigram_vector(c) for c in candidates]
    selected = [seed_index]
    min_dist = [cosine_distance(vecs[i], vecs[seed_index]) for i in range(n)]
    min_dist[seed_index] = -1.0

    while len(selected) < k:
        # Deterministic tie-break: pick lowest index with strictly maximal min-distance.
        best_idx = max(range(n), key=lambda i: (min_dist[i], -i))
        selected.append(best_idx)
        min_dist[best_idx] = -1.0
        for i in range(n):
            if min_dist[i] >= 0.0:
                d = cosine_distance(vecs[i], vecs[best_idx])
                if d < min_dist[i]:
                    min_dist[i] = d
    return selected


def top_delta_reward(outcomes: Sequence[float], *, top_delta: float = 0.5) -> float:
    """StraTA top-delta strategy reward: mean of top ceil(delta * M) rollout outcomes."""
    if not outcomes:
        raise ValueError("outcomes must be non-empty")
    if not (0.0 < top_delta <= 1.0):
        raise ValueError("top_delta must be in (0, 1]")
    if any(not math.isfinite(x) for x in outcomes):
        raise ValueError("outcomes must be finite")
    m = max(1, math.ceil(top_delta * len(outcomes)))
    top = sorted((float(x) for x in outcomes), reverse=True)[:m]
    return math.fsum(top) / m


def strategy_advantages(
    outcome_groups: Sequence[Sequence[float]],
    *,
    top_delta: float = 0.5,
) -> list[float]:
    """Unnormalized leave-one-out advantages over StraTA top-delta strategy rewards."""
    if not outcome_groups:
        raise ValueError("outcome_groups must be non-empty")
    rewards = [top_delta_reward(group, top_delta=top_delta) for group in outcome_groups]
    n = len(rewards)
    if n == 1 or all(r == rewards[0] for r in rewards):
        return [0.0] * n
    centered = [r - rewards[0] for r in rewards]
    total = math.fsum(centered)
    return [r - (total - r) / (n - 1) for r in centered]


def judgment_penalty(judgments: Sequence[bool], *, kappa: float = 0.1) -> float:
    """Optional step-level <judgment> penalty proportional to invalid steps."""
    if not math.isfinite(kappa) or kappa < 0.0:
        raise ValueError("kappa must be finite and non-negative")
    return kappa * sum(1 for ok in judgments if not ok)


class GresoStreakFilter:
    """Per-task rolling zero-variance streak filter (GRESO) to save sandbox rollouts."""

    def __init__(
        self,
        *,
        streak_threshold: int = 2,
        keep_prob: float = 0.15,
        seed: int = 0,
    ) -> None:
        if streak_threshold < 0:
            raise ValueError("streak_threshold must be non-negative")
        if not (0.0 <= keep_prob <= 1.0):
            raise ValueError("keep_prob must be in [0, 1]")
        self.streak_threshold = int(streak_threshold)
        self.keep_prob = float(keep_prob)
        self._rng = random.Random(seed)
        self._streaks: dict[str, int] = {}

    def streak(self, task_id: str) -> int:
        return self._streaks.get(task_id, 0)

    def record(self, task_id: str, *, zero_variance: bool) -> int:
        if zero_variance:
            self._streaks[task_id] = self._streaks.get(task_id, 0) + 1
        else:
            self._streaks[task_id] = 0
        return self._streaks[task_id]

    def should_skip(self, task_id: str) -> bool:
        if self.streak_threshold <= 0:
            return False
        if self._streaks.get(task_id, 0) < self.streak_threshold:
            return False
        return self._rng.random() >= self.keep_prob
