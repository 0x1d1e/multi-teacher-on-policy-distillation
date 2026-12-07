"""Contamination screening for external and mined local trajectories."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def normalize_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    toks = normalize_tokens(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class ContaminationScreener:
    """Detect holdout task IDs or overlapping word n-grams in candidate training text."""

    def __init__(
        self,
        *,
        holdout_ids: Iterable[str] = (),
        holdout_texts: Iterable[str] = (),
        ngram_size: int = 13,
    ) -> None:
        self.ngram_size = int(ngram_size)
        self.holdout_ids = {s.strip().lower() for s in holdout_ids if s and s.strip()}
        self._ngrams: set[tuple[str, ...]] = set()
        for txt in holdout_texts:
            self._ngrams.update(word_ngrams(txt, self.ngram_size))

    @classmethod
    def from_local_holdouts(cls, *, ngram_size: int = 13) -> ContaminationScreener:
        from .data import load_split

        ids: list[str] = []
        texts: list[str] = []
        for catalog in ("v1", "v2"):
            for split in ("dev", "test"):
                for fx in load_split(split, catalog=catalog):
                    ids.append(fx.id)
                    texts.append(fx.prompt)
        return cls(holdout_ids=ids, holdout_texts=texts, ngram_size=ngram_size)

    def match_reason(self, text: str) -> str | None:
        lower = text.lower()
        for hid in self.holdout_ids:
            if len(hid) >= 8 and hid in lower:
                return f"holdout_id:{hid}"
        if self._ngrams and self._ngrams.intersection(word_ngrams(text, self.ngram_size)):
            return f"ngram_{self.ngram_size}_overlap"
        return None

    def is_contaminated(self, texts: Sequence[str]) -> str | None:
        for txt in texts:
            reason = self.match_reason(txt)
            if reason is not None:
                return reason
        return None
