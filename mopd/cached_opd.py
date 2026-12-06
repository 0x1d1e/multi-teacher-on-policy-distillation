"""Build and verify per-episode evidence for cached, same-tokenizer OPD."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from time import monotonic

from .training import ActionExample, CachedOPDAction


@dataclass(frozen=True)
class PreparedRollout:
    task_id: str
    domain: str
    recorded_turns: int
    recorded_tokens: int
    actions: tuple[tuple[int, ActionExample], ...]

    def binding(self, update: int, source_row: int) -> dict:
        return {"update": update, "source_row": source_row, "task_id": self.task_id, "domain": self.domain,
                "teacher": self.domain, "teacher_routing": "domain", "recorded_turns": self.recorded_turns,
                "recorded_tokens": self.recorded_tokens}


def _prepare_rollout(backend, row, prefix_tokens: int | None) -> PreparedRollout:
    actions = []
    recorded_tokens = 0
    steps = row["episode"]["steps"]
    for turn, step in enumerate(steps):
        prompt_ids, target_ids = step["prompt_ids"], step["token_ids"]
        for ids in (prompt_ids, target_ids):
            if not isinstance(ids, list) or any(type(id_) is not int or not 0 <= id_ < backend.vocab_size for id_ in ids):
                raise ValueError(f"Invalid exact token IDs in {row['task_id']} turn {turn}")
        if not prompt_ids or backend.prompt_ids(step["messages"]) != prompt_ids:
            raise ValueError(f"Frozen prompt token IDs differ from the current template for {row['task_id']} turn {turn}")
        remaining = None if prefix_tokens is None else max(prefix_tokens - recorded_tokens, 0)
        kept = target_ids[:remaining]
        if kept:
            actions.append((turn, ActionExample(tuple(prompt_ids), tuple(kept))))
        recorded_tokens += len(target_ids)
    return PreparedRollout(row["task_id"], row["domain"], len(steps), recorded_tokens, tuple(actions))


def _action_binding(turn: int, action: ActionExample) -> dict:
    return {"turn": turn, "prompt_ids": list(action.prompt_ids), "target_ids": list(action.target_ids)}


def _load_cache(path, schedule):
    """Read the exact artifact consumed by training and bind each action to the schedule."""
    digest = hashlib.sha256()
    episodes = []
    with path.open("rb") as stream:
        for update, (line, (source_row, rollout)) in enumerate(zip(stream, schedule, strict=True)):
            digest.update(line)
            row = json.loads(line)
            action_rows = row.pop("actions")
            if row != rollout.binding(update, source_row) or len(action_rows) != len(rollout.actions):
                raise ValueError(f"Cached OPD episode does not match update {update}")
            actions = []
            for scored, (turn, action) in zip(action_rows, rollout.actions, strict=True):
                behavior = tuple(scored.pop("behavior_logps"))
                target = tuple(scored.pop("target_logps"))
                if scored != _action_binding(turn, action):
                    raise ValueError(f"Cached OPD action does not match update {update}, turn {turn}")
                cached = CachedOPDAction(action, behavior, target)
                cached.validate_scores()
                actions.append(cached)
            episodes.append(tuple(actions))
    return episodes, digest.hexdigest()


def prepare_cache(args, evidence, trainer, rows, *, shift):
    """Score every scheduled exact action before updates and reload its persisted scores."""
    rollouts = [_prepare_rollout(trainer.student, row, getattr(args, "prefix_tokens", None))
                for row in rows[:args.steps]]
    source_rows = (index % len(rollouts) for index in range(args.steps))
    schedule = [(source_row, rollouts[source_row]) for source_row in source_rows]

    started = monotonic()
    scored = {}
    chunks = 0
    for rollout in rollouts:
        for _, action in rollout.actions:
            key = (rollout.domain, action)
            if key not in scored:
                cached, action_chunks = trainer.score_cached_opd(action, rollout.domain, shift=shift)
                scored[key] = cached
                chunks += action_chunks
    scoring_seconds = monotonic() - started

    for update, (source_row, rollout) in enumerate(schedule):
        actions = []
        for turn, action in rollout.actions:
            cached = scored[rollout.domain, action]
            actions.append({**_action_binding(turn, action), "behavior_logps": cached.behavior_logps,
                            "target_logps": cached.target_logps})
        evidence.append("cached_opd", {**rollout.binding(update, source_row), "actions": actions})
    episodes, digest = _load_cache(evidence.path / "cached_opd.jsonl", schedule)
    passes = {"behavior": chunks, "teacher": chunks}
    if shift is not None:
        passes.update(anchor=chunks, precursor=chunks)
    stats = {
        "schema_version": 1,
        "path": "cached_opd.jsonl",
        "sha256": digest,
        "train_spec_sha256": evidence.manifest["train_spec_sha256"],
        "scheduled_rollouts": len(episodes),
        "distinct_source_rollouts": len(rollouts),
        "empty_rollouts": sum(not episode for episode in episodes),
        "distinct_actions": len(scored),
        "scored_tokens": sum(len(action.target_ids) for _, action in scored),
        "scheduled_tokens": sum(len(sample.action.target_ids) for episode in episodes for sample in episode),
        "score_passes": sum(passes.values()),
        "score_passes_by_policy": passes,
        "scoring_seconds": scoring_seconds,
    }
    evidence.update(cached_opd_cache=stats)
    return episodes, stats
