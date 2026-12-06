"""Build and verify per-episode evidence for cached, same-tokenizer OPD."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from time import monotonic

from .training import OPD_RATIO_BOUNDS, ActionExample, CachedOPDAction, _validate_opd_logps


def validate_sampled_logps(rows, *, recorded: bool, required: bool) -> None:
    """Bind sampled scores to exact prompt and sampled IDs before prefix cuts or model load."""
    if required and not recorded:
        raise ValueError("--require-sampled-logps requires captured provenance in the rollout manifest")
    for row in rows:
        if recorded != ("sampled_logps" in row):
            raise ValueError(f"Missing or undeclared sampled log probabilities for {row['task_id']}")
        if not recorded:
            continue
        steps, captures = row["episode"]["steps"], row["sampled_logps"]
        if not isinstance(captures, list) or len(captures) != len(steps):
            raise ValueError(f"Sampled log probabilities do not align with turns in {row['task_id']}")
        for turn, (capture, step) in enumerate(zip(captures, steps, strict=True)):
            if (not isinstance(capture, dict) or type(capture.get("turn")) is not int or capture["turn"] != turn
                    or not isinstance(capture.get("logps"), list)):
                raise ValueError(f"Invalid sampled log probability binding for {row['task_id']} turn {turn}")
            for field in ("prompt_ids", "token_ids"):
                ids, captured_ids = step.get(field), capture.get(field)
                if (not isinstance(ids, list) or not isinstance(captured_ids, list) or ids != captured_ids
                        or any(type(token) is not int or token < 0 for token in ids)
                        or any(type(token) is not int for token in captured_ids)):
                    raise ValueError(f"Invalid sampled log probability binding for {row['task_id']} turn {turn}: {field}")
            _validate_opd_logps(capture["logps"], len(capture["token_ids"]))


@dataclass(frozen=True)
class PreparedAction:
    turn: int
    action: ActionExample
    sampled_logps: tuple[float, ...] | None


@dataclass(frozen=True)
class PreparedRollout:
    task_id: str
    domain: str
    recorded_turns: int
    recorded_tokens: int
    actions: tuple[PreparedAction, ...]

    def binding(self, update: int, source_row: int, behavior_source: str) -> dict:
        return {"update": update, "source_row": source_row, "task_id": self.task_id, "domain": self.domain,
                "teacher": self.domain, "teacher_routing": "domain", "recorded_turns": self.recorded_turns,
                "recorded_tokens": self.recorded_tokens, "behavior_source": behavior_source}


def _prepare_rollout(backend, row, prefix_tokens: int | None) -> PreparedRollout:
    actions = []
    recorded_tokens = 0
    steps = row["episode"]["steps"]
    captured = row.get("sampled_logps")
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
            logps = tuple(captured[turn]["logps"][:remaining]) if captured is not None else None
            actions.append(PreparedAction(turn, ActionExample(tuple(prompt_ids), tuple(kept)), logps))
        recorded_tokens += len(target_ids)
    return PreparedRollout(row["task_id"], row["domain"], len(steps), recorded_tokens, tuple(actions))


def _action_binding(turn: int, action: ActionExample) -> dict:
    return {"turn": turn, "prompt_ids": list(action.prompt_ids), "target_ids": list(action.target_ids)}


def _load_cache(path, schedule, behavior_source, fresh_scores):
    """Read the training artifact and bind it to the schedule and fresh scores."""
    digest = hashlib.sha256()
    episodes = []
    with path.open("rb") as stream:
        for update, (line, (source_row, rollout)) in enumerate(zip(stream, schedule, strict=True)):
            digest.update(line)
            row = json.loads(line)
            action_rows = row.pop("actions")
            if row != rollout.binding(update, source_row, behavior_source) or len(action_rows) != len(rollout.actions):
                raise ValueError(f"Cached OPD episode does not match update {update}")
            actions = []
            for scored, prepared in zip(action_rows, rollout.actions, strict=True):
                turn, action = prepared.turn, prepared.action
                behavior = tuple(scored.pop("behavior_logps"))
                target = tuple(scored.pop("target_logps"))
                rescored = tuple(scored.pop("rescored_behavior_logps"))
                if scored != _action_binding(turn, action):
                    raise ValueError(f"Cached OPD action does not match update {update}, turn {turn}")
                cached = CachedOPDAction(action, behavior, target, rescored)
                cached.validate_scores()
                fresh = fresh_scores[rollout.domain, action]
                expected_rescored = tuple(fresh.behavior_logps)
                if target != tuple(fresh.target_logps):
                    raise ValueError(
                        f"Cached OPD target log probabilities do not match fresh scores at update {update}, turn {turn}"
                    )
                if rescored != expected_rescored:
                    raise ValueError(
                        f"Cached OPD rescored behavior log probabilities do not match fresh scores "
                        f"at update {update}, turn {turn}"
                    )
                expected_behavior = prepared.sampled_logps if behavior_source == "sampled" else expected_rescored
                if behavior != expected_behavior:
                    raise ValueError(f"Cached OPD behavior denominator does not match source at update {update}, turn {turn}")
                actions.append(cached)
            episodes.append(tuple(actions))
    return episodes, digest.hexdigest()


def _rescore_comparison(episodes):
    lower, upper = map(math.log, OPD_RATIO_BOUNDS)
    count = outside = 0
    total_abs = maximum_abs = 0.0
    for episode in episodes:
        for sample in episode:
            for sampled, rescored in zip(sample.behavior_logps, sample.rescored_behavior_logps, strict=True):
                delta = rescored - sampled
                count += 1
                outside += delta < lower or delta > upper
                total_abs += abs(delta)
                maximum_abs = max(maximum_abs, abs(delta))
    return {"scope": "scheduled_tokens", "ratio": "rescored_over_sampled", "token_count": count,
            "mean_abs_logp_delta": total_abs / count if count else None,
            "max_abs_logp_delta": maximum_abs if count else None, "outside_clip_count": outside,
            "outside_clip_fraction": outside / count if count else None}


def prepare_cache(args, evidence, trainer, rows, *, shift, behavior_source):
    """Score every scheduled exact action before updates and reload its persisted scores."""
    rollouts = [_prepare_rollout(trainer.student, row, getattr(args, "prefix_tokens", None))
                for row in rows[:args.steps]]
    source_rows = (index % len(rollouts) for index in range(args.steps))
    schedule = [(source_row, rollouts[source_row]) for source_row in source_rows]

    started = monotonic()
    scored = {}
    chunks = 0
    for rollout in rollouts:
        for prepared in rollout.actions:
            key = (rollout.domain, prepared.action)
            if key not in scored:
                cached, action_chunks = trainer.score_cached_opd(prepared.action, rollout.domain, shift=shift)
                scored[key] = cached
                chunks += action_chunks
    scoring_seconds = monotonic() - started

    for update, (source_row, rollout) in enumerate(schedule):
        actions = []
        for prepared in rollout.actions:
            cached = scored[rollout.domain, prepared.action]
            behavior = prepared.sampled_logps if behavior_source == "sampled" else cached.behavior_logps
            actions.append({**_action_binding(prepared.turn, prepared.action), "behavior_logps": behavior,
                            "rescored_behavior_logps": cached.behavior_logps, "target_logps": cached.target_logps})
        evidence.append("cached_opd", {**rollout.binding(update, source_row, behavior_source), "actions": actions})
    episodes, digest = _load_cache(evidence.path / "cached_opd.jsonl", schedule, behavior_source, scored)
    passes = {"behavior": chunks, "teacher": chunks}
    if shift is not None:
        passes.update(anchor=chunks, precursor=chunks)
    stats = {
        "schema_version": 2,
        "path": "cached_opd.jsonl",
        "behavior_source": behavior_source,
        "rescore_comparison": _rescore_comparison(episodes) if behavior_source == "sampled" else None,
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
