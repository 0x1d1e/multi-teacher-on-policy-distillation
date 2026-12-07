"""Score and train the Stage 2 uniform-versus-CAST credit ablation on fixed rollouts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import torch

from mopd.agent import _unique_fields, render_prompt
from mopd.cast import (
    ARMS,
    CREDIT_TOKENS,
    DELTA_FLOOR,
    ENTROPY_FLOOR,
    SINGLETON_DELTA,
    credit_advantages,
    credit_step,
    project_teacher_logps,
    score_action,
    validate_logps,
    visible_byte_boundaries,
)
from mopd.data import load_split
from mopd.experiments import (
    Evidence,
    _adapter_identity,
    _completed_run,
    _json,
    _load_model,
    _positive_float,
    _positive_int,
    _sha256,
)
from mopd.model import ModelBackend
from mopd.training import (
    OPD_MAX_LOG_RATIO,
    OPD_RATIO_BOUNDS,
    ActionExample,
    ActionTrainer,
)

STUDENT_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
TEACHER_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SCORES = "teacher_scores"
BEHAVIOR = "behavior_scores"
PROTOCOL = {
    "version": 2,
    "alignment": "shared_utf8_byte_boundaries",
    "added_token_policy": "require_visible_nonspecial_byte_round_trip",
    "terminal_student_eos": "drop",
    "teacher_projection": "uniform_within_span",
    "credit_chunk_tokens": CREDIT_TOKENS,
    "cast_entropy_floor": ENTROPY_FLOOR,
    "cast_mean_delta_floor": DELTA_FLOOR,
    "cast_singleton_delta": SINGLETON_DELTA,
    "behavior_temperature": 1,
    "behavior_scoring": "teacher_forced_full_softmax_rescore_of_unmasked_rollout_policy",
    "quantization": "nf4_bf16",
    "enable_thinking": False,
    "anchor_coefficient": 0,
    "ratio_bounds": list(OPD_RATIO_BOUNDS),
    "max_log_ratio": OPD_MAX_LOG_RATIO,
    "normalization": "aligned_student_tokens_per_update",
    "update_schedule": "one_pass_in_rollout_order_one_update_per_nonempty_rollout",
}


class TokenizerPolicy(SimpleNamespace):
    """Render native chat prefixes without loading the corresponding model weights."""

    native_tools = False
    enable_thinking = False
    prompt_ids = ModelBackend.prompt_ids


def _snapshot(path, revision):
    path = path.resolve(strict=True)
    if not path.is_dir() or path.name != revision or path.parent.name != "snapshots":
        raise ValueError(f"Expected a local snapshot directory snapshots/{revision}")
    return {"id": str(path), "revision": revision, "local_files_only": True}


def _tokenizer_policy(source, model_type, *, student=False):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    path = Path(source["id"])
    try:
        config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        found_type = config.model_type
        vocab_size = config.get_text_config().vocab_size
        generation = (
            GenerationConfig.from_pretrained(str(path), local_files_only=True)
            if student
            else GenerationConfig.from_model_config(config)
        )
        eos = generation.eos_token_id
    except (KeyError, ValueError, OSError):
        if student:
            raise
        cfg_file = path / "config.json" if (path / "config.json").exists() else path.parent / "config.json"
        raw_cfg = json.loads(cfg_file.read_text())
        found_type = raw_cfg.get("model_type")
        vocab_size = (raw_cfg.get("text_config") or raw_cfg).get("vocab_size")
        gen_file = path / "generation_config.json" if (path / "generation_config.json").exists() else path.parent / "generation_config.json"
        eos = json.loads(gen_file.read_text()).get("eos_token_id") if gen_file.exists() else None
    if found_type != model_type:
        raise ValueError(f"Expected {model_type} at {path}, got {found_type}")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    eos_ids = {tokenizer.get_added_vocab().get("<|im_end|>"), tokenizer.eos_token_id}
    eos_ids.update(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)
    return TokenizerPolicy(tokenizer=tokenizer, vocab_size=int(vocab_size), eos_ids=eos_ids)


def _read_trace(path):
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            rows.append(json.loads(line, object_pairs_hook=_unique_fields))
    return rows, digest.hexdigest()


def _rollouts(args, source, adapter):
    path, manifest, manifest_digest = _completed_run(args.trajectories, stages=("evaluate",))
    options = manifest["arguments"]
    temperature = options["temperature"]
    if (options["split"] != "train" or options.get("catalog") != "v2" or options["policy"] != "pass@1"
            or type(temperature) not in (int, float) or temperature != 1
            or options.get("native_tools") is not False or options.get("constrain_actions") is not False
            or manifest.get("native_tools") or manifest.get("constrain_actions")
            or options.get("route") or manifest.get("routes") or options.get("k") is not None
            or options["enable_thinking"] is not False or options["quantization"] != "4bit"):
        raise ValueError("Expected single-adapter, unmasked v2 train pass@1 rollouts at temperature 1 with 4bit and thinking disabled")
    rollout_model = manifest["model"]
    if any(rollout_model[key] != source[key] for key in ("id", "revision")):
        raise ValueError("Rollout LFM3 model and revision must match the pinned snapshot")
    if not manifest.get("adapter") or manifest["adapter"]["sha256"] != adapter["sha256"]:
        raise ValueError("Adapter config and weights SHA-256 must match the rollout starting adapter")
    rows, trace_digest = _read_trace(path / "candidates.jsonl")
    task_ids = [row["task_id"] for row in rows]
    if not rows or len(rows) != options["limit"] or task_ids != manifest["task_ids"] or len(set(task_ids)) != len(rows):
        raise ValueError("Expected one candidate per task in the rollout manifest's order")
    seed = options["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid rollout seed")
    return rows, seed, {"manifest_sha256": manifest_digest, "trace_sha256": trace_digest}


def _valid_ids(ids, vocab_size):
    return isinstance(ids, list) and all(type(token) is int and 0 <= token < vocab_size for token in ids)


def _alignment(student, teacher, messages, sampled_ids, text):
    target_ids = sampled_ids[:-1] if sampled_ids and sampled_ids[-1] in student.eos_ids else sampled_ids
    if not target_ids:
        return {"exclusion": "empty_student_action"}
    if student.eos_ids.intersection(target_ids):
        return {"exclusion": "internal_student_eos"}
    try:
        student_bytes, student_boundaries = visible_byte_boundaries(student.tokenizer, target_ids)
    except ValueError as error:
        return {"exclusion": f"student_bytes: {error}"}
    student_text = student.tokenizer.decode(target_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not student_bytes or student_bytes != text.encode("utf-8") or student_text != text:
        return {"exclusion": "student_action_bytes_differ_from_decoded_text"}

    teacher_ids = teacher.tokenizer.encode(text, add_special_tokens=False)
    if not _valid_ids(teacher_ids, teacher.vocab_size):
        raise ValueError("Teacher tokenizer emitted out-of-vocabulary action IDs")
    if teacher.eos_ids.intersection(teacher_ids):
        return {"exclusion": "teacher_eos"}
    try:
        teacher_bytes, teacher_boundaries = visible_byte_boundaries(teacher.tokenizer, teacher_ids)
    except ValueError as error:
        return {"exclusion": f"teacher_bytes: {error}"}
    teacher_text = teacher.tokenizer.decode(teacher_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if teacher_bytes != student_bytes or teacher_text != text:
        return {"exclusion": "teacher_retokenization_changed_action_bytes"}
    teacher_prompt = teacher.prompt_ids(messages)
    if not teacher_prompt or not _valid_ids(teacher_prompt, teacher.vocab_size):
        raise ValueError("Teacher chat template emitted invalid prompt IDs")
    shared = sorted(student_boundaries.keys() & teacher_boundaries.keys())
    spans = [[offset, student_boundaries[offset], teacher_boundaries[offset]] for offset in shared]
    if (not spans or spans[-1] != [len(student_bytes), len(target_ids), len(teacher_ids)]
            or any(not all(left < right for left, right in zip(previous, current, strict=True))
                   for previous, current in pairwise([[0, 0, 0], *spans]))):
        raise ValueError("Invalid shared UTF-8 boundaries for a byte-identical action")
    return {"student_target_ids": target_ids, "teacher_prompt_ids": teacher_prompt,
            "teacher_target_ids": teacher_ids, "shared_spans": spans}


def _prepare_rows(rows, student, teacher):
    fixtures = {fixture.id: fixture for fixture in load_split("train", catalog="v2")}
    episodes = []
    for source_row, row in enumerate(rows):
        task_id = row["task_id"]
        fixture = fixtures.get(task_id)
        episode = row["episode"]
        if (fixture is None or fixture.domain != row["domain"] or episode["task_id"] != task_id
                or row["policy"] != "pass@1" or type(row["candidate"]) is not int or row["candidate"] != 0
                or row["action_turns"] != len(episode["steps"]) or row.get("error") is not None):
            raise ValueError(f"Rollout row {source_row} is not an exact candidate-0 v2 train trajectory")
        task = fixture.to_task()
        history, actions = [], []
        for turn, step in enumerate(episode["steps"]):
            prompt_ids, token_ids, text = step["prompt_ids"], step["token_ids"], step["raw_response"]
            messages = render_prompt(task, history)
            context = f"{task_id}, turn {turn}"
            if (messages != step["messages"] or not prompt_ids or not _valid_ids(prompt_ids, student.vocab_size)
                    or student.prompt_ids(messages) != prompt_ids):
                raise ValueError(f"Frozen prompt messages or IDs differ for {context}")
            if not _valid_ids(token_ids, student.vocab_size) or student.tokenizer.decode(
                token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            ) != text:
                raise ValueError(f"Frozen sampled token IDs or decoded response differ for {context}")
            actions.append({"turn": turn, "prompt_ids": prompt_ids, "token_ids": token_ids,
                            "terminal_eos_dropped": bool(token_ids and token_ids[-1] in student.eos_ids),
                            **_alignment(student, teacher, messages, token_ids, text)})
            history.append((text, step["observation"]))
        episodes.append({"source_row": source_row, "task_id": task_id, "domain": fixture.domain, "actions": actions})
    return episodes


def _counts(episodes):
    actions = [action for row in episodes for action in row["actions"]]
    aligned = [action for action in actions if "exclusion" not in action]
    return {
        "rollouts": len(episodes),
        "recorded_actions": len(actions),
        "recorded_tokens": sum(len(action["token_ids"]) for action in actions),
        "excluded_actions_by_reason": dict(Counter(action["exclusion"] for action in actions if "exclusion" in action)),
        "excluded_student_tokens_after_eos": sum(
            len(action["token_ids"]) - action["terminal_eos_dropped"] for action in actions if "exclusion" in action
        ),
        "terminal_student_eos_dropped": sum(action["terminal_eos_dropped"] for action in actions),
        "aligned_actions": len(aligned),
        "aligned_student_tokens": sum(len(action["student_target_ids"]) for action in aligned),
        "aligned_prompt_tokens": sum(len(action["prompt_ids"]) for action in aligned),
        "scored_teacher_tokens": sum(len(action["teacher_target_ids"]) for action in aligned),
        "aligned_spans": sum(len(action["shared_spans"]) for action in aligned),
        "aligned_bytes": sum(action["shared_spans"][-1][0] for action in aligned),
        "empty_rollouts": sum(not _accepted(row) for row in episodes),
    }


def _accepted(row):
    return [action for action in row["actions"] if "exclusion" not in action]


def _artifact(evidence, name):
    path = evidence.path / f"{name}.jsonl"
    return {"path": path.name, "sha256": _sha256(path)}


def _verify_adapter(adapter):
    if _adapter_identity(adapter["path"])["sha256"] != adapter["sha256"]:
        raise ValueError("Starting adapter changed during the ablation")


def _load_resume_cache(path: Path | None) -> dict[tuple, list[list[float]]]:
    if path is None:
        return {}
    cache: dict[tuple, list[list[float]]] = {}
    for line in path.resolve(strict=True).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        acc = _accepted(row)
        if any("teacher_logps" not in a for a in acc):
            continue
        key = (
            row.get("source_row"),
            row.get("task_id"),
            tuple((tuple(a["teacher_prompt_ids"]), tuple(a["teacher_target_ids"])) for a in acc),
        )
        logps_list = [a["teacher_logps"] for a in acc]
        for a, lp in zip(acc, logps_list, strict=True):
            validate_logps(lp, len(a["teacher_target_ids"]))
        cache[key] = logps_list
    return cache


def _score(args, evidence, options, source, adapter, episodes, counts):
    resume_cache = _load_resume_cache(getattr(args, "resume_from", None))
    remote_model = getattr(args, "remote_model", None)
    if remote_model is not None:
        from mopd.strata_backend import RemoteOpenAILogprobScorer

        resumed = 0
        with RemoteOpenAILogprobScorer(remote_model, models_json=getattr(args, "models_json", "~/.pi/agent/models.json")) as scorer:
            for row in episodes:
                acc = _accepted(row)
                key = (
                    row.get("source_row"),
                    row.get("task_id"),
                    tuple((tuple(a["teacher_prompt_ids"]), tuple(a["teacher_target_ids"])) for a in acc),
                )
                cached = resume_cache.get(key)
                if cached is not None:
                    for action, logps in zip(acc, cached, strict=True):
                        validate_logps(logps, len(action["teacher_target_ids"]))
                        action["teacher_logps"] = logps
                    resumed += 1
                else:
                    for action in acc:
                        logps = scorer.score_action(action["teacher_prompt_ids"], action["teacher_target_ids"])
                        validate_logps(logps, len(action["teacher_target_ids"]))
                        action["teacher_logps"] = logps
                evidence.append(SCORES, row)
        _verify_adapter(adapter)
        out = {"scores": _artifact(evidence, SCORES), "fit": counts, "scoring_backend": "remote_openai_echo"}
        if resumed:
            out["resumed_episodes"] = resumed
        return out
    strata_config = getattr(args, "strata_config", None)
    if strata_config is not None:
        from mopd.strata_backend import StrataLogprobScorer

        resumed = 0
        with StrataLogprobScorer(strata_config, short_read=getattr(args, "strata_short_read", 1024)) as scorer:
            for row in episodes:
                acc = _accepted(row)
                key = (
                    row.get("source_row"),
                    row.get("task_id"),
                    tuple((tuple(a["teacher_prompt_ids"]), tuple(a["teacher_target_ids"])) for a in acc),
                )
                cached = resume_cache.get(key)
                if cached is not None:
                    for action, logps in zip(acc, cached, strict=True):
                        validate_logps(logps, len(action["teacher_target_ids"]))
                        action["teacher_logps"] = logps
                    resumed += 1
                else:
                    for action in acc:
                        logps = scorer.score_action(action["teacher_prompt_ids"], action["teacher_target_ids"])
                        validate_logps(logps, len(action["teacher_target_ids"]))
                        action["teacher_logps"] = logps
                evidence.append(SCORES, row)
        _verify_adapter(adapter)
        out = {"scores": _artifact(evidence, SCORES), "fit": counts, "scoring_backend": "strata_logpos"}
        if resumed:
            out["resumed_episodes"] = resumed
        return out
    teacher = _load_model(options, source, evidence)
    for row in episodes:
        for action in _accepted(row):
            example = ActionExample(action["teacher_prompt_ids"], action["teacher_target_ids"])
            action["teacher_logps"], _ = score_action(teacher, example, args.chunk_tokens)
        evidence.append(SCORES, row)
    _verify_adapter(adapter)
    return {"scores": _artifact(evidence, SCORES), "fit": counts}


def _load_scores(args, binding, episodes, counts):
    path, manifest, digest = _completed_run(args.score_run, stages=("score",))
    if digest != args.score_manifest_sha256:
        raise ValueError("Score manifest SHA-256 does not match --score-manifest-sha256")
    if manifest["binding"] != binding or manifest["protocol"] != PROTOCOL or manifest["summary"]["fit"] != counts:
        raise ValueError("Score manifest does not match rollout, starting adapter, snapshots or alignment protocol")
    scores, score_digest = _read_trace(path / f"{SCORES}.jsonl")
    if manifest["summary"]["scores"] != {"path": f"{SCORES}.jsonl", "sha256": score_digest}:
        raise ValueError("Teacher score file SHA-256 differs from the score manifest")
    if len(scores) != len(episodes):
        raise ValueError("Teacher score rows differ from the incoming rollout rows")
    for scored, expected in zip(scores, episodes, strict=True):
        comparable_actions = []
        for action in scored["actions"]:
            if "exclusion" in action:
                comparable_actions.append(action)
                continue
            comparable = action.copy()
            logps = comparable.pop("teacher_logps")
            validate_logps(logps, len(action["teacher_target_ids"]))
            comparable_actions.append(comparable)
        if _json({**scored, "actions": comparable_actions}) != _json(expected):
            raise ValueError(f"Teacher score row {expected['source_row']} differs in exact tokens, spans or exclusions")
    return scores, {"path": str(path), "manifest_sha256": digest, "scores_sha256": score_digest}


def _student_example(action):
    return ActionExample(action["prompt_ids"], action["student_target_ids"])


def _behavior_scores(args, evidence, student, episodes):
    # Teacher-forced BF16 forwards can differ numerically from cached generation.
    behavior = []
    for row in episodes:
        action_scores = []
        for action in _accepted(row):
            logps, entropy = score_action(student, _student_example(action), args.chunk_tokens, with_entropy=True)
            action_scores.append({"turn": action["turn"], "logps": logps, "entropy": entropy})
        evidence.append(BEHAVIOR, {"source_row": row["source_row"], "task_id": row["task_id"], "actions": action_scores})
        behavior.append(action_scores)
    return behavior


def _passed_task_ids(trajectories_dir: Path) -> set[str]:
    results_path = trajectories_dir / "results.jsonl"
    if not results_path.is_file():
        raise ValueError(f"Expected {results_path} for --reward-gate pass_only")
    passed: set[str] = set()
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("private_passed"):
            passed.add(str(r["task_id"]))
    return passed


def _fit_arm(args, evidence, options, source, adapter, tokenizer, arm, episodes, behavior):
    _verify_adapter(adapter)
    student = _load_model(options, source, evidence, adapter=adapter, trainable=True)
    _verify_adapter(adapter)
    if student.vocab_size != tokenizer.vocab_size or set(student.eos_ids) != tokenizer.eos_ids:
        raise ValueError("Loaded LFM3 vocabulary or EOS IDs differ from the validated snapshot metadata")
    if behavior is None:
        behavior = _behavior_scores(args, evidence, student, episodes)
    reward_gate = getattr(args, "reward_gate", "none")
    passed_ids = _passed_task_ids(args.trajectories) if reward_gate == "pass_only" else None
    anchor_coef = float(getattr(args, "anchor_coefficient", 0.0))
    target_kl = getattr(args, "target_kl", None)
    trainer = ActionTrainer(student, learning_rate=args.learning_rate, chunk_tokens=args.chunk_tokens)
    exposure = {"optimizer_steps": 0, "target_tokens": 0, "prompt_tokens": 0}
    for row, frozen in zip(episodes, behavior, strict=True):
        accepted = _accepted(row)
        gated_out = passed_ids is not None and str(row["task_id"]) not in passed_ids
        should_step = bool(accepted) and not gated_out
        update = {"credit": arm, "source_row": row["source_row"], "task_id": row["task_id"],
                  "optimizer_step": should_step, "gated_out": gated_out}
        if should_step:
            actions = [_student_example(action) for action in accepted]
            advantages = [
                credit_advantages(project_teacher_logps(action["teacher_logps"], action["shared_spans"]),
                                  score["logps"], score["entropy"], arm)
                for action, score in zip(accepted, frozen, strict=True)
            ]
            kl_info: dict[str, float] = {}
            metrics = credit_step(
                trainer,
                actions,
                [score["logps"] for score in frozen],
                advantages,
                anchor_coefficient=anchor_coef,
                kl_out=kl_info,
            )
            mean_kl = kl_info.get("mean_kl", 0.0)
            update["anchor_coefficient"] = anchor_coef
            update["mean_kl"] = mean_kl
            if target_kl is not None and target_kl > 0.0:
                if mean_kl > 1.5 * target_kl:
                    anchor_coef = min(10.0, max(1e-4, anchor_coef * 1.5 if anchor_coef > 0 else 0.05))
                elif mean_kl < target_kl / 1.5 and anchor_coef > 0.0:
                    anchor_coef = max(1e-4, anchor_coef / 1.5)
            exposure["optimizer_steps"] += 1
            exposure["target_tokens"] += metrics.target_tokens
            exposure["prompt_tokens"] += metrics.prompt_tokens
            update["metrics"] = metrics
        evidence.append("updates", update)
    output = evidence.path / arm / "adapter"
    student.save_adapter(output)
    return {"adapter": _adapter_identity(output), "exposure": exposure}, behavior


def _train(args, evidence, options, source, adapter, tokenizer, episodes, counts, binding):
    scores, provenance = _load_scores(args, binding, episodes, counts)
    evidence.update(score_input=provenance)
    arms, behavior = {}, None
    expected = {"optimizer_steps": len(scores) - counts["empty_rollouts"],
                "target_tokens": counts["aligned_student_tokens"], "prompt_tokens": counts["aligned_prompt_tokens"]}
    for arm in ARMS:
        arms[arm], behavior = _fit_arm(args, evidence, options, source, adapter, tokenizer, arm, scores, behavior)
        if getattr(args, "reward_gate", "none") == "none" and arms[arm]["exposure"] != expected:
            raise ValueError(f"{arm} update exposure differs from the validated alignment")
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    behavior_artifact = _artifact(evidence, BEHAVIOR)
    for result in arms.values():
        result["exposure"].update(scores_sha256=provenance["scores_sha256"], behavior_sha256=behavior_artifact["sha256"])
    return {"behavior": behavior_artifact, "fit": counts, "arms": arms}


def _run(args, evidence):
    student = _snapshot(args.student_snapshot, STUDENT_REVISION)
    remote_model = getattr(args, "remote_model", None)
    strata_config = getattr(args, "strata_config", None)
    def _tok_hashes(tpath: Path) -> dict[str, str]:
        return {
            name: _sha256(tpath / name)
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
            if (tpath / name).is_file()
        }

    if remote_model is not None:
        teacher_path = args.teacher_snapshot.resolve(strict=True)
        teacher = {
            "id": str(teacher_path),
            "revision": getattr(args, "teacher_revision", None) or "remote_openai",
            "local_files_only": True,
            "remote_model": remote_model,
            "tokenizer_sha256": _tok_hashes(teacher_path),
        }
    elif strata_config is not None:
        cfg_path = strata_config.resolve(strict=True)
        teacher_path = args.teacher_snapshot.resolve(strict=True)
        teacher = {
            "id": str(teacher_path),
            "revision": getattr(args, "teacher_revision", None) or "strata_local",
            "local_files_only": True,
            "strata_config": str(cfg_path),
            "strata_config_sha256": _sha256(cfg_path),
            "tokenizer_sha256": _tok_hashes(teacher_path),
        }
    else:
        teacher = _snapshot(args.teacher_snapshot, TEACHER_REVISION)
    adapter = _adapter_identity(args.adapter)
    rows, seed, provenance = _rollouts(args, student, adapter)
    binding = {"rollouts": provenance, "student": student, "teacher": teacher, "starting_adapter_sha256": adapter["sha256"]}
    options = SimpleNamespace(device=args.device, seed=seed, quantization="4bit", enable_thinking=False)
    evidence.update(binding=binding, protocol=PROTOCOL, starting_adapter=adapter,
                    trajectories=args.trajectories.resolve(), script_sha256=_sha256(Path(__file__)))
    student_tokens = _tokenizer_policy(student, "lfm3", student=True)
    teacher_model_type = getattr(args, "teacher_model_type", None) or "qwen3_5"
    teacher_tokens = _tokenizer_policy(teacher, teacher_model_type)
    episodes = _prepare_rows(rows, student_tokens, teacher_tokens)
    counts = _counts(episodes)
    evidence.update(fit=counts)
    if not counts["aligned_actions"]:
        raise ValueError(f"No byte-aligned sampled actions: {counts['excluded_actions_by_reason']}")
    if args.stage == "score":
        return _score(args, evidence, options, teacher, adapter, episodes, counts)
    return _train(args, evidence, options, student, adapter, student_tokens, episodes, counts, binding)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="stage", required=True)
    score = phases.add_parser("score", help="cache Qwen scores and the fixed byte alignment")
    train = phases.add_parser("train", help="fit both arms on the same frozen LFM3 behavior cache")
    for phase in (score, train):
        phase.add_argument("--run-dir", type=Path, required=True, help="new evidence directory")
        phase.add_argument("--trajectories", type=Path, required=True, help="completed v2 train pass@1 evaluate run")
        phase.add_argument("--adapter", type=Path, required=True, help="starting adapter with the rollout's exact config and weights hashes")
        phase.add_argument("--student-snapshot", type=Path, required=True)
        phase.add_argument("--teacher-snapshot", type=Path, required=True)
        phase.add_argument("--device", default="cuda:0")
        phase.add_argument("--chunk-tokens", type=_positive_int, default=32, help="maximum vocabulary rows per model forward")
    for phase in (score, train):
        phase.add_argument("--strata-config", type=Path, default=None,
                           help="optional Strata config JSON to score teacher logprobs via STRATA_LOGPOS")
        phase.add_argument("--remote-model", default=None,
                           help="optional remote OpenAI /completions echo model ID from --models-json")
        phase.add_argument("--models-json", type=Path, default=Path("~/.pi/agent/models.json"),
                           help="path to models.json containing remote provider credentials (never written to manifests)")
        phase.add_argument("--teacher-model-type", default="qwen3_5",
                           help="expected HuggingFace model_type for --teacher-snapshot (default: qwen3_5)")
        phase.add_argument("--teacher-revision", default=None,
                           help="optional revision label when scoring via --strata-config")
    score.add_argument("--strata-short-read", type=_positive_int, default=1024,
                       help="resident strata --serve --short-read window size")
    score.add_argument("--resume-from", type=Path, default=None,
                       help="optional partial teacher_scores.jsonl from a prior run to reuse verified episode scores")
    train.add_argument("--score-run", type=Path, required=True)
    train.add_argument("--score-manifest-sha256", required=True, help="manifest digest printed by score")
    train.add_argument("--learning-rate", type=_positive_float, required=True)
    train.add_argument("--anchor-coefficient", type=float, default=0.0,
                       help="Schulman k3 KL penalty weight toward the frozen starting adapter (default: 0.0)")
    train.add_argument("--target-kl", type=float, default=None,
                       help="optional adaptive KL target; scales --anchor-coefficient up/down per step")
    train.add_argument("--reward-gate", choices=("none", "pass_only"), default="none",
                       help="outcome-conditioned gating on rollout trajectories (default: none)")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cuda(?::\d+)?", args.device):
        parser.error("--device must identify a CUDA device")
    if args.stage == "train" and not re.fullmatch(r"[a-f0-9]{64}", args.score_manifest_sha256):
        parser.error("--score-manifest-sha256 must be a lowercase SHA-256 digest")
    evidence = None
    try:
        evidence = Evidence(args)
        summary = _run(args, evidence)
        evidence.finish("complete", summary=summary)
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - Preserve a failed manifest at the CLI boundary.
        detail = f"{type(error).__name__}: {error}"
        if evidence is not None:
            evidence.finish("failed", error=detail)
        parser.exit(130 if isinstance(error, KeyboardInterrupt) else 1, f"{args.stage}: {detail}\n")
    print(_json({"run_dir": evidence.path, "manifest_sha256": _sha256(evidence.path / "manifest.json"), "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
