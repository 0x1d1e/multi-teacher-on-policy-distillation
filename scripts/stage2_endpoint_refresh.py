"""Compare one cached endpoint OPD refresh with replay from a common fork."""

from __future__ import annotations

import argparse
import copy
import gc
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils._pytree import tree_map

from mopd import experiments as exp
from mopd.agent import MAX_BRANCHES
from mopd.cached_opd import prepare_cache, validate_sampled_logps
from mopd.data import load_split
from mopd.model import SAMPLED_LOGPS_MODEL, SAMPLED_LOGPS_REVISION, SAMPLED_LOGPS_TRANSFORMERS
from mopd.training import OPD_MAX_LOG_RATIO, OPD_RATIO_BOUNDS, ActionTrainer

SEED = 37
EXPOSURES = ("actions", "prompt_tokens", "target_tokens")
BUDGET_GATE = {"relative_to": "replay", "tolerance_percent": dict.fromkeys(EXPOSURES, 20),
               "require_all_optimizer_steps": True, "require_exact_schedule": True,
               "allow_generation_wall_censoring": False, "equal_compute_arm": False}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run the deterministic CPU fork preflight")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--trajectories", type=Path, help="completed strict sampled v2 train pass@1 run")
    parser.add_argument("--adapter", type=Path, help="the rollout's starting PEFT adapter")
    parser.add_argument("--teacher", type=exp._domain_path, action="append", help="one DOMAIN=ADAPTER per domain")
    parser.add_argument("--model", default=SAMPLED_LOGPS_MODEL)
    parser.add_argument("--revision", default=SAMPLED_LOGPS_REVISION)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",),
                        help="expose one GPU via CUDA_VISIBLE_DEVICES")
    parser.add_argument("--quantization", choices=("none", "4bit"), default="4bit")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--steps", type=exp._positive_int, default=12, help="one update per input task per block")
    parser.add_argument("--learning-rate", type=exp._positive_float, default=2e-5)
    parser.add_argument("--chunk-tokens", type=exp._positive_int, default=96)
    parser.set_defaults(stage="stage2-endpoint-refresh", seed=SEED)
    return parser


def _default_adapter(backend):
    if backend.model.active_adapter != "default" or backend.model.training:
        raise ValueError("Behavior policy requires the default adapter in eval mode")


def _clone_cpu(value):
    return tree_map(lambda item: item.detach().to(device="cpu", copy=True) if torch.is_tensor(item)
                    else copy.deepcopy(item), value)


@dataclass
class Fork:
    weights: dict
    adamw: dict
    python_rng: tuple
    numpy_rng: tuple
    torch_rng: torch.Tensor
    cuda_rng: torch.Tensor | None

    @classmethod
    def capture(cls, trainer):
        backend = trainer.student
        _default_adapter(backend)
        parameters = {name: param for name, param in backend.model.named_parameters() if param.requires_grad}
        if (not parameters or any(param.grad is not None for param in parameters.values())
                or not trainer.optimizer.state):
            raise ValueError("Fork requires trained parameters, cleared gradients and populated AdamW state")
        return cls(_clone_cpu(parameters), _clone_cpu(trainer.optimizer.state_dict()), random.getstate(),
                   np.random.get_state(), torch.get_rng_state(),
                   torch.cuda.get_rng_state(backend.device) if backend.device.type == "cuda" else None)

    def require_weights(self, backend):
        _default_adapter(backend)
        parameters = dict(backend.model.named_parameters())
        for name, saved in self.weights.items():
            param = parameters.get(name)
            if param is None or param.dtype != saved.dtype or not torch.equal(param.detach().cpu(), saved):
                raise ValueError(f"Behavior adapter differs from the pinned fork at {name}")

    def restore(self, trainer):
        backend = trainer.student
        _default_adapter(backend)
        parameters = {name: param for name, param in backend.model.named_parameters() if param.requires_grad}
        if list(parameters) != list(self.weights) or (backend.device.type == "cuda") != (self.cuda_rng is not None):
            raise ValueError("Fork trainable parameter order or RNG device differs from the original trainer")
        with torch.no_grad():
            for name, param in parameters.items():
                weight = self.weights[name]
                if param.shape != weight.shape or param.dtype != weight.dtype:
                    raise ValueError(f"Fork parameter shape or dtype differs at {name}")
                param.copy_(weight)
        trainer.optimizer.load_state_dict(_clone_cpu(self.adamw))
        self.require_weights(backend)
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.set_rng_state(self.torch_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state(self.cuda_rng, backend.device)


def _budget(row):
    budget = row["budget"]
    if (set(budget) != {"seed", "max_tokens", "max_turns", "max_seconds"}
            or type(budget["seed"]) is not int or type(row["episode"]["seed"]) is not int
            or budget["seed"] != row["episode"]["seed"]
            or any(type(budget[key]) is not int or budget[key] < 1 for key in ("max_tokens", "max_turns"))
            or type(budget["max_seconds"]) not in (float, int)
            or not math.isfinite(budget["max_seconds"]) or budget["max_seconds"] <= 0):
        raise ValueError(f"Invalid recorded episode budget for {row['task_id']}")
    return budget


def _schedule(rows):
    return [{key: row[key] for key in ("task_id", "domain", "budget")} for row in rows]


def _source_rows(args, evidence, source, adapter):
    validation = argparse.Namespace(**vars(args) | {"stage": "offline-distill", "cached_opd": "endpoint",
                                                     "require_sampled_logps": True})
    rows = exp._train_input(validation, evidence, source, adapter)
    rollout = evidence.manifest["training_input"]["rollout_arguments"]
    if type(rollout["seed"]) is not int or rollout["seed"] != SEED or rollout["limit"] != args.steps:
        raise ValueError(f"Source must specify seed {SEED} and exactly {args.steps} tasks")
    exp._validate_args(argparse.Namespace(**rollout))
    fixtures = load_split("train", catalog="v2", seed=SEED, limit=args.steps, domain=rollout.get("domain"))
    expected = [(fixture.id, fixture.domain) for fixture in fixtures]
    if len(rows) != args.steps or [(row["task_id"], row["domain"]) for row in rows] != expected:
        raise ValueError("Source does not match the seed-37 ordered v2 train task schedule")
    for index, row in enumerate(rows):
        budget = _budget(row)
        if (budget["seed"] != exp._episode_seed(SEED, index * MAX_BRANCHES)
                or any(budget[key] != rollout[key] for key in ("max_tokens", "max_turns"))
                or budget["max_seconds"] > rollout["max_seconds"]):
            raise ValueError(f"Recorded pass@1 seed or caps differ for {row['task_id']}")
    return rows, fixtures, rollout.get("recover_snapshot", False)


def _task_exposure(row, eos_ids):
    budget = _budget(row)
    steps = row["episode"]["steps"]
    targets = sum(len(step["token_ids"]) for step in steps)
    if (targets > budget["max_tokens"] or len(steps) > budget["max_turns"] or row["backend_idle"] is not True
            or row.get("error") or row["episode"]["termination"] in {"backend_error", "sandbox_error"}):
        raise ValueError(f"Invalid generation receipt for {row['task_id']}")
    exposure = {"actions": 0, "prompt_tokens": 0, "target_tokens": targets, "eos_ended_actions": 0,
                "token_cap_clipped_actions": 0, "other_unterminated_actions": 0, "empty_actions": 0,
                "parsed_json_actions": 0}
    action_exposure = []
    remaining = budget["max_tokens"]
    for step in steps:
        tokens = step["token_ids"]
        remaining -= len(tokens)
        if not tokens:
            exposure["empty_actions"] += 1
            continue
        prompt_tokens = len(step["prompt_ids"])
        exposure["actions"] += 1
        exposure["prompt_tokens"] += prompt_tokens
        kind = (step.get("action") or {}).get("action")
        exposure["parsed_json_actions"] += kind is not None
        if tokens[-1] in eos_ids:
            completion = "eos_ended"
        elif remaining == 0:
            completion = "token_cap_clipped"
        else:
            completion = "other_unterminated"
        exposure[completion + "_actions"] += 1
        action_exposure.append({"kind": kind, "completion": completion, "prompt_tokens": prompt_tokens,
                                "target_tokens": len(tokens)})
    termination = row["episode"]["termination"]
    return {"task_id": row["task_id"], "domain": row["domain"], "budget": budget, "termination": termination,
            "wall_censored": termination in {"time_limit", "backend_timeout"}, **exposure,
            "action_exposure": action_exposure, "generation_prompt_tokens": row["prompt_tokens"],
            "generation_target_tokens": row["generated_tokens"], "generation_peak_vram_bytes": row["peak_vram_bytes"],
            "episode_seconds": row["seconds"], "runner_seconds": row["runner_seconds"]}


def _exposures(evidence, phase, rows, eos_ids):
    tasks = [_task_exposure(row, eos_ids) for row in rows]
    for task in tasks:
        evidence.append("exposure", {"phase": phase, **task})
    if empty := [task["task_id"] for task in tasks if not task["actions"]]:
        raise ValueError(f"{phase} has no sampled targets for scheduled tasks {empty}")
    return tasks


def _score(args, evidence, phase, trainer, rows, generating_adapter, *, fork=None):
    _default_adapter(trainer.student)
    if fork is None:
        if phase != "phase1" or trainer.optimizer.state:
            raise ValueError("Initial behavior rescoring requires the rollout adapter before any updates")
    else:
        fork.require_weights(trainer.student)
    validate_sampled_logps(rows, recorded=True, required=True)
    score_evidence = exp.Evidence(argparse.Namespace(stage="endpoint-cache", run_dir=evidence.path / phase))
    score_evidence.update(train_spec_sha256=evidence.manifest["train_spec_sha256"],
                          generating_adapter=generating_adapter)
    exp._cuda_peak(reset=True)
    started = monotonic()
    try:
        episodes, stats = prepare_cache(args, score_evidence, trainer, rows, shift=None, behavior_source="sampled")
    except Exception as error:
        score_evidence.finish("failed", error=str(error))
        raise
    stats.update(path=f"{phase}/{stats['path']}", wall_seconds=monotonic() - started,
                 peak_vram_bytes=exp._cuda_peak())
    score_evidence.finish("complete")
    return episodes, stats


def _train_block(evidence, trainer, phase, episodes, tasks):
    updates = []
    steps = 0

    def count_step(*_):
        nonlocal steps
        steps += 1

    _default_adapter(trainer.student)
    started = monotonic()
    hook = trainer.optimizer.register_step_post_hook(count_step)
    try:
        for index, (samples, exposure) in enumerate(zip(episodes, tasks, strict=True)):
            task = {key: exposure[key] for key in ("task_id", "domain", "budget", *EXPOSURES)}
            diagnostics = {}
            try:
                metrics = trainer.cached_opd_step(samples, regulation="log", ratio_diagnostics=diagnostics)
                if (steps != index + 1 or len(samples) != task["actions"] or metrics is None
                        or any(getattr(metrics, key) != task[key] for key in ("prompt_tokens", "target_tokens"))
                        or diagnostics.get("token_count") != task["target_tokens"]):
                    raise ValueError(f"{phase} update {index} did not consume the full action schedule in one step")
            except Exception as error:
                evidence.append("updates", {"phase": phase, "update": index, **task,
                                            "status": "failed", "optimizer_steps_so_far": steps, "error": str(error)})
                raise
            evidence.append("updates", {"phase": phase, "update": index, **task, "status": "applied",
                                        "metrics": metrics, "ratio_diagnostics": diagnostics})
            updates.append(metrics)
    finally:
        hook.remove()
    return {"optimizer_steps": steps, **{key: sum(task[key] for task in tasks) for key in EXPOSURES},
            "training_seconds": sum(metric.seconds for metric in updates), "wall_seconds": monotonic() - started,
            "peak_vram_bytes": max(metric.peak_allocated_bytes for metric in updates),
            "peak_reserved_vram_bytes": max(metric.peak_reserved_bytes for metric in updates)}


def _compare_budget(schedule, replay_tasks, refresh_tasks, replay, refresh):
    reasons = []
    if (len(schedule) != replay["optimizer_steps"] or len(schedule) != refresh["optimizer_steps"]):
        reasons.append("optimizer_step_count")
    if _schedule(replay_tasks) != schedule or _schedule(refresh_tasks) != schedule:
        reasons.append("ordered_task_schedule")
    if any(task["wall_censored"] for task in replay_tasks + refresh_tasks):
        reasons.append("generation_wall_censoring")
    balance = {}
    for key, tolerance in BUDGET_GATE["tolerance_percent"].items():
        original, new = replay[key], refresh[key]
        delta = new - original
        within = bool(original) and abs(delta) * 100 <= tolerance * original
        balance[key] = {"replay": original, "refresh": new, "delta": delta, "within_tolerance": within,
                        "relative_delta": delta / original if original else None}
        if not within:
            reasons.append(key)
    return {"status": "unmatched" if reasons else "matched", "reasons": reasons, "balance": balance}


def _refresh(args, evidence, source, fixture_rows, fork, adapter, recover_snapshot):
    started = monotonic()
    generation = argparse.Namespace(**vars(args) | {"record_sampled_logps": True, "temperature": 1.0,
                                                     "recover_snapshot": recover_snapshot})
    if exp._adapter_identity(adapter["path"]) != adapter:
        raise ValueError("Saved fork adapter changed before refresh")
    backend = exp._load_model(generation, source, evidence, adapter=adapter)
    fork.require_weights(backend)
    if backend.trainable or not backend.record_sampled_logps:
        raise ValueError("Refresh requires the frozen fork with exact sampled log probabilities")
    evidence.update(refresh_sampler={**exp._sampled_logps_protocol(), "do_sample": True, "use_cache": True,
                                     "repetition_penalty": 1.0, "eos_ids": backend.eos_ids, "pad_id": backend.pad_id,
                                     "seed_policy": "recorded episode seed plus zero-based turn",
                                     "recover_snapshot": recover_snapshot, "adapter": adapter})
    rows = []
    for fixture, original in fixture_rows:
        row = exp._episode(backend, fixture, fixture.to_task(), generation, evidence, stream="refresh_candidates",
                           budget=_budget(original).copy(), policy="pass@1", candidate=0)
        rows.append({**row, "episode": asdict(row["episode"])})
    tasks = _exposures(evidence, "refresh", rows, backend.eos_ids)
    validate_sampled_logps(rows, recorded=True, required=True)
    stats = {"wall_seconds": monotonic() - started, "episode_seconds": sum(row["seconds"] for row in rows),
             "peak_vram_bytes": max((row["peak_vram_bytes"] or 0 for row in rows), default=0)}
    return rows, tasks, stats


def _release_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def _run(args, evidence):
    if torch.cuda.device_count() != 1:
        raise ValueError("Measured run requires exactly one visible CUDA device (use CUDA_VISIBLE_DEVICES)")
    if exp._installed_versions().get("transformers") != SAMPLED_LOGPS_TRANSFORMERS:
        raise ValueError(f"Refresh requires transformers=={SAMPLED_LOGPS_TRANSFORMERS}")
    source, adapter = exp._model_source(args), exp._adapter_identity(args.adapter)
    rows, fixtures, recover = _source_rows(args, evidence, source, adapter)
    schedule = _schedule(rows)
    teachers = exp._routes(args.teacher, {row["domain"] for row in rows})
    spec = {"model": source, "adapter": adapter, "teachers": teachers, "schedule": schedule,
            "training_input": evidence.manifest["training_input"], "seed": args.seed, "optimizer": "AdamW",
            "max_grad_norm": 1.0, "chunk_tokens": args.chunk_tokens, "learning_rate": args.learning_rate,
            "quantization": args.quantization, "enable_thinking": args.enable_thinking,
            "objective": "endpoint", "routing": "domain", "regulation": "log", "prefix_tokens": None,
            "behavior_source": "sampled", "ratio_clip": OPD_RATIO_BOUNDS, "max_log_ratio": OPD_MAX_LOG_RATIO,
            "refresh_sampler": exp._sampled_logps_protocol(), "budget_gate": BUDGET_GATE,
            "phase2_order": ["replay", "refresh"], "driver_sha256": exp._sha256(Path(__file__))}
    evidence.update(train_spec=spec, train_spec_sha256=exp._text_sha256(exp._json(spec)),
                    exposure_comparison={"status": "pending"})

    def load_trainer(initialization):
        if exp._adapter_identity(initialization["path"]) != initialization:
            raise ValueError("Training adapter changed before model load")
        backend = exp._load_model(args, source, evidence, adapter=initialization, trainable=True)
        for domain, teacher in teachers.items():
            if exp._adapter_identity(teacher["path"]) != teacher:
                raise ValueError(f"Frozen teacher adapter changed for {domain}")
            backend.load_teacher_adapter(domain, teacher["path"])
        return ActionTrainer(backend, learning_rate=args.learning_rate, chunk_tokens=args.chunk_tokens)

    started = monotonic()
    random.seed(SEED)
    np.random.seed(SEED)
    trainer = load_trainer(adapter)
    original = _exposures(evidence, "phase1", rows, trainer.student.eos_ids)
    original_cache, original_scores = _score(args, evidence, "phase1", trainer, rows, adapter)
    phase1 = _train_block(evidence, trainer, "phase1", original_cache, original)
    fork = Fork.capture(trainer)
    output = evidence.path / "phase1" / "adapter"
    trainer.student.save_adapter(output)
    fork_adapter = exp._adapter_identity(output)
    phase1.update(adapter=fork_adapter, scores=original_scores, phase_wall_seconds=monotonic() - started)
    evidence.update(phase1=phase1)
    del trainer
    _release_cuda()

    refreshed_rows, refreshed, refresh_sampling = _refresh(args, evidence, source, zip(fixtures, rows, strict=True),
                                                           fork, fork_adapter, recover)
    if _schedule(refreshed_rows) != schedule:
        raise ValueError("Refreshed task order, actual episode seeds or generation caps changed")
    evidence.update(refresh_sampling=refresh_sampling)
    _release_cuda()
    trainer = load_trainer(fork_adapter)
    fork.restore(trainer)
    refreshed_cache, refreshed_scores = _score(args, evidence, "refresh", trainer, refreshed_rows, fork_adapter,
                                                fork=fork)

    arms = {}
    for phase, cached, tasks, scores in (("replay", original_cache, original, original_scores),
                                         ("refresh", refreshed_cache, refreshed, refreshed_scores)):
        started = monotonic()
        fork.restore(trainer)
        result = _train_block(evidence, trainer, phase, cached, tasks)
        output = evidence.path / phase / "adapter"
        trainer.student.save_adapter(output)
        result.update(adapter=exp._adapter_identity(output), cache_path=scores["path"], cache_sha256=scores["sha256"],
                      phase_wall_seconds=monotonic() - started)
        if phase == "refresh":
            result.update(sampling=refresh_sampling, scores=refreshed_scores)
        else:
            result.update(new_score_passes=0, refresh_seconds=0.0)
        arms[phase] = result
        evidence.update(**{phase: result})
    gate = _compare_budget(schedule, original, refreshed, arms["replay"], arms["refresh"])
    evidence.update(exposure_comparison=gate)
    return {"phase1": phase1, **arms, "exposure_comparison": gate}


def _check():
    """Exercise state restoration with real CPU AdamW and RNG-consuming updates."""
    torch.random.default_generator.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    model = torch.nn.Linear(2, 1).eval()
    model.active_adapter = "default"
    trainer = SimpleNamespace(student=SimpleNamespace(model=model, device=torch.device("cpu")),
                              optimizer=torch.optim.AdamW(model.parameters(), lr=0.1))

    def update():
        draws = torch.rand(1, 2) + random.random() + np.random.random()
        trainer.optimizer.zero_grad(set_to_none=True)
        model(draws).square().sum().backward()
        trainer.optimizer.step()
        trainer.optimizer.zero_grad(set_to_none=True)
        return draws

    update()
    fork = Fork.capture(trainer)
    draws = update()
    expected = Fork.capture(trainer)
    for _ in range(2):
        fork.restore(trainer)
        torch.testing.assert_close(update(), draws, rtol=0, atol=0)
        observed = Fork.capture(trainer)
        torch.testing.assert_close(observed.weights, expected.weights, rtol=0, atol=0)
        torch.testing.assert_close(observed.adamw, expected.adamw, rtol=0, atol=0)
    for value, error_text in (("teacher", "default adapter"), ("default", "pinned fork")):
        model.active_adapter = value
        try:
            fork.require_weights(trainer.student)
        except ValueError as error:
            if error_text not in str(error):
                raise
        else:
            raise AssertionError(f"Missing behavior guard: {error_text}")
    return {"cpu_fork": "pass", "adamw_resume": "pass", "rng_replay": "pass", "behavior_guards": "pass"}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.check:
        print(exp._json(_check()))
        return 0
    if not all((args.run_dir, args.trajectories, args.adapter, args.teacher)):
        parser.error("measured run requires --run-dir, --trajectories, --adapter and --teacher")
    evidence = None
    try:
        evidence = exp.Evidence(args)
        summary = _run(args, evidence)
        evidence.finish("complete", summary=summary)
    except (Exception, KeyboardInterrupt) as error:
        detail = f"{type(error).__name__}: {error}"
        if evidence is not None:
            evidence.finish("failed", error=detail,
                            exposure_comparison={"status": "unmatched", "reasons": ["run_failed"]})
        parser.exit(130 if isinstance(error, KeyboardInterrupt) else 1, f"{args.stage}: {detail}\n")
    print(exp._json({"run_dir": evidence.path, "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
