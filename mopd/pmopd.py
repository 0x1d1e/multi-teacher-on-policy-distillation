"""Training-only relational and tool-transition objectives for live MOPD."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.nn.functional as F

from .model import ModelBackend

TASKS_PER_STEP = 3
VIEWS_PER_TASK = 2
MAX_TOKENS = 512
MAX_ACTION_TOKENS = 384
PROJECTION_DIM = 128
RELATION_STD_FLOOR = 0.05
BANK_SIZE = 32
TOOL_ACTIONS = {"list", "read", "write", "edit", "exec", "test"}


def _relation(vectors: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(vectors.float(), dim=-1)
    return normalized @ normalized.T


def _calibrated_relation(vectors: torch.Tensor, off_diagonal: torch.Tensor) -> torch.Tensor:
    relation = _relation(vectors)
    pairs = relation[off_diagonal]
    return (relation - pairs.mean()) / pairs.std(unbiased=False).clamp_min(RELATION_STD_FLOOR)


@dataclass(frozen=True)
class _Transition:
    update: int
    task_id: str
    step: int
    tool: str
    failed: bool
    target_ids: list[int]
    command_exit_code: int | None

    def source(self) -> dict:
        return {"update": self.update, "task_id": self.task_id, "step": self.step,
                "tool": self.tool, "failed": self.failed, "observation_tokens": len(self.target_ids),
                "command_exit_code": self.command_exit_code}


def _shuffle_alternatives(primary: _Transition, candidates: list[_Transition]) -> tuple[str | None, list[_Transition]]:
    strata = {
        "same_tool_outcome": [], "same_outcome": [], "same_tool": [], "different_tool_outcome": [],
    }
    for candidate in candidates:
        if candidate.target_ids == primary.target_ids:
            continue
        same_tool, same_outcome = candidate.tool == primary.tool, candidate.failed == primary.failed
        stratum = {
            (True, True): "same_tool_outcome", (False, True): "same_outcome",
            (True, False): "same_tool", (False, False): "different_tool_outcome",
        }[same_tool, same_outcome]
        strata[stratum].append(candidate)
    return next(((stratum, items) for stratum, items in strata.items() if items), (None, []))


class PlatonicAuxiliary:
    """Own auxiliary heads and sample matching work for every cache-enabled arm."""

    def __init__(
        self,
        student: ModelBackend,
        records: dict[str, dict],
        families: dict[str, str],
        *,
        seed: int,
        alignment_weight: float = 0.0,
        jepa_weight: float = 0.0,
        shuffle_alignment: bool = False,
        shuffle_jepa: bool = False,
    ) -> None:
        if len(records) < TASKS_PER_STEP or not records.keys() <= families.keys():
            raise ValueError("Platonic cache needs at least three known train tasks")
        self.student = student
        self.records = records
        self.families = families
        self.task_ids = sorted(records)
        self.seed = seed
        self.alignment_weight = alignment_weight
        self.jepa_weight = jepa_weight
        self.shuffle_alignment = shuffle_alignment
        self.shuffle_jepa = shuffle_jepa
        self._student_parameters = tuple(p for p in student.model.parameters() if p.requires_grad)
        hidden_size = student.model.config.get_text_config().hidden_size
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.alignment_head = torch.nn.Linear(hidden_size, PROJECTION_DIM, bias=False, device="cpu", dtype=torch.float32)
            self.jepa_head = torch.nn.Linear(hidden_size, PROJECTION_DIM, bias=False, device="cpu", dtype=torch.float32)
            basis = torch.randn(PROJECTION_DIM, hidden_size, device="cpu", dtype=torch.float32)
        self.alignment_head.to(student.device)
        self.jepa_head.to(student.device)
        self.target_basis = F.normalize(basis, dim=-1).to(student.device)
        self._bank: deque[_Transition] = deque(maxlen=BANK_SIZE)

    @property
    def parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return (*self.alignment_head.parameters(), *self.jepa_head.parameters())

    def _backward(self, loss: torch.Tensor, weight: float, head: torch.nn.Module) -> None:
        if weight:
            (loss * weight).backward()
        else:
            # Exercise backward without touching the KL buffers or giving AdamW a head gradient.
            torch.autograd.grad(loss * 0.0, (*self._student_parameters, *head.parameters()), allow_unused=True)

    def backward(self, update: int, task_id: str, steps: list[dict]) -> dict:
        """Run both auxiliary backward passes even when their weights are zero."""
        started = perf_counter()
        devices = [self.student.device] if self.student.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            rng = random.Random(f"{self.seed}:alignment:{update}")
            alignment = self._align(task_id, rng)
            rng = random.Random(f"{self.seed}:jepa:{update}")
            jepa = self._predict(update, task_id, steps, rng)
        loss = alignment["loss"] * self.alignment_weight + (jepa["loss"] or 0.0) * self.jepa_weight
        return {"alignment": alignment, "jepa": jepa, "weighted_loss": loss,
                "seconds": perf_counter() - started}

    def _task_groups(self, task_id: str, rng: random.Random) -> list[str]:
        candidates = self.task_ids.copy()
        rng.shuffle(candidates)
        if task_id in self.records:
            candidates.remove(task_id)
            candidates.insert(0, task_id)
        unique_families = {}
        for candidate in candidates:
            unique_families.setdefault(self.families[candidate], candidate)
        selected = list(unique_families.values())[:TASKS_PER_STEP]
        selected.extend(candidate for candidate in candidates if candidate not in selected)
        return selected[:TASKS_PER_STEP]

    def _align(self, task_id: str, rng: random.Random) -> dict:
        tasks = self._task_groups(task_id, rng)
        views = [rng.sample(range(len(self.records[task]["texts"])), VIEWS_PER_TASK) for task in tasks]
        entities = [(task, view) for task, pair in zip(tasks, views, strict=True) for view in pair]
        ids = [self.student.tokenizer.encode(self.records[task]["texts"][view], add_special_tokens=True)[:MAX_TOKENS]
               for task, view in entities]
        if any(not item for item in ids):
            raise ValueError("Platonic cache view encoded to zero student tokens")
        count = len(ids)
        device = self.student.device
        off_diagonal = ~torch.eye(count, dtype=torch.bool, device=device)
        teacher_count = len(self.records[tasks[0]]["teachers"])
        targets = []
        for teacher in range(teacher_count):
            vectors = torch.tensor([self.records[task]["teachers"][teacher][view] for task, view in entities],
                                   dtype=torch.float32, device=device)
            targets.append(_calibrated_relation(vectors, off_diagonal))
        target = torch.stack(targets).mean(dim=0)
        shift = rng.randrange(1, TASKS_PER_STEP)
        order = [(index + shift) % TASKS_PER_STEP if self.shuffle_alignment else index
                 for index in range(TASKS_PER_STEP)]
        permutation = [group * VIEWS_PER_TASK + view for group in order for view in range(VIEWS_PER_TASK)]
        target = target[permutation][:, permutation]
        vectors = torch.stack([self.student.hidden_vector(item) for item in ids])
        predicted = _calibrated_relation(self.alignment_head(vectors), off_diagonal)[off_diagonal]
        target_pairs = target[off_diagonal]
        loss = F.mse_loss(predicted, target_pairs)
        self._backward(loss, self.alignment_weight, self.alignment_head)
        with torch.no_grad():
            pearson = F.cosine_similarity(predicted - predicted.mean(), target_pairs - target_pairs.mean(), dim=0, eps=1e-6)
            agreement = None
            if teacher_count > 1:
                teacher_pairs = torch.stack(targets)[:, off_diagonal]
                teacher_pairs = F.normalize(teacher_pairs - teacher_pairs.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
                teacher_off_diagonal = ~torch.eye(teacher_count, dtype=torch.bool, device=device)
                agreement = (teacher_pairs @ teacher_pairs.T)[teacher_off_diagonal].mean().item()
        return {"loss": loss.item(), "target_prediction_pearson": pearson.item(), "teacher_agreement": agreement,
                "student_examples": count, "student_queries": count,
                "student_tokens": sum(map(len, ids)), "cached_teacher_examples": count * teacher_count,
                "live_teacher_queries": 0, "relation_pairs": count * (count - 1),
                "entities": entities, "target_entities": [entities[index] for index in permutation]}

    def _transitions(self, update: int, task_id: str, steps: list[dict]) -> tuple[list[_Transition], dict]:
        transitions = []
        coverage = {"pre_action_deadlines": 0, "command_docker_launch_timeouts": 0, "other_docker_launch_timeouts": 0,
                    "confirmed_commands": 0, "unconfirmed_commands": 0}
        for index, step in enumerate(steps):
            tool = (step["action"] or {}).get("action")
            observation = step["observation"]
            status = observation.partition("\n")[0]
            if (tool is None and status == "Episode deadline reached before the action could run.") or (
                step["action_failed"] and status == "workspace time limit reached"
            ):
                coverage["pre_action_deadlines"] += 1
            if step["action_failed"] and status == "workspace operation exceeded its time limit":
                # The timeout confirms launch of the Docker client, but provides no child status.
                key = "command_docker_launch_timeouts" if tool in {"exec", "test"} else "other_docker_launch_timeouts"
                coverage[key] += 1
            exit_code = None
            if tool in {"exec", "test"}:
                exit_code = step.get("command_exit_code")
                confirmed = type(exit_code) is int and not step["action_failed"]
                coverage["confirmed_commands" if confirmed else "unconfirmed_commands"] += 1
                if not confirmed:
                    continue
            if (tool not in TOOL_ACTIONS or step["action_failed"] or not step["raw_response"].strip()
                    or not observation.strip() or not step["prompt_ids"] or not step["token_ids"]):
                continue
            target_ids = self.student.action_ids(observation, append_eos=False)[:MAX_TOKENS]
            if target_ids:
                failed = exit_code is not None and exit_code != 0
                transitions.append(_Transition(update, task_id, index, tool, failed, target_ids, exit_code))
        return transitions, coverage

    def _predict(self, update: int, task_id: str, steps: list[dict], rng: random.Random) -> dict:
        transitions, coverage = self._transitions(update, task_id, steps)
        metrics = {"eligible_transitions": len(transitions), "student_queries": 0, "frozen_base_queries": 0,
                   "student_tokens": 0, "frozen_base_tokens": 0, "shuffle_source": None, "shuffle_stratum": None,
                   "loss": None, "cosine": None, "loss_examples": 0, **coverage}
        if not transitions:
            return {**metrics, "skip_reason": "no_observed_tool_transition"}
        primary = rng.choice([item for item in transitions if item.failed] or transitions)
        stratum, alternatives = _shuffle_alternatives(primary, transitions)
        source = "same_rollout"
        if not alternatives:
            stratum, alternatives = _shuffle_alternatives(primary, [item for item in self._bank if item.tool == primary.tool])
            source = "prior_rollout_same_tool"
        alternate = rng.choice(alternatives) if alternatives else None
        self._bank.extend(transitions)

        step = steps[primary.step]
        action_ids = step["token_ids"][:MAX_ACTION_TOKENS]
        # Retain a causal prompt suffix and the sampled action prefix, with no later messages.
        context = step["prompt_ids"][-(MAX_TOKENS - len(action_ids)):] + action_ids
        candidates = [primary, alternate] if alternate is not None else [primary]
        with torch.no_grad():
            targets = [self.target_basis @ self.student.hidden_vector(item.target_ids, frozen=True)
                       for item in candidates]
        prediction = self.jepa_head(self.student.hidden_vector(context, last=True))
        target = targets[-1] if self.shuffle_jepa else targets[0]
        cosine = F.cosine_similarity(prediction, target, dim=0)
        loss = 1.0 - cosine
        eligible = alternate is not None
        self._backward(loss, self.jepa_weight if eligible else 0.0, self.jepa_head)
        metrics.update(
            student_queries=1, frozen_base_queries=len(candidates),
            student_tokens=len(context), frozen_base_tokens=sum(len(item.target_ids) for item in candidates),
            action_tokens=len(action_ids), sampled_action_tokens=len(step["token_ids"]),
            context=primary.source(), shuffle_source=source if alternate is not None else None, shuffle_stratum=stratum,
            shuffle_candidate=alternate.source() if alternate is not None else None,
            target=candidates[-1 if self.shuffle_jepa else 0].source() if eligible else None,
            loss=loss.item() if eligible else None, cosine=cosine.item() if eligible else None,
            loss_examples=int(eligible),
        )
        if not eligible:
            metrics["skip_reason"] = "no_distinct_shuffle_target"
        return metrics
