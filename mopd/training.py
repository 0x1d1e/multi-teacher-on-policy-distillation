"""Single-update, action-only SFT, on-policy distillation and policy gradient."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F

from .model import ModelBackend

if TYPE_CHECKING:
    from .agent import Generation

KLDivergence = Literal["forward", "reverse"]


@dataclass(frozen=True)
class ActionExample:
    """One action with the exact context visible when that action was taken."""

    prompt_ids: Sequence[int]
    target_ids: Sequence[int]

    @classmethod
    def from_generation(cls, generation: Generation) -> ActionExample:
        """Use the recorded student action, including any sampled EOS token."""
        return cls(generation.prompt_ids, generation.token_ids)

    @classmethod
    def from_text(
        cls,
        backend: ModelBackend,
        messages: list[dict[str, str]],
        target: str,
        *,
        append_eos: bool = True,
    ) -> ActionExample:
        """Encode offline demonstrations or another tokenizer's teacher action text."""
        return cls(backend.prompt_ids(messages), backend.action_ids(target, append_eos=append_eos))


@dataclass(frozen=True)
class CrossTokenizerAction:
    """Exact student IDs and the visible messages for the teacher's own template."""

    action: ActionExample
    messages: list[dict[str, str]]


@dataclass(frozen=True)
class CachedCrossTokenizerAction:
    """Teacher-forced scores for the sampled action text, excluding terminal EOS.

    Provide one cumulative UTF-8 byte end offset and one log probability per
    teacher token. The first token starts at byte zero.
    """

    sample: CrossTokenizerAction
    teacher_text: str
    teacher_byte_offsets: Sequence[int]
    teacher_logprobs: Sequence[float]


@dataclass(frozen=True)
class CachedOPDAction:
    """Selected, full-vocabulary log probabilities aligned to exact sampled IDs."""

    action: ActionExample
    behavior_logps: Sequence[float]
    target_logps: Sequence[float]
    rescored_behavior_logps: Sequence[float] | None = None

    def validate_scores(self) -> None:
        length = len(self.action.target_ids)
        _validate_opd_logps(self.behavior_logps, length)
        _validate_opd_logps(self.target_logps, length)
        if self.rescored_behavior_logps is not None:
            _validate_opd_logps(self.rescored_behavior_logps, length)


def _validate_opd_logps(scores: Sequence[float], length: int) -> None:
    minimum = torch.finfo(torch.float32).min
    if len(scores) != length or any(type(score) not in (float, int) or not minimum <= score <= 0 for score in scores):
        raise ValueError("Cached OPD requires one finite nonpositive FP32 log probability per token and policy")


AdvantageRegulation = Literal["raw", "clip", "log"]
OPD_RATIO_BOUNDS = (0.8, 1.2)
OPD_MAX_LOG_RATIO = 20.0


@dataclass(frozen=True)
class RewardedRollout:
    """Student actions and their terminal reward from the visible environment."""

    actions: Sequence[ActionExample]
    reward: float


@dataclass(frozen=True)
class StepMetrics:
    loss: float
    gradient_norm: float
    prompt_tokens: int
    target_tokens: int
    seconds: float
    tokens_per_second: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    reward_mean: float | None = None
    aligned_bytes: int | None = None
    aligned_spans: int | None = None


@dataclass(frozen=True)
class BaseKLSFTMetrics(StepMetrics):
    base_kl_loss: float = 0.0
    base_kl_teacher_seconds: float = 0.0


def action_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    direction: KLDivergence = "reverse",
) -> torch.Tensor:
    """Sum FP32 KL across action positions over the entire aligned vocabulary."""
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 2:
        raise ValueError("Student and teacher logits must have matching [action tokens, vocabulary] shapes")
    student_logp = F.log_softmax(student_logits, dim=-1, dtype=torch.float32)
    teacher_logp = F.log_softmax(teacher_logits.detach(), dim=-1, dtype=torch.float32)
    if direction == "forward":
        return F.kl_div(student_logp, teacher_logp, log_target=True, reduction="sum")
    if direction == "reverse":
        return F.kl_div(teacher_logp, student_logp, log_target=True, reduction="sum")
    raise ValueError(f"Unknown KL direction: {direction!r}")


class ActionTrainer:
    """Own a LoRA optimizer and update it once per step using action targets only.

    `student` is a trainable ModelBackend. Fetch fresh student rollouts between
    MOPD or RL updates. `chunk_tokens` bounds the number of vocabulary rows
    materialized per forward and backward. Each chunk recomputes its causal
    prefix. `max_grad_norm` clips adapter gradients before the optimizer step.
    `use_trl_sft=True` uses TRL's selective log-softmax for the same SFT CE.
    Instantiate a new trainer for a new stage when fresh optimizer state is wanted.
    """

    def __init__(
        self,
        student: ModelBackend,
        *,
        learning_rate: float = 2e-5,
        chunk_tokens: int = 32,
        max_grad_norm: float = 1.0,
        use_trl_sft: bool = False,
        auxiliary_parameters: Sequence[torch.nn.Parameter] = (),
    ) -> None:
        if not student.trainable:
            raise ValueError("ActionTrainer requires a trainable student backend")
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        self.student = student
        self.chunk_tokens = chunk_tokens
        self.max_grad_norm = max_grad_norm
        self._parameters = [parameter for parameter in student.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.AdamW(self._parameters, lr=learning_rate)
        self._auxiliary_parameters = tuple(auxiliary_parameters)
        if self._auxiliary_parameters:
            self.optimizer.add_param_group({"params": self._auxiliary_parameters, "weight_decay": 0.0})
        self._sft_loss = _trl_cross_entropy if use_trl_sft else _cross_entropy

    def sft_step(self, actions: Sequence[ActionExample], *, base_kl_weight: float = 0.0) -> StepMetrics:
        """Minimize action CE, optionally with forward KL from the native base on the same tokens."""
        if not math.isfinite(base_kl_weight) or base_kl_weight < 0:
            raise ValueError("Base KL weight must be finite and nonnegative")
        weights = [(action, 1.0) for action in actions]
        with self.student.execution_lock:
            return self._update(
                weights, sum(len(action.target_ids) for action in actions), self._sft_loss,
                base_kl_weight=base_kl_weight,
            )

    def mopd_step(
        self,
        actions: Sequence[ActionExample],
        teacher: ModelBackend | str | tuple[str, ...],
        *,
        direction: KLDivergence = "reverse",
        auxiliary_backward: Callable[[], None] | None = None,
        auxiliary_diagnostics: dict[str, float | None] | None = None,
    ) -> StepMetrics:
        """Distill frozen teachers on sampled student action IDs in one update.

        Pass a frozen backend or a named adapter for all actions, or a tuple
        with one frozen adapter name per action in the same order. Forward KL
        is KL(teacher || student). Reverse KL is KL(student || teacher). Both
        are averaged over all student action tokens. If supplied, the auxiliary
        callback adds gradients after KL backward and before clipping and stepping.
        Pass a diagnostics dictionary to record the LoRA gradient delta it adds.
        """
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"Unknown KL direction: {direction!r}")
        if isinstance(teacher, tuple):
            if len(teacher) != len(actions) or any(not isinstance(name, str) or not name for name in teacher):
                raise ValueError("Pass one nonempty teacher adapter name per action")
        elif not isinstance(teacher, str):
            self._require_matched_teacher(teacher)
        weights = [(action, 1.0) for action in actions]

        def divergence(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
            return action_kl(student_logits, teacher_logits, direction=direction)

        with self.student.execution_lock:
            return self._update(
                weights, sum(len(action.target_ids) for action in actions), divergence, teacher=teacher,
                auxiliary_backward=auxiliary_backward, auxiliary_diagnostics=auxiliary_diagnostics,
            )

    def cross_tokenizer_step(
        self,
        actions: Sequence[CrossTokenizerAction],
        teacher: ModelBackend,
    ) -> StepMetrics:
        """Match raw sampled log probabilities of shared UTF-8 spans.

        The teacher retokenizes the student action text under its own prefix.
        Each gap is the student sum minus the teacher sum of log probabilities
        on one observed token span. The loss is half the squared gap divided
        by the span's byte length, summed and divided by total aligned bytes.
        This surrogate compares the sampled student path and its teacher retokenization.
        ByteLevel tokenizers are required. Terminal EOS is excluded, and
        internal special tokens, invalid UTF-8 and lossy retokenization fail.
        """
        if teacher.trainable or not actions:
            raise ValueError("Cross-tokenizer scoring requires a frozen teacher and sampled student actions")
        with self.student.execution_lock:
            return self._cross_tokenizer_update(actions, teacher)

    def cached_cross_tokenizer_step(self, actions: Sequence[CachedCrossTokenizerAction]) -> StepMetrics:
        """Apply the byte-aligned loss using offline teacher scores in one update."""
        if not actions:
            raise ValueError("Cross-tokenizer scoring requires sampled student actions")
        with self.student.execution_lock:
            return self._cross_tokenizer_update(actions)

    def _cross_tokenizer_update(
        self,
        actions: Sequence[CrossTokenizerAction | CachedCrossTokenizerAction],
        teacher: ModelBackend | None = None,
    ) -> StepMetrics:
        started = self._start_step()
        weighted_actions = []
        position_weights = []
        losses = []
        aligned_bytes = aligned_spans = 0
        for item in actions:
            if isinstance(item, CachedCrossTokenizerAction):
                sample, cached = item.sample, item
            else:
                sample, cached = item, None
            student_action = sample.action
            if student_action.target_ids and student_action.target_ids[-1] in self.student.eos_ids:
                student_action = ActionExample(student_action.prompt_ids, student_action.target_ids[:-1])
            self._validate_action(student_action)
            if self.student.prompt_ids(sample.messages) != list(student_action.prompt_ids):
                raise ValueError("Cross-tokenizer scoring requires the recorded student prompt IDs and messages to match")
            text_bytes, student_boundaries = _byte_boundaries(self.student.tokenizer, student_action.target_ids)
            if not text_bytes:
                raise ValueError("Sampled action contains no bytes to align")
            if cached is None:
                assert teacher is not None
                teacher_boundaries, teacher_logps = self._live_cross_tokenizer_scores(teacher, sample, text_bytes)
            else:
                teacher_boundaries, teacher_logps = self._cached_cross_tokenizer_scores(cached, text_bytes)
            with torch.no_grad():
                # Rescore the same deterministic student policy used for the backward pass.
                model = self.student.model
                was_training = model.training
                model.train()
                try:
                    student_logps = self._score_tokens(self.student, student_action)
                finally:
                    model.train(was_training)

                shared = sorted(student_boundaries.keys() & teacher_boundaries.keys())
                start_s = start_t = start_byte = 0
                weights = torch.empty_like(student_logps)
                for end_byte in shared:
                    end_s, end_t = student_boundaries[end_byte], teacher_boundaries[end_byte]
                    size = end_byte - start_byte
                    gap = student_logps[start_s:end_s].sum() - teacher_logps[start_t:end_t].sum()
                    losses.append(0.5 * gap.square() / size)
                    # Differentiate the span loss via a second pass of bounded token chunks.
                    weights[start_s:end_s] = -gap / size
                    start_s, start_t, start_byte = end_s, end_t, end_byte
            aligned_bytes += len(text_bytes)
            aligned_spans += len(shared)
            position_weights.append(weights)
            weighted_actions.append((student_action, 1.0))
        loss_value = (torch.stack(losses).sum() / aligned_bytes).item()
        metrics = self._update(
            weighted_actions, aligned_bytes, _cross_entropy,
            position_weights=position_weights, started=started,
        )
        return replace(metrics, loss=loss_value, aligned_bytes=aligned_bytes, aligned_spans=aligned_spans)

    def _live_cross_tokenizer_scores(
        self, teacher: ModelBackend, sample: CrossTokenizerAction, text_bytes: bytes,
    ) -> tuple[dict[int, int], torch.Tensor]:
        teacher_ids = teacher.action_ids(text_bytes.decode("utf-8"), append_eos=False)
        teacher_bytes, boundaries = _byte_boundaries(teacher.tokenizer, teacher_ids)
        if teacher_bytes != text_bytes:
            raise ValueError("Teacher retokenization changed the sampled action bytes")
        teacher_action = ActionExample(teacher.prompt_ids(sample.messages), teacher_ids)
        if not teacher_action.prompt_ids:
            raise ValueError("Cross-tokenizer scoring requires a nonempty teacher prefix")
        with teacher.execution_lock, torch.no_grad():
            logps = self._score_tokens(teacher, teacher_action).to(self.student.device)
        return boundaries, logps

    def _cached_cross_tokenizer_scores(
        self, cached: CachedCrossTokenizerAction, text_bytes: bytes,
    ) -> tuple[dict[int, int], torch.Tensor]:
        if cached.teacher_text.encode("utf-8") != text_bytes:
            raise ValueError("Cached teacher text must match the sampled action bytes")
        offsets, logprobs = cached.teacher_byte_offsets, cached.teacher_logprobs
        if not offsets or len(offsets) != len(logprobs):
            raise ValueError("Cached teacher scores require one byte offset per token log probability")
        if (
            any(not isinstance(offset, int) or isinstance(offset, bool) for offset in offsets)
            or offsets[0] <= 0
            or any(start >= end for start, end in pairwise(offsets))
            or offsets[-1] != len(text_bytes)
        ):
            raise ValueError(
                "Cached teacher byte offsets must be positive and strictly increasing, ending at the UTF-8 byte length"
            )
        if any(not math.isfinite(score) or score > 0 for score in logprobs):
            raise ValueError("Cached teacher log probabilities must be finite and nonpositive")
        boundaries = {offset: index for index, offset in enumerate(offsets, 1)}
        return boundaries, torch.tensor(logprobs, device=self.student.device, dtype=torch.float32)

    def score_cached_opd(
        self,
        action: ActionExample,
        teacher: str,
        *,
        shift: tuple[str, str] | None = None,
    ) -> tuple[CachedOPDAction, int]:
        """Score the starting student and endpoint or (anchor, precursor) shift before training."""
        self._validate_action(action)
        behavior, target = [], []
        chunks = 0
        student = self.student
        with student.execution_lock, torch.no_grad():
            was_training = student.model.training
            student.model.eval()
            try:
                for inputs, positions, targets in self._chunks(action, student.device):
                    behavior.append(_selected_logps(student.action_logits(inputs, positions), targets))
                    with student.scoring_teacher(teacher) as backend:
                        target_logits = backend.action_logits(inputs, positions)
                    if shift is not None:
                        anchor, precursor = shift
                        target_logits = target_logits.to(dtype=torch.float32, copy=True)
                        with student.scoring_teacher(precursor) as backend:
                            target_logits.sub_(backend.action_logits(inputs, positions))
                        with student.scoring_teacher(anchor) as backend:
                            target_logits.add_(backend.action_logits(inputs, positions))
                    target.append(_selected_logps(target_logits, targets))
                    del target_logits
                    chunks += 1
            finally:
                student.model.train(was_training)
        cached = CachedOPDAction(action, tuple(torch.cat(behavior).tolist()), tuple(torch.cat(target).tolist()))
        cached.validate_scores()
        return cached, chunks

    def cached_opd_step(
        self, actions: Sequence[CachedOPDAction], *, regulation: AdvantageRegulation,
        ratio_diagnostics: dict[str, float | int] | None = None,
    ) -> StepMetrics:
        """Apply one clipped policy-gradient update using only cached scores and student logits."""
        if regulation not in {"raw", "clip", "log"}:
            raise ValueError(f"Unknown advantage regulation: {regulation!r}")
        weights, scores = [], []
        for sample in actions:
            sample.validate_scores()
            weights.append((sample.action, 1.0))
            behavior, target = torch.tensor(
                (sample.behavior_logps, sample.target_logps), dtype=torch.float32, device=self.student.device,
            ).unbind()
            advantage = target - behavior
            if regulation == "clip":
                advantage = advantage.clamp(-2.0, 2.0)
            elif regulation == "log":
                advantage = advantage.sign() * advantage.abs().log1p()
            scores.append((behavior, advantage))

        log_ratios = []

        def chunk_loss(index, chunk, logits, targets):
            behavior, advantage = scores[index]
            start = chunk * self.chunk_tokens
            span = slice(start, start + len(targets))
            current = _selected_logps(logits, targets)
            log_ratios.append(current.detach() - behavior[span])
            return _cached_opd_loss(current, behavior[span], advantage[span])

        def check_ratios():
            diagnostics = _opd_ratio_diagnostics(torch.cat(log_ratios))
            if ratio_diagnostics is not None:
                ratio_diagnostics.update(diagnostics)

        with self.student.execution_lock:
            return self._update(
                weights, sum(len(action.target_ids) for action, _ in weights), chunk_loss=chunk_loss, training=False,
                before_step=check_ratios,
            )

    def rl_step(
        self,
        rollouts: Sequence[RewardedRollout],
        *,
        temperature: float,
        group_baseline: bool = False,
        token_level_loss: bool = False,
        clip_low: float | None = None,
        clip_high: float | None = None,
    ) -> StepMetrics:
        """Average reward-weighted action log probability sums across rollouts.

        Use fresh stochastic ModelBackend generations at the supplied positive
        temperature. Use `group_baseline=True` for independent rollouts from
        the same task to subtract the other rollouts' mean reward (unnormalized
        LOO / Dr. GRPO). Set `token_level_loss=True` for DAPO token-level PG
        normalization and `clip_low`/`clip_high` (e.g. 0.20 / 0.28) for DAPO
        Clip-Higher asymmetric ratio clipping.
        """
        if self.student.constrain_actions:
            raise ValueError("Policy-gradient rollouts require full-softmax sampling with constrain_actions=False")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Policy-gradient rollouts require a finite, positive sampling temperature")
        if not rollouts or any(not rollout.actions or not math.isfinite(rollout.reward) for rollout in rollouts):
            raise ValueError("Each RL rollout must have recorded actions and a finite visible reward")
        if (clip_low is None) != (clip_high is None):
            raise ValueError("clip_low and clip_high must either both be set or both be None")
        if clip_low is not None and clip_high is not None:
            if not (math.isfinite(clip_low) and clip_low > 0 and math.isfinite(clip_high) and clip_high > 0):
                raise ValueError("clip_low and clip_high must be finite positive floats")
        count = len(rollouts)
        rewards = [rollout.reward for rollout in rollouts]
        advantages = rewards
        if group_baseline and count > 1:
            centered = [reward - rewards[0] for reward in rewards]
            centered_sum = math.fsum(centered)
            advantages = [reward - (centered_sum - reward) / (count - 1) for reward in centered]
        weighted_actions = [
            (action, advantage)
            for rollout, advantage in zip(rollouts, advantages, strict=True)
            for action in rollout.actions
        ]
        normalizer = (
            sum(len(action.target_ids) for action, _ in weighted_actions)
            if token_level_loss
            else count
        )
        reward_mean = math.fsum(rewards) / count

        if clip_low is not None and clip_high is not None:
            action_advs = [adv for _, adv in weighted_actions]
            unit_actions = [(action, 1.0) for action, _ in weighted_actions]
            device = self.student.device
            with self.student.execution_lock:
                behavior: list[torch.Tensor] = []
                with torch.no_grad():
                    for action, _ in unit_actions:
                        self._validate_action(action)
                        behavior.append(
                            torch.cat([
                                _selected_logps(self.student.action_logits(inputs, positions).float() / temperature, targets)
                                for inputs, positions, targets in self._chunks(action, device)
                            ])
                        )

                def dapo_chunk_loss(index: int, chunk: int, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                    start = chunk * self.chunk_tokens
                    span = slice(start, start + len(targets))
                    current = _selected_logps(logits.float() / temperature, targets)
                    old = behavior[index][span]
                    adv = action_advs[index]
                    log_ratio = (current - old).clamp(-OPD_MAX_LOG_RATIO, OPD_MAX_LOG_RATIO)
                    ratio = log_ratio.exp()
                    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
                    return -torch.minimum(ratio * adv, clipped * adv).sum()

                return self._update(unit_actions, normalizer, chunk_loss=dapo_chunk_loss, reward_mean=reward_mean)

        def tempered_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return _cross_entropy(logits.float() / temperature, targets)

        with self.student.execution_lock:
            return self._update(weighted_actions, normalizer, tempered_ce, reward_mean=reward_mean)

    def _require_matched_teacher(self, teacher: ModelBackend) -> None:
        if teacher.trainable:
            raise ValueError("The separate teacher backend must be frozen")
        student_tokenizer = self.student.tokenizer
        teacher_tokenizer = teacher.tokenizer
        if (
            teacher.vocab_size != self.student.vocab_size
            or student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab()
            or set(student_tokenizer.all_special_ids) != set(teacher_tokenizer.all_special_ids)
        ):
            raise ValueError("Action KL requires identical token-to-ID mapping, special IDs and output vocabulary size")

    def _teacher_logits(
        self, teacher: ModelBackend | str, inputs: torch.Tensor, positions: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(teacher, str):
            with self.student.scoring_teacher(teacher) as backend:
                return backend.action_logits(inputs, positions)
        with teacher.execution_lock, torch.no_grad():
            return teacher.action_logits(inputs.to(teacher.device), positions.to(teacher.device)).to(inputs.device)

    def _score_tokens(self, backend: ModelBackend, action: ActionExample) -> torch.Tensor:
        return torch.cat([
            _selected_logps(backend.action_logits(inputs, positions), targets)
            for inputs, positions, targets in self._chunks(action, backend.device)
        ])

    def _chunks(self, action: ActionExample, device: torch.device):
        ids = torch.tensor(
            [list(action.prompt_ids) + list(action.target_ids)], device=device, dtype=torch.long,
        )
        first = len(action.prompt_ids) - 1
        for start in range(first, ids.shape[1] - 1, self.chunk_tokens):
            stop = min(start + self.chunk_tokens, ids.shape[1] - 1)
            yield ids[:, :stop], torch.arange(start, stop, device=device), ids[0, start + 1:stop + 1]

    def _validate_action(self, action: ActionExample) -> None:
        if not action.prompt_ids or not action.target_ids:
            raise ValueError("Every action needs a nonempty prompt and target")
        for ids in (action.prompt_ids, action.target_ids):
            if min(ids) < 0 or max(ids) >= self.student.vocab_size:
                raise ValueError("Action token IDs must be in the student vocabulary")

    def _start_step(self) -> float:
        device = self.student.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        return perf_counter()

    def _update(
        self,
        weighted_actions: Sequence[tuple[ActionExample, float]],
        normalizer: int,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        *,
        teacher: ModelBackend | str | tuple[str, ...] | None = None,
        reward_mean: float | None = None,
        position_weights: Sequence[torch.Tensor] | None = None,
        chunk_loss: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        training: bool = True,
        started: float | None = None,
        auxiliary_backward: Callable[[], None] | None = None,
        auxiliary_diagnostics: dict[str, float | None] | None = None,
        before_step: Callable[[], None] | None = None,
        base_kl_weight: float = 0.0,
    ) -> StepMetrics:
        if not weighted_actions or normalizer <= 0:
            raise ValueError("An update requires at least one nonempty action")
        for action, weight in weighted_actions:
            self._validate_action(action)
            if not math.isfinite(weight):
                raise ValueError("Action weight must be finite")

        device = self.student.device
        cuda = device.type == "cuda"
        if started is None:
            started = self._start_step()
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        model = self.student.model
        was_training = model.training
        if base_kl_weight:
            mixed_modes = [(module, module.training) for module in model.modules() if module.training != was_training]
            total_base_kl = torch.zeros_like(total_loss)
            base_teacher_seconds = 0.0
            base_teacher_events = []
            stream = torch.cuda.current_stream(device) if cuda else None
        self.optimizer.zero_grad(set_to_none=True)
        model.train(training)
        try:
            for index, (action, weight) in enumerate(weighted_actions):
                action_teacher = teacher[index] if isinstance(teacher, tuple) else teacher
                for chunk, (inputs, positions, targets) in enumerate(self._chunks(action, device)):
                    if action_teacher is not None:
                        targets = self._teacher_logits(action_teacher, inputs, positions)
                    if base_kl_weight:
                        if cuda:
                            teacher_start = torch.cuda.Event(enable_timing=True)
                            teacher_end = torch.cuda.Event(enable_timing=True)
                            teacher_start.record(stream)
                        else:
                            teacher_started = perf_counter()
                        with self.student.scoring_base():
                            base_logits = self.student.action_logits(inputs, positions)
                        if cuda:
                            teacher_end.record(stream)
                            base_teacher_events.append((teacher_start, teacher_end))
                        else:
                            base_teacher_seconds += perf_counter() - teacher_started
                    logits = self.student.action_logits(inputs, positions)
                    if chunk_loss is not None:
                        loss = chunk_loss(index, chunk, logits, targets)
                    elif position_weights is not None:
                        start = chunk * self.chunk_tokens
                        weights = position_weights[index][start:start + len(positions)]
                        loss = -_selected_logps(logits, targets).dot(weights)
                    else:
                        assert loss_fn is not None
                        loss = loss_fn(logits, targets)
                    if base_kl_weight:
                        kl = action_kl(logits, base_logits, direction="forward")
                        total_base_kl += kl.detach()
                        loss = loss + base_kl_weight * kl
                        del base_logits, kl
                    loss = loss * (weight / normalizer)
                    loss.backward()
                    total_loss += loss.detach()
                    del logits, targets, loss
            if base_kl_weight and not torch.stack((total_loss, total_base_kl)).isfinite().all().item():
                raise ValueError("Base KL SFT encountered a nonfinite loss")
            if chunk_loss is not None and not torch.isfinite(total_loss).item():
                raise ValueError("Cached OPD encountered a nonfinite student log probability or loss")
            if before_step is not None:
                before_step()
            if auxiliary_backward is not None:
                kl_gradients = None
                if auxiliary_diagnostics is not None:
                    kl_gradients = [p.grad.detach().clone() if p.grad is not None else None for p in self._parameters]
                auxiliary_backward()
                if kl_gradients is not None:
                    auxiliary_diagnostics.update(_gradient_diagnostics(self._parameters, kl_gradients, device))
                    del kl_gradients
                if self._auxiliary_parameters:
                    torch.nn.utils.clip_grad_norm_(
                        self._auxiliary_parameters, self.max_grad_norm, error_if_nonfinite=True,
                    )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self._parameters, self.max_grad_norm, error_if_nonfinite=True,
            ).item()
            if any(weight != 0 for _, weight in weighted_actions):
                self.optimizer.step()
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            model.train(was_training)
            if base_kl_weight:
                for module, mode in mixed_modes:
                    module.training = mode

        loss_value = total_loss.item()
        if cuda:
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        target_tokens = sum(len(action.target_ids) for action, _ in weighted_actions)
        metrics = StepMetrics(
            loss=loss_value,
            gradient_norm=gradient_norm,
            prompt_tokens=sum(len(action.prompt_ids) for action, _ in weighted_actions),
            target_tokens=target_tokens,
            seconds=seconds,
            tokens_per_second=target_tokens / seconds,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0,
            reward_mean=reward_mean,
        )
        if base_kl_weight:
            if cuda:
                base_teacher_seconds = sum(start.elapsed_time(end) for start, end in base_teacher_events) / 1000
            return BaseKLSFTMetrics(
                **vars(metrics), base_kl_loss=(total_base_kl / normalizer).item(),
                base_kl_teacher_seconds=base_teacher_seconds,
            )
        return metrics


@torch.no_grad()
def _gradient_diagnostics(parameters, kl_gradients, device) -> dict[str, float | None]:
    kl_squared, aux_squared, dot = torch.zeros(3, device=device, dtype=torch.float32).unbind()
    for parameter, before in zip(parameters, kl_gradients, strict=True):
        if parameter.grad is None:
            continue
        joint = parameter.grad.float().reshape(-1)
        if before is None:
            aux_squared.add_(joint.dot(joint))
            continue
        kl = before.float().reshape(-1)
        delta = joint - kl
        kl_squared.add_(kl.dot(kl))
        aux_squared.add_(delta.dot(delta))
        dot.add_(kl.dot(delta))
    kl_norm, aux_norm, dot_value = torch.stack((kl_squared.sqrt(), aux_squared.sqrt(), dot)).tolist()
    return {
        "kl_norm": kl_norm, "aux_norm": aux_norm,
        "aux_to_kl_norm_ratio": aux_norm / kl_norm if kl_norm else None,
        "cosine": max(-1.0, min(1.0, dot_value / (kl_norm * aux_norm))) if kl_norm and aux_norm else None,
    }


def _cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float(), targets, reduction="sum")


def _trl_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    from trl.trainer.utils import selective_log_softmax

    return -selective_log_softmax(logits.float(), targets).sum()


def _selected_logps(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -F.cross_entropy(logits.float(), targets, reduction="none")


def _opd_ratio_diagnostics(log_ratios: torch.Tensor) -> dict[str, float | int]:
    """Use uncapped max-scaled weights for Kish ESS and the loss cap for ratio min/max."""
    log_ratios = log_ratios.to(torch.float64)
    lower, upper = map(math.log, OPD_RATIO_BOUNDS)
    low, high = torch.aminmax(log_ratios)
    scaled = (log_ratios - high).exp()
    ess = scaled.sum().square() / scaled.square().sum()
    outside = ((log_ratios < lower) | (log_ratios > upper)).sum().to(torch.float64)
    ratio_low, ratio_high = torch.stack((low, high)).clamp(max=OPD_MAX_LOG_RATIO).exp().unbind()
    minimum, maximum, log_min, log_max, outside_count, kish_ess = torch.stack(
        (ratio_low, ratio_high, low, high, outside, ess),
    ).tolist()
    if not all(math.isfinite(value) for value in (minimum, maximum, log_min, log_max, outside_count, kish_ess)):
        raise ValueError("Cached OPD encountered a nonfinite importance ratio")
    count = log_ratios.numel()
    return {"token_count": count, "ratio_min": minimum, "ratio_max": maximum,
            "log_ratio_min": log_min, "log_ratio_max": log_max, "outside_clip_count": int(outside_count),
            "outside_clip_fraction": outside_count / count, "kish_ess": kish_ess, "kish_ess_fraction": kish_ess / count}


def _cached_opd_loss(
    current_logps: torch.Tensor, behavior_logps: torch.Tensor, advantage: torch.Tensor,
) -> torch.Tensor:
    ratio = (current_logps - behavior_logps.detach()).clamp(max=OPD_MAX_LOG_RATIO).exp()
    advantage = advantage.detach()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(*OPD_RATIO_BOUNDS) * advantage)
    return loss.masked_fill(~current_logps.isfinite(), torch.nan).sum()


def _byte_boundaries(tokenizer, token_ids: Sequence[int]) -> tuple[bytes, dict[int, int]]:
    from tokenizers.decoders import ByteLevel
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not token_ids or backend is None or not isinstance(backend.decoder, ByteLevel):
        raise ValueError("Byte alignment requires nonempty actions and a fast ByteLevel tokenizer")
    added_ids = set(tokenizer.get_added_vocab().values()) | set(tokenizer.all_special_ids)
    if added_ids.intersection(token_ids):
        raise ValueError("Byte alignment requires action content without added or special tokens")
    byte_decoder = {symbol: value for value, symbol in bytes_to_unicode().items()}
    data = bytearray()
    offsets = []
    for piece in tokenizer.convert_ids_to_tokens(list(token_ids)):
        try:
            data.extend(byte_decoder[character] for character in piece)
        except (KeyError, TypeError) as error:
            raise ValueError("Action token has no ByteLevel byte representation") from error
        offsets.append(len(data))
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Sampled action is incomplete or invalid UTF-8") from error
    boundaries = {
        offset: index for index, offset in enumerate(offsets, 1)
        if offset == len(data) or data[offset] & 0xC0 != 0x80
    }
    return bytes(data), boundaries
