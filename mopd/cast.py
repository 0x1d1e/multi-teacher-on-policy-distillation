"""Credit assignment on fixed cross-tokenizer spans for the Stage 2 ablation."""

from __future__ import annotations

import math
from itertools import pairwise
from types import SimpleNamespace

import torch

from .training import ActionTrainer, _cached_opd_loss, _selected_logps

CREDIT_TOKENS = 6
ARMS = ("uniform", "cast")


def validate_logps(logps, count):
    minimum = torch.finfo(torch.float32).min
    if not isinstance(logps, list) or len(logps) != count or any(
        type(value) not in (float, int) or not minimum <= value <= 0 for value in logps
    ):
        raise ValueError("Expected one finite nonpositive FP32 log probability per scored token")


def project_teacher_logps(logps, spans):
    """Spread each shared span's teacher log probability across its student tokens."""
    projected = []
    start_student = start_teacher = 0
    for _, end_student, end_teacher in spans:
        width = end_student - start_student
        projected.extend([math.fsum(logps[start_teacher:end_teacher]) / width] * width)
        start_student, start_teacher = end_student, end_teacher
    return projected


def credit_advantages(projected, behavior, entropy, arm):
    """Allocate each consecutive six-token chunk's advantage, including its tail."""
    if arm not in ARMS or not len(projected) == len(behavior) == len(entropy):
        raise ValueError("Credit requires an arm and matched teacher, behavior and entropy vectors")
    advantages = []
    for start in range(0, len(projected), CREDIT_TOKENS):
        stop = start + CREDIT_TOKENS
        teacher_chunk = projected[start:stop]
        advantage = math.fsum(t - b for t, b in zip(teacher_chunk, behavior[start:stop], strict=True))
        if arm == "uniform":
            advantages.extend([advantage / len(teacher_chunk)] * len(teacher_chunk))
            continue
        differences = [abs(left - right) for left, right in pairwise(teacher_chunk)]
        if differences:
            delta = [differences[0], *((left + right) / 2 for left, right in pairwise(differences)), differences[-1]]
        else:
            delta = [0.0]
        floor = max(math.fsum(delta) / len(delta), 0.1)
        weights = [max(h, 1e-8) / (d + floor) for h, d in zip(entropy[start:stop], delta, strict=True)]
        total = math.fsum(weights)
        advantages.extend(advantage * (weight / total) for weight in weights)
    return advantages


@torch.no_grad()
def score_action(backend, action, chunk_tokens, *, with_entropy=False):
    """Score temperature-1 selected tokens in FP32, optionally with full-softmax entropy."""
    selected, entropies = [], []
    # The chunk iterator only needs chunk_tokens, including when the teacher has no optimizer.
    chunks = ActionTrainer._chunks(SimpleNamespace(chunk_tokens=chunk_tokens), action, backend.device)
    with backend.execution_lock:
        was_training = backend.model.training
        backend.model.eval()
        try:
            for inputs, positions, targets in chunks:
                logits = backend.action_logits(inputs, positions)
                if with_entropy:
                    logps = logits.log_softmax(dim=-1, dtype=torch.float32)
                    selected.append(logps.gather(-1, targets[:, None]).squeeze(-1))
                    entropies.append(-(logps.exp() * logps).masked_fill(logps.isneginf(), 0).sum(dim=-1))
                    del logps
                else:
                    selected.append(_selected_logps(logits, targets))
                del logits
        finally:
            backend.model.train(was_training)
    logps = torch.cat(selected).tolist()
    validate_logps(logps, len(action.target_ids))
    entropy = torch.cat(entropies).tolist() if with_entropy else []
    if any(not math.isfinite(value) or value < 0 for value in entropy):
        raise ValueError("Expected finite nonnegative student entropy")
    return logps, entropy


def credit_step(trainer, actions, behavior, advantages):
    """Apply the cached OPD PPO objective normalized by aligned student tokens."""
    scores = [torch.tensor((logps, credit), dtype=torch.float32, device=trainer.student.device)
              for logps, credit in zip(behavior, advantages, strict=True)]

    def chunk_loss(index, chunk, logits, targets):
        start = chunk * trainer.chunk_tokens
        logps, credit = scores[index][:, start:start + len(targets)]
        return _cached_opd_loss(_selected_logps(logits, targets), logps, credit)

    with trainer.student.execution_lock:
        return trainer._update(
            [(action, 1.0) for action in actions], sum(len(action.target_ids) for action in actions),
            chunk_loss=chunk_loss, training=False,
        )
