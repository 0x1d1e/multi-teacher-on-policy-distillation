"""Credit assignment on fixed cross-tokenizer spans for the Stage 2 ablation."""

from __future__ import annotations

import math
from itertools import pairwise
from types import SimpleNamespace

import torch

from .training import ActionTrainer, _byte_boundaries, _cached_opd_loss, _selected_logps

CREDIT_TOKENS = 6
ENTROPY_FLOOR = 1e-8
DELTA_FLOOR = 0.1
SINGLETON_DELTA = 0.0
ARMS = ("uniform", "cast")


def visible_byte_boundaries(tokenizer, token_ids):
    """Map visible added token text to ByteLevel pieces before checking boundaries."""
    added_ids = set(tokenizer.get_added_vocab().values()).intersection(token_ids)
    if not added_ids:
        return _byte_boundaries(tokenizer, token_ids)

    from transformers.convert_slow_tokenizer import bytes_to_unicode

    byte_encoder = bytes_to_unicode()
    added_tokens = getattr(tokenizer, "added_tokens_decoder", {})
    added_pieces = {}
    for token_id in added_ids:
        token = added_tokens.get(token_id)
        if token is None or not token.content or token.special or token_id in tokenizer.all_special_ids:
            raise ValueError("Byte alignment requires visible nonspecial added tokens")
        added_pieces[token_id] = "".join(byte_encoder[byte] for byte in token.content.encode("utf-8"))

    def convert_pieces(ids):
        pieces = tokenizer.convert_ids_to_tokens(ids)
        return [added_pieces.get(token_id, piece) for token_id, piece in zip(ids, pieces, strict=True)]

    # Reuse the legacy decoder with literal added text represented in its byte alphabet.
    byte_view = SimpleNamespace(
        backend_tokenizer=getattr(tokenizer, "backend_tokenizer", None),
        get_added_vocab=dict,
        all_special_ids=tokenizer.all_special_ids,
        convert_ids_to_tokens=convert_pieces,
    )
    return _byte_boundaries(byte_view, token_ids)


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
            delta = [SINGLETON_DELTA]
        floor = max(math.fsum(delta) / len(delta), DELTA_FLOOR)
        weights = [max(h, ENTROPY_FLOOR) / (d + floor) for h, d in zip(entropy[start:stop], delta, strict=True)]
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


def credit_step(trainer, actions, behavior, advantages, *, anchor_coefficient: float = 0.0, kl_out: dict | None = None):
    """Apply the cached OPD PPO objective normalized by aligned student tokens."""
    anchor = float(anchor_coefficient)
    if anchor < 0.0 or not math.isfinite(anchor):
        raise ValueError("anchor_coefficient must be finite and >= 0")
    scores = [torch.tensor((logps, credit), dtype=torch.float32, device=trainer.student.device)
              for logps, credit in zip(behavior, advantages, strict=True)]
    kl_sums: list[float] = []
    tok_counts: list[int] = []

    def chunk_loss(index, chunk, logits, targets):
        start = chunk * trainer.chunk_tokens
        logps, credit = scores[index][:, start:start + len(targets)]
        cur = _selected_logps(logits, targets)
        loss = _cached_opd_loss(cur, logps, credit)
        log_r = (logps.detach() - cur).clamp(-20.0, 20.0)
        kl = torch.expm1(log_r) - log_r
        kl_val = kl.masked_fill(~cur.isfinite(), torch.nan).sum()
        kl_sums.append(float(kl_val.detach().item()))
        tok_counts.append(int(len(targets)))
        if anchor > 0.0:
            loss = loss + anchor * kl_val
        return loss

    with trainer.student.execution_lock:
        metrics = trainer._update(
            [(action, 1.0) for action in actions], sum(len(action.target_ids) for action in actions),
            chunk_loss=chunk_loss, training=False,
        )
    if kl_out is not None:
        total_toks = sum(tok_counts)
        kl_out["mean_kl"] = (sum(kl_sums) / total_toks) if total_toks > 0 else 0.0
    return metrics
