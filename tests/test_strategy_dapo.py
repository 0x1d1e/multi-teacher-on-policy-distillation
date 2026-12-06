"""Unit tests for StraTA strategy selection, GRESO streak filtering, DAPO rl_step, and Strata CAST wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from mopd.strategy import (
    GresoStreakFilter,
    extract_strategy,
    farthest_point_select,
    judgment_penalty,
    strategy_advantages,
    strategy_prompt,
    strip_strategy,
    top_delta_reward,
)
from mopd.training import ActionExample, ActionTrainer, RewardedRollout


def test_strategy_extract_strip_and_prompt() -> None:
    raw = "Preface <strategy> Inspect failing test, patch parser, re-run pytest. </strategy> Action"
    assert extract_strategy(raw) == "Inspect failing test, patch parser, re-run pytest."
    assert strip_strategy(raw) == "Preface  Action"
    assert extract_strategy("no tags here") is None
    msgs = strategy_prompt([{"role": "system", "content": "sys"}], max_tokens=120)
    assert len(msgs) == 2
    assert "<strategy>" in msgs[-1]["content"]
    assert "120" in msgs[-1]["content"]


def test_farthest_point_select_diverse() -> None:
    cands = [
        "Inspect parser.py and fix regex matching for nested brackets",
        "Inspect parser.py and fix regex matching for nested braces",
        "Rewrite database migration SQL schema and index columns",
        "Profile CUDA kernel memory bandwidth and warp occupancy",
    ]
    picked = farthest_point_select(cands, 3, seed_index=0)
    assert picked[0] == 0
    assert len(picked) == 3
    # Near-duplicate candidate 1 should be skipped in favor of distinct candidates 2 and 3.
    assert set(picked) == {0, 2, 3}


def test_strategy_advantages_and_judgment_penalty() -> None:
    assert top_delta_reward([0.0, 0.2, 1.0, 0.8], top_delta=0.5) == pytest.approx(0.9)
    advs = strategy_advantages([[1.0, 1.0], [0.0, 0.0]], top_delta=0.5)
    assert advs == pytest.approx([1.0, -1.0])
    assert strategy_advantages([[0.5, 0.5], [0.5, 0.5]]) == [0.0, 0.0]
    assert judgment_penalty([True, False, False, True], kappa=0.1) == pytest.approx(0.2)


def test_greso_streak_filter() -> None:
    f = GresoStreakFilter(streak_threshold=2, keep_prob=0.0, seed=42)
    assert not f.should_skip("t1")
    f.record("t1", zero_variance=True)
    assert not f.should_skip("t1")
    f.record("t1", zero_variance=True)
    assert f.should_skip("t1")
    f.record("t1", zero_variance=False)
    assert f.streak("t1") == 0
    assert not f.should_skip("t1")


class _TinyModel(torch.nn.Module):
    def __init__(self, vocab: int = 8) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)


class _TinyBackend:
    def __init__(self, vocab: int = 8) -> None:
        from threading import Lock

        self.model = _TinyModel(vocab)
        self.vocab_size = vocab
        self.device = torch.device("cpu")
        self.constrain_actions = False
        self.trainable = True
        self.execution_lock = Lock()

    def action_logits(self, inputs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)[0, positions]


def test_dapo_rl_step_clip_higher_and_token_level() -> None:
    backend = _TinyBackend(vocab=8)
    trainer = ActionTrainer(backend, learning_rate=1e-2, chunk_tokens=4)
    r1 = RewardedRollout([ActionExample([1, 2], [3, 4, 5])], reward=1.0)
    r2 = RewardedRollout([ActionExample([1, 2], [5, 6])], reward=0.0)
    metrics = trainer.rl_step(
        [r1, r2],
        temperature=1.0,
        group_baseline=True,
        token_level_loss=True,
        clip_low=0.20,
        clip_high=0.28,
    )
    assert math.isfinite(metrics.loss)
    assert metrics.target_tokens == 5
    assert metrics.reward_mean == pytest.approx(0.5)


def test_pmopd_cast_strata_score_wiring(tmp_path) -> None:
    import scripts.pmopd_cast as pmopd_cast

    cfg = tmp_path / "strata.json"
    cfg.write_text("{}")
    episodes = [
        {
            "source_row": 0,
            "task_id": "t1",
            "domain": "coding",
            "actions": [
                {
                    "turn": 0,
                    "teacher_prompt_ids": [10, 11],
                    "teacher_target_ids": [12, 13],
                }
            ],
        }
    ]
    evidence = MagicMock()
    evidence.path = tmp_path
    (tmp_path / "teacher_scores.jsonl").write_text("{}\n")

    fake_scorer = MagicMock()
    fake_scorer.__enter__.return_value = fake_scorer
    fake_scorer.score_action.return_value = [-0.5, -0.25]

    args = SimpleNamespace(strata_config=cfg, strata_short_read=1024, chunk_tokens=32)
    adapter = {"path": tmp_path, "sha256": "abc"}

    with (
        patch("mopd.strata_backend.StrataLogprobScorer", return_value=fake_scorer),
        patch.object(pmopd_cast, "_verify_adapter"),
    ):
        res = pmopd_cast._score(args, evidence, SimpleNamespace(), {}, adapter, episodes, {"aligned_actions": 1})

    assert res["scoring_backend"] == "strata_logpos"
    assert episodes[0]["actions"][0]["teacher_logps"] == [-0.5, -0.25]
    fake_scorer.score_action.assert_called_once_with([10, 11], [12, 13])
