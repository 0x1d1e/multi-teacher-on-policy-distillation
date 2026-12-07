"""Regression tests for Pi strict verification, enforced external gate, and LoRA/KL wiring."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_external_gate as gate
from scripts import mine_pi_trajectories as pi_miner


def test_pi_pass_regex_rejects_bare_ok_and_accepts_real_verifiers() -> None:
    assert not pi_miner._PASS_OBS_RE.search("looks ok to me, proceeding")
    assert not pi_miner._PASS_OBS_RE.search("status: ok_maybe")
    assert pi_miner._PASS_OBS_RE.search("12 passed in 0.41s")
    assert pi_miner._PASS_OBS_RE.search("test result: ok. 5 passed; 0 failed")
    assert pi_miner._PASS_OBS_RE.search("Command exited with code 0")
    assert pi_miner._PASS_OBS_RE.search("OK (3 tests)")


def test_external_promotion_gate_blocks_missing_and_regressions() -> None:
    incomplete = {"deepswe": {"score": 0.35}}
    res_missing = gate.evaluate_promotion_gate(incomplete)
    assert not res_missing["promoted"]
    assert len(res_missing["reasons"]) == 7

    full_base = {s: {"score": 0.40} for s in gate.REQUIRED_EXTERNAL_SUITES}
    full_reg = {s: {"score": 0.40} for s in gate.REQUIRED_EXTERNAL_SUITES}
    full_reg["bfcl"] = {"score": 0.38}
    res_reg = gate.evaluate_promotion_gate(full_reg, baseline_scores=full_base)
    assert not res_reg["promoted"]
    assert any("bfcl:regression" in r for r in res_reg["reasons"])

    full_win = {s: {"score": 0.42} for s in gate.REQUIRED_EXTERNAL_SUITES}
    res_win = gate.evaluate_promotion_gate(full_win, baseline_scores=full_base)
    assert res_win["promoted"]
    assert res_win["reasons"] == []
