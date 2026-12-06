"""CPU checks for the cached same-tokenizer OPD objective and experiment path."""

import math
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from mopd import agent, data, experiments, model
from mopd.training import ActionExample, ActionTrainer, _cached_opd_loss, _opd_ratio_diagnostics

MODEL = model.SAMPLED_LOGPS_MODEL
REVISION = model.SAMPLED_LOGPS_REVISION
VOCAB_SIZE = 5


def _base_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        base = torch.nn.Sequential(torch.nn.Linear(VOCAB_SIZE, VOCAB_SIZE))
    base.name_or_path = MODEL
    return base


def _save_adapter(path, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        adapter = get_peft_model(_base_model(), LoraConfig(
            r=2, lora_alpha=2, target_modules=["0"], revision=REVISION, init_lora_weights=False,
        ))
    adapter.save_pretrained(path, safe_serialization=True)
    return path


class _CPUBackend(model.ModelBackend):
    def __init__(self, model_id, *, revision, adapter_path, trainable=False, **options):
        self.model_id = model_id
        self.revision = revision
        self.trainable = trainable
        self.local_files_only = options.get("local_files_only", True)
        self.device = torch.device("cpu")
        self.execution_lock = RLock()
        self.vocab_size = VOCAB_SIZE
        self._teacher_adapters = set()
        self.model = PeftModel.from_pretrained(_base_model(), adapter_path, is_trainable=trainable).eval()
        self.tokenizer = SimpleNamespace(save_pretrained=lambda output: None)
        self.forwards = []

    def prompt_ids(self, messages):
        return [3, len(messages) % VOCAB_SIZE]

    def action_logits(self, inputs, positions):
        self.forwards.append((self.model.active_adapter, torch.is_grad_enabled(), self.model.training))
        hidden = torch.nn.functional.one_hot(inputs, num_classes=VOCAB_SIZE).float().cumsum(dim=1)
        return self.model(hidden[0, positions])


def test_cached_opd_scores_normalize_the_shift_before_gather(tmp_path, monkeypatch):
    paths = {name: _save_adapter(tmp_path / name, seed)
             for seed, name in enumerate(("start", "teacher", "anchor", "precursor"))}
    backend = _CPUBackend(MODEL, revision=REVISION, adapter_path=paths["start"], trainable=True)
    for name in ("teacher", "anchor", "precursor"):
        backend.load_teacher_adapter(name, paths[name])
    raw_logits = backend.action_logits
    monkeypatch.setattr(backend, "action_logits", lambda *args: raw_logits(*args).bfloat16())
    trainer = ActionTrainer(backend, chunk_tokens=2)
    action = ActionExample((1, 4), (2, 4, 0))
    ids = torch.tensor([action.prompt_ids + action.target_ids])
    positions = torch.arange(1, 4)
    with torch.no_grad():
        start_logits = backend.action_logits(ids, positions)
        logits = {}
        for name in ("teacher", "anchor", "precursor"):
            with backend.scoring_teacher(name):
                logits[name] = backend.action_logits(ids, positions).float()
    shift, chunks = trainer.score_cached_opd(action, "teacher", shift=("anchor", "precursor"))
    endpoint, _ = trainer.score_cached_opd(action, "teacher")
    equal_shift, _ = trainer.score_cached_opd(action, "teacher", shift=("precursor", "precursor"))

    def selected(values):
        return values.float().log_softmax(-1)[torch.arange(3), torch.tensor(action.target_ids)]

    assert chunks == 2
    torch.testing.assert_close(torch.tensor(shift.behavior_logps), selected(start_logits))
    torch.testing.assert_close(torch.tensor(endpoint.target_logps), selected(logits["teacher"]))
    expected_shift = logits["anchor"] + (logits["teacher"] - logits["precursor"])
    torch.testing.assert_close(torch.tensor(shift.target_logps), selected(expected_shift))
    torch.testing.assert_close(torch.tensor(equal_shift.target_logps), torch.tensor(endpoint.target_logps))
    assert not torch.allclose(torch.tensor(shift.target_logps), selected(logits["teacher"]))
    assert all(not gradients and not training for _, gradients, training in backend.forwards)
    assert backend.model.active_adapter == "default" and not backend.model.training


def test_cached_opd_clipping_gradient_signs_and_bounds():
    behavior = torch.tensor([-2.0] * 6 + [-1e10], requires_grad=True)
    ratios = torch.tensor([1.0, 1.0, 1.3, 0.7, 0.7, 1.3, 1.0])
    current = (behavior.detach() + ratios.log()).requires_grad_()
    with torch.no_grad():
        current[-1] = -1.0
    advantage = torch.tensor([2.0, -2.0, 2.0, -2.0, 2.0, -2.0, -1.0], requires_grad=True)
    loss = _cached_opd_loss(current, behavior, advantage)
    ordinary = _cached_opd_loss(current[:-1], behavior[:-1], advantage[:-1])
    torch.testing.assert_close(ordinary, torch.tensor(-2.0 * (1.2 - 0.8 + 0.7 - 1.3)))
    assert math.isfinite(loss.item())
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([-2.0, 2.0, 0.0, 0.0, -1.4, 2.6, 0.0]))
    assert behavior.grad is None and advantage.grad is None


def test_cached_opd_ratio_diagnostics_use_uncapped_kish_weights():
    ratios = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    diagnostics = _opd_ratio_diagnostics(ratios.log())
    assert diagnostics["token_count"] == 3
    assert diagnostics["ratio_min"] == 0.5
    assert diagnostics["ratio_max"] == 2.0
    assert diagnostics["outside_clip_count"] == 2
    assert diagnostics["outside_clip_fraction"] == pytest.approx(2 / 3)
    ess = 3.5 ** 2 / (0.25 + 1 + 4)
    assert diagnostics["kish_ess"] == pytest.approx(ess)
    assert diagnostics["kish_ess_fraction"] == pytest.approx(ess / 3)

    extreme = _opd_ratio_diagnostics(torch.tensor([1000.0, 1001.0]))
    assert extreme["ratio_max"] == pytest.approx(math.exp(20.0))
    assert extreme["log_ratio_max"] == 1001.0
    assert extreme["kish_ess"] == pytest.approx((1 + math.exp(-1)) ** 2 / (1 + math.exp(-2)))
    with pytest.raises(ValueError, match="nonfinite importance ratio"):
        _opd_ratio_diagnostics(torch.tensor([float("-inf"), 0.0]))


@pytest.mark.parametrize("case", [
    "shift", "endpoint", "masked", "temperature", "bad_cache", "captured", "captured_optional", "strict_missing",
    "captured_bad_id", "captured_missing_row", "captured_bad_value", "captured_bad_ordinal", "captured_bad_shape",
    "captured_bad_prompt", "captured_bad_cache", "bad_target", "bad_rescore", "captured_bad_target",
    "captured_bad_rescore", "wrong_endpoint", "wrong_precursor", "wrong_model", "missing_lineage", "endpoint_lineage",
])
def test_cached_opd_cli_uses_persisted_exact_scores_before_updates(tmp_path, monkeypatch, case):
    start = _save_adapter(tmp_path / "start", 4)
    teacher = _save_adapter(tmp_path / "teacher", 5)
    anchor = _save_adapter(tmp_path / "anchor", 6)
    precursor = _save_adapter(tmp_path / "precursor", 7)
    fixtures = data.load_split("train", domain="coding", catalog="v2", limit=2, seed=3)
    monkeypatch.setattr(data, "load_split", lambda *args, **kwargs: fixtures)
    rollout = tmp_path / "rollout"
    run = tmp_path / "distill"
    backends = []
    capture = case.startswith("captured")
    lineage_path = tmp_path / "teacher_manifest.json"
    lineage = {
        "schema_version": 1, "stage": "specialist", "status": "complete", "arguments": {"domain": "coding"},
        "model": {"id": MODEL if case != "wrong_model" else "student/model", "revision": REVISION},
        "adapter": experiments._adapter_identity(anchor if case == "wrong_precursor" else precursor),
        "summary": {"adapter": experiments._adapter_identity(anchor if case == "wrong_endpoint" else teacher)},
    }
    experiments._write_json(lineage_path, lineage)

    def load(*args, **kwargs):
        backend = _CPUBackend(*args, **kwargs)
        backends.append(backend)
        return backend

    def run_episode(backend, task, *, seed, **kwargs):
        steps = []
        if task.id == fixtures[0].id:
            history = []
            for tokens in ([1, 2], [4, 0], [3], []):
                messages = agent.render_prompt(task, history)
                prompt = backend.backend.prompt_ids(messages)
                generation = agent.Generation('{"action":"test"}', tokens, prompt)
                if capture:
                    def generate(messages, **options):
                        backend.backend.last_sampled_logps = tuple(-1.25 - token / 4 for token in tokens)
                        return generation

                    backend.backend.generate = generate
                    generation = backend.generate(messages, max_new_tokens=8, temperature=1, seed=seed)
                steps.append(agent.Step(messages, generation.text, generation.token_ids, generation.prompt_ids,
                                        {"action": "test"}, "exit code 1"))
                history.append((steps[-1].raw_response, steps[-1].observation))
        return agent.Episode(task.id, seed, steps=steps, candidate_files=task.files)

    monkeypatch.setattr(model, "ModelBackend", load)
    monkeypatch.setattr(agent, "run_episode", run_episode)
    common = ["--model", MODEL, "--revision", REVISION, "--device", "cuda:0", "--quantization", "none",
              "--adapter", str(start), "--seed", "3"]
    rollout_args = ["evaluate", "--run-dir", str(rollout), "--catalog", "v2", "--split", "train", "--limit", "2",
                    "--policy", "pass@1", "--max-tokens", "8", "--max-turns", "4", "--max-seconds", "5",
                    "--temperature", "0.5" if case == "temperature" else "1", *common]
    if case == "masked":
        rollout_args.append("--constrain-actions")
    if capture:
        rollout_args.append("--record-sampled-logps")
    assert experiments.main(rollout_args) == 0
    trace_path = rollout / "candidates.jsonl"
    recorded = list(experiments._read_rows(trace_path))
    rollout_manifest = experiments._read_json(rollout / "manifest.json")
    if capture:
        assert rollout_manifest["sampled_logps"] == experiments._sampled_logps_protocol()
        assert recorded[1]["sampled_logps"] == []
        for turn, row in enumerate(recorded[0]["sampled_logps"]):
            step = recorded[0]["episode"]["steps"][turn]
            assert row == {"turn": turn, "prompt_ids": step["prompt_ids"], "token_ids": step["token_ids"],
                           "logps": [-1.25 - token / 4 for token in step["token_ids"]]}
    else:
        assert "sampled_logps" not in rollout_manifest and "record_sampled_logps" not in rollout_manifest["arguments"]
        assert all("sampled_logps" not in row for row in recorded)
    cache_tampering = case.removeprefix("captured_") in {"bad_cache", "bad_target", "bad_rescore"}
    if case.startswith("captured_bad_") and not cache_tampering:
        truncated_turn = recorded[0]["sampled_logps"][2]
        if case == "captured_bad_id":
            truncated_turn["token_ids"] = [2]
        if case == "captured_bad_ordinal":
            truncated_turn["turn"] = 3
        if case == "captured_bad_shape":
            truncated_turn["logps"] = []
        if case == "captured_bad_value":
            truncated_turn["logps"] = [0.01]
        if case == "captured_bad_prompt":
            step = recorded[0]["episode"]["steps"][2]
            messages = agent.render_prompt(fixtures[0].to_task())
            prompt_ids = backends[0].prompt_ids(messages)
            assert prompt_ids != step["prompt_ids"]
            step.update(messages=messages, prompt_ids=prompt_ids)
        trace_path.write_text("".join(experiments._json(row) + "\n" for row in recorded), encoding="utf-8")
    if case == "captured_missing_row":
        del recorded[1]["sampled_logps"]
        trace_path.write_text("".join(experiments._json(row) + "\n" for row in recorded), encoding="utf-8")
    objective = "endpoint" if case in {"endpoint", "endpoint_lineage"} else "shift"
    train_args = ["offline-distill", "--run-dir", str(run), "--trajectories", str(rollout), "--teacher",
                  f"coding={teacher}", "--cached-opd", objective, "--chunk-tokens", "1", "--steps", "3",
                  "--learning-rate", "0.01", *common]
    if objective == "shift":
        train_args.extend(["--shift-anchor", str(anchor), "--teacher-precursor", str(precursor), "--prefix-tokens", "3"])
    else:
        train_args.extend(["--advantage-regulation", "raw"])
    if (objective == "shift" and case != "missing_lineage") or case == "endpoint_lineage":
        train_args.extend(["--teacher-lineage", f"coding={lineage_path}"])
    if (capture and case != "captured_optional") or case == "strict_missing":
        train_args.append("--require-sampled-logps")
    if cache_tampering:
        append = experiments.Evidence.append

        def write_bad_score(self, name, row):
            if name == "cached_opd" and row["update"] == 2:
                action = row["actions"][-1]
                if case == "bad_cache":
                    action["target_logps"] = [1.0]
                elif case == "captured_bad_cache":
                    action["behavior_logps"] = [-1.0]
                else:
                    field = "target_logps" if case.endswith("bad_target") else "rescored_behavior_logps"
                    original, = action[field]
                    tampered = math.nextafter(original, -math.inf)
                    assert math.isfinite(tampered) and tampered < original <= 0
                    action[field] = [tampered]
                    if case == "bad_rescore":
                        action["behavior_logps"] = [tampered]
            append(self, name, row)

        monkeypatch.setattr(experiments.Evidence, "append", write_bad_score)
    if case not in {"shift", "endpoint", "captured", "captured_optional"}:
        with pytest.raises(SystemExit, match="1"):
            experiments.main(train_args)
        manifest = experiments._read_json(run / "manifest.json")
        assert manifest["status"] == "failed" and not (run / "updates.jsonl").exists()
        assert not (run / "adapter").exists()
        expected_error = {
            "bad_cache": "one finite nonpositive FP32 log probability",
            "captured_bad_cache": "behavior denominator does not match source",
            "bad_target": "target log probabilities do not match fresh scores",
            "captured_bad_target": "target log probabilities do not match fresh scores",
            "bad_rescore": "rescored behavior log probabilities do not match fresh scores",
            "captured_bad_rescore": "rescored behavior log probabilities do not match fresh scores",
            "captured_bad_prompt": "turn 2: prompt_ids",
            "captured_bad_id": "Invalid sampled log probability binding",
            "captured_bad_ordinal": "Invalid sampled log probability binding",
            "captured_bad_shape": "one finite nonpositive FP32 log probability",
            "captured_bad_value": "one finite nonpositive FP32 log probability",
            "captured_missing_row": "Missing or undeclared sampled log probabilities",
            "strict_missing": "captured provenance", "wrong_endpoint": "endpoint adapter SHA-256",
            "wrong_precursor": "precursor adapter SHA-256", "wrong_model": "different base checkpoint or revision",
            "missing_lineage": "--teacher-lineage are required", "endpoint_lineage": "--teacher-lineage are required",
            "temperature": "unmasked temperature-1", "masked": "unmasked temperature-1",
        }
        assert expected_error[case] in manifest["error"]
        if cache_tampering:
            assert len(backends) == 2 and len(backends[1].forwards) == 12
            assert all(not gradients for _, gradients, _ in backends[1].forwards)
        else:
            assert len(backends) == 1 and not (run / "model_loads.jsonl").exists()
        return

    assert experiments.main(train_args) == 0
    manifest = experiments._read_json(run / "manifest.json")
    assert manifest["status"] == "complete"
    spec = manifest["train_spec"]
    pass_order = ["default", "coding"]
    if objective == "shift":
        assert spec["cached_opd"]["advantage_regulation"] == "log"
        assert spec["cached_opd"]["shift_anchor"]["sha256"] == experiments._adapter_identity(anchor)["sha256"]
        assert spec["cached_opd"]["teacher_precursor"]["sha256"] == experiments._adapter_identity(precursor)["sha256"]
        recorded_lineage = spec["cached_opd"]["teacher_lineage"]["coding"]
        assert recorded_lineage["manifest_sha256"] == experiments._sha256(lineage_path)
        assert recorded_lineage["model"] == {"id": MODEL, "revision": REVISION}
        assert recorded_lineage["precursor"]["sha256"] == lineage["adapter"]["sha256"]
        assert recorded_lineage["endpoint"]["sha256"] == lineage["summary"]["adapter"]["sha256"]
        assert recorded_lineage["precursor"]["available"] and recorded_lineage["endpoint"]["available"]
        pass_order.extend(spec["cached_opd"][key]["name"] for key in ("teacher_precursor", "shift_anchor"))
    else:
        assert spec["cached_opd"]["advantage_regulation"] == "raw"
        assert "shift_anchor" not in spec["cached_opd"] and "teacher_precursor" not in spec["cached_opd"]
    assert spec["training_input"]["trace_sha256"] == experiments._sha256(rollout / "candidates.jsonl")
    assert spec["training_input"]["manifest_sha256"] == experiments._sha256(rollout / "manifest.json")
    stats = manifest["cached_opd_cache"]
    assert stats == manifest["summary"]["cached_opd"]
    cache = run / stats["path"]
    assert stats["train_spec_sha256"] == manifest["train_spec_sha256"] == experiments._text_sha256(experiments._json(spec))
    assert stats["sha256"] == experiments._sha256(cache)
    assert stats["empty_rollouts"] == 1
    rows = list(experiments._read_rows(cache))
    recorded, _ = experiments._read_rows(rollout / "candidates.jsonl")
    steps = recorded["episode"]["steps"]
    assert [(row["update"], row["source_row"], row["task_id"], row["teacher"]) for row in rows] == [
        (0, 0, fixtures[0].id, "coding"), (1, 1, fixtures[1].id, "coding"), (2, 0, fixtures[0].id, "coding"),
    ]
    assert rows[0]["actions"] == rows[2]["actions"] and rows[1]["actions"] == []
    selected = [(turn, step["prompt_ids"], step["token_ids"]) for turn, step in enumerate(steps) if step["token_ids"]]
    if objective == "shift":
        selected = [selected[0], (1, steps[1]["prompt_ids"], steps[1]["token_ids"][:1])]
    assert [(scored["turn"], scored["prompt_ids"], scored["target_ids"]) for scored in rows[0]["actions"]] == selected
    tokens = sum(len(ids) for _, _, ids in selected)
    assert stats["distinct_actions"] == len(selected)
    assert stats["score_passes"] == tokens * len(pass_order)
    assert (stats["scored_tokens"], stats["scheduled_tokens"]) == (tokens, 2 * tokens)
    assert backends[1].forwards == (
        [(name, False, False) for name in pass_order] * tokens + [("default", True, False)] * (2 * tokens)
    )
    updates = list(experiments._read_rows(run / "updates.jsonl"))
    assert [row["optimizer_step"] for row in updates] == [True, False, True]
    assert updates[1]["skip_reason"] == "no_sampled_actions" and updates[1]["ratio_diagnostics"] is None
    behavior_source = "sampled" if capture else "recomputed"
    assert spec["cached_opd"]["behavior_source"] == stats["behavior_source"] == behavior_source
    assert all(row["behavior_source"] == behavior_source for row in [*rows, *updates])
    ratios = []
    for scored in rows[0]["actions"]:
        if capture:
            expected = recorded["sampled_logps"][scored["turn"]]["logps"][:len(scored["target_ids"])]
            assert scored["behavior_logps"] == expected
        else:
            assert scored["behavior_logps"] == scored["rescored_behavior_logps"]
        ratios.extend(math.exp(current - behavior) for current, behavior in zip(
            scored["rescored_behavior_logps"], scored["behavior_logps"], strict=True,
        ))
    assert (stats["rescore_comparison"] is not None) == capture
    if capture:
        comparison = stats["rescore_comparison"]
        assert comparison["token_count"] == 2 * tokens
        assert comparison["mean_abs_logp_delta"] == pytest.approx(sum(abs(math.log(ratio)) for ratio in ratios) / tokens)
        assert comparison["max_abs_logp_delta"] == pytest.approx(max(abs(math.log(ratio)) for ratio in ratios))
        assert comparison["outside_clip_count"] == 2 * sum(not 0.8 <= ratio <= 1.2 for ratio in ratios)
    diagnostics = updates[0]["ratio_diagnostics"]
    assert diagnostics["token_count"] == tokens
    assert diagnostics["ratio_min"] == pytest.approx(min(ratios), rel=1e-6)
    assert diagnostics["ratio_max"] == pytest.approx(max(ratios), rel=1e-6)
    assert diagnostics["outside_clip_count"] == sum(not 0.8 <= ratio <= 1.2 for ratio in ratios)
    assert diagnostics["kish_ess"] == pytest.approx(sum(ratios) ** 2 / sum(ratio ** 2 for ratio in ratios))
    advantages = [target - behavior for scored in rows[0]["actions"]
                  for target, behavior in zip(scored["target_logps"], scored["behavior_logps"], strict=True)]
    if objective == "shift":
        advantages = [math.copysign(math.log1p(abs(value)), value) for value in advantages]
    terms = [min(ratio * advantage, min(1.2, max(0.8, ratio)) * advantage)
             for ratio, advantage in zip(ratios, advantages, strict=True)]
    assert updates[0]["metrics"]["loss"] == pytest.approx(-sum(terms) / tokens, rel=1e-6)
    assert all(math.isfinite(row["metrics"]["loss"]) and row["metrics"]["gradient_norm"] > 0
               for row in updates if row["optimizer_step"])
    output_path = Path(manifest["summary"]["adapter"]["path"])
    assert manifest["summary"]["adapter"]["sha256"] != experiments._adapter_identity(start)["sha256"]
    reloaded = _CPUBackend(MODEL, revision=REVISION, adapter_path=output_path)
    with torch.no_grad():
        ids, positions = torch.tensor([[3, 2, 1]]), torch.tensor([1, 2])
        torch.testing.assert_close(reloaded.action_logits(ids, positions), backends[1].action_logits(ids, positions))
