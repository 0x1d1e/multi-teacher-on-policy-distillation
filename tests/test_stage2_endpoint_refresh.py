"""CPU checks for the exact rollout branch and shared Stage 2 fork."""

import json
from types import SimpleNamespace

import pytest
import torch
from test_cached_opd import MODEL, REVISION, _CPUBackend, _base_model, _save_adapter

from mopd import agent, experiments as exp, model
from scripts import stage2_endpoint_refresh as refresh


@pytest.mark.parametrize("failure", [None, "bad_capture", "skip_update"])
def test_driver_forks_once_and_reuses_exact_scores(tmp_path, monkeypatch, failure):
    start = _save_adapter(tmp_path / "start", 4)
    teachers = {domain: _save_adapter(tmp_path / domain, seed)
                for seed, domain in enumerate(("coding", "debugging"), 5)}
    loads, generations, updates = [], [], []

    class CPUBackend(_CPUBackend):
        def __init__(self, *args, adapter_path, trainable, record_sampled_logps=False, **options):
            super().__init__(*args, adapter_path=adapter_path, trainable=trainable, **options)
            self.is_refresh = adapter_path != start and not trainable
            self.record_sampled_logps = record_sampled_logps
            self.eos_ids, self.pad_id = [0], 0
            loads.append((adapter_path, trainable, record_sampled_logps))

        def generate_until(self, messages, *, max_new_tokens, temperature, seed, deadline):
            assert not self.trainable and self.record_sampled_logps
            assert not self.model.training and self.model.active_adapter == "default"
            generations.append((self.is_refresh, max_new_tokens, temperature, seed))
            tokens = [4, 2, 3] if self.is_refresh else [1, 0]
            self.last_sampled_logps = tuple(-1.0 - token / 8 for token in tokens)
            return agent.Generation('{"action":"list"}', tokens, self.prompt_ids(messages))

    def run_episode(backend, task, *, seed, max_tokens, max_turns, max_seconds, temperature, **_):
        messages = agent.render_prompt(task)
        generation = backend.generate_until(messages, max_new_tokens=max_tokens, temperature=temperature,
                                            seed=seed, deadline=0)
        step = agent.Step(messages, generation.text, generation.token_ids, generation.prompt_ids,
                          {"action": "list"})
        termination = "token_limit" if backend.backend.is_refresh else "turn_limit"
        return agent.Episode(task.id, seed, steps=[step], candidate_files=task.files, termination=termination)

    update = refresh.ActionTrainer.cached_opd_step

    def track_update(trainer, samples, **options):
        updates.append((refresh.Fork.capture(trainer) if trainer.optimizer.state else None, samples))
        if failure == "skip_update" and len(updates) == 3:
            return None
        return update(trainer, samples, **options)

    monkeypatch.setattr(model, "ModelBackend", CPUBackend)
    monkeypatch.setattr(agent, "run_episode", run_episode)
    monkeypatch.setattr(refresh.ActionTrainer, "cached_opd_step", track_update)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    rollout, output = tmp_path / "rollouts", tmp_path / "experiment"
    model_args = ["--model", MODEL, "--revision", REVISION, "--device", "cuda:0", "--quantization", "none",
                  "--adapter", str(start)]
    assert exp.main(["evaluate", "--run-dir", str(rollout), "--catalog", "v2", "--split", "train",
                     "--policy", "pass@1", "--seed", "37", "--limit", "2", "--max-tokens", "3", "--max-turns", "1",
                     "--max-seconds", "20", "--temperature", "1", "--record-sampled-logps", *model_args]) == 0
    if failure == "bad_capture":
        path = rollout / "candidates.jsonl"
        candidates = list(exp._read_rows(path))
        candidates[0]["sampled_logps"][0]["token_ids"][0] = 3
        path.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    command = ["--trajectories", str(rollout), "--run-dir", str(output), "--steps", "2", *model_args]
    for domain, adapter in teachers.items():
        command.extend(["--teacher", f"{domain}={adapter}"])
    if failure:
        with pytest.raises(SystemExit, match="1"):
            refresh.main(command)
        manifest = exp._read_json(output / "manifest.json")
        assert manifest["status"] == "failed"
        assert manifest["exposure_comparison"]["status"] == "unmatched"
        if failure == "bad_capture":
            assert "binding" in manifest["error"] and not updates
            assert loads == [(start, False, True)]
        else:
            assert "in one step" in manifest["error"]
            assert list(exp._read_rows(output / "updates.jsonl"))[-1]["status"] == "failed"
        return

    assert refresh.main(command) == 0
    manifest = exp._read_json(output / "manifest.json")
    summary = manifest["summary"]
    fork_path = output / "phase1" / "adapter"
    assert loads == [(start, False, True), (start, True, False), (fork_path, False, True), (fork_path, True, False)]
    assert [item[1:] for item in generations[:2]] == [item[1:] for item in generations[2:]]
    assert refresh._schedule(list(exp._read_rows(rollout / "candidates.jsonl"))) == refresh._schedule(
        list(exp._read_rows(output / "refresh_candidates.jsonl")))
    assert [summary[phase]["optimizer_steps"] for phase in ("phase1", "replay", "refresh")] == [2, 2, 2]
    replay_start, refresh_start = updates[2][0], updates[4][0]
    torch.testing.assert_close(replay_start.weights, refresh_start.weights, rtol=0, atol=0)
    torch.testing.assert_close(replay_start.adamw, refresh_start.adamw, rtol=0, atol=0)
    torch.testing.assert_close(replay_start.torch_rng, refresh_start.torch_rng, rtol=0, atol=0)
    assert replay_start.python_rng == refresh_start.python_rng
    assert updates[0][1] is updates[2][1] and updates[1][1] is updates[3][1]
    assert updates[2][1][0].behavior_logps == (-1.125, -1.0)
    refreshed = updates[4][1][0]
    assert refreshed.behavior_logps == (-1.5, -1.25, -1.375)
    assert refreshed.action.target_ids == (4, 2, 3)
    fixture = refresh.load_split("train", seed=37, limit=1, catalog="v2")[0]
    teacher = CPUBackend(MODEL, revision=REVISION, trainable=True, adapter_path=fork_path)
    teacher.load_teacher_adapter(fixture.domain, teachers[fixture.domain])
    independently_scored, _ = refresh.ActionTrainer(teacher, chunk_tokens=96).score_cached_opd(
        refreshed.action, fixture.domain)
    assert refreshed.target_logps == independently_scored.target_logps
    assert refreshed.rescored_behavior_logps == independently_scored.behavior_logps
    assert summary["phase1"]["scores"]["sha256"] == summary["replay"]["cache_sha256"]
    assert summary["replay"]["new_score_passes"] == 0
    assert summary["refresh"]["scores"]["score_passes_by_policy"] == {"behavior": 2, "teacher": 2}
    assert summary["exposure_comparison"]["reasons"] == ["target_tokens"]
    assert summary["exposure_comparison"]["status"] == "unmatched"
    exposure = list(exp._read_rows(output / "exposure.jsonl"))
    assert exposure[0]["eos_ended_actions"] == exposure[2]["token_cap_clipped_actions"] == 1
    assert list(exp._read_rows(output / "updates.jsonl"))[-1]["ratio_diagnostics"]["kish_ess"] > 0
    for phase in ("replay", "refresh"):
        assert exp._adapter_identity(output / phase / "adapter")["sha256"] == summary[phase]["adapter"]["sha256"]


def test_restores_selected_cuda_rng_with_mocked_device(monkeypatch):
    backend = SimpleNamespace(model=_base_model().eval(), device=torch.device("cuda:0"))
    backend.model.active_adapter = "default"
    optimizer = torch.optim.AdamW(backend.model.parameters())
    trainer = SimpleNamespace(student=backend, optimizer=optimizer)
    backend.model(torch.ones(1, 5)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    mock_cuda = torch.Generator().manual_seed(37)
    devices = []

    def get_rng(device):
        devices.append(device)
        return mock_cuda.get_state()

    def set_rng(state, device):
        devices.append(device)
        mock_cuda.set_state(state)

    monkeypatch.setattr(torch.cuda, "get_rng_state", get_rng)
    monkeypatch.setattr(torch.cuda, "set_rng_state", set_rng)
    fork = refresh.Fork.capture(trainer)
    expected = torch.rand(3, generator=mock_cuda)
    fork.restore(trainer)
    torch.testing.assert_close(torch.rand(3, generator=mock_cuda), expected, rtol=0, atol=0)
    assert devices == [torch.device("cuda:0")] * 2


def test_exposure_gate_requires_full_schedule_and_respects_fixed_boundary():
    task = {"task_id": "task", "domain": "coding", "budget": {}, "wall_censored": False}
    totals = {"actions": 5, "prompt_tokens": 100, "target_tokens": 50, "optimizer_steps": 1}
    schedule = refresh._schedule([task])
    at_boundary = totals | {"actions": 6, "prompt_tokens": 120, "target_tokens": 40}
    assert refresh._compare_budget(schedule, [task], [task], totals, at_boundary)["status"] == "matched"
    censored = task | {"wall_censored": True, "budget": {"seed": 1}}
    skipped = totals | {"optimizer_steps": 0}
    assert refresh._compare_budget(schedule, [task], [censored], totals, skipped)["reasons"] == [
        "optimizer_step_count", "ordered_task_schedule", "generation_wall_censoring",
    ]
