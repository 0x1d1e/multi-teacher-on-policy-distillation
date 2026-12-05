"""CPU checks for the cache-enabled live MOPD training arms."""

import dataclasses
import json
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers.models.lfm3 import Lfm3Config, Lfm3ForCausalLM

from mopd import agent, data, experiments, pmopd_cache
from mopd.model import ModelBackend
from mopd.pmopd import (
    MAX_ACTION_TOKENS,
    MAX_TOKENS,
    PlatonicAuxiliary,
    _calibrated_relation,
)
from mopd.training import _gradient_diagnostics


def _backend():
    config = Lfm3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=4, pad_token_id=0,
                        bos_token_id=1, eos_token_id=2, layer_types=["conv", "full_attention"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        base = Lfm3ForCausalLM(config)
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=2,
                                               target_modules=["q_proj", "out_proj"], init_lora_weights=False))
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    backend = ModelBackend.__new__(ModelBackend)
    backend.model = model.eval()
    backend.device = torch.device("cpu")
    backend.execution_lock = RLock()
    backend.tokenizer = SimpleNamespace(encode=lambda text, **_: [3 + ord(char) % 29 for char in text],
                                        save_pretrained=lambda _: None, all_special_ids=[0, 1, 2])
    backend.trainable = True
    backend.eos_ids = [2]
    backend.vocab_size = config.vocab_size
    backend._teacher_adapters = set()

    def add_teacher(name, path):
        model.add_adapter(name, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=2,
                                          target_modules=["q_proj", "out_proj"], inference_mode=True))
        backend._teacher_adapters.add(name)

    backend.load_teacher_adapter = add_teacher

    def action_logits(input_ids, positions):
        return model(input_ids=input_ids, logits_to_keep=positions, use_cache=False).logits[0]

    backend.action_logits = action_logits
    backend.hidden_vector = Mock(wraps=backend.hidden_vector)
    return backend


def _records(fixtures, view_count=3):
    rng = torch.Generator().manual_seed(20)
    return {fixture.id: {"texts": [f"{fixture.id}-{view}" for view in range(view_count)],
                         "teachers": [torch.randn(view_count, dim, generator=rng).tolist() for dim in (5, 7)]}
            for fixture in fixtures}


def _step(tool, observation, *, action_failed=False, prompt_ids=None, action_ids=None, exit_code=None):
    return agent.Step([], "action", [7, 2] if action_ids is None else action_ids,
                      [3, 4] if prompt_ids is None else prompt_ids,
                      {"action": tool} if tool is not None else None, observation, action_failed=action_failed,
                      command_exit_code=exit_code)


def test_both_sides_use_off_diagonal_calibration_and_floor():
    vectors = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    mask = ~torch.eye(3, dtype=torch.bool)
    calibrated = _calibrated_relation(vectors, mask)[mask]
    torch.testing.assert_close(calibrated.mean(), torch.tensor(0.))
    torch.testing.assert_close(calibrated.std(unbiased=False), torch.tensor(1.))
    assert calibrated.min() < -1
    degenerate = torch.ones((3, 2), requires_grad=True)
    loss = _calibrated_relation(degenerate, mask)[mask].square().mean()
    loss.backward()
    assert loss == 0
    assert torch.isfinite(degenerate.grad).all()


def test_gradient_diagnostic_measures_weighted_adapter_delta():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(1))
    first.grad = torch.tensor([1., 2.])
    second.grad = torch.tensor([2.])
    kl = [torch.tensor([3., 2.]), None]
    result = _gradient_diagnostics([first, second], kl, torch.device("cpu"))
    assert result == pytest.approx({"kl_norm": 13**0.5, "aux_norm": 8**0.5,
                                    "aux_to_kl_norm_ratio": (8 / 13)**0.5, "cosine": -6 / (13 * 8)**0.5})


def test_lfm3_hidden_path_matches_decoder_without_logits_and_freezes_target(monkeypatch):
    backend = _backend()
    model = backend.model
    base = model.get_base_model()
    ids = [3, 4, 7, 2]
    inputs = torch.tensor([ids])
    active = model(input_ids=inputs, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
    with model.disable_adapter():
        frozen = model(input_ids=inputs, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
    monkeypatch.setattr(base.lm_head, "forward", Mock(side_effect=AssertionError("vocabulary head used")))
    model.train()
    reference = backend.hidden_vector(ids, frozen=True)
    assert model.training and model.active_adapter == "default"
    assert not reference.requires_grad
    torch.testing.assert_close(reference, frozen[0].mean(0))
    context = backend.hidden_vector(ids, last=True)
    torch.testing.assert_close(context, active[0, -1])
    assert not torch.allclose(context, frozen[0, -1])
    context[0].backward()
    assert any(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)
    assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)


def test_zero_auxiliary_backward_preserves_live_gradient_buffers_and_rng():
    backend = _backend()
    fixtures = data.load_split("train", limit=4)
    auxiliary = PlatonicAuxiliary(backend, _records(fixtures), {row.id: row.family for row in fixtures}, seed=5)
    backend.model.train()
    backend.hidden_vector([3, 4, 5])[0].backward()
    parameters = [p for p in backend.model.parameters() if p.requires_grad]
    gradients = [(p.grad, p.grad.clone() if p.grad is not None else None) for p in parameters]
    rng_before = torch.get_rng_state()
    steps = [_step("exec", "exit code 1\nconfirmed failure", exit_code=1)]
    auxiliary.backward(0, fixtures[0].id, list(map(dataclasses.asdict, steps)))
    assert backend.model.training and backend.model.active_adapter == "default"
    torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
    assert all(p.grad is None for p in auxiliary.parameters)
    for parameter, (buffer, values) in zip(parameters, gradients, strict=True):
        assert parameter.grad is buffer
        if values is not None:
            torch.testing.assert_close(parameter.grad, values, rtol=0, atol=0)


def test_jepa_shuffle_coverage_tracks_fallback_and_excludes_unconfirmed_execution():
    backend = _backend()
    fixtures = data.load_split("train", limit=4)
    auxiliary = PlatonicAuxiliary(backend, _records(fixtures), {row.id: row.family for row in fixtures},
                                  seed=5, jepa_weight=0.2, shuffle_jepa=True)
    task = fixtures[0].id
    launch_timeout = _step("exec", "workspace operation exceeded its time limit", action_failed=True)
    before_launch = _step("exec", "workspace time limit reached", action_failed=True)
    before_parse = _step(None, "Episode deadline reached before the action could run.")
    unexecuted = _step("test", "No public test command was supplied.")
    empty = _step("read", "File contents")
    empty.raw_response = " "
    missing_cwd = _step("exec", "exit code 1\nexec: missing cwd")
    first = [_step("submit", "Public test exit code 1"), launch_timeout, before_launch, before_parse,
             unexecuted, empty, _step("exec", "exit code 1\nfirst command failure", exit_code=1), missing_cwd]
    first = list(map(dataclasses.asdict, first))
    initial = auxiliary.backward(0, task, first)["jepa"]
    assert initial["eligible_transitions"] == 1 and initial["context"]["step"] == 6
    assert initial["unconfirmed_commands"] == 4 and initial["confirmed_commands"] == 1
    assert initial["pre_action_deadlines"] == 2 and initial["command_docker_launch_timeouts"] == 1
    assert initial["skip_reason"] == "no_distinct_shuffle_target"
    assert initial["loss_examples"] == 0 and initial["frozen_base_queries"] == 1
    original = PlatonicAuxiliary(backend, _records(fixtures), {row.id: row.family for row in fixtures},
                                 seed=5, jepa_weight=0.2)
    assert original.backward(0, task, first)["jepa"] == initial
    assert all(p.grad is None for p in original.jepa_head.parameters())
    backend.hidden_vector.reset_mock()

    long_context = _step("exec", "exit code 2\nsecond command failure", prompt_ids=[3] * 800,
                         action_ids=[6] * 900, exit_code=2)
    bank = auxiliary.backward(1, task, [dataclasses.asdict(long_context)])["jepa"]
    assert bank["student_tokens"] == MAX_TOKENS and bank["action_tokens"] == MAX_ACTION_TOKENS
    assert bank["shuffle_source"] == "prior_rollout_same_tool" and bank["shuffle_stratum"] == "same_tool_outcome"
    assert bank["target"]["update"] == 0 and bank["target"]["step"] == 6
    calls = backend.hidden_vector.call_args_list
    assert calls[-1].args == ([3] * (MAX_TOKENS - MAX_ACTION_TOKENS) + [6] * MAX_ACTION_TOKENS,)
    assert calls[-1].kwargs == {"last": True}
    assert all(call.kwargs == {"frozen": True} for call in calls[-3:-1])

    same_rollout = [long_context, _step("exec", "exit code 3\nthird failure", exit_code=3),
                    _step("exec", "exit code 0", exit_code=0)]
    result = auxiliary.backward(2, task, list(map(dataclasses.asdict, same_rollout)))["jepa"]
    assert result["shuffle_source"] == "same_rollout" and result["shuffle_stratum"] == "same_tool_outcome"
    assert result["context"]["step"] != result["target"]["step"]
    assert result["context"]["failed"] and result["target"]["failed"]


def test_live_cli_preserves_baseline_and_runs_matched_training_arms(tmp_path, monkeypatch):
    fixtures = data.load_split("train", seed=3)
    fixture = fixtures[0]
    task = fixture.to_task()
    kinds = list(pmopd_cache.VIEW_KINDS)
    records = _records(fixtures, len(kinds))
    for row in fixtures:
        record = records[row.id]
        record.update(family=row.family, domain=row.domain, kinds=kinds,
                      view_sha256=[experiments._text_sha256(text) for text in record["texts"]])
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({"schema_version": pmopd_cache.SCHEMA_VERSION, "records": records, "metadata": {
        "split": "train", "task_ids": list(records), "view_kinds": kinds, "max_chars": 512,
        "teachers": [{"hidden_size": 5}, {"hidden_size": 7}],
    }}))
    load_cache = Mock(wraps=pmopd_cache.load_cache)
    monkeypatch.setattr(pmopd_cache, "load_cache", load_cache)
    monkeypatch.setattr(experiments, "_load_model", lambda *args, **kwargs: _backend())
    def rollout(backend, task, seed, *, confirm_commands=False, **_):
        return agent.Episode(task.id, seed, steps=[
            _step("exec", "exit code 1\nfirst failure", exit_code=1 if confirm_commands else None),
            _step("exec", "exit code 2\nsecond failure", action_ids=[8, 2], exit_code=2 if confirm_commands else None),
        ])

    monkeypatch.setattr(agent, "run_episode", rollout)

    initial_adapter = tmp_path / "initial"
    initial_adapter.mkdir()
    (initial_adapter / "adapter_model.safetensors").write_bytes(b"initial adapter placeholder")
    (initial_adapter / "adapter_config.json").write_text("{}")
    base = ["onpolicy-distill", "--model", "a/model", "--revision", "a" * 40, "--device", "cuda:0",
            "--quantization", "none", "--seed", "3", "--steps", "1", "--learning-rate", "0.01",
            "--adapter", str(initial_adapter), "--split", "train", "--limit", "1", "--max-tokens", "16",
            "--max-turns", "4", "--max-seconds", "1", "--temperature", "0", "--kl", "reverse",
            "--teacher", f"{task.domain}={initial_adapter}"]
    profiles = {
        "plain": [], "zero": [], "alignment": ["--alignment-weight", "0.2"], "jepa": ["--jepa-weight", "0.2"],
        "combined": ["--alignment-weight", "0.2", "--jepa-weight", "0.2"],
        "shuffled": ["--alignment-weight", "0.2", "--jepa-weight", "0.2", "--shuffle-alignment", "--shuffle-jepa"],
    }
    pin = experiments._sha256(cache_path)
    cache_args = ["--platonic-cache", str(cache_path), "--platonic-cache-sha256", pin]
    updates, manifests, adapters = {}, {}, {}
    for profile, flags in profiles.items():
        output = tmp_path / profile
        cache = [] if profile == "plain" else cache_args
        assert experiments.main(base + ["--run-dir", str(output)] + cache + flags) == 0
        updates[profile], = experiments._read_rows(output / "updates.jsonl")
        manifests[profile] = experiments._read_json(output / "manifest.json")
        adapters[profile] = load_file(output / "adapter" / "adapter_model.safetensors")

    assert load_cache.call_count == len(profiles) - 1
    assert "platonic" not in updates["plain"] and "platonic_cache" not in manifests["plain"]["arguments"]
    assert updates["plain"]["metrics"]["loss"] == updates["zero"]["metrics"]["loss"]
    for key, tensor in adapters["plain"].items():
        torch.testing.assert_close(adapters["zero"][key], tensor, rtol=0, atol=0)
    for profile in ("alignment", "jepa", "combined", "shuffled"):
        assert adapters[profile].keys() == adapters["plain"].keys()
        assert any(not torch.equal(tensor, adapters["plain"][key]) for key, tensor in adapters[profile].items())

    zero = updates["zero"]["platonic"]
    assert zero["weighted_loss"] == 0 and zero["seconds"] > 0
    assert zero["lora_gradient"] == {"kl_norm": pytest.approx(updates["plain"]["metrics"]["gradient_norm"]),
                                     "aux_norm": 0.0, "aux_to_kl_norm_ratio": 0.0, "cosine": None}
    assert zero["alignment"]["student_examples"] == 6 and zero["alignment"]["relation_pairs"] == 30
    assert len({task for task, _ in zero["alignment"]["entities"]}) == 3
    assert len({next(row.family for row in fixtures if row.id == task) for task, _ in zero["alignment"]["entities"]}) == 3
    shuffled = updates["shuffled"]["platonic"]
    assert all(a[0] != b[0] for a, b in zip(shuffled["alignment"]["entities"], shuffled["alignment"]["target_entities"]))
    assert sorted(shuffled["alignment"]["target_entities"]) == sorted(zero["alignment"]["entities"])
    for index in (0, 2, 4):
        assert shuffled["alignment"]["target_entities"][index][0] == shuffled["alignment"]["target_entities"][index + 1][0]
    assert shuffled["jepa"]["target"] == zero["jepa"]["shuffle_candidate"]
    for profile, row in updates.items():
        assert row["optimizer_step"] and manifests[profile]["summary"]["optimizer_steps"] == 1
        if profile != "plain":
            aux = row["platonic"]
            assert aux["alignment"]["entities"] == zero["alignment"]["entities"]
            assert aux["jepa"]["frozen_base_queries"] == zero["jepa"]["frozen_base_queries"] == 2
            assert aux["jepa"]["context"] == zero["jepa"]["context"]
            if profile != "zero":
                assert aux["lora_gradient"]["aux_to_kl_norm_ratio"] > 0
                assert -1 <= aux["lora_gradient"]["cosine"] <= 1
            assert -1.000001 <= aux["alignment"]["target_prediction_pearson"] <= 1.000001
            assert -1.000001 <= aux["alignment"]["teacher_agreement"] <= 1.000001
            provenance = manifests[profile]["train_spec"]["platonic"]
            assert provenance["cache_sha256"] == experiments._sha256(cache_path)
            assert manifests[profile]["summary"]["platonic"]["jepa_covered_updates"] == 1

    for index, (flags, error) in enumerate([
        (["--jepa-weight", "0"], "require --platonic-cache"),
        (cache_args[:2], "requires --platonic-cache-sha256"),
        (cache_args[:-1] + ["0" * 64], "does not match the supplied pin"),
    ]):
        output = tmp_path / f"rejected-{index}"
        with pytest.raises(SystemExit) as rejected:
            experiments.main(base + ["--run-dir", str(output)] + flags)
        assert rejected.value.code == 1
        assert error in experiments._read_json(output / "manifest.json")["error"]
    assert load_cache.call_count == len(profiles) - 1

    def load_and_replace(path):
        records = load_cache(path)
        cache_path.write_text("{}")
        return records

    monkeypatch.setattr(pmopd_cache, "load_cache", load_and_replace)
    output = tmp_path / "replaced"
    with pytest.raises(SystemExit) as rejected:
        experiments.main(base + ["--run-dir", str(output)] + cache_args)
    assert rejected.value.code == 1
    assert "cache changed while loading" in experiments._read_json(output / "manifest.json")["error"]
