"""CPU regression checks for exact-score sampling and candidate evidence binding."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import GenerationConfig, Lfm3Config, Lfm3ForCausalLM, LogitsProcessorList

from mopd.agent import Generation
from mopd.experiments import MeasuredBackend, _parser, _validate_args
from mopd.model import SAMPLED_LOGPS_MODEL, SAMPLED_LOGPS_REVISION, GenerationMetrics, _sampled_logps_processor


@pytest.fixture
def sampler():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        base = Lfm3ForCausalLM(Lfm3Config(
            vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=4, max_position_embeddings=16,
            bos_token_id=0, eos_token_id=6, pad_token_id=6, layer_types=["conv", "full_attention"],
            attn_implementation="sdpa",
        ))
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=2,
                                               target_modules=["q_proj", "out_proj"], init_lora_weights=False)).eval()
    config = GenerationConfig(max_new_tokens=4, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                              eos_token_id=6, pad_token_id=6, use_cache=True, disable_compile=True,
                              return_dict_in_generate=False)
    return model, config


@pytest.mark.parametrize(("seed", "length", "ended_with_eos"), [(0, 1, True), (4, 2, True), (1, 4, False)])
def test_sampled_logps_match_hf_output_scores(sampler, seed, length, ended_with_eos):
    model, config = sampler
    prompt = torch.tensor([[0, 1]])
    attention_mask = torch.ones_like(prompt)
    capture = _sampled_logps_processor(model.get_base_model(), config, prompt.shape[1])
    reference = deepcopy(config)
    reference.return_dict_in_generate = reference.output_scores = True

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        plain = model.generate(prompt, attention_mask=attention_mask, generation_config=config)
        torch.manual_seed(seed)
        captured = model.generate(prompt, attention_mask=attention_mask, generation_config=config,
                                  logits_processor=LogitsProcessorList([capture]))
        torch.manual_seed(seed)
        full = model.generate(prompt, attention_mask=attention_mask, generation_config=reference)

    torch.testing.assert_close(captured, plain)
    torch.testing.assert_close(captured, full.sequences)
    sampled = captured[0, prompt.shape[1]:]
    assert len(sampled) == length
    assert (sampled[-1].item() == config.eos_token_id) == ended_with_eos
    expected = [scores[0].log_softmax(dim=0)[token] for scores, token in zip(full.scores, sampled, strict=True)]
    torch.testing.assert_close(torch.tensor(capture.finish(captured)), torch.stack(expected))
    assert capture._row is None
    assert all(score.numel() == 1 for score in capture._selected)


@pytest.mark.parametrize(("option", "value"), [("min_p", 0.2), ("suppress_tokens", [1]), ("renormalize_logits", True)])
def test_sampled_logps_reject_inherited_transforms(sampler, option, value):
    model, config = sampler
    setattr(model.generation_config, option, value)
    with pytest.raises(ValueError, match="unmodified HF sampling distribution"):
        _sampled_logps_processor(model.get_base_model(), config, 2)


@pytest.mark.parametrize("options", [
    ["--constrain-actions"], ["--native-tools"], ["--temperature", "0.5"], ["--policy", "fixed", "--k", "2"],
    ["--model", "other/model"], ["--revision", "0" * 40],
])
def test_sampled_logps_reject_unsupported_rollout_options(options):
    parsed = _parser().parse_args([
        "evaluate", "--run-dir", "unused", "--model", SAMPLED_LOGPS_MODEL, "--revision", SAMPLED_LOGPS_REVISION,
        "--device", "cuda", "--quantization", "4bit", "--adapter", "starting-adapter", "--split", "train",
        "--catalog", "v2", "--limit", "2", "--seed", "1", "--max-tokens", "16", "--max-turns", "4", "--max-seconds",
        "5", "--temperature", "1", "--policy", "pass@1", "--record-sampled-logps", *options,
    ])
    with pytest.raises(ValueError, match="--record-sampled-logps requires"):
        _validate_args(parsed)


def test_timeout_metric_cannot_be_bound_to_an_earlier_successful_turn():
    backend = SimpleNamespace()

    def generate(messages, *, seed, **options):
        backend.last_generation_metrics = GenerationMetrics(2, 1, 1.0, 1.0, 0, 0)
        backend.last_sampled_logps = (-float(seed),)
        if seed == 2:
            raise TimeoutError("past deadline")
        return Generation("action", [4], [1, 2])

    backend.generate_until = generate
    measured = MeasuredBackend(backend, record_sampled_logps=True)
    options = {"max_new_tokens": 1, "temperature": 1.0, "deadline": 4.0}
    measured.generate_until([], seed=1, **options)
    with pytest.raises(TimeoutError):
        measured.generate_until([], seed=2, **options)
    assert measured.close()
    assert len(measured.metrics) == 2
    assert measured.sampled_logps == [([1, 2], [4], [-1.0])]
