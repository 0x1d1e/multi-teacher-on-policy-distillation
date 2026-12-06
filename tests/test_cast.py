"""CPU checks for fixed byte alignment, credit conservation and paired training."""

from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from transformers import PreTrainedTokenizerFast

from mopd import agent, experiments, model
from mopd.cast import (
    credit_advantages,
    project_teacher_logps,
    score_action,
    visible_byte_boundaries,
)
from mopd.training import ActionExample, _byte_boundaries
from scripts import pmopd_cast as cli


def test_shared_span_projection_and_credit_conserve_likelihood():
    logps = [-4.0, -2.0, -1.0, -6.0, -2.0, -8.0]
    projected = project_teacher_logps(logps, [(2, 2, 1), (6, 5, 4), (10, 8, 6)])
    assert projected == pytest.approx([-2.0] * 2 + [-3.0] * 3 + [-10 / 3] * 3)
    assert sum(projected) == pytest.approx(sum(logps))
    behavior = [-2.5] * 8
    entropy = [0.0, 1.0, 1.0, 0.1, 0.2, 1.0, 5.0, 0.2]
    for arm in cli.ARMS:
        credit = credit_advantages(projected, behavior, entropy, arm)
        for span in (slice(0, 6), slice(6, 8)):
            assert sum(credit[span]) == pytest.approx(sum(projected[span]) - sum(behavior[span]))


def test_cast_credit_equal_weights_entropy_and_local_variation():
    teacher, behavior = [-1.0] * 6, [-6.0] * 6
    uniform = credit_advantages(teacher, behavior, [0.0] * 6, "uniform")
    assert credit_advantages(teacher, behavior, [0.0] * 6, "cast") == pytest.approx(uniform)
    assert credit_advantages(teacher, behavior, [1.0, 2.0, 1.0, 1.0, 1.0, 1.0], "cast") == pytest.approx(
        [30 / 7, 60 / 7, 30 / 7, 30 / 7, 30 / 7, 30 / 7]
    )
    # Local deltas are [0, 2, 2, 0, 0, 0], so a flat position gets four times the weight.
    teacher = [-1.0, -1.0, -5.0, -5.0, -5.0, -5.0, -99.0]
    cast = credit_advantages(teacher, [*behavior, -101.0], [1.0] * 7, "cast")
    assert cast == pytest.approx([28 / 9, 7 / 9, 7 / 9, 28 / 9, 28 / 9, 28 / 9, 2.0])


def test_cast_credit_applies_the_intentional_entropy_floor():
    assert cli.PROTOCOL["cast_entropy_floor"] == 1e-8
    credit = credit_advantages([-1.0] * 3, [-2.0] * 3, [0.0, 5e-9, 2e-8], "cast")
    assert credit == pytest.approx([0.75, 0.75, 1.5])


def test_visible_added_bytes_keep_utf8_safe_boundaries_and_reject_special_ids():
    raw = Tokenizer(BPE(vocab={"Ã": 0, "©": 1, "x": 2}, merges=[]))
    raw.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    raw.decoder = ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw)
    tokenizer.add_tokens([AddedToken("漢")])
    tokenizer.backend_tokenizer.add_special_tokens([AddedToken("<hidden>", special=True)])
    text = "é漢x"
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids[:2] == [0, 1] and tokenizer.get_added_vocab()["漢"] in ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert visible_byte_boundaries(tokenizer, ids) == (text.encode("utf-8"), {2: 2, 5: 3, 6: 4})
    with pytest.raises(ValueError, match="without added or special tokens"):
        _byte_boundaries(tokenizer, ids)
    with pytest.raises(ValueError, match="invalid UTF-8"):
        visible_byte_boundaries(tokenizer, ids[1:])
    hidden = tokenizer.get_added_vocab()["<hidden>"]
    assert hidden not in tokenizer.all_special_ids
    with pytest.raises(ValueError, match="nonspecial"):
        visible_byte_boundaries(tokenizer, [*ids, hidden])


class _ByteTokenizer:
    backend_tokenizer = SimpleNamespace(decoder=ByteLevel())
    all_special_ids = (0,)
    pieces = ("", "Ã", "©", "x", "Ã©")

    def get_added_vocab(self):
        return {"<eos>": 0}

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[token] for token in ids]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        return "".join(self.pieces[token] for token in ids if token).encode("latin-1").decode("utf-8", "replace")

    def encode(self, text, *, add_special_tokens):
        return [4 if character == "é" else 3 for character in text]


def _policy(teacher):
    return SimpleNamespace(tokenizer=_ByteTokenizer(), vocab_size=5, eos_ids={0},
                           prompt_ids=lambda messages: [2 if teacher else 1, len(messages) % 5])


def _base_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        base = torch.nn.Sequential(torch.nn.Linear(5, 5))
    base.name_or_path = "lfm3"
    return base


class _CPUBackend(model.ModelBackend):
    def __init__(self, *, adapter_path=None, trainable=False):
        self.device = torch.device("cpu")
        self.execution_lock = RLock()
        self.trainable = trainable
        self.vocab_size = 5
        self.eos_ids = [0]
        self.model = PeftModel.from_pretrained(_base_model(), adapter_path, is_trainable=trainable) if adapter_path else _base_model()
        self.model.eval()
        self.tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
        self.forwards = []

    def action_logits(self, input_ids, positions):
        self.forwards.append((torch.is_grad_enabled(), self.model.training, len(positions)))
        hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float().cumsum(dim=1)
        return self.model(hidden[0, positions]).bfloat16()


def test_full_softmax_student_behavior_scores():
    backend = _CPUBackend()
    action = ActionExample([3, 4], [1, 0, 4])
    lp, entropy = score_action(backend, action, 2, with_entropy=True)
    logits = backend.action_logits(torch.tensor([[3, 4, 1, 0]]), torch.arange(1, 4)).float()
    expected = logits.log_softmax(-1)
    assert lp == pytest.approx(expected[torch.arange(3), torch.tensor(action.target_ids)].tolist())
    expected_entropy = -(expected.exp() * expected).sum(dim=-1)
    assert entropy == pytest.approx(expected_entropy.tolist())
    assert backend.forwards[:2] == [(False, False, 2), (False, False, 1)]


@pytest.fixture
def rollout(tmp_path, monkeypatch):
    fixtures = cli.load_split("train", catalog="v2", limit=2, seed=37)
    monkeypatch.setattr(cli, "load_split", lambda *args, **kwargs: fixtures)
    student = tmp_path / "lfm3" / "snapshots" / cli.STUDENT_REVISION
    teacher = tmp_path / "qwen" / "snapshots" / cli.TEACHER_REVISION
    student.mkdir(parents=True)
    teacher.mkdir(parents=True)
    adapter = tmp_path / "start"
    get_peft_model(_base_model(), LoraConfig(r=2, lora_alpha=2, target_modules=["0"])).save_pretrained(adapter)
    rollout_path = tmp_path / "rollout"
    options = SimpleNamespace(stage="evaluate", run_dir=rollout_path, split="train", catalog="v2", policy="pass@1",
                              temperature=1.0, native_tools=False, constrain_actions=False, enable_thinking=False,
                              quantization="4bit", limit=2, seed=37)
    evidence = experiments.Evidence(options)
    evidence.update(task_ids=[fixture.id for fixture in fixtures], model=cli._snapshot(student, cli.STUDENT_REVISION),
                    adapter=experiments._adapter_identity(adapter))
    for fixture, token_lists in zip(fixtures, ([[1, 2, 3, 0, 0]], [[1, 2, 3, 1, 2, 3, 3, 0], [1, 2, 0]]), strict=True):
        steps = []
        for turn, tokens in enumerate(token_lists):
            messages = agent.render_prompt(fixture.to_task(), [(step.raw_response, step.observation) for step in steps])
            policy = _policy(False)
            text = policy.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            steps.append(agent.Step(messages, text, tokens, policy.prompt_ids(messages), observation=f"Obs {turn}"))
        evidence.append("candidates", {"task_id": fixture.id, "domain": fixture.domain, "policy": "pass@1", "candidate": 0,
                                       "action_turns": len(steps), "episode": agent.Episode(fixture.id, 37, steps=steps)})
    evidence.finish("complete")
    loads = []

    def load(options, source, evidence, *, adapter=None, trainable=False):
        backend = _CPUBackend(adapter_path=adapter["path"] if adapter else None, trainable=trainable)
        loads.append((source["revision"], backend))
        return backend

    monkeypatch.setattr(cli, "_tokenizer_policy", lambda source, kind, **kwargs: _policy(kind == "qwen3_5"))
    monkeypatch.setattr(cli, "_load_model", load)
    common = ["--trajectories", str(rollout_path), "--student-snapshot", str(student), "--teacher-snapshot", str(teacher),
              "--adapter", str(adapter), "--chunk-tokens", "2"]
    return rollout_path, adapter, common, loads


def test_cast_cli_fits_both_arms_and_reloads_adapters(tmp_path, rollout):
    _, adapter, common, loads = rollout
    score_run, train_run = tmp_path / "score", tmp_path / "train"
    assert cli.main(["score", "--run-dir", str(score_run), *common]) == 0
    scores = list(experiments._read_rows(score_run / "teacher_scores.jsonl"))
    assert scores[0]["actions"][0]["exclusion"] == "internal_student_eos"
    first = scores[1]["actions"][0]
    assert first["prompt_ids"][0] != first["teacher_prompt_ids"][0]
    assert first["shared_spans"] == [[2, 2, 1], [3, 3, 2], [5, 5, 3], [6, 6, 4], [7, 7, 5]]
    train = ["train", "--run-dir", str(train_run), "--score-run", str(score_run), "--score-manifest-sha256",
             experiments._sha256(score_run / "manifest.json"), "--learning-rate", "0.01", *common]
    assert cli.main(train) == 0
    summary = experiments._read_json(train_run / "manifest.json")["summary"]
    assert [revision for revision, _ in loads] == [cli.TEACHER_REVISION, cli.STUDENT_REVISION, cli.STUDENT_REVISION]
    assert loads[0][1].forwards == [(False, False, 2), (False, False, 2), (False, False, 1), (False, False, 1)]
    assert loads[1][1].forwards == ([(False, False, 2)] * 3 + [(False, False, 1), (False, False, 2)]
                                    + [(True, False, 2)] * 3 + [(True, False, 1), (True, False, 2)])
    assert loads[2][1].forwards == loads[1][1].forwards[5:]

    assert summary["fit"]["aligned_student_tokens"] == 9
    assert summary["fit"]["terminal_student_eos_dropped"] == 3
    assert summary["arms"]["uniform"]["exposure"] == summary["arms"]["cast"]["exposure"]
    exposure = summary["arms"]["cast"]["exposure"]
    assert exposure["target_tokens"] == 9 and exposure["optimizer_steps"] == 1
    assert exposure["behavior_sha256"] == experiments._sha256(train_run / "behavior_scores.jsonl")
    updates = list(experiments._read_rows(train_run / "updates.jsonl"))
    assert [row["optimizer_step"] for row in updates] == [False, True, False, True]
    assert updates[1]["metrics"]["gradient_norm"] > 0 and updates[3]["metrics"]["gradient_norm"] > 0
    assert updates[1]["metrics"]["loss"] == pytest.approx(updates[3]["metrics"]["loss"], abs=1e-6)
    identity = experiments._adapter_identity(adapter)["sha256"]
    outputs = []
    for (_, backend), arm in zip(loads[1:], cli.ARMS, strict=True):
        trained = summary["arms"][arm]["adapter"]
        outputs.append(trained["sha256"])
        assert trained["sha256"] != identity
        reloaded = _CPUBackend(adapter_path=Path(trained["path"]))
        inputs, positions = torch.tensor([[1, 2, 3]]), torch.tensor([0, 1, 2])
        torch.testing.assert_close(reloaded.action_logits(inputs, positions), backend.action_logits(inputs, positions))
    assert outputs[0] != outputs[1]


@pytest.mark.parametrize("corrupt", ["prompt", "temperature", "adapter", "out_of_memory"])
def test_score_checks_structure_and_propagates_cuda_errors(tmp_path, rollout, monkeypatch, corrupt):
    path, adapter, common, loads = rollout
    if corrupt == "prompt":
        candidates = list(experiments._read_rows(path / "candidates.jsonl"))
        candidates[1]["episode"]["steps"][0]["prompt_ids"][0] = 4
        (path / "candidates.jsonl").write_text("".join(experiments._json(row) + "\n" for row in candidates))
    elif corrupt == "temperature":
        manifest = experiments._read_json(path / "manifest.json")
        manifest["arguments"]["temperature"] = 0.5
        experiments._write_json(path / "manifest.json", manifest)
    elif corrupt == "adapter":
        (adapter / "adapter_config.json").write_text("{}")
    else:
        def out_of_memory(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("scoring failed")

        monkeypatch.setattr(_CPUBackend, "action_logits", out_of_memory)
    output = tmp_path / "score"
    with pytest.raises(SystemExit, match="1"):
        cli.main(["score", "--run-dir", str(output), *common])
    manifest = experiments._read_json(output / "manifest.json")
    assert manifest["status"] == "failed"
    assert {"prompt": "Frozen prompt", "temperature": "temperature 1", "adapter": "starting adapter",
            "out_of_memory": "OutOfMemoryError"}[corrupt] in manifest["error"]
    assert len(loads) == (1 if corrupt == "out_of_memory" else 0)


def test_train_rejects_rehashed_score_corruption_before_loading_student(tmp_path, rollout):
    _, _, common, loads = rollout
    score_run = tmp_path / "score"
    assert cli.main(["score", "--run-dir", str(score_run), *common]) == 0
    score_file = score_run / "teacher_scores.jsonl"
    scored = list(experiments._read_rows(score_file))
    scored[1]["actions"][0]["teacher_target_ids"][0] = 3
    score_file.write_text("".join(experiments._json(row) + "\n" for row in scored))
    manifest = experiments._read_json(score_run / "manifest.json")
    manifest["summary"]["scores"]["sha256"] = experiments._sha256(score_file)
    experiments._write_json(score_run / "manifest.json", manifest)
    for pin, error in [("0" * 64, "Score manifest SHA-256"),
                       (experiments._sha256(score_run / "manifest.json"), "differs in exact tokens")]:
        output = tmp_path / pin
        with pytest.raises(SystemExit, match="1"):
            cli.main(["train", "--run-dir", str(output), "--score-run", str(score_run), "--score-manifest-sha256", pin,
                      "--learning-rate", "0.01", *common])
        assert error in experiments._read_json(output / "manifest.json")["error"]
    assert [revision for revision, _ in loads] == [cli.TEACHER_REVISION]
