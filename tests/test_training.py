"""Numerical checks for action masking, chunked KL, and rollout weighting."""

import unittest
from dataclasses import replace
from threading import RLock
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import torch.nn.functional as F

from mopd.model import (
    ConstrainedActionError,
    ModelBackend,
    _action_schema,
    _ActionLogitsProcessor,
    _GenerationDeadline,
)
from mopd.training import (
    ActionExample,
    ActionTrainer,
    CachedCrossTokenizerAction,
    CrossTokenizerAction,
    RewardedRollout,
    action_kl,
)


class _Tokenizer:
    all_special_ids = [0]

    def get_vocab(self):
        return {str(token): token for token in range(5)}


class _ByteTokenizer(_Tokenizer):
    def __init__(self):
        from tokenizers.decoders import ByteLevel

        self.backend_tokenizer = SimpleNamespace(decoder=ByteLevel())

    def get_added_vocab(self):
        return {"<eos>": 0}

    def convert_ids_to_tokens(self, ids):
        pieces = {1: "Ã", 2: "©", 3: "x", 4: "Ã©"}
        return [pieces[token] for token in ids]


class _Backend(ModelBackend):
    def __init__(self, seed, *, trainable=True):
        self.device = torch.device("cpu")
        self.execution_lock = RLock()
        self.constrain_actions = False
        self.trainable = trainable
        self.vocab_size = 5
        self.tokenizer = _Tokenizer()
        self.model = torch.nn.Embedding(self.vocab_size, self.vocab_size).eval()
        with torch.no_grad():
            self.model.weight.copy_(torch.randn(5, 5, generator=torch.Generator().manual_seed(seed)))
        self.model.requires_grad_(trainable)

    def action_logits(self, input_ids, positions):
        return self.model(input_ids).cumsum(dim=1)[0, positions]

    def dense_logits(self, action):
        ids = torch.tensor(list(action.prompt_ids) + list(action.target_ids))
        return self.model(ids).cumsum(dim=0)[len(action.prompt_ids) - 1:-1]


class ActionTrainingTests(unittest.TestCase):
    def setUp(self):
        self.student = _Backend(seed=1)
        self.teacher = _Backend(seed=2, trainable=False)
        self.trainer = ActionTrainer(self.student, chunk_tokens=2, max_grad_norm=100.0)
        self.actions = [ActionExample([1, 2, 3], [2, 4, 0]), ActionExample([2, 3, 1, 2], [1, 0])]

    def _assert_update(self, expected, step):
        gradient, = torch.autograd.grad(expected, self.student.model.parameters())
        before = self.student.model.weight.detach().clone()
        result = step()
        self.assertAlmostEqual(result.loss, expected.item(), places=5)
        self.assertAlmostEqual(result.gradient_norm, gradient.norm().item(), places=5)
        self.assertFalse(torch.equal(before, self.student.model.weight))
        self.assertFalse(self.student.model.training)
        self.assertEqual(result.target_tokens, 5)
        return result

    def test_sft_selects_only_the_explicit_action_targets(self):
        loss = sum(
            F.cross_entropy(self.student.dense_logits(action), torch.tensor(action.target_ids), reduction="sum")
            for action in self.actions
        ) / 5
        self._assert_update(loss, lambda: self.trainer.sft_step(self.actions))

    def _attach_lora(self):
        from peft import LoraConfig, get_peft_model

        config = LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            self.student.model = get_peft_model(torch.nn.Sequential(self.student.model), config).eval()
        return ActionTrainer(self.student, chunk_tokens=2, max_grad_norm=100.0)

    def test_base_kl_sft_matches_dense_loss_gradient_and_causal_chunks(self):
        frozen_base = self.student.model
        trainer = self._attach_lora()
        model = self.student.model
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        base_before = frozen_base.weight.detach().clone()
        weight = 0.1
        ce = kl = 0.0
        for action in self.actions:
            ids = torch.tensor([*action.prompt_ids, *action.target_ids])
            with torch.no_grad():
                teacher_logits = frozen_base(ids).cumsum(dim=0)[len(action.prompt_ids) - 1:-1]
                teacher_logps = teacher_logits.log_softmax(-1)
            student_logits = self.student.dense_logits(action)
            ce += F.cross_entropy(student_logits, torch.tensor(action.target_ids), reduction="sum") / 5
            kl += (teacher_logps.exp() * (teacher_logps - student_logits.log_softmax(-1))).sum() / 5
        self.assertGreater(kl.item(), 0.01)
        expected = ce + weight * kl
        gradients = torch.autograd.grad(expected, parameters)
        ce_gradients = torch.autograd.grad(
            sum(F.cross_entropy(self.student.dense_logits(action), torch.tensor(action.target_ids), reduction="sum")
                for action in self.actions) / 5,
            parameters,
        )
        self.assertTrue(any(not torch.allclose(ce_grad, grad) for ce_grad, grad in zip(ce_gradients, gradients)))

        forwards = []
        action_logits = self.student.action_logits

        def record_forward(inputs, positions):
            logits = action_logits(inputs, positions)
            forwards.append((inputs.tolist(), positions.tolist(), model.training, torch.is_grad_enabled(),
                             model.get_model_status().enabled, logits.requires_grad))
            return logits

        optimizer_step = trainer.optimizer.step

        def check_gradients():
            for parameter, gradient in zip(parameters, gradients, strict=True):
                torch.testing.assert_close(parameter.grad, gradient)
            optimizer_step()

        with (
            patch.object(self.student, "action_logits", side_effect=record_forward),
            patch.object(trainer.optimizer, "step", side_effect=check_gradients) as step,
        ):
            metrics = trainer.sft_step(self.actions, base_kl_weight=weight)

        self.assertEqual(len(forwards), 6)
        for pair, (ids, positions) in zip(zip(forwards[::2], forwards[1::2]), [
            ([[1, 2, 3, 2]], [2, 3]), ([[1, 2, 3, 2, 4]], [4]), ([[2, 3, 1, 2, 1]], [3, 4]),
        ], strict=True):
            self.assertEqual(pair, ((ids, positions, False, False, False, False),
                                    (ids, positions, True, True, True, True)))
        step.assert_called_once_with()
        self.assertAlmostEqual(metrics.loss, expected.item(), places=6)
        self.assertAlmostEqual(metrics.base_kl_loss, kl.item(), places=6)
        self.assertAlmostEqual(metrics.gradient_norm, torch.cat([grad.flatten() for grad in gradients]).norm().item(),
                               places=6)
        self.assertGreater(metrics.base_kl_teacher_seconds, 0.0)
        self.assertEqual((metrics.prompt_tokens, metrics.target_tokens), (7, 5))
        self.assertFalse(model.training)
        self.assertEqual(model.active_adapter, "default")
        self.assertTrue(model.get_model_status().enabled)
        self.assertIsNone(frozen_base.weight.grad)
        torch.testing.assert_close(frozen_base.weight, base_before, rtol=0, atol=0)

    def test_scoring_base_restores_active_frozen_adapter_and_mixed_modes_on_error(self):
        from peft import LoraConfig

        self._attach_lora()
        model = self.student.model.train()
        model.add_adapter("probe", LoraConfig(r=2, lora_alpha=2, target_modules=["0"], inference_mode=True))
        model.set_adapter("probe", inference_mode=True)
        model.get_base_model()[0].eval()
        modes = [module.training for module in model.modules()]
        grad_flags = [parameter.requires_grad for parameter in model.parameters()]
        self.assertTrue(any(modes) and not all(modes))

        with self.assertRaisesRegex(RuntimeError, "teacher failure"), self.student.scoring_base():
            self.assertTrue(all(not module.training for module in model.modules()))
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.get_model_status().enabled)
            raise RuntimeError("teacher failure")

        self.assertEqual(model.active_adapter, "probe")
        self.assertTrue(model.get_model_status().enabled)
        self.assertEqual([module.training for module in model.modules()], modes)
        self.assertEqual([parameter.requires_grad for parameter in model.parameters()], grad_flags)

    def test_base_kl_sft_skips_nonfinite_loss_or_gradient_and_restores_state(self):
        for failure in ("loss", "gradient", "teacher error"):
            with self.subTest(failure=failure):
                self.student = _Backend(seed=1)
                trainer = self._attach_lora()
                model = self.student.model.eval()
                model.get_base_model()[0].train()
                modes = [module.training for module in model.modules()]
                flags = [parameter.requires_grad for parameter in model.parameters()]
                before = [parameter.detach().clone() for parameter in model.parameters()]
                action_logits = self.student.action_logits

                def forward(inputs, positions):
                    logits = action_logits(inputs, positions)
                    if not torch.is_grad_enabled():
                        if failure == "teacher error":
                            raise RuntimeError(failure)
                        if failure == "loss":
                            return torch.full_like(logits, float("nan"))
                    elif failure == "gradient":
                        logits.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
                    return logits

                message = {"loss": "nonfinite loss", "gradient": "non-finite", "teacher error": "teacher error"}[failure]
                with (
                    patch.object(self.student, "action_logits", side_effect=forward),
                    patch.object(trainer.optimizer, "step") as step,
                    self.assertRaisesRegex(ValueError if failure == "loss" else RuntimeError, message),
                ):
                    trainer.sft_step(self.actions, base_kl_weight=0.1)
                step.assert_not_called()
                self.assertEqual(model.active_adapter, "default")
                self.assertTrue(model.get_model_status().enabled)
                self.assertEqual([module.training for module in model.modules()], modes)
                self.assertEqual([parameter.requires_grad for parameter in model.parameters()], flags)
                for parameter, original in zip(model.parameters(), before, strict=True):
                    self.assertIsNone(parameter.grad)
                    torch.testing.assert_close(parameter, original, rtol=0, atol=0)

    def test_reverse_kl_matches_dense_action_loss_and_gradient(self):
        loss = 0.0
        for action in self.actions:
            student = self.student.dense_logits(action)
            teacher = self.teacher.dense_logits(action)
            loss += (student.softmax(-1) * (student.log_softmax(-1) - teacher.log_softmax(-1))).sum() / 5
        self._assert_update(loss, lambda: self.trainer.mopd_step(self.actions, self.teacher))
        self.assertIsNone(self.teacher.model.weight.grad)

    def test_per_action_adapters_match_dense_loss_and_share_one_update(self):
        from peft import LoraConfig, get_peft_model

        teachers = ("teacher-z", "teacher-a")
        config = {"r": 2, "lora_alpha": 2, "target_modules": ["0"], "init_lora_weights": False}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            model = get_peft_model(torch.nn.Sequential(self.student.model), LoraConfig(**config))
            for name in teachers:
                model.add_adapter(name, LoraConfig(**config, inference_mode=True))
        self.student.model = model.eval()
        self.student._teacher_adapters = set(teachers)
        trainer = ActionTrainer(self.student, chunk_tokens=2, max_grad_norm=100.0)
        parameters = dict(model.named_parameters())
        trainable = [name for name, parameter in parameters.items() if parameter.requires_grad]
        before = {name: parameter.detach().clone() for name, parameter in parameters.items()}

        losses = []
        for action, name in zip(self.actions, teachers, strict=True):
            with self.student.scoring_teacher(name):
                teacher_logits = self.student.dense_logits(action)
            student_logits = self.student.dense_logits(action)
            losses.append(action_kl(student_logits, teacher_logits))
        expected = sum(losses) / 5
        gradients = torch.autograd.grad(expected, [parameters[name] for name in trainable])
        expected_norm = torch.cat([gradient.flatten() for gradient in gradients]).norm()

        forwards = []
        action_logits = self.student.action_logits

        def record_forward(inputs, positions):
            forwards.append((model.active_adapter, torch.is_grad_enabled()))
            return action_logits(inputs, positions)

        with (
            patch.object(self.student, "action_logits", side_effect=record_forward),
            patch.object(trainer.optimizer, "step", wraps=trainer.optimizer.step) as step,
            patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip,
        ):
            metrics = trainer.mopd_step(self.actions, teachers)
        self.assertEqual(forwards, [
            ("teacher-z", False), ("default", True),
            ("teacher-z", False), ("default", True),
            ("teacher-a", False), ("default", True),
        ])
        step.assert_called_once_with()
        clip.assert_called_once()
        self.assertAlmostEqual(metrics.loss, expected.item(), places=5)
        self.assertAlmostEqual(metrics.gradient_norm, expected_norm.item(), places=5)
        self.assertEqual(metrics.target_tokens, 5)
        self.assertEqual(model.active_adapter, "default")
        self.assertFalse(model.training)
        self.assertTrue(any(not torch.equal(before[name], parameters[name]) for name in trainable))
        for name, parameter in parameters.items():
            self.assertEqual(parameter.requires_grad, name in trainable)
            self.assertIsNone(parameter.grad)
            if name not in trainable:
                torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)

    def test_per_action_adapters_require_one_nonempty_name_per_action(self):
        for teachers in [(), ("teacher-a",), ("teacher-a", ""), ("teacher-a", self.teacher)]:
            with (
                self.subTest(teachers=teachers),
                self.assertRaisesRegex(ValueError, "one nonempty teacher adapter name per action"),
            ):
                self.trainer.mopd_step(self.actions, teachers)

    def test_forward_kl_matches_dense_with_frozen_teacher(self):
        student = self.student.dense_logits(self.actions[0])
        teacher = self.teacher.dense_logits(self.actions[0])
        expected = (teacher.softmax(-1) * (teacher.log_softmax(-1) - student.log_softmax(-1))).sum()
        torch.testing.assert_close(action_kl(student, teacher, direction="forward"), expected)

    def test_distillation_rejects_a_different_token_order(self):
        self.teacher.tokenizer.get_vocab = lambda: {str(token): 4 - token for token in range(5)}
        with self.assertRaisesRegex(ValueError, "identical token-to-ID mapping"):
            self.trainer.mopd_step(self.actions, self.teacher)

    def test_rl_uses_leave_one_out_advantages_and_rollout_average(self):
        temperature = 0.7
        rollout_losses = []
        for action in self.actions:
            logits = self.student.dense_logits(action) / temperature
            rollout_losses.append(F.cross_entropy(logits, torch.tensor(action.target_ids), reduction="sum"))
        expected = (rollout_losses[0] - rollout_losses[1]) / 2
        rollouts = [RewardedRollout([self.actions[0]], 1.0), RewardedRollout([self.actions[1]], 0.0)]
        metrics = self._assert_update(expected, lambda: self.trainer.rl_step(
            rollouts, temperature=temperature, group_baseline=True,
        ))
        self.assertEqual(metrics.reward_mean, 0.5)

    def test_rl_rejects_constrained_sampling(self):
        self.student.constrain_actions = True
        with self.assertRaisesRegex(ValueError, "full-softmax sampling"):
            self.trainer.rl_step([RewardedRollout(self.actions, 1.0)], temperature=0.7)

    def test_rl_group_with_identical_rewards_cannot_move_existing_optimizer_state(self):
        self.trainer.sft_step(self.actions)
        before = self.student.model.weight.detach().clone()
        rollouts = [RewardedRollout([action], 0.1) for action in [*self.actions, self.actions[0]]]
        metrics = self.trainer.rl_step(rollouts, temperature=1.0, group_baseline=True)
        self.assertEqual(metrics.gradient_norm, 0.0)
        torch.testing.assert_close(self.student.model.weight, before, rtol=0, atol=0)

    def test_cross_tokenizer_matches_utf8_spans_and_dense_gradient(self):
        self.student.tokenizer = self.teacher.tokenizer = _ByteTokenizer()
        self.student.eos_ids = [0]
        self.student.prompt_ids = lambda messages: [2, 3]
        self.teacher.action_ids = lambda text, append_eos: [4, 3] if text == "éx" and not append_eos else []
        self.teacher.prompt_ids = lambda messages: [4, 4]
        student_action = ActionExample([2, 3], [1, 2, 3])
        teacher_action = ActionExample([4, 4], [4, 3])
        student_logits = self.student.dense_logits(student_action)
        teacher_logits = self.teacher.dense_logits(teacher_action)
        student_logps = -F.cross_entropy(student_logits, torch.tensor(student_action.target_ids), reduction="none")
        teacher_logps = -F.cross_entropy(teacher_logits, torch.tensor(teacher_action.target_ids), reduction="none")
        expected = ((student_logps[:2].sum() - teacher_logps[0]).square() / 2
                    + (student_logps[2] - teacher_logps[1]).square()) / 6
        gradient, = torch.autograd.grad(expected, self.student.model.parameters())
        action_with_eos = ActionExample(student_action.prompt_ids, [*student_action.target_ids, 0])
        sample = CrossTokenizerAction(action_with_eos, [{"role": "user", "content": "question"}])
        trainer = ActionTrainer(self.student, chunk_tokens=1, max_grad_norm=100.0)
        metrics = trainer.cross_tokenizer_step([sample], self.teacher)
        self.assertAlmostEqual(metrics.loss, expected.item(), places=5)
        self.assertAlmostEqual(metrics.gradient_norm, gradient.norm().item(), places=5)
        self.assertEqual((metrics.target_tokens, metrics.aligned_bytes, metrics.aligned_spans), (3, 3, 2))

    def test_cached_cross_tokenizer_matches_live_update(self):
        cached_student = _Backend(seed=1)
        for student in (self.student, cached_student):
            student.tokenizer = _ByteTokenizer()
            student.eos_ids = [0]
            student.prompt_ids = lambda messages: [2, 3] if messages else [1, 2, 3]
        self.teacher.tokenizer = _ByteTokenizer()
        teacher_tokens = {"éx": [4, 3], "xéé": [3, 1, 2, 4]}
        self.teacher.action_ids = Mock(side_effect=lambda text, append_eos: teacher_tokens[text])
        self.teacher.prompt_ids = lambda messages: [4, 4]
        samples = [
            CrossTokenizerAction(ActionExample([2, 3], [1, 2, 3, 0]), [{"role": "user", "content": "question"}]),
            CrossTokenizerAction(ActionExample([1, 2, 3], [3, 4, 1, 2]), []),
        ]
        cached = [
            CachedCrossTokenizerAction(samples[0], "éx", [2, 3], [-2.5, -0.9]),
            CachedCrossTokenizerAction(samples[1], "xéé", (1, 2, 3, 5), (0.0, -0.3, -1.2, -2.6)),
        ]
        scores_by_target = {
            tuple(teacher_tokens[item.teacher_text]): torch.tensor(item.teacher_logprobs) for item in cached
        }
        live_trainer = ActionTrainer(self.student, chunk_tokens=1, max_grad_norm=100.0)
        cached_trainer = ActionTrainer(cached_student, chunk_tokens=1, max_grad_norm=100.0)
        score_tokens = live_trainer._score_tokens

        def score_with_mock_teacher(backend, action):
            if backend is self.teacher:
                self.assertEqual(action.prompt_ids, [4, 4])
                self.assertFalse(torch.is_grad_enabled())
                return scores_by_target[tuple(action.target_ids)]
            return score_tokens(backend, action)

        with (
            patch.object(live_trainer, "_score_tokens", side_effect=score_with_mock_teacher),
            patch.object(live_trainer.optimizer, "step", wraps=live_trainer.optimizer.step) as live_step,
            patch.object(cached_trainer.optimizer, "step", wraps=cached_trainer.optimizer.step) as cached_step,
        ):
            live_metrics = live_trainer.cross_tokenizer_step(samples, self.teacher)
            cached_metrics = cached_trainer.cached_cross_tokenizer_step(cached)
        live_step.assert_called_once_with()
        cached_step.assert_called_once_with()
        self.assertEqual(
            self.teacher.action_ids.call_args_list,
            [call("éx", append_eos=False), call("xéé", append_eos=False)],
        )
        self.assertEqual((cached_metrics.prompt_tokens, cached_metrics.target_tokens), (5, 7))
        self.assertEqual((cached_metrics.aligned_bytes, cached_metrics.aligned_spans), (8, 5))
        self.assertEqual(
            replace(cached_metrics, seconds=0, tokens_per_second=0),
            replace(live_metrics, seconds=0, tokens_per_second=0),
        )
        torch.testing.assert_close(cached_student.model.weight, self.student.model.weight, rtol=0, atol=0)
        self.assertFalse(cached_student.model.training)

    def test_cached_cross_tokenizer_rejects_invalid_artifacts_before_update(self):
        self.student.tokenizer = _ByteTokenizer()
        self.student.eos_ids = [0]
        self.student.prompt_ids = lambda messages: [2, 3]
        sample = CrossTokenizerAction(ActionExample([2, 3], [1, 2, 3, 0]), [])
        cached = CachedCrossTokenizerAction(sample, "éx", [2, 3], [-2.5, -0.9])
        cases = [
            (replace(cached, teacher_text="éy"), "must match the sampled action bytes"),
            (replace(cached, teacher_text="e\u0301x"), "must match the sampled action bytes"),
            (replace(cached, teacher_byte_offsets=[], teacher_logprobs=[]), "one byte offset per token"),
            (replace(cached, teacher_logprobs=[-2.5]), "one byte offset per token"),
            (replace(cached, teacher_byte_offsets=[0, 3]), "byte offsets must be positive"),
            (replace(cached, teacher_byte_offsets=[-1, 3]), "byte offsets must be positive"),
            (replace(cached, teacher_byte_offsets=[3, 3]), "strictly increasing"),
            (replace(cached, teacher_byte_offsets=[4, 3]), "strictly increasing"),
            (replace(cached, teacher_byte_offsets=[1.5, 3]), "byte offsets must be positive"),
            (replace(cached, teacher_byte_offsets=[1, 2]), "end.*UTF-8 byte length"),
            (replace(cached, teacher_byte_offsets=[2, 4]), "end.*UTF-8 byte length"),
            (replace(cached, teacher_logprobs=[float("nan"), -1.0]), "finite and nonpositive"),
            (replace(cached, teacher_logprobs=[float("-inf"), -1.0]), "finite and nonpositive"),
            (replace(cached, teacher_logprobs=[-1.0, 0.1]), "finite and nonpositive"),
        ]
        for action, error in [
            (ActionExample([1], [1, 2, 3, 0]), "recorded student prompt IDs"),
            (ActionExample([], [1, 2, 3, 0]), "nonempty prompt and target"),
            (ActionExample([2, 3], [0]), "nonempty prompt and target"),
            (ActionExample([2, 3], [1, 0, 2, 3]), "without added or special tokens"),
            (ActionExample([2, 3], [1, 3]), "invalid UTF-8"),
            (ActionExample([2, 3], [5, 0]), "student vocabulary"),
        ]:
            cases.append((replace(cached, sample=replace(sample, action=action)), error))
        with patch.object(self.trainer.optimizer, "step", wraps=self.trainer.optimizer.step) as step:
            with self.assertRaisesRegex(ValueError, "requires sampled student actions"):
                self.trainer.cached_cross_tokenizer_step([])
            for invalid, error in cases:
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, error):
                    self.trainer.cached_cross_tokenizer_step([cached, invalid])
        step.assert_not_called()
        self.assertFalse(self.student.model.training)

    def test_offline_teacher_text_uses_student_prompt_and_target_encoding(self):
        backend = SimpleNamespace(
            prompt_ids=lambda messages: [len(messages)],
            action_ids=lambda target, append_eos: [len(target)] + ([0] if append_eos else []),
        )
        example = ActionExample.from_text(backend, [{"role": "user", "content": "question"}], "text")
        self.assertEqual(example, ActionExample([1], [4, 0]))


class ModelGenerationTests(unittest.TestCase):
    def test_native_tools_and_json_constraints_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "native_tools and constrain_actions are mutually exclusive"):
            ModelBackend("unused", native_tools=True, constrain_actions=True)

    def test_prompt_ids_use_native_tool_template_only_when_enabled(self):
        model = ModelBackend.__new__(ModelBackend)
        model.tokenizer = Mock()
        model.tokenizer.apply_chat_template.return_value = "rendered JSON prompt"
        model.tokenizer.encode.return_value = [1, 2]
        model.enable_thinking = False
        messages = [{"role": "user", "content": "Submit."}]

        with patch("mopd.native_tools.native_prompt_ids", return_value=[3, 4]) as native_prompt_ids:
            model.native_tools = False
            self.assertEqual(model.prompt_ids(messages), [1, 2])
            native_prompt_ids.assert_not_called()

            model.native_tools = True
            self.assertEqual(model.prompt_ids(messages), [3, 4])
            native_prompt_ids.assert_called_once_with(model.tokenizer, messages, enable_thinking=False)

        model.tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        model.tokenizer.encode.assert_called_once_with("rendered JSON prompt", add_special_tokens=False)

    def test_action_grammar_requires_fields_from_runtime_contract(self):
        from lmformatenforcer import JsonSchemaParser

        cases = {
            '{"action":"submit"}': True,
            '{"action":"read","path":"x"}': True,
            '{"command":"echo hi","action":"exec","cwd":"."}': True,
            '{"action":"edit","path":"x","old":"a","new":"b"}': True,
            '{"action":"read"}': False,
            '{"action":"exec","command":""}': False,
            '{"action":"submit","path":"x"}': False,
            '{"action":"list","path":42}': False,
            '{"action":"bogus"}': False,
        }
        for text, valid in cases.items():
            with self.subTest(text=text):
                parser = JsonSchemaParser(_action_schema())
                for character in text:
                    if character not in parser.get_allowed_characters():
                        self.assertFalse(valid)
                        break
                    parser = parser.add_character(character)
                else:
                    self.assertEqual(parser.can_end(), valid)

    def test_grammar_processor_handles_dead_end_and_no_finite_scores(self):
        token_ids = torch.tensor([[1, 2]])
        scores = torch.tensor([[3.0, 2.0, -torch.inf, 0.0]])
        parser = SimpleNamespace(can_end=lambda: False)
        enforcer = SimpleNamespace(prefix_states={(1, 2): SimpleNamespace(parser=parser)})
        processor = _ActionLogitsProcessor(enforcer, eos_ids=[0])
        for allowed in ([], [0], [2], [9]):
            enforcer.get_allowed_tokens = lambda tokens: SimpleNamespace(allowed_tokens=allowed)
            with self.assertRaisesRegex(ConstrainedActionError, "no valid continuation token"):
                processor(token_ids, scores)
        enforcer.get_allowed_tokens = lambda tokens: SimpleNamespace(allowed_tokens=[1, 2])
        self.assertEqual(processor(token_ids, scores).tolist(), [[-torch.inf, 2.0, -torch.inf, -torch.inf]])
        parser.can_end = lambda: True
        enforcer.get_allowed_tokens = lambda tokens: SimpleNamespace(allowed_tokens=[0, 1])
        self.assertEqual(processor(token_ids, scores).tolist(), [[3.0, -torch.inf, -torch.inf, -torch.inf]])

    def test_generate_until_preflight_and_stopping_criterion(self):
        model = ModelBackend.__new__(ModelBackend)
        model._generate = Mock()
        with self.assertRaises(TimeoutError):
            model.generate_until([], max_new_tokens=2, temperature=0, seed=7, deadline=monotonic() - 1)
        model._generate.assert_not_called()
        deadline = monotonic() + 10
        model.generate_until([], max_new_tokens=2, temperature=0, seed=7, deadline=deadline)
        model._generate.assert_called_once_with([], 2, 0, 7, deadline=deadline)
        ids = torch.tensor([[1], [2]])
        self.assertEqual(_GenerationDeadline(deadline)(ids, None).tolist(), [False, False])
        self.assertEqual(_GenerationDeadline(monotonic() - 1)(ids, None).tolist(), [True, True])
