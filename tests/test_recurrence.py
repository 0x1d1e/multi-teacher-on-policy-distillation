"""CPU checks with randomly initialized Transformers LFM3 models."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch
from transformers import Lfm3Config, Lfm3ForCausalLM
from transformers.cache_utils import DynamicCache

from mopd.recurrence import RecurrentLFM3

START = 5
WIDTH = 4
PASSES = 3
RTOL = 1e-4
ATOL = 1e-5


def _model(attention="eager", num_layers=10, sliding_window=4):
    config = Lfm3Config(
        vocab_size=47,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=sliding_window,
        conv_L_cache=5,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation=attention,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(289)
        return Lfm3ForCausalLM(config).eval()


def _tokens():
    return torch.tensor([
        [8, 9, 13, 12, 21, 5, 23, 10, 6, 4, 19],
        [3, 28, 23, 6, 12, 22, 31, 7, 13, 8, 9],
    ])


class RecurrentLFM3Tests(unittest.TestCase):
    @torch.no_grad()
    def test_one_pass_calls_native_decoder_and_matches_logits_and_cache_exactly(self):
        ids = _tokens()[:, :7]
        mask = torch.ones_like(ids)
        mask[0, :2] = 0
        position_ids = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        keep = torch.tensor([[2, 5], [3, 6]])
        for attention in ("eager", "sdpa"):
            with self.subTest(attention=attention):
                model = _model(attention)
                wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=1, bridge_rank=4)
                self.assertIs(wrapper.causal_lm, model)
                self.assertEqual(list(wrapper.bridge_parameters()), [])
                for use_cache in (False, True):
                    with self.subTest(use_cache=use_cache):
                        kwargs = {"attention_mask": mask, "position_ids": position_ids, "use_cache": use_cache}
                        stock = model(ids, logits_to_keep=keep, output_hidden_states=True, **kwargs)
                        with patch.object(model.model, "forward", wraps=model.model.forward) as native_forward:
                            result = wrapper(ids, logits_to_keep=keep, capture_states=True, **kwargs)
                        native_forward.assert_called_once()
                        torch.testing.assert_close(result.logits, stock.logits, rtol=0, atol=0)
                        torch.testing.assert_close(result.last_hidden_state, stock.hidden_states[-1], rtol=0, atol=0)
                        self.assertEqual(len(result.pass_hidden_states), 1)
                        torch.testing.assert_close(
                            result.pass_hidden_states[0], stock.hidden_states[START + WIDTH], rtol=0, atol=0
                        )
                        if not use_cache:
                            self.assertIsNone(result.cache)
                            continue
                        self.assertEqual(result.cache.extra_passes, ())
                        self.assertIsInstance(result.cache.primary, DynamicCache)
                        self.assertEqual(result.cache.get_seq_length(), ids.shape[1])
                        for index, kind in enumerate(model.config.layer_types):
                            if kind == "conv":
                                torch.testing.assert_close(
                                    result.cache.primary.get_conv_state(index), stock.cache.get_conv_state(index),
                                    rtol=0, atol=0,
                                )
                            else:
                                actual = result.cache.primary.layers[index]
                                expected = stock.cache.layers[index]
                                torch.testing.assert_close(actual.keys, expected.keys, rtol=0, atol=0)
                                torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
                        next_token = _tokens()[:, 7:8]
                        continued = wrapper(next_token, use_cache=True, cache=result.cache)
                        stock_continued = model(next_token, use_cache=True, cache=stock.cache)
                        self.assertIs(continued.cache, result.cache)
                        torch.testing.assert_close(continued.logits, stock_continued.logits, rtol=0, atol=0)

    @torch.no_grad()
    def test_physical_layers_positions_and_raw_block_exits(self):
        model = _model()
        wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=PASSES)
        ids = _tokens()
        positions = torch.arange(11, 22)[None, :]
        stock = model.model(ids, position_ids=positions, output_hidden_states=START + WIDTH, use_cache=False)
        layer_calls = []

        def record(layer, args, kwargs, output):
            layer_calls.append((layer, args[0], kwargs["position_ids"], output))

        with ExitStack() as hooks:
            for layer in model.model.layers:
                hooks.enter_context(layer.register_forward_hook(record, with_kwargs=True))
            result = wrapper(ids, position_ids=positions, capture_states=True)

        layers = list(model.model.layers)
        stop = START + WIDTH
        expected = layers[:stop] + layers[START:stop] * (PASSES - 1) + layers[stop:]
        self.assertEqual([call[0] for call in layer_calls], expected)
        self.assertTrue(all(call[2] is positions for call in layer_calls))
        self.assertEqual(len(result.pass_hidden_states), PASSES)
        torch.testing.assert_close(result.pass_hidden_states[0], stock.hidden_states[stop], rtol=0, atol=0)
        for pass_index, state in enumerate(result.pass_hidden_states):
            end = stop + pass_index * WIDTH
            self.assertIs(state, layer_calls[end - 1][3])
            self.assertIs(state, layer_calls[end][1])
        stock_logits = model(ids, position_ids=positions, use_cache=False).logits
        self.assertFalse(torch.equal(result.logits, stock_logits))

    def _decode_chunks(self, wrapper, ids, chunks, attention_mask=None):
        offset = 0
        cache = None
        logits = []
        for width in chunks:
            end = offset + width
            result = wrapper(
                ids[:, offset:end],
                attention_mask=attention_mask[:, :end] if attention_mask is not None else None,
                use_cache=True,
                cache=cache,
            )
            if cache is not None:
                self.assertIs(result.cache, cache)
            cache = result.cache
            self.assertEqual(cache.get_seq_length(), end)
            self.assertIsNone(result.pass_hidden_states)
            logits.append(result.logits)
            offset = end
        self.assertEqual(offset, ids.shape[1])
        return torch.cat(logits, dim=1), cache

    def _assert_cache_layout(self, model, cache, tokens_seen):
        self.assertEqual(len(cache.extra_passes), PASSES - 1)
        tensor_addresses = set()
        for pass_index, native_cache in enumerate((cache.primary, *cache.extra_passes)):
            self.assertIsInstance(native_cache, DynamicCache)
            self.assertEqual(len(native_cache.layers), model.config.num_hidden_layers)
            for index, (kind, layer) in enumerate(zip(model.config.layer_types, native_cache.layers, strict=True)):
                active = pass_index == 0 or START <= index < START + WIDTH
                if kind == "conv":
                    state = native_cache.get_conv_state(index)
                    if not active:
                        self.assertIsNone(state)
                        continue
                    self.assertEqual(state.shape[-1], model.config.conv_L_cache)
                    tensors = (state,)
                else:
                    self.assertEqual(layer.get_seq_length(), tokens_seen if active else 0)
                    if not active:
                        self.assertIsNone(layer.keys)
                        self.assertIsNone(layer.values)
                        continue
                    retained = min(tokens_seen, model.config.sliding_window - 1) if layer.is_sliding else tokens_seen
                    self.assertEqual(layer.keys.shape[-2], retained)
                    self.assertEqual(layer.values.shape[-2], retained)
                    tensors = (layer.keys, layer.values)
                for tensor in tensors:
                    address = tensor.untyped_storage().data_ptr()
                    self.assertNotIn(address, tensor_addresses)
                    tensor_addresses.add(address)

    @torch.no_grad()
    def test_repeated_logits_are_causal_and_chunk_invariant_past_both_windows(self):
        ids = _tokens()
        for attention in ("eager", "sdpa"):
            model = _model(attention)
            for rank in (0, 4):
                with self.subTest(attention=attention, bridge_rank=rank):
                    wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=PASSES, bridge_rank=rank)
                    full = wrapper(ids, capture_states=True)
                    varied = ids.clone()
                    varied[:, 6:] = (varied[:, 6:] + 14) % model.config.vocab_size
                    changed = wrapper(varied, capture_states=True)
                    torch.testing.assert_close(full.logits[:, :6], changed.logits[:, :6], rtol=RTOL, atol=ATOL)
                    for before, after in zip(full.pass_hidden_states, changed.pass_hidden_states, strict=True):
                        torch.testing.assert_close(before[:, :6], after[:, :6], rtol=RTOL, atol=ATOL)
                    self.assertFalse(torch.equal(full.logits[:, 6:], changed.logits[:, 6:]))
                    for chunks in ((ids.shape[1],), (1,) * ids.shape[1], (3, 1, 4, 1, 2)):
                        with self.subTest(chunks=chunks):
                            decoded, cache = self._decode_chunks(wrapper, ids, chunks)
                            torch.testing.assert_close(decoded, full.logits, rtol=RTOL, atol=ATOL)
                            self._assert_cache_layout(model, cache, ids.shape[1])

                    mask = torch.ones_like(ids)
                    mask[0, :2] = 0
                    mask[1, 4] = 0
                    padded = wrapper(ids, attention_mask=mask).logits[mask.bool()]
                    for chunks in ((3, 1, 4, 1, 2), (4, 1, 6)):
                        with self.subTest(padded_chunks=chunks):
                            decoded, _ = self._decode_chunks(wrapper, ids, chunks, mask)
                            torch.testing.assert_close(decoded[mask.bool()], padded, rtol=RTOL, atol=ATOL)

    @torch.no_grad()
    def test_invalid_logit_selector_preserves_cache_for_retry(self):
        ids = _tokens()
        invalid = (
            torch.tensor([1]),
            torch.tensor([-2]),
            torch.tensor([[1], [0]]),
            torch.tensor([[-2], [0]]),
            torch.tensor([0.0]),
            torch.tensor([[0], [0]], dtype=torch.int32),
            torch.empty(1, dtype=torch.long, device="meta"),
            torch.tensor([[0], [0], [0]]),
            torch.tensor([True, False]),
            torch.tensor([[True]]),
            torch.zeros(2, 1, 1, dtype=torch.long),
            [0],
        )
        for passes in (1, PASSES):
            wrapper = RecurrentLFM3(_model(), start=START, layers=WIDTH, passes=passes)
            for keep in invalid:
                with self.subTest(passes=passes, invalid=keep):
                    cache = wrapper(ids[:, :4], use_cache=True).cache
                    with self.assertRaisesRegex((TypeError, ValueError, IndexError), "logits_to_keep"):
                        wrapper(ids[:, 4:5], use_cache=True, cache=cache, logits_to_keep=keep)
                    lengths = [cache.get_seq_length(), *(c.get_seq_length(6) for c in cache.extra_passes)]
                    self.assertEqual(lengths, [4] * passes)
                    expected = wrapper(ids[:, :5]).logits[:, -1:]
                    retried = wrapper(ids[:, 4:5], use_cache=True, cache=cache, logits_to_keep=torch.tensor([-1]))
                    self.assertIs(retried.cache, cache)
                    torch.testing.assert_close(retried.logits, expected, rtol=RTOL, atol=ATOL)

    @torch.no_grad()
    def test_logit_selector_matches_stock_indexing(self):
        ids = _tokens()[:, :5]
        selections = (
            (-2, (slice(None), slice(2, None))),
            (99, (slice(None), slice(None))),
            (torch.tensor([-5, -1, 1]), (slice(None), [0, 4, 1])),
            (torch.tensor([1, 0], dtype=torch.int32), (slice(None), [1, 0])),
            (torch.tensor([True, False, True, False, False]), (slice(None), [0, 2])),
            (torch.tensor([[3, 0]]), (slice(None), [3, 0])),
            (torch.tensor([[-2, 0], [-1, -5]]), ([[0], [1]], [[3, 0], [4, 0]])),
            (torch.tensor([[True, False, False, False, False], [False, True, False, False, False]]), ([0, 1], [0, 1])),
        )
        for passes in (1, PASSES):
            model = _model()
            wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=passes)
            full_logits = wrapper(ids).logits
            for keep, indices in selections:
                with self.subTest(passes=passes, keep=keep):
                    result = wrapper(ids, logits_to_keep=keep)
                    torch.testing.assert_close(result.logits, full_logits[indices], rtol=RTOL, atol=ATOL)
                    if passes == 1:
                        stock = model(ids, logits_to_keep=keep, use_cache=False)
                        torch.testing.assert_close(result.logits, stock.logits, rtol=0, atol=0)

    @torch.no_grad()
    def test_cached_window_one_rejected_only_with_sliding_layers(self):
        ids = _tokens()[:, :4]
        for passes in (1, PASSES):
            with self.subTest(passes=passes):
                model = _model(sliding_window=1)
                wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=passes)
                self.assertEqual(wrapper(ids).logits.shape[:2], ids.shape)
                with patch.object(model.model.layers[0], "forward", wraps=model.model.layers[0].forward) as first_layer:
                    with self.assertRaisesRegex(ValueError, "sliding_window=1"):
                        wrapper(ids, use_cache=True)
                    first_layer.assert_not_called()
                model.config.sliding_window = 4
                cache = wrapper(ids, use_cache=True).cache
                model.config.sliding_window = 1
                with self.assertRaisesRegex(ValueError, "sliding_window=1"):
                    wrapper(ids[:, :1], use_cache=True, cache=cache)
                self.assertEqual(cache.get_seq_length(), ids.shape[1])
                self.assertTrue(all(c.get_seq_length(6) == ids.shape[1] for c in cache.extra_passes))

                full_only = _model(num_layers=4, sliding_window=1)
                wrapper = RecurrentLFM3(full_only, start=1, layers=2, passes=passes)
                full = wrapper(ids).logits
                mixed, _ = self._decode_chunks(wrapper, ids, (2, 1, 1))
                torch.testing.assert_close(full, mixed, rtol=RTOL, atol=ATOL)

    def test_bridge_gradients_and_optimizer_leave_frozen_backbone_untouched(self):
        model = _model().requires_grad_(False)
        keys = tuple(model.state_dict())
        weights = {name: value.detach().clone() for name, value in model.named_parameters()}
        wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=PASSES, bridge_rank=4)
        bridge = list(wrapper.bridge_parameters())
        torch.testing.assert_close(wrapper.bridge.gate_logits.sigmoid(), torch.full((PASSES - 1,), 0.1))
        self.assertEqual(sum(parameter.numel() for parameter in bridge), 2 * 4 * model.config.hidden_size + PASSES - 1)
        self.assertEqual({id(parameter) for parameter in bridge}, {
            id(parameter) for parameter in wrapper.parameters() if parameter.requires_grad
        })
        before_bridge = [parameter.detach().clone() for parameter in bridge]
        optimizer = torch.optim.SGD(bridge, lr=0.1)

        ids = _tokens()
        stock = model.model(ids, output_hidden_states=START + WIDTH, use_cache=False)
        result = wrapper(ids, capture_states=True)
        torch.testing.assert_close(result.pass_hidden_states[0], stock.hidden_states[START + WIDTH], rtol=0, atol=0)
        loss = torch.nn.functional.cross_entropy(result.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        for parameter in bridge:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertTrue(torch.count_nonzero(parameter.grad).item() > 0)
        self.assertTrue(torch.all(wrapper.bridge.gate_logits.grad != 0))
        optimizer.step()

        for name, parameter in model.named_parameters():
            self.assertIsNone(parameter.grad)
            torch.testing.assert_close(parameter, weights[name], rtol=0, atol=0)
        self.assertEqual(tuple(model.state_dict()), keys)
        for parameter, before in zip(bridge, before_bridge, strict=True):
            self.assertFalse(torch.equal(parameter, before))

    @torch.no_grad()
    def test_terminal_conv_block_and_inputs_embeds(self):
        model = _model()
        start = model.config.num_hidden_layers - 1
        self.assertEqual(model.config.layer_types[start], "conv")
        ids = _tokens()
        native = RecurrentLFM3(model, start=start, layers=1, passes=1)
        repeated = RecurrentLFM3(model, start=start, layers=1, passes=8)
        baseline = native(ids, capture_states=True)
        with_embeds = repeated(inputs_embeds=model.model.embed_tokens(ids), capture_states=True, logits_to_keep=1)
        self.assertEqual(len(with_embeds.pass_hidden_states), 8)
        self.assertIs(with_embeds.pass_hidden_states[-1], with_embeds.last_hidden_state)
        self.assertEqual(with_embeds.logits.shape, (ids.shape[0], 1, model.config.vocab_size))
        torch.testing.assert_close(with_embeds.pass_hidden_states[0], baseline.last_hidden_state, rtol=0, atol=0)
        full, _ = self._decode_chunks(repeated, ids, (11,))
        mixed, _ = self._decode_chunks(repeated, ids, (4, 1, 6))
        torch.testing.assert_close(full, mixed, rtol=RTOL, atol=ATOL)

    @torch.no_grad()
    def test_configuration_and_cache_validation(self):
        model = _model(num_layers=24)
        for width in (4, 6, 8, 12):
            with self.subTest(width=width):
                RecurrentLFM3(model, start=24 - width, layers=width, passes=8)
                with self.assertRaisesRegex(ValueError, "within the decoder"):
                    RecurrentLFM3(model, start=25 - width, layers=width, passes=8)
        for overrides in ({"start": -1}, {"layers": 0}, {"passes": 0}, {"passes": 9}, {"bridge_rank": -1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                RecurrentLFM3(model, **({"start": 1, "layers": 4, "passes": 2} | overrides))
        with self.assertRaises(TypeError):
            RecurrentLFM3(model, start=True, layers=4, passes=2)

        ids = _tokens()[:, :2]
        wrapper = RecurrentLFM3(model, start=START, layers=WIDTH, passes=2)
        cache = wrapper(ids, use_cache=True).cache
        with self.assertRaisesRegex(ValueError, "use_cache=True"):
            wrapper(ids, cache=cache)
        with self.assertRaisesRegex(ValueError, "must come from this"):
            wrapper(ids, use_cache=True, cache=cache.primary)
        for other_passes in (2, 3):
            other = RecurrentLFM3(model, start=START, layers=WIDTH, passes=other_passes)
            with self.assertRaisesRegex(ValueError, "must come from this"):
                other(ids, use_cache=True, cache=cache)
        self.assertEqual(cache.get_seq_length(), ids.shape[1])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            wrapper(ids, inputs_embeds=model.model.embed_tokens(ids))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            wrapper()
