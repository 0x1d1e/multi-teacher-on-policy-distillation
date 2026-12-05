"""Fixed-depth weight sharing for the Transformers 5.24.1 LFM3 decoder."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.lfm3.modeling_lfm3 import Lfm3ForCausalLM

_MASK_FACTORIES = {
    "full_attention": create_causal_mask,
    "sliding_attention": create_sliding_window_causal_mask,
    "conv": create_recurrent_attention_mask,
}


def _validate_logit_selector(
    selection: int | torch.Tensor, batch: int, tokens: int, device: torch.device
) -> None:
    if type(selection) is int:
        return
    if not isinstance(selection, torch.Tensor) or selection.layout != torch.strided or selection.ndim not in (1, 2):
        raise TypeError("logits_to_keep must be an integer or a strided 1D or 2D tensor")

    if selection.dtype == torch.bool:
        expected = (tokens,) if selection.ndim == 1 else (batch, tokens)
        if selection.shape != expected:
            raise ValueError(f"boolean logits_to_keep must have shape {expected}")
    elif selection.ndim == 2:
        if selection.dtype != torch.long:
            raise TypeError("2D index logits_to_keep must have dtype torch.long")
        if selection.shape[0] not in (1, batch):
            raise ValueError("2D index logits_to_keep must match or broadcast to the input batch")
    elif selection.dtype not in (torch.int, torch.long):
        raise TypeError("1D index logits_to_keep must have dtype torch.int or torch.long")

    # Native advanced indexing accepts CPU indices. The 2D integer gather
    # requires indices on the hidden-state device.
    advanced_index = selection.ndim == 1 or selection.dtype == torch.bool
    if selection.device != device and not (advanced_index and selection.device.type == "cpu"):
        raise ValueError("logits_to_keep indices must be on the hidden-state device")
    if selection.dtype != torch.bool and ((selection < -tokens) | (selection >= tokens)).any():
        raise IndexError(f"logits_to_keep indices must be in [{-tokens}, {tokens - 1}]")


@dataclass(frozen=True)
class RecurrentLFM3Cache:
    """Mutable sequence history held in independent native caches.

    Use one cache per sequence batch and pass it back to the wrapper that made
    it. Extra caches track sequence length at the repeated attention indices.
    """

    primary: DynamicCache
    extra_passes: tuple[DynamicCache, ...]
    _owner: object = field(repr=False)

    def get_seq_length(self) -> int:
        return self.primary.get_seq_length()


@dataclass(frozen=True)
class RecurrentLFM3Output:
    """Logits, cache, normalized decoder output, and optional block exits.

    Captured states are ordered by pass, after any bridge and before the
    suffix. If the block ends at the final layer, states use the decoder's
    final normalization, matching the native hidden-state output convention.
    """

    logits: torch.Tensor
    cache: RecurrentLFM3Cache | None
    last_hidden_state: torch.Tensor
    pass_hidden_states: tuple[torch.Tensor, ...] | None = None


class _ResidualBridge(nn.Module):
    def __init__(self, hidden_size: int, rank: int, extra_passes: int, device: torch.device):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(rank, hidden_size, bias=False, device=device, dtype=torch.float32)
        nn.init.normal_(self.up.weight, std=0.01 / math.sqrt(rank))
        self.gate_logits = nn.Parameter(torch.full((extra_passes,), -math.log(9.0), device=device, dtype=torch.float32))

    def forward(self, before: torch.Tensor, after: torch.Tensor, pass_index: int) -> torch.Tensor:
        delta = after - before
        correction = self.up(self.down(delta.to(self.down.weight.dtype))).to(delta.dtype)
        gate = self.gate_logits[pass_index].sigmoid().to(delta.dtype)
        return before + gate * (delta + correction)


class RecurrentLFM3(nn.Module):
    """Reuse a contiguous block of an existing LFM3 model at a fixed depth.

    ``start`` is a zero-based physical layer index. The prefix and suffix run
    once. The borrowed causal LM keeps its parameters and trainability flags.
    Freeze it before optimizing ``bridge_parameters()`` for bridge-only tuning.

    With one pass, stock LFM3 treats a one-token input as an unpadded decode
    step for convolution. Use multi-token chunks for padding in that mode.
    Multiple passes honor a 2D padding mask even for a one-token chunk.
    """

    def __init__(self, causal_lm: Lfm3ForCausalLM, *, start: int, layers: int, passes: int, bridge_rank: int = 0):
        super().__init__()
        if not isinstance(causal_lm, Lfm3ForCausalLM):
            raise TypeError("causal_lm must be an Lfm3ForCausalLM")
        if any(type(value) is not int for value in (start, layers, passes, bridge_rank)):
            raise TypeError("start, layers, passes, and bridge_rank must be integers")
        config = causal_lm.model.config
        if start < 0 or layers < 1 or start + layers > config.num_hidden_layers:
            raise ValueError("the repeated block must be within the decoder and contain at least one layer")
        if not 1 <= passes <= 8:
            raise ValueError("passes must be between 1 and 8")
        if bridge_rank < 0:
            raise ValueError("bridge_rank must be nonnegative")

        self.causal_lm = causal_lm
        self._start = start
        self._stop = start + layers
        self._passes = passes
        self._cache_owner = object()
        self.bridge = None
        if bridge_rank and passes > 1:
            device = causal_lm.model.embed_tokens.weight.device
            self.bridge = _ResidualBridge(config.hidden_size, bridge_rank, passes - 1, device)

    def bridge_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only trainable bridge parameters. Save via ``bridge.state_dict()``."""
        return iter(()) if self.bridge is None else self.bridge.parameters()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool = False,
        cache: RecurrentLFM3Cache | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        *,
        capture_states: bool = False,
        inputs_embeds: torch.Tensor | None = None,
    ) -> RecurrentLFM3Output:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if cache is not None:
            if not use_cache:
                raise ValueError("a cache requires use_cache=True")
            if not isinstance(cache, RecurrentLFM3Cache) or cache._owner is not self._cache_owner:
                raise ValueError("cache must come from this RecurrentLFM3 wrapper")

        decoder = self.causal_lm.model
        config = decoder.config
        if use_cache and config.sliding_window == 1 and "sliding_attention" in config.layer_types:
            raise ValueError("cached LFM3 sliding attention requires sliding_window > 1 (got sliding_window=1)")

        if inputs_embeds is None:
            if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
                raise ValueError("input_ids must have shape (batch, tokens)")
            if input_ids.dtype not in (torch.int, torch.long):
                raise TypeError("input_ids must have dtype torch.int or torch.long")
            batch, tokens = input_ids.shape
        else:
            if not isinstance(inputs_embeds, torch.Tensor) or inputs_embeds.ndim != 3:
                raise ValueError("inputs_embeds must have shape (batch, tokens, hidden_size)")
            batch, tokens, hidden_size = inputs_embeds.shape
            if hidden_size != config.hidden_size or not inputs_embeds.is_floating_point():
                raise ValueError("inputs_embeds must be floating point with the decoder's hidden size")
        if not batch or not tokens:
            raise ValueError("LFM3 requires a nonempty input batch and token sequence")
        _validate_logit_selector(logits_to_keep, batch, tokens, decoder.embedding_norm.weight.device)

        if use_cache and cache is None:
            cache = RecurrentLFM3Cache(
                primary=DynamicCache(config=decoder.config),
                extra_passes=tuple(DynamicCache(config=decoder.config) for _ in range(self._passes - 1)),
                _owner=self._cache_owner,
            )

        if self._passes == 1:
            at_decoder_end = self._stop == decoder.config.num_hidden_layers
            output = decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache.primary if cache is not None else None,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_hidden_states=self._stop if capture_states and not at_decoder_end else False,
                output_attentions=False,
                return_dict=True,
            )
            hidden_states = output.last_hidden_state
            pass_states = None
            if capture_states:
                pass_states = (hidden_states if at_decoder_end else output.hidden_states[self._stop],)
        else:
            if inputs_embeds is None:
                inputs_embeds = decoder.embed_tokens(input_ids)
            hidden_states, pass_states = self._repeated_forward(
                inputs_embeds, attention_mask, position_ids, cache, capture_states
            )

        logits = self.causal_lm.lm_head(slice_logits_to_keep(hidden_states, logits_to_keep))
        return RecurrentLFM3Output(logits, cache, hidden_states, pass_states)

    def _repeated_forward(self, inputs_embeds, attention_mask, position_ids, cache, capture_states):
        decoder = self.causal_lm.model
        config = decoder.config
        layer_types = config.layer_types
        primary = cache.primary if cache is not None else None
        if position_ids is None:
            past_length = primary.get_seq_length() if primary is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_length)[None, :]

        def make_masks(pass_cache, mask_indices):
            if isinstance(attention_mask, dict):
                return attention_mask
            masks = {
                layer_type: _MASK_FACTORIES[layer_type](
                    config=config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=pass_cache,
                    position_ids=position_ids,
                    layer_idx=index,
                )
                for layer_type, index in mask_indices.items()
            }
            if (
                "conv" in masks
                and inputs_embeds.shape[1] == 1
                and isinstance(attention_mask, torch.Tensor)
                and attention_mask.ndim == 2
            ):
                # Upstream assumes a singleton chunk is a generated token.
                # A caller can also isolate a padding token in that chunk.
                masks["conv"] = attention_mask[:, -1:].contiguous()
            return masks

        native_masks = make_masks(primary, dict.fromkeys(layer_types))
        position_embeddings = {
            layer_type: decoder.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=layer_type)
            for layer_type in decoder.rotary_emb.layer_types
        }

        def run_layers(hidden_states, start, stop, pass_cache, masks):
            for index in range(start, stop):
                layer_type = layer_types[index]
                hidden_states = decoder.layers[index](
                    hidden_states,
                    attention_mask=masks[layer_type],
                    position_embeddings=position_embeddings.get(layer_type),
                    position_ids=position_ids,
                    cache=pass_cache,
                )
            return hidden_states

        block_indices = {
            layer_types[index]: index for index in range(self._start, self._stop)
        }
        pass_states = [] if capture_states else None
        hidden_states = run_layers(inputs_embeds, 0, self._stop, primary, native_masks)
        if pass_states is not None:
            pass_states.append(hidden_states)
        for pass_index in range(self._passes - 1):
            pass_cache = cache.extra_passes[pass_index] if cache is not None else None
            # Native mask inference can select an unused physical layer. Size
            # each replay mask from an active layer before updating that cache.
            masks = make_masks(pass_cache, block_indices) if pass_cache is not None else native_masks
            repeated = run_layers(hidden_states, self._start, self._stop, pass_cache, masks)
            hidden_states = repeated if self.bridge is None else self.bridge(hidden_states, repeated, pass_index)
            if pass_states is not None:
                pass_states.append(hidden_states)

        hidden_states = run_layers(hidden_states, self._stop, config.num_hidden_layers, primary, native_masks)
        hidden_states = decoder.embedding_norm(hidden_states)
        if pass_states is not None and self._stop == config.num_hidden_layers:
            pass_states = [decoder.embedding_norm(state) for state in pass_states[:-1]] + [hidden_states]
        return hidden_states, tuple(pass_states) if pass_states is not None else None
