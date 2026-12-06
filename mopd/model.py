"""Native Transformers CUDA backend for LFM3 and Qwen text generation."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import RLock
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .agent import Generation


@dataclass(frozen=True)
class GenerationMetrics:
    prompt_tokens: int
    generated_tokens: int
    seconds: float
    tokens_per_second: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int


SAMPLED_LOGPS_MODEL = "LiquidAI/LFM3-1.7B"
SAMPLED_LOGPS_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
SAMPLED_LOGPS_TRANSFORMERS = "5.24.1"


def _sampled_logps_model(model_id: str | Path, revision: str | None) -> bool:
    path = Path(model_id).expanduser()
    return revision == SAMPLED_LOGPS_REVISION and (
        str(model_id) == SAMPLED_LOGPS_MODEL
        or (path.is_dir() and path.name == revision and path.parent.name == "snapshots")
    )


class _SampledLogpsProcessor:
    """Remember one FP32 score row, then gather the ID that HF actually appended."""

    def __init__(self, prompt_length: int):
        self.prompt_length = prompt_length
        self._row: torch.Tensor | None = None
        self._normalizer: torch.Tensor | None = None
        self._selected: list[torch.Tensor] = []

    def _gather(self, token: torch.Tensor) -> None:
        assert self._row is not None and self._normalizer is not None
        self._selected.append(self._row.gather(0, token.reshape(1)) - self._normalizer)
        self._row = self._normalizer = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        next_position = self.prompt_length + len(self._selected) + int(self._row is not None)
        if input_ids.shape != (1, next_position) or scores.shape[0] != 1 or scores.dtype != torch.float32:
            raise ValueError("Sampled log probabilities require sequential FP32 score rows for one sequence")
        if self._row is not None:
            self._gather(input_ids[0, -1])
        self._row = scores.detach()[0]
        self._normalizer = self._row.logsumexp(dim=0)
        return scores

    def finish(self, output: torch.Tensor) -> tuple[float, ...]:
        if self._row is None or output.shape != (1, self.prompt_length + len(self._selected) + 1):
            raise ValueError("Sampled log probabilities do not align with the final sequence")
        self._gather(output[0, -1])
        values = tuple(torch.cat(self._selected).tolist())
        if any(not math.isfinite(value) or value > 0 for value in values):
            raise ValueError("Sampled log probabilities must be finite and nonpositive")
        return values


def _sampled_logps_processor(model, config, prompt_length: int) -> _SampledLogpsProcessor:
    """Check the effective HF generation configuration before attaching the recorder."""
    from transformers import LogitsProcessorList

    effective, _ = model._prepare_generation_config(config)
    if (
        model.config.is_encoder_decoder or effective.get_generation_mode().value != "sample"
        or effective.num_beams != 1 or effective.num_return_sequences != 1
        or effective.temperature != 1.0 or effective.top_k != 0 or effective.top_p != 1.0
        or effective.max_time is not None or effective.stop_strings is not None
        or effective.return_dict_in_generate or effective.output_scores or effective.output_logits
    ):
        raise ValueError("Sampled log probabilities require standard temperature-1 HF sampling of one sequence")
    recorder = _SampledLogpsProcessor(prompt_length)
    # Transformers 5.24.1 merges custom processors before sampling warpers and normalization.
    # Resolve that same stack on CPU, including checkpoint defaults inherited by GenerationConfig.
    cpu = torch.device("cpu")
    model._prepare_special_tokens(effective, kwargs_has_attention_mask=True, device=cpu, batch_size=1)
    dummy_ids = torch.zeros((1, 1), dtype=torch.long)
    processors = model._get_logits_processor(effective, input_ids_seq_length=prompt_length, encoder_input_ids=dummy_ids,
                                             logits_processor=LogitsProcessorList([recorder]), device=cpu)
    if list(processors) != [recorder]:
        raise ValueError("Sampled log probabilities require an unmodified HF sampling distribution")
    return recorder


class ConstrainedActionError(ValueError):
    """The agent action grammar cannot continue or finish this generation."""


def _action_schema() -> dict:
    from .agent import MAX_COMMAND_CHARS, _SCHEMAS

    options = []
    for name, (required, optional) in _SCHEMAS.items():
        fields = {key: {"type": "string"} for key in sorted(required | optional)}
        if "command" in fields:
            fields["command"].update(minLength=1, maxLength=MAX_COMMAND_CHARS)
        options.append({
            "type": "object",
            "properties": {"action": {"type": "string", "enum": [name]}, **fields},
            "required": ["action", *sorted(required)],
            "additionalProperties": False,
        })
    return {"anyOf": options}


def _action_tokenizer_data(tokenizer, eos_ids: list[int], vocab_size: int):
    # LM Format Enforcer's Transformers adapter imports a tokenizer symbol removed in v5.
    from lmformatenforcer import TokenEnforcerTokenizerData

    decode = partial(tokenizer.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    decode_batch = partial(tokenizer.batch_decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    excluded = set(tokenizer.all_special_ids) | set(eos_ids)
    ids = sorted(set(tokenizer.get_vocab().values()) - excluded)
    ids = [token_id for token_id in ids if 0 <= token_id < vocab_size]
    anchor = tokenizer.encode("0", add_special_tokens=False)
    anchor_text = decode(anchor)
    regular = []
    for start in range(0, len(ids), 4096):
        chunk = ids[start:start + 4096]
        isolated = decode_batch([[token_id] for token_id in chunk])
        joined = decode_batch([anchor + [token_id] for token_id in chunk])
        for token_id, single, after_anchor in zip(chunk, isolated, joined, strict=True):
            if after_anchor.startswith(anchor_text):
                piece = after_anchor[len(anchor_text):]
                if piece:
                    regular.append((token_id, piece, len(piece) > len(single)))
    return TokenEnforcerTokenizerData(regular, lambda tokens: decode(tokens).rstrip("\ufffd"), eos_ids, False, vocab_size)


class _ActionLogitsProcessor:
    def __init__(self, enforcer, eos_ids: list[int]):
        self.enforcer = enforcer
        self.eos_ids = set(eos_ids)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        tokens = input_ids[0].tolist()
        allowed = self.enforcer.get_allowed_tokens(tokens).allowed_tokens
        complete = self.enforcer.prefix_states[tuple(tokens)].parser.can_end()
        allowed = [
            token_id for token_id in allowed
            if 0 <= token_id < scores.shape[-1] and (token_id in self.eos_ids) == complete
        ]
        if not allowed:
            raise ConstrainedActionError("Agent action grammar has no valid continuation token")
        selected = scores[:, allowed]
        finite = torch.isfinite(selected)
        if not finite.any().item():
            raise ConstrainedActionError("Agent action grammar has no valid continuation token with a finite score")
        masked = torch.full_like(scores, -torch.inf)
        masked[:, allowed] = selected.masked_fill(~finite, -torch.inf)
        return masked


class _GenerationDeadline:
    def __init__(self, deadline: float):
        self.deadline = deadline

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor | None, **kwargs) -> torch.Tensor:
        return torch.full((input_ids.shape[0],), monotonic() >= self.deadline, device=input_ids.device, dtype=torch.bool)


def _safe_adapter_path(adapter_path: str | Path, local_files_only: bool) -> Path:
    path = Path(adapter_path).expanduser()
    if not path.exists() and isinstance(adapter_path, str):
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(
            repo_id=adapter_path,
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            local_files_only=local_files_only,
        ))
    if not all((path / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
        raise ValueError(f"Expected a PEFT adapter directory with safetensors weights: {path}")
    return path


class ModelBackend:
    """Load a native HF causal LM and its tokenizer on a single CUDA device.

    `model_id` is a Hub repo or local model directory. `revision` pins its Hub
    revision. `quantize=True` uses double-quantized NF4 weights with BF16
    compute. `trainable=True` creates a LoRA adapter or resumes the adapter at
    `adapter_path`. With `trainable=False`, weights and any adapter are frozen.
    `device` selects a BF16-capable CUDA device. `local_files_only` makes all
    loads use local files. `enable_thinking` controls the native chat template.
    `constrain_actions=True` limits generation to the agent's JSON action grammar.
    `native_tools=True` renders tool calls with the checkpoint's chat template for evaluation.
    LoRA rank, alpha and target modules can be overridden when creating an adapter.
    """

    def __init__(
        self,
        model_id: str | Path,
        *,
        trainable: bool = False,
        quantize: bool = True,
        adapter_path: str | Path | None = None,
        device: str = "cuda",
        revision: str | None = None,
        local_files_only: bool = False,
        enable_thinking: bool = False,
        constrain_actions: bool = False,
        native_tools: bool = False,
        record_sampled_logps: bool = False,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        target_modules: list[str] | str | None = None,
    ) -> None:
        if native_tools and constrain_actions:
            raise ValueError("native_tools and constrain_actions are mutually exclusive")

        import transformers
        from packaging.version import Version
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if Version(transformers.__version__) < Version("5.24.1"):
            raise RuntimeError("ModelBackend requires transformers>=5.24.1 for native LFM3 support")
        if record_sampled_logps and (
            not _sampled_logps_model(model_id, revision) or constrain_actions or native_tools or trainable
            or adapter_path is None or transformers.__version__ != SAMPLED_LOGPS_TRANSFORMERS
        ):
            raise ValueError(f"Sampled log probabilities require the pinned LFM3 checkpoint, one frozen adapter, "
                             f"unmasked JSON actions, and Transformers {SAMPLED_LOGPS_TRANSFORMERS}")
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("ModelBackend requires a CUDA device with native BF16 support")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"{self.device} does not support native BF16")

        self.model_id = str(model_id)
        self.revision = revision
        self.execution_lock = RLock()
        self.trainable = trainable
        self.enable_thinking = enable_thinking
        self.constrain_actions = constrain_actions
        self.native_tools = native_tools
        self.local_files_only = local_files_only
        self.last_generation_metrics: GenerationMetrics | None = None
        self.record_sampled_logps = record_sampled_logps
        self.last_sampled_logps: tuple[float, ...] | None = None
        self._teacher_adapters: set[str] = set()
        source = dict(revision=revision, local_files_only=local_files_only, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **source)
        quantization = {}
        if quantize:
            quantization["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            **source,
            **quantization,
            dtype=torch.bfloat16,
            device_map={"": str(self.device)},
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        if record_sampled_logps and self.model.config.model_type != "lfm3":
            raise ValueError("Sampled log probabilities require native LFM3")
        self.vocab_size = self.model.config.get_text_config().vocab_size
        config = self.model.generation_config
        eos_ids = config.eos_token_id
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        turn_end = self.tokenizer.get_added_vocab().get("<|im_end|>")
        self.eos_ids = list(dict.fromkeys(
            token for token in (turn_end, self.tokenizer.eos_token_id, *eos_ids) if token is not None
        ))
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None and self.eos_ids:
            self.pad_id = self.eos_ids[0]
        if constrain_actions:
            if not self.eos_ids:
                raise ValueError("Constrained actions require a model with an EOS token")
            self._action_tokens = _action_tokenizer_data(self.tokenizer, self.eos_ids, self.vocab_size)

        if quantize:
            from peft import prepare_model_for_kbit_training

            # Keep non-quantized parameters at the same precision in a student and its reload.
            self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing=False)
        if adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model,
                _safe_adapter_path(adapter_path, local_files_only),
                is_trainable=trainable,
            )
        elif trainable:
            from peft import LoraConfig, get_peft_model

            if target_modules is None:
                target_modules = "all-linear"
                if self.model.config.model_type == "lfm3":
                    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]
            self.model = get_peft_model(self.model, LoraConfig(
                task_type="CAUSAL_LM",
                revision=revision,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
            ))
        if trainable:
            self.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.model.requires_grad_(False)
        self.model.eval()

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        """Render an action prefix with the checkpoint's chat template."""
        if self.native_tools:
            from .native_tools import native_prompt_ids

            return native_prompt_ids(self.tokenizer, messages, enable_thinking=self.enable_thinking)

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def action_ids(self, text: str, *, append_eos: bool = True) -> list[int]:
        """Encode action text as a continuation of a separately rendered prefix."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if append_eos and self.eos_ids and (not ids or ids[-1] not in self.eos_ids):
            ids.append(self.eos_ids[0])
        return ids

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> Generation:
        """Return decoded action text and exact prompt and generated token IDs."""
        return self._generate(messages, max_new_tokens, temperature, seed, deadline=None)

    def generate_until(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
        deadline: float,
    ) -> Generation:
        """Generate until the absolute monotonic deadline or a normal stop.

        Raise TimeoutError on expiry. An in-progress GPU prefill or decode step
        can cross the deadline before Transformers checks the stopping criterion.
        """
        if not math.isfinite(deadline):
            raise ValueError("Generation deadline must be a finite monotonic timestamp")
        if monotonic() >= deadline:
            raise TimeoutError("Generation deadline passed before inference")
        return self._generate(messages, max_new_tokens, temperature, seed, deadline=deadline)

    @contextmanager
    def _generation_slot(self, deadline: float | None) -> Iterator[None]:
        if deadline is None:
            with self.execution_lock:
                yield
            return
        remaining = deadline - monotonic()
        if remaining <= 0 or not self.execution_lock.acquire(timeout=remaining):
            raise TimeoutError("Generation deadline passed while waiting for the model")
        try:
            yield
        finally:
            self.execution_lock.release()

    def _generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        seed: int,
        *,
        deadline: float | None,
    ) -> Generation:
        from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteriaList

        from .agent import Generation, _parse_action

        if max_new_tokens <= 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature must be finite and nonnegative")
        prompt_ids = self.prompt_ids(messages)
        if not prompt_ids:
            raise ValueError("Generation requires a nonempty prompt")
        do_sample = temperature > 0
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_k=0 if do_sample else 50,
            top_p=1.0,
            repetition_penalty=1.0,
            eos_token_id=self.eos_ids or None,
            pad_token_id=self.pad_id,
            use_cache=True,
            disable_compile=True,
            return_dict_in_generate=False,
        )
        with self._generation_slot(deadline):
            self.last_generation_metrics = None
            self.last_sampled_logps = None
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            started = perf_counter()
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            options = {}
            recorder = None
            if self.record_sampled_logps:
                recorder = _sampled_logps_processor(self.model.get_base_model(), config, len(prompt_ids))
                options["logits_processor"] = LogitsProcessorList([recorder])
            if self.constrain_actions:
                from lmformatenforcer import JsonSchemaParser, TokenEnforcer

                enforcer = TokenEnforcer(self._action_tokens, JsonSchemaParser(_action_schema()))
                options["logits_processor"] = LogitsProcessorList([_ActionLogitsProcessor(enforcer, self.eos_ids)])
            if deadline is not None:
                if monotonic() >= deadline:
                    raise TimeoutError("Generation deadline passed before inference")
                options["stopping_criteria"] = StoppingCriteriaList([_GenerationDeadline(deadline)])
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.cuda.device(self.device), torch.random.fork_rng(devices=[self.device.index]):
                    torch.cuda.manual_seed(seed)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        output = self.model.generate(
                            input_ids=inputs,
                            attention_mask=torch.ones_like(inputs),
                            generation_config=config,
                            **options,
                        )
            finally:
                self.model.train(was_training)
            sampled_logps = recorder.finish(output) if recorder is not None else None
            token_ids = output[0, len(prompt_ids):].tolist()
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            torch.cuda.synchronize(self.device)
            seconds = perf_counter() - started
            self.last_generation_metrics = GenerationMetrics(
                len(prompt_ids), len(token_ids), seconds, len(token_ids) / seconds,
                torch.cuda.max_memory_allocated(self.device), torch.cuda.max_memory_reserved(self.device),
            )
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Generation exceeded the deadline")
            if self.constrain_actions:
                try:
                    _parse_action(text)
                except ValueError as error:
                    raise ConstrainedActionError("Generation ended before a valid agent action was complete") from error
            self.last_sampled_logps = sampled_logps
            return Generation(text=text, token_ids=token_ids, prompt_ids=prompt_ids)

    def action_logits(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Select next-token logits at action prediction positions for one prefix."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(
                input_ids=input_ids,
                logits_to_keep=positions,
                use_cache=False,
                return_dict=True,
            ).logits[0]

    def hidden_vector(self, ids: list[int], *, frozen: bool = False, last: bool = False) -> torch.Tensor:
        """Pool one sequence with the student LoRA or the frozen base encoder."""
        with self.execution_lock, torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            model = self.model
            was_training = model.training
            if frozen:
                model.eval()
            try:
                with model.disable_adapter() if frozen else nullcontext(), torch.set_grad_enabled(
                    not frozen and torch.is_grad_enabled(),
                ):
                    inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
                    base = model.get_base_model()
                    if base.config.model_type == "lfm3":
                        # The causal LM feeds this decoder output directly to its vocabulary head.
                        hidden = base.model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state
                    else:
                        hidden = model(
                            input_ids=inputs, use_cache=False, return_dict=True,
                            output_hidden_states=True, logits_to_keep=1,
                        ).hidden_states[-1]
                    return hidden[0, -1].float() if last else hidden[0].float().mean(dim=0)
            finally:
                if frozen:
                    model.train(was_training)

    def load_teacher_adapter(self, name: str, adapter_path: str | Path) -> None:
        """Register a frozen teacher LoRA using this student's own base and tokenizer."""
        from peft import PeftConfig

        with self.execution_lock:
            if not self.trainable or not name or name == "default" or name in self._teacher_adapters:
                raise ValueError("A trainable LoRA student and a unique teacher name are required")
            path = _safe_adapter_path(adapter_path, self.local_files_only)
            config = PeftConfig.from_pretrained(path)
            if config.base_model_name_or_path != self.model_id:
                raise ValueError("Teacher adapter must identify the same base checkpoint as the student")
            if config.revision is not None and self.revision is not None and config.revision != self.revision:
                raise ValueError("Teacher adapter and student identify different base revisions")
            self.model.load_adapter(path, adapter_name=name, is_trainable=False)
            self._teacher_adapters.add(name)

    @contextmanager
    def scoring_teacher(self, name: str) -> Iterator[ModelBackend]:
        """Temporarily score with a teacher adapter, restoring student state on exit."""
        with self.execution_lock:
            if name not in self._teacher_adapters:
                raise ValueError(f"Unknown teacher adapter: {name!r}")
            previous = self.model.active_adapter
            was_training = self.model.training
            try:
                self.model.set_adapter(name, inference_mode=True)
                self.model.eval()
                with torch.no_grad():
                    yield self
            finally:
                self.model.set_adapter(previous, inference_mode=previous in self._teacher_adapters)
                self.model.train(was_training)

    @contextmanager
    def scoring_base(self) -> Iterator[ModelBackend]:
        """Score the native base in eval mode with this model's adapters disabled."""
        with self.execution_lock:
            model = self.model
            modes = [(module, module.training) for module in model.modules()]
            # PEFT can re-enable gradients for the active adapter when leaving disable_adapter().
            grad_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
            try:
                model.eval()
                with model.disable_adapter(), torch.no_grad():
                    yield self
            finally:
                for parameter, requires_grad in grad_flags:
                    if parameter.requires_grad != requires_grad:
                        parameter.requires_grad_(requires_grad)
                for module, training in modes:
                    module.training = training

    def save_adapter(self, output_dir: str | Path) -> None:
        """Save the student's PEFT safetensors and tokenizer for later reload."""
        if not self.trainable:
            raise ValueError("save_adapter requires a trainable student")
        with self.execution_lock:
            self.model.save_pretrained(output_dir, safe_serialization=True, selected_adapters=["default"])
            self.tokenizer.save_pretrained(output_dir)
