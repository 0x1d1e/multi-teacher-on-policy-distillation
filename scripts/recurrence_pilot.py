"""Screen fixed LFM3 recurrence and fit one bridge on archived train actions.

Run with the project Python under taskset (1–12 available CPUs). Use --check
for offline CPU preflight. A CUDA run requires a new immediate child of runs/.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
LOCK = REPO / "scripts/pmopd-pilot.bash"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
MODEL = RUNS / "models/snapshots" / REVISION
ADAPTER = RUNS / "lfm3-sft-v1/adapter"
REFERENCES = RUNS / "pmopd-v1/references"
SOURCE_PINS = {
    REFERENCES / "manifest.json": "4a0bf0ce8a7c75aa1fa3a79baa7464311469848b4288eb27d6561f2509b1852f",
    REFERENCES / "references.jsonl": "2ead2b2f5c9eefb88a2c8712d59eeedecd86da42bd61894dbc0cc0c4836c6011",
    ADAPTER / "adapter_config.json": "f969e94beae18bafaa1aa19a463c2c731d8320bc3b41a500ea400e29af58917c",
    ADAPTER / "adapter_model.safetensors": "68884684872d8d20d792bbd4a683af327d5a2ce51ec78c3e56589944ad76417a",
    MODEL / "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    MODEL / "generation_config.json": "0095ba7158e938b1e2d3082d412f00d8be85e42cbbd7608b63866f7a081cf270",
    MODEL / "special_tokens_map.json": "7946f864cbfb62a1b041bda937244210a1a87f4a6cab3a48b791131b2cd57f88",
    MODEL / "tokenizer_config.json": "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457",
    MODEL / "tokenizer.json": "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701",
    MODEL / "chat_template.jinja": "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818",
    MODEL / "model.safetensors": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
}
FAMILIES = {
    "screen": ("pages", "adjustments", "packet", "variables"),
    "fit": ("weekday", "cached-values", "export", "tree-index"),
    "confirmation": ("invoice", "date-filter", "quality", "windows"),
}
TASKS_PER_FAMILY = {"screen": 2, "fit": 3, "confirmation": 2}
SEED = 37
MAX_TOKENS = 1024
CACHE_CHUNKS = (241, 17, 1, 13)
# The semantic gate runs on an FP32 eager control. NF4/BF16 kernels drift by
# 1-5 logits between chunked and uncached paths, so their deltas are recorded
# rather than gated (see runs/recurrence-pilot-v2/cache-diagnostics.json).
SEMANTIC_MAX_ABS = 0.01
SEMANTIC_MEAN_ABS = 0.001
SCREEN_BAND = 0.01
BRIDGE_RANK = 8
BRIDGE_LR = 0.001
CLIP_NORM = 1.0
GREEDY_TOKENS = 8


@dataclass(frozen=True)
class Arm:
    name: str
    start: int
    layers: int
    passes: int
    bridge_rank: int = 0

    def wrapper_settings(self):
        return {"start": self.start, "layers": self.layers, "passes": self.passes, "bridge_rank": self.bridge_rank}


@dataclass(frozen=True)
class Example:
    task_id: str
    family: str
    turn: int
    action: str
    prompt: list[int]
    target: list[int]

    def evidence(self):
        return {
            "task_id": self.task_id, "family": self.family, "turn": self.turn, "action": self.action,
            "prompt_tokens": len(self.prompt), "target_tokens": len(self.target),
            "example_sha256": digest(asdict(self)),
        }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_line(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(json_line(value).encode()).hexdigest()


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def cpu_mask():
    cpus = sorted(os.sched_getaffinity(0))
    require(1 <= len(cpus) <= 12, "run under taskset with an available CPU affinity of 1–12 cores")
    return cpus


def configure_environment(cpus, check):
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": str(len(cpus)),
        "MKL_NUM_THREADS": str(len(cpus)), "OPENBLAS_NUM_THREADS": str(len(cpus)),
    })
    if not check:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def raw_arms(depth):
    grid = [
        Arm(f"raw-w{width}-{position}-p{passes}", start, width, passes)
        for width in (4, 6, 8, 12)
        for position, start in (("start", 0), ("center", (depth - width) // 2), ("end", depth - width))
        for passes in range(2, 9)
    ]
    return grid + [Arm(f"raw-w3-s11-p{passes}", 11, 3, passes) for passes in range(2, 5)]


def archived_examples(encoder, vocab_size):
    manifest = json.loads((REFERENCES / "manifest.json").read_bytes())
    rows = [json.loads(line) for line in (REFERENCES / "references.jsonl").read_bytes().splitlines()]
    require(manifest["schema_version"] == 1 and manifest["stage"] == "references"
            and manifest["arguments"]["split"] == "train" and manifest["status"] == "complete"
            and manifest["summary"]["verified"] == len(rows) == 48,
            "expected the complete archive of 48 verified train references")
    tasks = manifest["tasks"]
    task_ids = [row["task_id"] for row in rows]
    require(task_ids == manifest["task_ids"] == [task["id"] for task in tasks] and len(set(task_ids)) == 48,
            "train reference archive task IDs differ from its manifest")
    families = set(itertools.chain.from_iterable(FAMILIES.values()))
    require(families == {task["family"] for task in tasks} and len(families) == sum(map(len, FAMILIES.values())),
            "screen, fit, and confirmation must partition the train fixture families")
    unknown = encoder.tokenizer.unk_token_id
    by_family = {task["family"]: [] for task in tasks}
    eligible_count = 0
    for task, row in sorted(zip(tasks, rows, strict=True), key=lambda pair: pair[0]["id"]):
        task_id, family = task["id"], task["family"]
        episode = row["episode"]
        require(task["split"] == "train" and task_id.startswith("train-") and row["verified"] is True
                and episode["task_id"] == task_id and episode["submitted"] is True
                and episode["public_passed"] is True and episode["termination"] == "submitted",
                f"{task_id}: expected a verified, public-passing train reference")
        choices = []
        for turn, step in enumerate(episode["steps"], start=1):
            messages, text = step["messages"], step["raw_response"]
            roles = ["system", "user"] + ["assistant", "user"] * (turn - 1)
            require([message["role"] for message in messages] == roles and not step["action_failed"]
                    and json.loads(text) == step["action"], f"{task_id} turn {turn}: invalid archived action")
            prompt = encoder.prompt_ids(messages)
            target = encoder.action_ids(text, append_eos=True)
            require(prompt and target and target[-1] in encoder.eos_ids,
                    f"{task_id} turn {turn}: missing prompt or action terminator")
            for name, tokens in (("prompt", prompt), ("target", target)):
                invalid = sorted({token for token in tokens if not 0 <= token < vocab_size or token == unknown})
                require(not invalid, f"{task_id} turn {turn}: OOV or unknown {name} token IDs {invalid}")
            if len(prompt) + len(target) <= MAX_TOKENS:
                choices.append(Example(task_id, family, turn, step["action"]["action"], prompt, target))
        eligible_count += len(choices)
        if choices:
            # Prefer the last substantive change or command, falling back to the first action.
            substantive = [example for example in choices if example.action in {"edit", "write", "exec"}]
            by_family[family].append(substantive[-1] if substantive else choices[0])
    groups = {}
    for group, families in FAMILIES.items():
        count = TASKS_PER_FAMILY[group]
        for family in families:
            require(len(by_family[family]) >= count, f"{group}/{family}: too few actions under the length cap")
        groups[group] = [by_family[family][index] for index in range(count) for family in families]
    return groups, eligible_count


def preflight():
    for path, expected in SOURCE_PINS.items():
        require(sha256_file(path) == expected, f"source SHA-256 mismatch for {path}")
    from transformers import AutoTokenizer

    from mopd.model import ModelBackend

    config = json.loads((MODEL / "config.json").read_bytes())
    generation_config = json.loads((MODEL / "generation_config.json").read_bytes())
    require(config["model_type"] == "lfm3" and config["num_hidden_layers"] == 24
            and config["layer_types"][11:14] == ["conv", "sliding_attention", "conv"]
            and sum(CACHE_CHUNKS[:-1]) > config["sliding_window"], "unexpected LFM3 decoder layout")
    # Bind the actual ModelBackend renderers without calling its CUDA-only initializer.
    encoder = ModelBackend.__new__(ModelBackend)
    encoder.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                                      trust_remote_code=False)
    encoder.native_tools = encoder.enable_thinking = False
    eos_ids = generation_config["eos_token_id"]
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids]
    turn_end = encoder.tokenizer.get_added_vocab().get("<|im_end|>")
    encoder.eos_ids = list(dict.fromkeys(
        token for token in (turn_end, encoder.tokenizer.eos_token_id, *eos_ids) if token is not None
    ))
    groups, eligible_count = archived_examples(encoder, config["vocab_size"])
    probe = max(groups["screen"], key=lambda example: (len(example.prompt), example.task_id))
    require(len(probe.prompt) >= sum(CACHE_CHUNKS), "screen has no archived prompt long enough for cache verification")
    stock = Arm("stock", 0, 1, 1)
    arms = raw_arms(config["num_hidden_layers"])
    protocol = {
        "schema_version": 1, "model_revision": REVISION,
        "source_sha256": {str(path.relative_to(REPO)): sha for path, sha in SOURCE_PINS.items()},
        "train_reference_tasks": 48, "actions_under_length_cap": eligible_count,
        "reference_split": "train", "seed": SEED, "max_prompt_plus_target_tokens": MAX_TOKENS,
        "render": "archived messages via ModelBackend.prompt_ids and raw action via action_ids with EOS",
        "family_groups": FAMILIES,
        "selection": "first eligible task IDs per family, one last edit/write/exec or first action per task, interleaved families",
        "items": {group: [example.evidence() for example in items] for group, items in groups.items()},
        "prompt_oov_tokens": 0, "target_oov_tokens": 0, "vocab_size": config["vocab_size"],
        "eos_token_ids": encoder.eos_ids,
        "stock": asdict(stock), "raw_arms": [asdict(arm) for arm in arms],
        "score": "teacher-forced reference action-token cross-entropy including EOS, in nats",
        "timing": "CUDA-synchronized wall time and PyTorch allocated bytes, with one unmeasured stock scoring warm-up",
        "screen_category_band_nats_per_token": SCREEN_BAND,
        "bridge_selection": "2–4 pass raw arms with finite NLL, ordered by screen NLL category, NLL, passes, width, start, then verified on the FP32 semantic control",
        "cache_semantics": "FP32 eager full-precision weights with the SFT adapter, cached chunks vs uncached",
        "quantized_cache_drift": "recorded for the native NF4/BF16 SDPA path without gating",
        "bridge_fit": {"objective": "reference_action_ce", "rank": BRIDGE_RANK, "optimizer": "AdamW",
                       "learning_rate": BRIDGE_LR, "weight_decay": 0.0, "gradient_clip_norm": CLIP_NORM,
                       "steps": len(groups["fit"])},
        "probe_item": probe.evidence(), "cache_chunks": CACHE_CHUNKS,
        "cache_probe_tokens_sha256": digest(probe.prompt[:sum(CACHE_CHUNKS)]),
        "cache_tolerance": {"max_absolute_logit_delta": SEMANTIC_MAX_ABS, "mean_absolute_logit_delta": SEMANTIC_MEAN_ABS},
        "greedy_probe": {"fixed_new_tokens": GREEDY_TOKENS, "stop_on_eos": False},
    }
    protocol["protocol_sha256"] = digest(protocol)
    return protocol, groups, probe, stock, arms


class Journal:
    def __init__(self, stream):
        self.stream = stream

    def record(self, event, *, label=None, **data):
        self.stream.write(json_line({"event": event, "label": label, **data}) + "\n")
        self.stream.flush()
        print(f"{event} {label or ''}".rstrip(), flush=True)


def begin_cuda(torch):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated(), perf_counter()


def end_cuda(torch, measurement):
    baseline, start = measurement
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return {"seconds": perf_counter() - start, "baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": peak, "peak_above_baseline_bytes": peak - baseline}


def action_logits(torch, model, example):
    count = len(example.target)
    inputs = torch.tensor([example.prompt + example.target[:-1]], device="cuda")
    targets = torch.tensor(example.target, device="cuda")
    logits = model(inputs, use_cache=False, logits_to_keep=count).logits[0]
    require(logits.shape[0] == count, "expected one next-token logit row per action target")
    return logits.float(), targets


def score(torch, model, examples):
    per_example = []
    torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for example in examples:
            measurement = begin_cuda(torch)
            logits, targets = action_logits(torch, model, example)
            loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            metrics = end_cuda(torch, measurement)
            per_example.append({**example.evidence(), **metrics,
                                "nll_sum": loss if math.isfinite(loss) else None,
                                "nll_per_token": loss / len(example.target) if math.isfinite(loss) else None})
            del logits, targets
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    tokens = sum(row["target_tokens"] for row in per_example)
    finite = all(row["nll_sum"] is not None for row in per_example)
    total = math.fsum(row["nll_sum"] for row in per_example) if finite else None
    peak_row = max(per_example, key=lambda row: row["peak_allocated_bytes"])
    return {"status": "ok" if finite else "non_finite_nll", "examples": per_example, "seconds": elapsed,
            "target_tokens": tokens, "nll_sum": total, "nll_per_token": total / tokens if finite else None,
            "baseline_at_peak_case_bytes": peak_row["baseline_allocated_bytes"],
            "peak_allocated_bytes": peak_row["peak_allocated_bytes"]}


def cache_storage(torch, cache):
    storages = {}

    def collect(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            if storage.nbytes():
                storages[(value.device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, dict):
            collect(tuple(value.values()))
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)

    caches = (cache.primary, *cache.extra_passes) if hasattr(cache, "primary") else (cache,)
    for native_cache in caches:
        for layer in native_cache.layers:
            for field in ("keys", "values", "conv_states", "recurrent_states"):
                collect(getattr(layer, field, None))
    require(storages, "cache probe found no live PyTorch cache tensor storage")
    return {"cache_storage_bytes": sum(storages.values()), "cache_storages": len(storages)}


def latent_stats(torch, states):
    if not states:
        return None
    vectors = [state[0].float() for state in states]
    norms = [vector.norm(dim=-1) for vector in vectors]
    result = {"mean_l2_norm_by_pass": [value.mean().item() for value in norms],
              "mean_successive_cosine": [torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
                                         for a, b in itertools.pairwise(vectors)]}
    return {name: [value if math.isfinite(value) else None for value in values] for name, values in result.items()}


def check_cache(torch, model, prompt, *, capture_states=False, tolerance=None, autocast=True):
    length = sum(CACHE_CHUNKS)
    inputs = torch.tensor([prompt[:length]], device="cuda")
    kwargs = {"capture_states": True} if capture_states else {}
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
    with torch.inference_mode(), ctx:
        uncached = model(inputs, use_cache=False, **kwargs)
        require(uncached.cache is None, "uncached probe unexpectedly returned cache state")
        latent = latent_stats(torch, getattr(uncached, "pass_hidden_states", None))
        reference = uncached.logits
        del uncached
        cache = None
        offset, absolute_sum, max_delta, argmax_matches = 0, 0.0, 0.0, 0
        finite = True
        chunks = []
        for count in CACHE_CHUNKS:
            end = offset + count
            output = model(inputs[:, offset:end], use_cache=True, cache=cache)
            cache = output.cache
            history = cache.get_seq_length() if cache is not None else None
            if history != end:
                return {"status": "fail", "reason": f"expected cache history {end}, got {history}", "chunks": chunks}
            expected = reference[:, offset:end]
            if output.logits.shape != expected.shape:
                return {"status": "fail", "reason": f"cached and uncached logit shapes differ at token {end}",
                        "chunks": chunks}
            delta = (output.logits.float() - expected.float()).abs()
            chunk_max = delta.max().item()
            finite &= math.isfinite(chunk_max)
            max_delta = max(max_delta, chunk_max)
            absolute_sum += delta.sum().item()
            argmax_matches += (output.logits.argmax(dim=-1) == expected.argmax(dim=-1)).sum().item()
            chunks.append({"tokens": count, "history_tokens": end, **cache_storage(torch, cache)})
            offset = end
            del output, delta
    mean_delta = absolute_sum / reference.numel()
    if tolerance is None:
        status = "measured" if finite else "fail"
    else:
        passed = finite and max_delta <= tolerance[0] and mean_delta <= tolerance[1]
        status = "pass" if passed else "fail"
    return {"status": status, "sequence_tokens": length,
            "mean_absolute_logit_delta": mean_delta if finite else None,
            "max_absolute_logit_delta": max_delta if finite else None,
            "argmax_agreement": argmax_matches / length, "chunks": chunks, "latent": latent}


def measure_arm(torch, model, arm, examples, prompt, journal, phase, *, semantic_model=None):
    label = f"{phase}/{arm.name}"
    journal.record("arm_started", label=label)
    result = {"arm": asdict(arm)}
    try:
        result["score"] = score(torch, model, examples)
        result["cache"] = check_cache(torch, model, prompt, capture_states=arm.passes > 1)
        if semantic_model is not None:
            result["semantic_cache"] = check_cache(
                torch, semantic_model, prompt, capture_states=arm.passes > 1,
                tolerance=(SEMANTIC_MAX_ABS, SEMANTIC_MEAN_ABS), autocast=False,
            )
    except torch.cuda.OutOfMemoryError as error:
        result["status"] = "cuda_out_of_memory"
        result["error"] = str(error)
    else:
        result["status"] = result["score"]["status"]
        semantic = result.get("semantic_cache")
        if result["status"] == "ok" and semantic is not None and semantic["status"] != "pass":
            result["status"] = "semantic_cache_failed"
    if result["status"] == "cuda_out_of_memory":
        torch.cuda.empty_cache()
    journal.record("arm_finished", label=label, **result)
    return result


def screen_category(result, baseline):
    if "score" not in result or result["score"]["nll_per_token"] is None:
        return "unscored"
    delta = result["score"]["nll_per_token"] - baseline
    if delta < -SCREEN_BAND:
        return "lower_nll"
    if delta > SCREEN_BAND:
        return "higher_nll"
    return "within_band"


def choose_arm(screen, verify_semantic):
    order = {"lower_nll": 0, "within_band": 1, "higher_nll": 2}
    candidates = [result for result in screen if result["arm"]["passes"] <= 4
                  and result["score"]["status"] == "ok" and result["screen_category"] in order]
    require(candidates, "no 2–4 pass arm produced a finite NLL")
    ranked = sorted(candidates, key=lambda result: (order[result["screen_category"]],
                                                    result["score"]["nll_per_token"],
                                                    result["arm"]["passes"], result["arm"]["layers"],
                                                    result["arm"]["start"]))
    for winner in ranked:
        arm = Arm(**winner["arm"])
        winner["semantic_cache"] = verify_semantic(arm)
        if winner["semantic_cache"]["status"] == "pass":
            return arm, winner["screen_category"]
    require(False, "no 2–4 pass arm passed the FP32 semantic cache check")


def load_semantic_control(torch):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.float32,
        device_map={"": "cuda:0"}, attn_implementation="eager", use_safetensors=True,
    )
    return PeftModel.from_pretrained(model, ADAPTER, is_trainable=False).eval()


def single_pass_parity(torch, native, one_pass, prompt):
    inputs = torch.tensor([prompt[:sum(CACHE_CHUNKS)]], device="cuda")
    checks = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, splits in (("uncached", (inputs.shape[1],)), ("cached", CACHE_CHUNKS)):
            native_cache = recurrent_cache = None
            use_cache = name == "cached"
            offset = 0
            exact = True
            for count in splits:
                tokens = inputs[:, offset:offset + count]
                a = native(tokens, use_cache=use_cache, cache=native_cache)
                b = one_pass(tokens, use_cache=use_cache, cache=recurrent_cache)
                exact &= torch.equal(a.logits, b.logits)
                native_cache, recurrent_cache = a.cache, b.cache
                offset += count
            checks[name] = {"exact_logits": exact, "tokens": offset}
    return checks


def fit_bridge(torch, model, frozen, examples, journal):
    params = list(model.bridge_parameters())
    require(params and all(parameter.requires_grad for parameter in params)
            and not any(parameter.requires_grad for parameter in frozen.parameters()),
            "expected a trainable bridge on a frozen SFT causal LM")
    initial = [parameter.detach().clone() for parameter in params]
    optimizer = torch.optim.AdamW(params, lr=BRIDGE_LR, weight_decay=0.0)
    steps = []
    for step, example in enumerate(examples, start=1):
        journal.record("fit_started", label=str(step), example=example.evidence())
        measurement = begin_cuda(torch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, targets = action_logits(torch, model, example)
            loss = torch.nn.functional.cross_entropy(logits, targets)
        require(torch.isfinite(loss).item(), f"bridge step {step}: non-finite reference action CE")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        metrics = {**end_cuda(torch, measurement), **example.evidence(), "step": step,
                   "reference_action_ce": loss.item(), "bridge_gradient_norm": norm.item()}
        steps.append(metrics)
        journal.record("fit_finished", label=str(step), **metrics)
        del logits, targets, loss
    optimizer.zero_grad(set_to_none=True)
    require(any(not torch.equal(before, after) for before, after in zip(initial, params, strict=True))
            and all(parameter.grad is None for parameter in frozen.parameters()),
            "expected updated bridge parameters and no gradients on the SFT causal LM")
    return steps


def greedy_probe(torch, model, prompt, eos_ids):
    inputs = torch.tensor([prompt], device="cuda")
    generated, decode = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        measurement = begin_cuda(torch)
        output = model(inputs, use_cache=True, logits_to_keep=1)
        cache = output.cache
        token = output.logits[:, -1:].argmax(dim=-1)
        prefill = {**end_cuda(torch, measurement), **cache_storage(torch, cache)}
        for _ in range(GREEDY_TOKENS):
            token_id = token.item()
            generated.append(token_id)
            if len(generated) == GREEDY_TOKENS:
                break
            measurement = begin_cuda(torch)
            output = model(token, use_cache=True, cache=cache, logits_to_keep=1)
            cache = output.cache
            token = output.logits[:, -1:].argmax(dim=-1)
            decode.append(end_cuda(torch, measurement))
    decode_seconds = math.fsum(step["seconds"] for step in decode)
    return {"prompt_tokens": len(prompt), "generated_token_ids": generated, "prefill": prefill,
            "first_eos_position": next((index for index, token in enumerate(generated, 1) if token in eos_ids), None),
            "decode_steps": decode, "decode_seconds": decode_seconds,
            "decode_seconds_per_step": decode_seconds / len(decode),
            "final_cache": {"history_tokens": cache.get_seq_length(), **cache_storage(torch, cache)}}


def save_bridge(root, model, arm, protocol, fit_steps):
    from safetensors.torch import save

    tensors = {name: parameter.detach().cpu() for name, parameter in model.bridge.named_parameters()}
    path = root / "bridge.safetensors"
    with path.open("xb") as stream:
        stream.write(save(tensors))
    metadata = {"arm": asdict(arm), "revision": REVISION, "dtype_by_parameter": {
        name: str(tensor.dtype) for name, tensor in tensors.items()},
        "parameters": sum(tensor.numel() for tensor in tensors.values()),
        "weights_sha256": sha256_file(path), "source_sha256": protocol["source_sha256"],
        "protocol_sha256": protocol["protocol_sha256"], "fit": protocol["bridge_fit"],
        "fit_item_sha256": [step["example_sha256"] for step in fit_steps]}
    write_json(root / "bridge.json", metadata)
    return metadata


def run(root, cpus, prepared, journal):
    import torch
    import transformers

    from mopd.model import ModelBackend
    from mopd.recurrence import RecurrentLFM3

    protocol, groups, probe, stock, arms = prepared
    require(torch.cuda.device_count() == 1, "expected exactly one visible CUDA GPU")
    torch.set_num_threads(len(cpus))
    torch.manual_seed(SEED)
    device = torch.cuda.get_device_properties(0)
    runtime = {"cpu_ids": cpus, "gpu": device.name, "gpu_total_memory_bytes": device.total_memory,
               "torch": str(torch.__version__), "transformers": transformers.__version__,
               "cuda": torch.version.cuda, "autocast": "cuda_bfloat16", "quantization": "NF4 double quantization",
               "pilot_sha256": sha256_file(Path(__file__)), "recurrence_sha256": sha256_file(REPO / "mopd/recurrence.py"),
               "model_backend_sha256": sha256_file(REPO / "mopd/model.py"),
               "semantic_control": "FP32 eager full-precision weights with the SFT adapter",
               "quantized_cache_drift": "recorded, not gated",
               "cache_bytes": "distinct live PyTorch cache tensor storages by device and address, including retained view backing storage"}
    journal.record("loading_model", **runtime)
    backend = ModelBackend(MODEL, trainable=False, quantize=True, adapter_path=ADAPTER,
                           revision=REVISION, local_files_only=True, device="cuda:0")
    native = backend.model.get_base_model()
    require(backend.model.active_adapters == ["default"] and backend.eos_ids == protocol["eos_token_ids"]
            and backend.vocab_size == protocol["vocab_size"]
            and not any(parameter.requires_grad for parameter in native.parameters()),
            "expected the active frozen SFT adapter and the preflight tokenizer settings")

    def wrapper(arm):
        return RecurrentLFM3(native, **arm.wrapper_settings()).eval()

    journal.record("loading_semantic_control")
    control = load_semantic_control(torch)
    control_base = control.get_base_model()

    def verify_semantic(arm, base):
        model = RecurrentLFM3(base, **arm.wrapper_settings()).eval()
        journal.record("semantic_started", label=arm.name)
        result = check_cache(torch, model, probe.prompt, capture_states=arm.passes > 1,
                             tolerance=(SEMANTIC_MAX_ABS, SEMANTIC_MEAN_ABS), autocast=False)
        journal.record("semantic_finished", label=arm.name, **result)
        return result

    journal.record("stock_warmup")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        action_logits(torch, native, probe)
    stock_screen = measure_arm(torch, native, stock, groups["screen"], probe.prompt, journal, "screen",
                               semantic_model=control)
    baseline = stock_screen.get("score", {}).get("nll_per_token")
    require(baseline is not None, "stock screen could not produce a finite reference NLL")
    require(stock_screen["semantic_cache"]["status"] == "pass",
            "stock failed the FP32 semantic cache check: "
            f"{stock_screen['semantic_cache'].get('max_absolute_logit_delta')}")
    screen = [measure_arm(torch, wrapper(arm), arm, groups["screen"], probe.prompt, journal, "screen") for arm in arms]
    for result in screen:
        result["screen_category"] = screen_category(result, baseline)
    journal.record("screen_finished", stock_nll_per_token=baseline,
                   categories={result["arm"]["name"]: result["screen_category"] for result in screen})
    selected, category = choose_arm(screen, lambda arm: verify_semantic(arm, control_base))
    journal.record("arm_selected", label=selected.name, arm=asdict(selected), screen_category=category)

    bridge_arm = Arm(f"bridge-{selected.name}", selected.start, selected.layers, selected.passes, BRIDGE_RANK)
    bridge = wrapper(bridge_arm)
    semantic_bridge = RecurrentLFM3(control_base, **bridge_arm.wrapper_settings()).eval()
    semantic_bridge.bridge = bridge.bridge
    journal.record("semantic_started", label=bridge_arm.name)
    bridge_semantic = check_cache(torch, semantic_bridge, probe.prompt, capture_states=True,
                                  tolerance=(SEMANTIC_MAX_ABS, SEMANTIC_MEAN_ABS), autocast=False)
    journal.record("semantic_finished", label=bridge_arm.name, **bridge_semantic)
    require(bridge_semantic["status"] == "pass", "bridge arm failed the FP32 semantic cache check")
    del semantic_bridge
    control_base = None
    del control
    torch.cuda.empty_cache()
    one_pass = wrapper(Arm("stock-parity", selected.start, selected.layers, 1, BRIDGE_RANK))
    # Share the actual bridge to verify that a single pass bypasses it before and after fitting.
    one_pass.bridge = bridge.bridge
    parity_before = single_pass_parity(torch, native, one_pass, probe.prompt)
    journal.record("single_pass_parity", label="before", **parity_before)
    require(all(check["exact_logits"] for check in parity_before.values()), "single-pass logits differ before bridge fitting")

    confirm = groups["confirmation"]
    raw = wrapper(selected)
    confirmation = {
        "stock": measure_arm(torch, native, stock, confirm, probe.prompt, journal, "confirmation"),
        "raw": measure_arm(torch, raw, selected, confirm, probe.prompt, journal, "confirmation"),
        "bridge_before": measure_arm(torch, bridge, bridge_arm, confirm, probe.prompt, journal, "confirmation-before"),
    }
    fit_steps = fit_bridge(torch, bridge, native, groups["fit"], journal)
    parity_after = single_pass_parity(torch, native, one_pass, probe.prompt)
    journal.record("single_pass_parity", label="after", **parity_after)
    require(all(check["exact_logits"] for check in parity_after.values()), "single-pass logits differ after bridge fitting")
    confirmation["bridge_after"] = measure_arm(torch, bridge, bridge_arm, confirm, probe.prompt, journal, "confirmation-after")

    greedy = {}
    for label, model in (("stock", native), ("raw", raw), ("bridge_after", bridge)):
        journal.record("greedy_started", label=label)
        greedy[label] = greedy_probe(torch, model, probe.prompt, backend.eos_ids)
        journal.record("greedy_finished", label=label, **greedy[label])
    bridge_metadata = save_bridge(root, bridge, bridge_arm, protocol, fit_steps)
    completed = all(result.get("score", {}).get("status") == "ok" for result in confirmation.values())
    nll = {key: value.get("score", {}).get("nll_per_token") for key, value in confirmation.items()}
    comparisons = (("raw", "stock"), ("bridge_before", "stock"), ("bridge_after", "stock"),
                   ("bridge_after", "raw"), ("bridge_after", "bridge_before"))
    deltas = {f"{a}_minus_{b}": nll[a] - nll[b] if nll[a] is not None and nll[b] is not None else None
              for a, b in comparisons}
    write_json(root / "report.json", {"status": "complete" if completed else "confirmation_failed", "protocol": protocol,
                                    "runtime": runtime, "stock_screen": stock_screen, "raw_screen": screen,
                                    "selected_arm": asdict(selected), "selected_category": category,
                                    "confirmation": confirmation, "confirmation_delta_nll_per_token": deltas,
                                    "bridge_fit_steps": fit_steps, "bridge_checkpoint": bridge_metadata, "greedy": greedy,
                                    "single_pass_parity": {"before": parity_before, "after": parity_after}})
    require(completed, "confirmation had non-finite NLL, failed cache checks, or an out-of-memory arm")
    journal.record("complete", label=str(root / "report.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate and render local inputs on CPU")
    parser.add_argument("--run-dir", type=Path, default=RUNS / "recurrence-pilot-v1",
                        help="new immediate child of the repository runs directory")
    args = parser.parse_args(argv)
    try:
        cpus = cpu_mask()
        configure_environment(cpus, args.check)
        if args.check:
            protocol, _, _, _, _ = preflight()
            print(json_line({"status": "preflight_ok", "cpu_ids": cpus, "protocol": protocol}))
            return 0
        root = args.run_dir.resolve()
        require(root.parent == RUNS and not root.exists() and not args.run_dir.is_symlink(),
                "--run-dir must be a new immediate child of runs/")
        with LOCK.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("another P-MOPD runner holds the GPU lock") from error
            print("Validating local model, adapter, and train reference hashes", flush=True)
            prepared = preflight()
            root.mkdir(mode=0o700)
            write_json(root / "protocol.json", prepared[0])
            with (root / "events.jsonl").open("x", encoding="utf-8") as stream:
                journal = Journal(stream)
                try:
                    run(root, cpus, prepared, journal)
                except (Exception, KeyboardInterrupt) as error:
                    journal.record("run_failed", error_type=type(error).__name__, error=str(error))
                    raise
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"recurrence-pilot: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "recurrence-pilot: interrupted. Existing run evidence is preserved.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
