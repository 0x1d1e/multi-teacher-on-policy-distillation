"""Run one offline recurrent LFM3 bridge ablation on the local fixture corpus.

Select stock (native SFT), raw (untrained recurrence), or a bridge objective
(mopd, align, jepa). Every cell evaluates greedy pass@1 on the same dev split.
Use --check to validate artifacts on CPU and --eval-only with --bridge-init to
score a saved bridge. The shared pilot lock covers every real run.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import sys
import tomllib
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter

sys.dont_write_bytecode = True
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mopd import experiments as exp
from mopd.agent import MAX_BRANCHES, SYSTEM_PROMPT, Generation
from mopd.data import load_split
from mopd.model import GenerationMetrics, ModelBackend
from scripts.pmopd_diagnostics import CACHE_PIN
from scripts.recurrence_pilot import (
    ADAPTER,
    LOCK,
    MODEL,
    REPO,
    REVISION,
    RUNS,
    SOURCE_PINS,
)

CACHE = RUNS / "pmopd-v1/teacher-cache.json"
TEACHER_PINS = {
    "coding": (
        "9571c63ed186774297e6fb2e8550b0842dde135a1c5432bdd03adb3a48f5b98b",
        "3bb0b68653b3aca35c41640bc21783defaf8f291b0a8d905adefae3740c0e731",
    ),
    "debugging": (
        "c479dd8ba8a08d99c470d2687254d1861906e5c0bfd5f8f22f44125fd0c65645",
        "e2527d785e18b3559830a324bd779a8d14f4ccf874981a30900221f6d9d2accd",
    ),
    "commands": (
        "ca1fb7ff4e6c057b79d419a1b600a38c510a967decb6ab58d343bfb2e9102482",
        "6e7ceb26101a442c265c8d6fd4ba9af8dc6ad56a25031a1ad9cb56a31568f9e5",
    ),
}
BRIDGE_ARMS = ("mopd", "align", "jepa")
DEPTH_FIELDS = ("start", "layers", "passes", "bridge_rank")


class RecurrentBackend(ModelBackend):
    """Keep native teacher and target paths while sharing the student's decoder."""

    def __init__(self, *args, depth, bridge_state=None, **kwargs):
        from mopd.recurrence import RecurrentLFM3

        super().__init__(*args, **kwargs)
        self.causal_lm = self.model.get_base_model()
        self.causal_lm.requires_grad_(False)
        self.recurrent = RecurrentLFM3(self.causal_lm, **depth)
        if (bridge := self.recurrent.bridge) is not None:
            if bridge_state is not None:
                bridge.load_state_dict(bridge_state, strict=True)
            bridge.requires_grad_(self.trainable)
            # Register just the bridge so ActionTrainer sees it without a second decoder path.
            self.model.add_module("recurrent_bridge", bridge)

    def load_teacher_adapter(self, name, adapter_path):
        with self.execution_lock:
            try:
                super().load_teacher_adapter(name, adapter_path)
            finally:
                self.causal_lm.requires_grad_(False)

    @contextmanager
    def scoring_teacher(self, name):
        with self.execution_lock:
            try:
                with super().scoring_teacher(name):
                    yield self
            finally:
                # The inherited context restores default with inference_mode=False.
                self.causal_lm.requires_grad_(False)

    def action_logits(self, input_ids, positions):
        if self.model.active_adapter in self._teacher_adapters:
            return super().action_logits(input_ids, positions)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.recurrent(input_ids, logits_to_keep=positions, use_cache=False).logits[0]

    def hidden_vector(self, ids, *, frozen=False, last=False):
        with self.execution_lock:
            if frozen:
                try:
                    return super().hidden_vector(ids, frozen=True, last=last)
                finally:
                    # PEFT's disable_adapter context can re-enable default LoRA gradients.
                    self.causal_lm.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                inputs = torch.tensor([ids], device=self.device, dtype=torch.long)
                hidden = self.recurrent(inputs, logits_to_keep=1, use_cache=False).last_hidden_state
                return hidden[0, -1].float() if last else hidden[0].float().mean(dim=0)

    def _generate(self, messages, max_new_tokens, temperature, seed, *, deadline):
        if self.constrain_actions or self.native_tools:
            raise ValueError("Recurrent generation supports unconstrained JSON action prompts only")
        if max_new_tokens <= 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature must be finite and nonnegative")
        prompt_ids = self.prompt_ids(messages)
        if not prompt_ids:
            raise ValueError("Generation requires a nonempty prompt")

        with self._generation_slot(deadline):
            self.last_generation_metrics = None
            cuda = self.device.type == "cuda"
            if cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Generation deadline passed before inference")
            started = perf_counter()
            inputs = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
            rng = torch.Generator(device=self.device).manual_seed(seed) if temperature else None
            token_ids = []
            cache = None
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    for _ in range(max_new_tokens):
                        if deadline is not None and monotonic() >= deadline:
                            break
                        output = self.recurrent(inputs, logits_to_keep=1, use_cache=True, cache=cache)
                        cache = output.cache
                        if cache is None:
                            raise RuntimeError("Recurrent forward did not return a generation cache")
                        scores = output.logits[0, -1].float()
                        if rng is None:
                            next_token = scores.argmax()
                        else:
                            if temperature < torch.finfo(torch.float32).tiny:
                                scores = scores.double()
                            probabilities = ((scores - scores.max()) / temperature).softmax(dim=-1)
                            next_token = torch.multinomial(probabilities, 1, generator=rng)
                        token_ids.append(next_token.item())
                        if token_ids[-1] in self.eos_ids:
                            break
                        inputs = next_token.reshape(1, 1)
            finally:
                self.model.train(was_training)

            text = self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if cuda:
                torch.cuda.synchronize(self.device)
            seconds = perf_counter() - started
            self.last_generation_metrics = GenerationMetrics(
                len(prompt_ids), len(token_ids), seconds, len(token_ids) / seconds,
                torch.cuda.max_memory_allocated(self.device) if cuda else 0,
                torch.cuda.max_memory_reserved(self.device) if cuda else 0,
            )
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Generation exceeded the deadline")
            return Generation(text=text, token_ids=token_ids, prompt_ids=prompt_ids)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("stock", "raw", *BRIDGE_ARMS))
    parser.add_argument("--run-dir", type=Path, help="new output directory for one cell")
    parser.add_argument("--check", action="store_true", help="verify local inputs without loading the model")
    parser.add_argument("--start", type=int, help="zero-based first recurrent decoder layer")
    parser.add_argument("--layers", type=exp._positive_int, help="number of consecutive recurrent layers")
    parser.add_argument("--passes", type=exp._positive_int, help="fixed number of block passes, from 2 to 8")
    parser.add_argument("--bridge-rank", type=exp._positive_int, help="rank for a fresh bridge (default 8)")
    parser.add_argument("--bridge-init", type=Path, help="directory containing bridge.json and bridge.safetensors")
    parser.add_argument("--eval-only", action="store_true", help="score a loaded bridge without training")
    parser.add_argument("--train-limit", type=exp._positive_int, default=3)
    parser.add_argument("--dev-limit", type=exp._positive_int, default=8)
    parser.add_argument("--seed", type=exp._seed, default=37, help="train fixture order and sampling seed")
    parser.add_argument("--dev-seed", type=exp._seed, default=37)
    parser.add_argument("--steps", type=exp._positive_int, default=3, help="fresh rollout attempts per training cell")
    parser.add_argument("--learning-rate", type=exp._positive_float, default=1e-3)
    parser.add_argument("--chunk-tokens", type=exp._positive_int, default=96)
    parser.add_argument("--max-tokens", type=exp._positive_int, default=768)
    parser.add_argument("--max-turns", type=exp._positive_int, default=8)
    parser.add_argument("--max-seconds", type=exp._positive_float, default=45)
    parser.add_argument("--grader-seconds", type=exp._positive_float, default=30)
    parser.add_argument("--temperature", type=exp._nonnegative_float, default=0.2, help="train sampling temperature")
    parser.add_argument("--alignment-weight", type=exp._positive_float, help="align arm weight (default 0.05)")
    parser.add_argument("--jepa-weight", type=exp._positive_float, help="jepa arm weight (default 0.05)")
    parser.add_argument("--quantization", choices=("4bit", "none"), default="4bit")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--constrain-actions", action="store_true", help="JSON action grammar, stock only")
    parser.set_defaults(stage="recurrence-onpolicy", model=str(MODEL), revision=REVISION,
                        enable_thinking=False, local_files_only=True, kl="reverse", teacher_routing="domain")
    return parser


def _configure_process(check):
    cpus = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, cpus)
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": str(len(cpus)),
        "MKL_NUM_THREADS": str(len(cpus)), "OPENBLAS_NUM_THREADS": str(len(cpus)),
    })
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if check:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.set_num_threads(len(cpus))
    return cpus


def _load_bridge(path, source_pins):
    from safetensors.torch import load

    files = path.resolve(strict=True)
    config_data = (files / "bridge.json").read_bytes()
    config = json.loads(config_data)
    if config.get("revision") != REVISION or any(
        config.get("source_sha256", {}).get(name) != expected for name, expected in source_pins.items()
    ):
        raise ValueError("bridge checkpoint must bind the pinned LFM3 snapshot and SFT adapter")
    weights = (files / "bridge.safetensors").read_bytes()
    weights_sha256 = hashlib.sha256(weights).hexdigest()
    if weights_sha256 != config.get("weights_sha256"):
        raise ValueError("bridge.safetensors SHA-256 does not match bridge.json")
    state = load(weights)
    if not state or any(t.dtype != torch.float32 or not t.isfinite().all().item() for t in state.values()):
        raise ValueError("bridge checkpoint must contain finite FP32 tensors")
    provenance = {"path": files, "config_sha256": hashlib.sha256(config_data).hexdigest(),
                  "weights_sha256": weights_sha256}
    return config["arm"], state, provenance, config


def _depth(args, config, source_pins):
    provided = {name: getattr(args, name) for name in DEPTH_FIELDS}
    if args.arm == "stock":
        if args.bridge_init or any(value is not None for value in provided.values()):
            raise ValueError("stock uses native depth one without recurrence options")
        return None, None, None, None
    if args.constrain_actions:
        raise ValueError("--constrain-actions is available for stock only")
    if args.bridge_init:
        if args.arm == "raw" or any(value is not None for value in provided.values()):
            raise ValueError("--bridge-init requires a bridge arm and supplies all recurrence settings")
        arm, state, provenance, checkpoint = _load_bridge(args.bridge_init, source_pins)
        if arm["name"] != args.arm:
            raise ValueError("bridge checkpoint arm differs from --arm")
        depth = {name: arm[name] for name in DEPTH_FIELDS}
    else:
        if any(provided[name] is None for name in DEPTH_FIELDS[:3]):
            raise ValueError("supply --start, --layers and --passes or load a bridge with --bridge-init")
        if args.arm == "raw" and args.bridge_rank is not None:
            raise ValueError("raw recurrence has no bridge rank")
        depth = {**provided, "bridge_rank": 0 if args.arm == "raw" else (args.bridge_rank or 8)}
        state = provenance = checkpoint = None
    start, layers, passes, rank = (depth[name] for name in DEPTH_FIELDS)
    minimum_rank = 0 if args.arm == "raw" else 1
    if (any(type(value) is not int for value in depth.values()) or start < 0 or layers < 1
            or start + layers > config["num_hidden_layers"] or not 2 <= passes <= 8
            or not minimum_rank <= rank <= config["hidden_size"]):
        raise ValueError("recurrence block, passes or bridge rank is outside the pinned model bounds")
    return depth, state, provenance, checkpoint


def _fixture_set(split, seed, limit):
    fixtures = load_split(split, seed=seed, limit=limit)
    if len(fixtures) != limit:
        raise ValueError(f"requested {limit} {split} fixtures, found {len(fixtures)}")
    rows = [{"id": f.id, "family": f.family, "domain": f.domain,
             "fixture_sha256": exp._text_sha256(exp._json(f))} for f in fixtures]
    return fixtures, {"split": split, "seed": seed, "tasks": rows,
                      "sha256": exp._text_sha256(exp._json(rows))}


def _preflight(args):
    exp._validate_args(args)
    if not MODEL.is_dir():
        raise ValueError(f"expected the pinned local snapshot at {MODEL}")
    source = exp._model_source(args)
    if args.eval_only and (args.arm not in BRIDGE_ARMS or args.bridge_init is None):
        raise ValueError("--eval-only requires a bridge arm and --bridge-init")
    if args.run_dir is not None and (args.run_dir.exists() or args.run_dir.is_symlink()):
        raise ValueError("--run-dir must be a new directory")
    training = args.arm in BRIDGE_ARMS and not args.eval_only
    for arm, name in (("align", "alignment_weight"), ("jepa", "jepa_weight")):
        if getattr(args, name) is not None and not (training and args.arm == arm):
            raise ValueError(f"--{name.replace('_', '-')} requires the {arm} training arm")

    model_config = exp._read_json(MODEL / "config.json")
    pins = {str(path.relative_to(REPO)): digest for path, digest in SOURCE_PINS.items()
            if path.parent in (MODEL, ADAPTER)}
    depth, bridge_state, bridge_input, bridge_config = _depth(args, model_config, pins)
    versions = {**exp._installed_versions(), "safetensors": importlib.metadata.version("safetensors")}
    pyproject = REPO / "pyproject.toml"
    for spec in tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]:
        name, version = spec.split("==")
        if versions.get(name, "").split("+", 1)[0] != version:
            raise ValueError(f"expected {spec}, installed version is {versions.get(name)}")
    for name, digest in pins.items():
        if exp._sha256(REPO / name) != digest:
            raise ValueError(f"pinned artifact SHA-256 mismatch for {name}")
    adapter = {"path": ADAPTER.resolve(), "sha256": {
        path.name: digest for path, digest in SOURCE_PINS.items() if path.parent == ADAPTER
    }}
    dev, dev_tasks = _fixture_set("dev", args.dev_seed, args.dev_limit)
    train, train_tasks, teachers, platonic, auxiliary_factory = [], None, {}, None, None
    if training:
        train, train_tasks = _fixture_set("train", args.seed, args.train_limit)
        domains = {fixture.domain for fixture in train}
        teachers = exp._routes([(d, RUNS / f"lfm3-specialist-{d}-v1/adapter") for d in sorted(domains)], domains)
        for domain, identity in teachers.items():
            config = exp._read_json(identity["path"] / "adapter_config.json")
            if (tuple(identity["sha256"][file] for file in ("adapter_config.json", "adapter_model.safetensors"))
                    != TEACHER_PINS[domain] or config["base_model_name_or_path"] != str(source["id"])
                    or config["revision"] != REVISION):
                raise ValueError(f"{domain} teacher adapter differs from the pinned LFM3 specialist")
        if args.arm in ("align", "jepa"):
            platonic_args = argparse.Namespace(
                platonic_cache=CACHE, platonic_cache_sha256=CACHE_PIN, seed=args.seed,
                alignment_weight=(args.alignment_weight or 0.05) if args.arm == "align" else 0.0,
                jepa_weight=(args.jepa_weight or 0.05) if args.arm == "jepa" else 0.0,
            )
            platonic, auxiliary_factory = exp._platonic_input(platonic_args)

    dependency_pins = {name: exp._sha256(REPO / name) for name in ("pyproject.toml", "uv.lock")}
    dependency_pins.update({f"scripts/{name}": exp._sha256(REPO / "scripts" / name) for name in (
        "recurrence_onpolicy.py", "recurrence_pilot.py", "pmopd_diagnostics.py",
    )})
    dependencies_sha256 = exp._text_sha256(exp._json({"files": dependency_pins, "versions": versions}))
    if bridge_config is not None:
        if bridge_config.get("dependencies_sha256") != dependencies_sha256:
            raise ValueError("bridge checkpoint dependency set differs from this run")
        if train_tasks is not None and bridge_config.get("train_corpus_sha256") != train_tasks["sha256"]:
            raise ValueError("bridge checkpoint train corpus differs from this run")
    protocol = {
        "model": source, "adapter": adapter, "teachers": teachers, "source_artifact_sha256": pins,
        "artifact_files_sha256": dependency_pins, "dependency_versions": versions,
        "dependencies_sha256": dependencies_sha256,
        "agent_prompt_sha256": exp._text_sha256(SYSTEM_PROMPT), "depth": depth,
        "bridge_input": bridge_input, "train_corpus": train_tasks, "dev_corpus": dev_tasks,
        "platonic": platonic, "dev_policy": "greedy pass@1", "train_confirm_commands": training,
        "optimization": {"objective": "sampled-action full-vocabulary reverse KL", "optimizer": "AdamW",
                         "max_grad_norm": 1.0, "trainable_model_parameters": "bridge only"} if training else None,
    }
    return protocol, train, dev, bridge_state, auxiliary_factory


def _load_backend(args, evidence, protocol, bridge_state):
    source, adapter = protocol["model"], protocol["adapter"]
    if args.arm == "stock":
        return exp._load_model(args, source, evidence, adapter=adapter)
    trainable = protocol["optimization"] is not None
    torch.manual_seed(args.seed)
    exp._cuda_peak(reset=True)
    started = monotonic()
    backend = RecurrentBackend(
        source["id"], revision=source["revision"], local_files_only=source["local_files_only"],
        quantize=args.quantization == "4bit", device=args.device, adapter_path=adapter["path"],
        trainable=trainable, depth=protocol["depth"], bridge_state=bridge_state,
    )
    for domain, teacher in protocol["teachers"].items():
        backend.load_teacher_adapter(domain, teacher["path"])
    bridge = backend.recurrent.bridge
    expected = {id(p) for p in bridge.parameters()} if trainable else set()
    if (backend.model.active_adapter != "default"
            or {id(p) for p in backend.model.parameters() if p.requires_grad} != expected):
        raise RuntimeError("recurrent model must use the SFT adapter and train only the bridge")
    evidence.append("model_loads", {
        "model": source, "adapter": adapter, "teachers": protocol["teachers"], "quantization": args.quantization,
        "device": str(backend.device), "depth": protocol["depth"], "trainable_parameters": sum(
            p.numel() for p in backend.model.parameters() if p.requires_grad
        ), "seconds": monotonic() - started, "peak_vram_bytes": exp._cuda_peak(),
    })
    return backend


def _save_bridge(evidence, bridge, protocol, args):
    from safetensors.torch import save

    path = evidence.path / "bridge.safetensors"
    state = {name: tensor.detach().cpu() for name, tensor in bridge.state_dict().items()}
    with path.open("xb") as stream:
        stream.write(save(state))
    config = {
        "schema_version": 1, "arm": {"name": args.arm, **protocol["depth"]}, "revision": REVISION,
        "weights_sha256": exp._sha256(path), "source_sha256": protocol["source_artifact_sha256"],
        "parameters": sum(tensor.numel() for tensor in state.values()),
        "train_corpus_sha256": protocol["train_corpus"]["sha256"],
        "dependencies_sha256": protocol["dependencies_sha256"],
        "protocol_sha256": evidence.manifest["protocol_sha256"],
    }
    exp._write_json(evidence.path / "bridge.json", config)
    return config


def _train(args, evidence, backend, fixtures, protocol, auxiliary_factory):
    from mopd.training import ActionTrainer

    auxiliary = auxiliary_factory(backend) if auxiliary_factory is not None else None
    trainer = ActionTrainer(backend, learning_rate=args.learning_rate, chunk_tokens=args.chunk_tokens,
                            auxiliary_parameters=auxiliary.parameters if auxiliary is not None else ())
    # _episode enables command confirmation for cache runs. Match the rollout protocol across objectives.
    rollout_args = argparse.Namespace(**vars(args), platonic_cache=CACHE)
    updates, auxiliary_updates = [], []
    for index in range(args.steps):
        fixture = fixtures[index % len(fixtures)]
        seed = exp._episode_seed(args.seed, index * MAX_BRANCHES)
        row = exp._episode(backend, fixture, fixture.to_task(), rollout_args, stream="train_rollouts",
                           evidence=evidence, budget=exp._full_budget(args, seed), update=index, candidate=0)
        steps = [asdict(step) for step in row["episode"].steps]
        backward = partial(auxiliary.backward, index, fixture.id, steps) if auxiliary is not None else None
        metrics, metadata = exp._distill_update(trainer, steps, fixture.domain, protocol["teachers"], args,
                                                auxiliary=backward)
        if "platonic" in metadata:
            stats = metadata["platonic"]
            stats["bridge_gradient"] = stats.pop("lora_gradient")
            auxiliary_updates.append(stats)
        evidence.append("updates", {"update": index, "task_id": fixture.id, "domain": fixture.domain,
                                    "metrics": metrics, "optimizer_step": metrics is not None, **metadata})
        if metrics is not None:
            updates.append(metrics)
    if not updates:
        raise ValueError("no optimizer updates were applied to sampled actions")
    summary = {
        "steps": args.steps, "optimizer_steps": len(updates), "skipped_steps": args.steps - len(updates),
        "prompt_tokens": sum(m.prompt_tokens for m in updates), "target_tokens": sum(m.target_tokens for m in updates),
        "training_seconds": sum(m.seconds for m in updates),
        "peak_vram_bytes": max(m.peak_allocated_bytes for m in updates),
    }
    if auxiliary is not None:
        summary["platonic"] = exp._platonic_summary(auxiliary_updates)
    return summary


def _dev(args, evidence, backend, fixtures):
    dev_args = argparse.Namespace(**{**vars(args), "temperature": 0.0})
    candidates = []
    for index, fixture in enumerate(fixtures):
        seed = exp._episode_seed(args.dev_seed, index * MAX_BRANCHES)
        rows, seconds = exp._policy_candidates(backend, fixture, dev_args, evidence, policy="pass@1", k=1, seed=seed)
        selected = exp._selection(rows)
        row = rows[0] if rows else None
        exhausted_attempts = int(row is not None and row["budget_exhausted"])
        selection = {
            "task_id": fixture.id, "domain": fixture.domain, "policy": "pass@1", "selected": selected,
            "attempts": len(rows), "requested_candidates": 1,
            "public_passed": selected is not None and row["public_passed"],
            "budget_exhausted": row is None or bool(exhausted_attempts), "budget_exhausted_attempts": exhausted_attempts,
            "wall_overrun": seconds > args.max_seconds, "seconds": seconds,
            "generated_tokens": row["generated_tokens"] if row else 0, "prompt_tokens": row["prompt_tokens"] if row else 0,
            "peak_vram_bytes": row["peak_vram_bytes"] if row else None,
        }
        evidence.append("selections", selection)
        candidates.append((fixture, selection, row))
    results = []
    for fixture, selection, row in candidates:
        status = "no_selection" if selection["selected"] is None else exp._grade(
            fixture, row["episode"], dev_args, evidence, public_status=row["public_grade_status"],
            policy="pass@1", candidate=selection["selected"], selected=True,
        )
        result = {**selection, "private_grade_status": status, "private_passed": status == "pass"}
        evidence.append("results", result)
        results.append(result)
    return exp._policy_summary(results)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.check and args.run_dir is None:
        parser.error("--run-dir is required for a real run")
    evidence = None
    try:
        cpus = _configure_process(args.check)
        if args.check:
            protocol, *_ = _preflight(args)
            print(exp._json({"status": "preflight_ok", "cpu_ids": cpus, "arm": args.arm, "protocol": protocol,
                             "recurrence_installed": importlib.util.find_spec("mopd.recurrence") is not None}))
            return 0
        if args.arm != "stock" and importlib.util.find_spec("mopd.recurrence") is None:
            raise ValueError("install mopd.recurrence before running a recurrent arm")
        with LOCK.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("another P-MOPD runner holds the shared GPU lock") from error
            protocol, train, dev, bridge_state, auxiliary_factory = _preflight(args)
            evidence = exp.Evidence(args)
            protocol.update(cpu_ids=cpus, arguments=vars(args), source_sha256=evidence.manifest["source_sha256"])
            evidence.update(protocol=protocol, protocol_sha256=exp._text_sha256(exp._json(protocol)))
            backend = _load_backend(args, evidence, protocol, bridge_state)
            summary = {}
            if train:
                summary["train"] = _train(args, evidence, backend, train, protocol, auxiliary_factory)
                summary["bridge"] = _save_bridge(evidence, backend.recurrent.bridge, protocol, args)
                evidence.update(training_summary=summary["train"], bridge=summary["bridge"])
            summary["dev"] = _dev(args, evidence, backend, dev)
            evidence.finish("complete", summary=summary)
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - Preserve any failed cell in its manifest.
        detail = f"{type(error).__name__}: {error}"
        if evidence is not None:
            evidence.finish("failed", error=detail)
        parser.exit(130 if isinstance(error, KeyboardInterrupt) else 1, f"{args.stage}: {detail}\n")
    print(exp._json({"run_dir": evidence.path, "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
