"""Evaluate a completed LFM3 onpolicy-distill adapter on the archived public suites."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
BENCHMARKS = RUNS / "benchmarks"
MODEL = "LiquidAI/LFM3-1.7B"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
BASE = RUNS / "models/snapshots" / REVISION
SERVER = RUNS / "llama/build/bin/llama-server"
CONVERTER = RUNS / "llama/source/convert_hf_to_gguf.py"
LLAMA_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
FILE_PINS = {
    SERVER: "8a9068efa04c6ecb7d4247adcc5d0b92164b1a2f23f693a710948a17bbcddf41",
    CONVERTER: "e816a9d7a0d10433009a2fa594e95e8d942f5ba5a40a57d3747708bd43884133",
}
BASE_PINS = {
    "model.safetensors": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
    "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    "generation_config.json": "0095ba7158e938b1e2d3082d412f00d8be85e42cbbd7608b63866f7a081cf270",
    "chat_template.jinja": "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818",
    "tokenizer.json": "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701",
    "tokenizer_config.json": "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457",
    "special_tokens_map.json": "7946f864cbfb62a1b041bda937244210a1a87f4a6cab3a48b791131b2cd57f88",
}
SFT = "lfm3-sft"
ARCHIVE_PINS = {
    "humaneval-plus": {
        SFT: "e5b16731f308eae780fae6530967c1a048c87e2a92f8c97b5834f1d9341577a2",
        "qwen3.5-4b": "608ecec17ace45c43c91033f0d57a49cc844b24112d2b07ed46b2d898c43a17f",
        "qwen3.5-9b": "7d6be218a5f7b0420bd0e72babdb2fa548a4220f76d8204bde14999fe115f461",
        "qwen4-35b-a3b": "f79684db2be95a329e6d91b4e23b0e5fa1c393ea97c85a83f929521dcd7d97bd",
    },
    "livecodebench-v6": {
        SFT: "7b06184acaa19ddb5f28b4f05d42451cdf803ae1648f26f00218f3a4566122e5",
        "qwen3.5-4b": "3ba6cd49afcbbb1349acf8ad2a83ebe6a5f28af5a3ea660f3396d2551032c9da",
        "qwen3.5-9b": "c18d38add1bf81863cabe5d2e5391ac5a51f4dfc0f127a4283cfe8fd2bed2463",
        "qwen4-35b-a3b": "b755f18db28c5f5801585d2b8ce42bacf89752115e31fe7db66be67a8da164f0",
    },
}
# Official filenames and dataset mounts come from the two pinned SFT judge invocations.
SUITE_FILES = {
    "humaneval-plus": ("samples.jsonl", "samples_eval_results.json", "HumanEvalPlus-v0.1.10.jsonl.gz"),
    "livecodebench-v6": ("samples.json", "samples_codegeneration_output_eval_all.json",
                         "livecodebench-v6-pinned.jsonl"),
}
GENERATION = {"n": 1, "max_new_tokens": 768, "temperature": 0.0, "seed": 37, "max_seconds": 45.0}
BACKEND = "mopd.gguf:GGUFBackend"
BACKEND_OPTIONS = {"ctx_size": 8192, "threads": 12, "request_timeout": 45,
                   "enable_thinking": False, "code_prefix": False, "gpu_layers": "auto"}
GPU_INDEX = 0
SAMPLE_INTERVAL_MS = 500
MERGE = """
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
base, adapter, destination = sys.argv[1:]
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map='cpu',
                                             use_safetensors=True, local_files_only=True, trust_remote_code=False)
model = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload(safe_merge=True)
model.save_pretrained(destination, safe_serialization=True)
AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False).save_pretrained(destination)
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hash(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch for {path}")


def read_json(path, pin=None):
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    require(pin is None or sha256 == pin, f"SHA-256 mismatch for {path}")
    return json.loads(data), sha256


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_training(root, pin):
    path = root / "manifest.json"
    manifest, sha256 = read_json(path, pin)
    require(manifest.get("schema_version") == 1 and manifest.get("stage") == "onpolicy-distill"
            and manifest.get("status") == "complete", f"expected a completed onpolicy-distill run: {path}")
    model = manifest["model"]
    spec = manifest["train_spec"]
    spec_hash = hashlib.sha256(json.dumps(spec, allow_nan=False, sort_keys=True).encode()).hexdigest()
    require(spec_hash == manifest["train_spec_sha256"] and spec["model"] == model,
            f"training specification differs from its recorded identity: {path}")
    require(model["revision"] == REVISION and (model["id"] == MODEL or Path(model["id"]).resolve() == BASE),
            f"training manifest must identify the pinned LFM3 model and revision: {path}")
    summary = manifest["summary"]
    adapter = root / "adapter"
    pins = summary["adapter"]["sha256"]
    require(pins.keys() == {"adapter_model.safetensors", "adapter_config.json"}, f"invalid adapter pins: {path}")
    config, _ = read_json(adapter / "adapter_config.json", pins["adapter_config.json"])
    require(config["peft_type"] == "LORA" and config["task_type"] == "CAUSAL_LM"
            and config["inference_mode"] is True and config["revision"] == REVISION
            and (config["base_model_name_or_path"] == MODEL or Path(config["base_model_name_or_path"]).resolve() == BASE),
            f"expected an inference-ready LoRA adapter for the pinned LFM3 base: {adapter}")
    check_hash(adapter / "adapter_model.safetensors", pins["adapter_model.safetensors"])
    return {"manifest": str(path), "manifest_sha256": sha256, "train_spec_sha256": spec_hash,
            "optimizer_steps": summary["optimizer_steps"], "base_model": model,
            "adapter": str(adapter), "adapter_files_sha256": pins}


def check_generation(run, assets, *, candidate=False):
    options = run["model"]["backend_options"]
    require(run["benchmark"] == assets["benchmark"] and run["public_tasks_sha256"] == assets["tasks_sha256"]
            and run["generation"] == GENERATION and run["model"]["backend"] == BACKEND
            and options["server_sha256"] == FILE_PINS[SERVER]
            and all(options.get(key, False if key == "code_prefix" else None) == value
                    for key, value in BACKEND_OPTIONS.items()), f"generation settings differ: {assets['tasks']}")
    if candidate:
        require(run["model"]["name"] == MODEL and run["model"]["revision"] == REVISION,
                f"expected the pinned LFM3 revision: {assets['tasks']}")


def load_reference(root, suite, label, pin=None):
    sample, grades, _ = SUITE_FILES[suite]
    manifest, manifest_pin = read_json(root / "judge-manifest.json", pin)
    check_hash(root / sample, manifest["sample_sha256"])
    check_hash(root / grades, manifest["grades_sha256"])
    run, _ = read_json(root / "run.json", manifest["run_sha256"])
    return {"label": label, "directory": str(root), "judge_manifest_sha256": manifest_pin,
            "judge": manifest, "run": run}


def load_suite(suite, baseline_output):
    sample, grades, asset_name = SUITE_FILES[suite]
    tasks = BENCHMARKS / "public" / f"{suite}.json"
    asset = BENCHMARKS / "judge-assets" / asset_name
    refs, missing = [], []
    for label, pin in ARCHIVE_PINS[suite].items():
        root = BENCHMARKS / f"{suite}-{label}-gguf-v1"
        if label != SFT and not all((root / name).exists() for name in ("judge-manifest.json", "run.json", sample, grades)):
            missing.append(label)
            continue
        refs.append(load_reference(root, suite, label, pin))
    control = refs[0]
    tasks_pin = control["run"]["public_tasks_sha256"]
    judge = control["judge"]
    require(bool(re.fullmatch(r"sha256:[a-f0-9]{64}", judge["image_id"])), f"mutable judge image: {suite}")
    check_hash(tasks, tasks_pin)
    check_hash(asset, judge["dataset_sha256"])
    if baseline_output is not None:
        refs.append(load_reference(baseline_output / suite, suite, "baseline-training"))
    assets = {"tasks": tasks, "tasks_sha256": tasks_pin, "benchmark": control["run"]["benchmark"],
              "asset": asset, "judge": judge, "references": refs, "missing_references": missing}
    for ref in refs:
        check_generation(ref["run"], assets, candidate=ref["label"] == "baseline-training")
        require(all(ref["judge"][key] == judge[key] for key in ("image_id", "dataset_sha256")),
                f"judge differs from pinned SFT control: {ref['directory']}")
    return assets


def validate_tools(env):
    for path, pin in FILE_PINS.items():
        check_hash(path, pin)
    for name, pin in BASE_PINS.items():
        check_hash(BASE / name, pin)
    git = ["git", "--no-optional-locks", "-C", CONVERTER.parent]
    require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == LLAMA_COMMIT
            and not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip(),
            "expected the pinned, clean llama.cpp converter checkout")
    subprocess.run([SERVER, "--version"], env=env, capture_output=True, check=True)


def convert(output, training, env):
    adapter = output / "adapter"
    adapter.mkdir()
    for name, pin in training["adapter_files_sha256"].items():
        shutil.copyfile(Path(training["adapter"]) / name, adapter / name)
        check_hash(adapter / name, pin)
    merged = output / "merged-bf16"
    gguf = output / "lfm3-onpolicy-q8.gguf"
    cpu_set = ",".join(map(str, sorted(os.sched_getaffinity(0))[:4]))
    worker = ["taskset", "--cpu-list", cpu_set, sys.executable, "-B"]
    for name, command in (
        ("merge", ["-c", MERGE, BASE, adapter, merged]),
        ("convert", [CONVERTER, merged, "--outtype", "q8_0", "--outfile", gguf]),
    ):
        with (output / f"{name}.log").open("x") as log:
            subprocess.run([*worker, *command], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    sha256 = digest(gguf)
    write_json(output / "conversion.json", {
        "adapter": adapter.name, "adapter_files_sha256": training["adapter_files_sha256"],
        "merge_dtype": "bfloat16", "merge_device": "cpu", "merged_files_sha256": {
            path.name: digest(path) for path in sorted(merged.iterdir()) if path.is_file()},
        "gguf": {"file": gguf.name, "sha256": sha256, "quantization": "Q8_0"},
    })
    shutil.rmtree(merged)
    return gguf, sha256


def benchmark(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", "-m", "mopd.benchmarks", *args], cwd=REPO, check=True, **kwargs)


def mount(source, target, *, readonly=False):
    spec = io.StringIO()
    fields = ["type=bind", f"src={source}", f"dst={target}"]
    csv.writer(spec).writerow([*fields, "readonly"] if readonly else fields)
    return spec.getvalue().removesuffix("\r\n")


def grade(root, sample, grades, assets):
    judge = assets["judge"]
    archived = judge["docker_argv"]
    mount_index = archived.index("--mount")
    asset_target = archived[mount_index + 3].split(",dst=", 1)[1].removesuffix(",readonly")
    sandbox = archived[:mount_index].copy()
    sandbox[sandbox.index("--user") + 1] = f"{os.getuid()}:{os.getgid()}"
    frozen = {"run_sha256": root / "run.json", "sample_sha256": root / sample,
              "public_tasks_sha256": assets["tasks"], "dataset_sha256": assets["asset"]}
    pins = {key: digest(path) for key, path in frozen.items()}
    require(pins["public_tasks_sha256"] == assets["tasks_sha256"]
            and pins["dataset_sha256"] == judge["dataset_sha256"], "judge inputs changed after preflight")
    with TemporaryDirectory(prefix="mopd-public-judge-") as scratch:
        (Path(scratch) / sample).touch()
        argv = ["--pull=never", *sandbox, "--mount", mount(scratch, "/grading"),
                "--mount", mount(root / sample, f"/grading/{sample}", readonly=True),
                "--mount", mount(assets["asset"], asset_target, readonly=True), *archived[mount_index + 4:]]
        with (root / "grade.log").open("x") as log:
            subprocess.run(["docker", "run", *argv], stdout=log, stderr=subprocess.STDOUT, check=True)
        for key, path in frozen.items():
            check_hash(path, pins[key])
        fd = os.open(Path(scratch) / grades, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), f"expected a regular grades file: {grades}")
            data = stream.read()
        json.loads(data)
    with (root / grades).open("xb") as stream:
        stream.write(data)
    write_json(root / "judge-manifest.json", dict(image_id=judge["image_id"], docker_argv=argv,
                                                 grades_sha256=hashlib.sha256(data).hexdigest(), **pins))


def sampled_device_usage(root):
    path = root / "device-use.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        memory = [int(row[1].strip()) for row in csv.reader(stream) if len(row) == 4 and row[1].strip().isdigit()]
    if not memory:
        return None
    return {"gpu_index": GPU_INDEX, "interval_ms": SAMPLE_INTERVAL_MS, "samples": len(memory),
            "peak_memory_mib": max(memory), "sha256": digest(path)}


def score_suite(root, suite, assets, gguf, sha256, sampler, env):
    sample, grades, _ = SUITE_FILES[suite]
    root.mkdir()
    options = BACKEND_OPTIONS | {"server_path": str(SERVER), "model_path": str(gguf)}
    generation_args = [item for key, value in GENERATION.items()
                       for item in (f"--{key.replace('_', '-')}", str(value))]
    tasks = assets["tasks"]
    check_hash(tasks, assets["tasks_sha256"])
    with ((root / "generate.log").open("x") as log,
          (root / "device-use.csv").open("x") as usage,
          (root / "device-use.log").open("x") as errors):
        monitor = subprocess.Popen(
            [sampler, f"--id={GPU_INDEX}", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits", f"--loop-ms={SAMPLE_INTERVAL_MS}"],
            env=env, stdout=usage, stderr=errors,
        )
        try:
            benchmark("generate", "--tasks", tasks, "--model", MODEL, "--revision", REVISION,
                      "--backend", BACKEND, "--backend-options", json.dumps(options), *generation_args,
                      "--output", root / "run.json", env=env, stdout=log, stderr=subprocess.STDOUT)
        finally:
            sampler_running = monitor.poll() is None
            if sampler_running:
                monitor.terminate()
            monitor.wait()
    device_usage = sampled_device_usage(root)
    require(sampler_running and device_usage is not None,
            f"whole-device sampling failed during generation: {root / 'device-use.log'}")
    run, _ = read_json(root / "run.json")
    check_generation(run, assets, candidate=True)
    require(run["model"]["backend_options"]["gguf_sha256"] == {gguf.name: sha256}, "GGUF changed after conversion")
    benchmark("export", "--run", root / "run.json", "--output", root / sample, env=env)
    grade(root, sample, grades, assets)
    score = ["summarize", "--run", root / "run.json", "--grades", root / grades]
    result = benchmark(*score, env=env, capture_output=True, text=True)
    summary = json.loads(result.stdout)
    summary["sampled_device_vram"] = device_usage
    write_json(root / "summary.json", summary)
    for ref in assets["references"]:
        baseline = Path(ref["directory"])
        frozen = load_reference(baseline, suite, ref["label"], ref["judge_manifest_sha256"])
        result = benchmark("summarize", "--run", baseline / "run.json", "--grades", baseline / grades,
                           "--compare-run", root / "run.json", "--compare-grades", root / grades,
                           "--bootstrap-seed", str(GENERATION["seed"]), env=env, capture_output=True, text=True)
        summary = json.loads(result.stdout)
        summary["judge_manifest_sha256"] = {"baseline": frozen["judge_manifest_sha256"],
                                             "comparison": digest(root / "judge-manifest.json")}
        summary["sampled_device_vram"] = {"baseline": sampled_device_usage(baseline), "comparison": device_usage}
        write_json(root / f"vs-{ref['label']}.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True, help="completed run with manifest.json and adapter/")
    parser.add_argument("--train-sha256", help="optional immutable SHA-256 of the training manifest")
    parser.add_argument("--suite", choices=(*SUITE_FILES, "all"), default="all")
    parser.add_argument("--baseline-output", type=Path, help="previous public output for a baseline training run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true", help="verify training and local public assets without writing")
    mode.add_argument("--output-dir", type=Path, help="fresh evidence directory with an existing parent")
    args = parser.parse_args()
    if args.train_sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", args.train_sha256):
        parser.error("--train-sha256 must be a lowercase SHA-256")
    train_dir = args.train_dir.resolve()
    baseline = args.baseline_output.resolve() if args.baseline_output is not None else None
    if args.output_dir is not None:
        output = args.output_dir.parent.resolve(strict=True) / args.output_dir.name
        require(output.parent.is_dir() and not os.path.lexists(output), f"expected a fresh output directory: {output}")
        require(not output.is_relative_to(train_dir) and (baseline is None or not output.is_relative_to(baseline)),
                "output directory must be outside the input runs")
    cpu_ids = sorted(os.sched_getaffinity(0).intersection(range(BACKEND_OPTIONS["threads"])))
    cpu_env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void", "HF_HUB_OFFLINE": "1",
                            "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4",
                            "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    cuda_lib = "/usr/local/cuda-12.9/targets/x86_64-linux/lib"
    cpu_env["LD_LIBRARY_PATH"] = ":".join(filter(None, (cuda_lib, cpu_env.get("LD_LIBRARY_PATH"))))
    training = load_training(train_dir, args.train_sha256)
    validate_tools(cpu_env)
    suites = {name: load_suite(name, baseline) for name in (SUITE_FILES if args.suite == "all" else (args.suite,))}
    images = sorted({assets["judge"]["image_id"] for assets in suites.values()})
    subprocess.run(["docker", "image", "inspect", *images], stdout=subprocess.DEVNULL, check=True)
    provenance = {
        "schema": 1, "training": training, "driver_sha256": digest(Path(__file__)),
        "benchmark_source_sha256": {name: digest(REPO / "mopd" / name) for name in ("benchmarks.py", "gguf.py")},
        "base": {"directory": str(BASE), "revision": REVISION, "files_sha256": BASE_PINS},
        "llama_cpp_commit": LLAMA_COMMIT, "pinned_files_sha256": {str(path): pin for path, pin in FILE_PINS.items()},
        "generation": GENERATION, "backend_options": BACKEND_OPTIONS, "host_cpu_affinity": cpu_ids,
        "gpu_sampling": {"gpu_index": GPU_INDEX, "interval_ms": SAMPLE_INTERVAL_MS, "scope": "whole device"},
        "suites": {name: {"tasks": str(assets["tasks"]), "tasks_sha256": assets["tasks_sha256"],
                          "dataset": str(assets["asset"]), "dataset_sha256": assets["judge"]["dataset_sha256"],
                          "image_id": assets["judge"]["image_id"], "missing_references": assets["missing_references"],
                          "references": [{key: ref[key] for key in ("label", "directory", "judge_manifest_sha256")}
                                         for ref in assets["references"]]}
                   for name, assets in suites.items()},
    }
    if args.check_inputs:
        print(json.dumps(provenance, indent=2))
        return
    sampler = shutil.which("nvidia-smi")
    require(sampler is not None, "GPU generation requires nvidia-smi for whole-device telemetry")
    require(len(cpu_ids) == BACKEND_OPTIONS["threads"], "GPU generation requires the archived CPU affinity (0-11)")
    gpu_env = cpu_env | {"CUDA_VISIBLE_DEVICES": str(GPU_INDEX), "NVIDIA_VISIBLE_DEVICES": str(GPU_INDEX),
                         "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6"}
    os.sched_setaffinity(0, cpu_ids)
    devices = subprocess.check_output([SERVER, "--list-devices"], env=gpu_env, text=True)
    require(re.search(r"^\s+CUDA0:", devices, re.MULTILINE) is not None, "pinned llama-server cannot see GPU 0")
    os.umask(0o077)
    output.mkdir(mode=0o700)
    write_json(output / "provenance.json", provenance)
    print(f"Merging and converting on CPU. Logs and artifacts: {output}", flush=True)
    gguf, sha256 = convert(output, training, cpu_env)
    print(f"Q8_0 SHA-256 {sha256}  {gguf}", flush=True)
    for suite, assets in suites.items():
        print(f"Generating {suite} on GPU {GPU_INDEX} and scoring offline", flush=True)
        score_suite(output / suite, suite, assets, gguf, sha256, sampler, gpu_env)
    print(f"Public transfer completed: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"pmopd-public: subprocess failed ({error.returncode}): {error.cmd[0]}") from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"pmopd-public: {error}") from None
