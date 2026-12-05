# MOPD for local coding agents

Train a small coding agent with multi-domain on-policy distillation (MOPD) and test whether it needs fewer retries. The local experiments use executable Python fixtures for coding, debugging, and command-line work. The target is one RTX 5070 Ti with 16 GB VRAM and a 12-CPU allocation. The [evaluation protocol](protocol.md) defines the controls and evidence needed for a comparison.

The pilot results record completed dev runs, training costs, the five graded HumanEval+ runs, and three single-task Harbor CPU smokes, with commands and evidence paths. [Pilot results](pilot-results.md)

The original Liquid AI notebook is retained as a reference. It demonstrates multi-teacher LoRA distillation for grounded QA and tool calling. The CLI uses its own action-level trainer and Docker workspaces for coding episodes. [Local notebook](lfm3_mopd_with_trl.ipynb) · [Upstream notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_mopd_with_trl.ipynb)

## Setup and pilot

Use Linux, Python 3.12, `uv`, and a CUDA driver with native BF16 support. Local fixture runs require a reachable Docker Unix socket and a trusted local Linux image with Python and `/bin/sh`. The default is `python:3.12-slim`. For comparisons, set `MOPD_SANDBOX_IMAGE` to a locally available immutable image reference and record the digest.

```bash
uv sync --locked --python 3.12
docker pull python:3.12-slim
uv run --locked mopd-experiment --help
```

Start with a CPU reference replay and a small LFM3 development run. The values below are pilot examples. Each stage creates a new evidence directory. Use a fresh `--run-dir` for retries.

```bash
uv run --locked mopd-experiment references --run-dir runs/reference-smoke \
  --split train --limit 3 --seed 42 --max-tokens 1024 --max-turns 12 \
  --max-seconds 180

model=LiquidAI/LFM3-1.7B
revision=f382538cba9c99c6706a608e91c567c7b530b751

uv run --locked mopd-experiment baseline --run-dir runs/lfm-dev-base \
  --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit \
  --split dev --limit 3 --seed 42 --max-tokens 1024 --max-turns 12 \
  --max-seconds 180 --temperature 0.2

uv run --locked mopd-experiment evaluate --run-dir runs/lfm-dev-policies \
  --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit \
  --split dev --limit 3 --seed 42 --max-tokens 1024 --max-turns 12 \
  --max-seconds 180 --temperature 0.2 --policy all --k 2

uv run --locked mopd-experiment report runs/lfm-dev-base runs/lfm-dev-policies
```

In `evaluate`, `pass@1` gives one candidate the full cap, `fixed` samples fresh attempts without feedback, and `adaptive` can retry with the previous public result and stop after a public pass. All three have the same per-task token, turn, and time caps. Add `--adapter` to evaluate a saved adapter or use `--route DOMAIN=ADAPTER` once per selected domain for specialist routing. `baseline` and `evaluate` accept `--native-tools` for the checkpoint's native tool-call template or `--constrain-actions` for the JSON action grammar. Use `--grade-all-attempts` to grade every attempt privately after freezing selections. [Experiment CLI](mopd/experiments.py)

## Train and compare adapters

With `model` and `revision` set as above, run a small training smoke from the completed reference replay. Use the whole train split for reference replay when preparing the full experiment.

```bash
uv run --locked mopd-experiment sft --run-dir runs/lfm-sft-smoke \
  --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit \
  --references runs/reference-smoke --steps 3 --learning-rate 2e-5 --seed 42
```

| Stage | Input and output |
| --- | --- |
| `references` → `sft` | Replay and verify train-split reference actions. Give `sft --references` the completed run directory. |
| `specialist` | Pass the shared SFT `--adapter`, the replay `--references`, and one `--domain`. Save one teacher per domain. |
| `offline-distill` | Give `--trajectories` the directory of a train-split `evaluate --policy pass@1` run from the same starting `--adapter`. Score the recorded prefixes with frozen domain teachers. |
| `onpolicy-distill` | Start from `--adapter` and collect fresh `--split train` rollouts. Route each episode to its frozen domain teacher and update on the sampled action positions. |
| `cross-onpolicy` | Start from `--adapter` and collect fresh train rollouts. Supply a frozen `--teacher-model` and `--teacher-revision` for cross-tokenizer distillation. |
| `rl` | Start from `--adapter` and collect fresh `--split train` rollouts. Set `--group-size` and use the public-test reward with token, turn, and loop costs. |

The training stages save a PEFT adapter in `<run-dir>/adapter`. Use the same immutable base revision and quantization when reloading it. The same-tokenizer KL arms take one `--teacher DOMAIN=ADAPTER` per selected domain and require explicit `--kl forward` or `--kl reverse`. Set `--teacher-routing feedback` to use the debugging teacher after a visible failure when that teacher is available. `sft --external-actions` accepts lineage-qualified JSONL. `--local-files-only` uses a cached Hub snapshot for native models. [Experiment CLI](mopd/experiments.py) · [Training implementation](mopd/training.py)

### Collect and train on teacher actions

`mopd.teacher_labels` reads a completed, unrouted train-split `pass@1` run with JSON actions. It asks a frozen GGUF teacher for one next action per selected student prefix, preferring the turn after the first visible command or test failure and otherwise using the last sampled prefix. The output is JSONL action text with an adjacent `.summary.json` that records source and teacher hashes. Collection validates the action schema and leaves action execution untested. `sft --teacher-labels` verifies the source and uses the original student messages and the teacher’s JSON action text with the student tokenizer. Cross-tokenizer on-policy distillation uses aligned spans during live rollouts. The archived `qwen4b-cross` folder refers to the Qwen3.5-4B teacher. [Label collector](mopd/teacher_labels.py) · [Training implementation](mopd/training.py)

With an archived train rollout and its starting adapter available, this example collects Qwen3.5-4B labels and uses the nonempty label file as the SFT input. Choose one of `--references`, `--external-actions`, and `--teacher-labels` for each SFT run.

```bash
labels=runs/lineage/imports/qwen3.5-4b-train-actions.jsonl
uv run --locked python -m mopd.teacher_labels \
  --trajectories runs/lfm3-frozen-train-v1 --output "$labels" \
  --server-path runs/llama/build/bin/llama-server \
  --model-path runs/gguf-pilot/qwen3.5-4b-q8.gguf \
  --teacher-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --limit 12 --max-tokens 512
```

```bash
uv run --locked mopd-experiment sft --run-dir runs/lfm3-teacher-sft \
  --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit \
  --adapter runs/lfm3-sft-v1/adapter --teacher-labels "$labels" \
  --steps "$(wc -l < "$labels")" --learning-rate 2e-5 --seed 37
```

## Checkpoint pins

| Hub checkpoint | Revision | Role |
| --- | --- | --- |
| `LiquidAI/LFM3-1.7B` | `f382538cba9c99c6706a608e91c567c7b530b751` | Student, shared-base specialists, and base control |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Cross-tokenizer teacher and source of the Q8_0 comparison |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Native checkpoint provenance |
| `unsloth/Qwen3.5-9B-GGUF` | `3885219b6810b007914f3a7950a8d1b469d598a5` | Q4_K_M artifact used for HumanEval+ |
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | Upstream checkpoint provenance |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `06c1bf24df22f0045948928730f4ac8169a81f30` | Q4_K_M generation comparator |

The GGUF backend takes a supplied llama.cpp `llama-server` executable and a model file or first shard. Keep the Qwen4 Q4_K_M shards together. The pilot records GGUF and server hashes, context size, offload settings, thread count, and sampled GPU memory for the completed comparators. [GGUF backend](mopd/gguf.py) · [HumanEval+ results](pilot-results.md#humaneval)

## External benchmark handoff

Use `python -m mopd.benchmarks` for the pinned public prompt artifacts, unselected generation, export, and score import. Print the grading contract, including the upstream version and expected files, before moving exported samples to the separate grading environment.

```bash
uv run --locked python -m mopd.benchmarks contract humaneval-plus
uv run --locked python -m mopd.benchmarks contract livecodebench
uv run --locked python -m mopd.benchmarks contract swe-verified
uv run --locked python -m mopd.benchmarks contract deepswe
uv run --locked python -m mopd.benchmarks contract terminal-bench
```

The HumanEval+ pilot used the same 164 pinned public prompts, one greedy candidate per task, and caps of 768 generated tokens and 45 seconds. Offline EvalPlus 0.3.1 pass@1 was 69/164 for frozen LFM3-1.7B (Q8_0), 98/164 for merged LFM3 SFT (Q8_0), 126/164 for Qwen3.5-4B (Q8_0), 133/164 for Qwen3.5-9B (Q4_K_M), and 143/164 (87.20%) for Qwen4-35B-A3B (Q4_K_M). The results include GGUF hashes, generation latency and throughput, sampled whole-device GPU memory, and 10,000-resample paired 95% bootstrap intervals. [HumanEval+ results](pilot-results.md#humaneval) · [LiveCodeBench v6 results](pilot-results.md#livecodebench-v6) · [Reproduction commands](pilot-results.md#reproduce-public-evaluations)

For multi-candidate runs with a public verifier, save its votes before private grading and use `select` to freeze the first public pass, falling back to candidate zero. Pass the selection to `summarize` to report its private score alongside oracle pass@k.

Incremental LiveCodeBench v6 uses a JSON sample export. SWE-bench Verified has a prediction exporter for externally produced patches. Of the three Harbor CPU SFT smokes, only DeepSWE `abs-module-cache-flags` r2 produced a task score (0, with a CTRF report). Terminal-Bench 2.1 `cancel-async-tasks` r2 and SWE-bench Verified `pytest-dev__pytest-6202` r3 hit verifier infrastructure failures and recorded fallback rewards of 0. Offline frozen regrades of those two archived states both scored 0. The failures remain as historical evidence. The full benchmark runs are pending. [Benchmark CLI](mopd/benchmarks.py) · [Harbor adapter](mopd/harbor_agent.py) · [Smoke results](pilot-results.md#external-harness-smokes) · [Offline regrades](pilot-results.md#offline-frozen-regrades)
