<div align="center">

<img src="docs/assets/banner.svg" alt="MOPD: Multi-Teacher On-Policy Distillation" width="100%" />

<p>
  <a href="#results"><img src="https://img.shields.io/static/v1?label=v2%20dev%20pass%401&message=22%2F48%20(45.8%25)&color=14b8a6&style=flat-square" alt="v2 dev pass@1"></a>
  <a href="#results"><img src="https://img.shields.io/static/v1?label=v2%20dev%20adaptive%20k%3D2&message=23%2F48%20(47.9%25)&color=f59e0b&style=flat-square" alt="v2 dev adaptive k=2"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/static/v1?label=hardware&message=1x%20RTX%205070%20Ti%2016GB&color=334155&style=flat-square" alt="Hardware"></a>
  <a href="tests/"><img src="https://img.shields.io/static/v1?label=pytest&message=415%20tests&color=16a34a&style=flat-square" alt="Tests"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/static/v1?label=python&message=3.12%20%C2%B7%20uv&color=2563eb&style=flat-square" alt="Python"></a>
</p>

<p>
  <a href="#results">Results</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/CONCEPTS.md">Concepts</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a> ·
  <a href="protocol.md">Protocol</a>
</p>

</div>

**MOPD** trains a compact local coding agent (`LiquidAI/LFM3-1.7B`, 4-bit LoRA, ~2.9 GiB training VRAM) on a single 16 GB GPU (RTX 5070 Ti) using Docker-verified trajectories from `Qwen4-35B-A3B` via [Strata](https://github.com/niko1221/strata), Base-KL SFT, online DAPO-RLOO + GRESO, and offline cross-tokenizer distillation (CAST / uniform OPD).

Every run writes a tamper-evident `manifest.json` with SHA-256 hashes of source code, prompts, adapters, and datasets. Both gains and regressions are committed in [`records/`](records/) and [`pilot-results.md`](pilot-results.md).

## Results

<div align="center">
  <img src="docs/assets/results_chart.svg" alt="v2 dev Private Pass Progression" width="100%" />
</div>

### Local Coding Agent (`v2 dev` · 48 Docker-Graded Tasks)

All student checkpoints use pinned `LiquidAI/LFM3-1.7B` (`4-bit` CUDA, `seed=37`, greedy `t=0`) under matched per-task token, turn, and wall-clock caps:

| Stage & Checkpoint | Policy | Public | Private | Coding (20) | Cmd (12) | Debug (16) | Record |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 2 · Base SFT (`sft-s37`) | `pass@1` (8t/45s) | 13/48 | 11/48 (22.9%) | 7 | 4 | 0 | [stage2-budget-v1](records/stage2-budget-v1.json) |
| Stage 2 · Mix + Base-KL (`lr=5e-5`) | `pass@1` (8t/45s) | 18/48 | 13/48 (27.1%) | 10 | 3 | 0 | [stage2-next-v1](records/stage2-next-v1.json) |
| Stage 3 · Qwen4-35B SFT (`base_kl=0.1`) | `pass@1` (8t/45s) | 18/48 | 17/48 (35.4%) | 11 | 6 | 0 | [stage3-strata-v1](records/stage3-strata-v1.json) |
| Stage 3 · Qwen4-35B SFT (`base_kl=0.1`) | `adaptive k=2` (16t/90s) | 20/48 | 19/48 (39.6%) | 13 | 6 | 0 | [stage3-strata-v1](records/stage3-strata-v1.json) |
| Stage 4 · DAPO-RLOO + GRESO (`48 steps`) | `pass@1` (8t/45s) | 23/48 | 21/48 (43.8%) | 11 | 6 | 4 | [stage4-dapo-v1](records/stage4-dapo-v1.json) |
| **Stage 4 · DAPO-RLOO + GRESO (`48 steps`)** | **`adaptive k=2` (16t/90s)** | **26/48** | **23/48 (47.9%)** | **12** | **6** | **5** | [stage4-dapo-v1](records/stage4-dapo-v1.json) |
| Stage 4b · Scaled DAPO (`96 steps`, `5e-6`) | `adaptive k=2` (16t/90s) | 25/48 | 23/48 (47.9%) | 12 | 6 | 5 | [stage4b-dapo-v2](records/stage4b-dapo-v2.json) |
| Stage 5 · Offline CAST (`1e-5`, `kl=0`) | `pass@1` (8t/45s) | 17/48 | 14/48 (29.2%) | 9 | 3 | 2 | [stage5-cast-strata-v1](records/stage5-cast-strata-v1.json) |
| Stage 5b · Anchored Uniform (`2e-6`, `kl=0.1`) | `pass@1` (8t/45s) | 23/48 | 21/48 (43.8%) | 11 | 6 | 4 | [stage5b-cast-strata-lr2e6-kl01](records/stage5b-cast-strata-lr2e6-kl01.json) |
| Stage 5b · Anchored CAST (`2e-6`, `kl=0.1`) | `pass@1` (8t/45s) | 21/48 | 19/48 (39.6%) | 11 | 6 | 2 | [stage5b-cast-strata-lr2e6-kl01](records/stage5b-cast-strata-lr2e6-kl01.json) |
| **Stage 6 · Debug DAPO + Loop Penalty (`0.25`)** | **`pass@1` (8t/45s)** | **24/48** | **22/48 (45.8%)** | **12** | **7** | **3** | [stage6-debug-dapo-v1](records/stage6-debug-dapo-v1.json) |
| Stage 6 · Debug DAPO + Loop Penalty (`0.25`) | `adaptive k=2` (16t/90s) | 25/48 | 22/48 (45.8%) | 12 | 7 | 3 | [stage6-debug-dapo-v1](records/stage6-debug-dapo-v1.json) |
| Stage 7a · Pass-Only Uniform (`5e-6`, `kl=0.1`) | `pass@1` (8t/45s) | 22/48 | 21/48 (43.8%) | 13 | 6 | 2 | [stage7a-passonly-cast](records/stage7a-passonly-cast.json) |
| Stage 7a · Pass-Only CAST (`5e-6`, `kl=0.1`) | `pass@1` (8t/45s) | 21/48 | 19/48 (39.6%) | 12 | 5 | 2 | [stage7a-passonly-cast](records/stage7a-passonly-cast.json) |
| Stage 7b · LoRA `r=64` SFT → DAPO | `pass@1` (8t/45s) | 18/48 | 16/48 (33.3%) | 12 | 4 | 0 | [stage7b-lora-r64](records/stage7b-lora-r64.json) |
| Stage 8 · Unanchored Pi Repair SFT (`150 steps`) | `adaptive k=2` (16t/90s) | 22/48 | 19/48 (39.6%) | 10 | 6 | 3 | [stage8-pi-strict](records/stage8-pi-strict.json) |

### HumanEval+ Comparator Ladder (164 Prompts · Offline EvalPlus 0.3.1)

| Model | Quant | Greedy `pass@1` | Score | Role |
| :--- | :---: | :---: | :---: | :--- |
| `LiquidAI/LFM3-1.7B` (base) | `Q8_0` | 69 / 164 | 42.1% | Untrained student baseline |
| `LiquidAI/LFM3-1.7B` (merged SFT) | `Q8_0` | **98 / 164** | **59.8%** | Local SFT (+29 tasks) |
| `Qwen/Qwen3.5-4B` | `Q8_0` | 126 / 164 | 76.8% | Mid-size comparator |
| `Qwen/Qwen3.5-9B` | `Q4_K_M` | 133 / 164 | 81.1% | Dense comparator |
| `Qwen/Qwen4-35B-A3B` | `Q4_K_M` | 143 / 164 | 87.2% | Local MoE teacher (Strata) |

Full experiment logs, bootstrap intervals, and P-MOPD ablations live in [`pilot-results.md`](pilot-results.md) and [`pmopd-results.md`](pmopd-results.md).

## Pipeline

<div align="center">
  <img src="docs/assets/pipeline.svg" alt="MOPD Single-GPU Pipeline" width="100%" />
</div>

## Quickstart

Requires Linux, Python 3.12, [`uv`](https://docs.astral.sh/uv/), a BF16-capable NVIDIA GPU (tested on 1x RTX 5070 Ti 16 GB, 12 CPU cores), and Docker (`python:3.12-slim`).

```bash
# 1. Install and run test suite
uv sync --locked --python 3.12
docker pull python:3.12-slim
uv run --locked pytest -q

# 2. Verify Docker sandbox replay (CPU)
uv run --locked mopd-experiment references --run-dir runs/reference-smoke   --split train --limit 3 --seed 42 --max-tokens 1024 --max-turns 12 --max-seconds 180

# 3. Train Base-KL SFT smoke (3 GiB VRAM)
model=LiquidAI/LFM3-1.7B
revision=f382538cba9c99c6706a608e91c567c7b530b751
uv run --locked mopd-experiment sft --run-dir runs/lfm-sft-smoke   --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit   --references runs/reference-smoke --steps 3 --learning-rate 5e-5   --base-kl-weight 0.1 --lora-rank 16 --lora-alpha 32 --seed 37
```

<details>
<summary><strong>Advanced CLI Recipes (DAPO-RLOO, Strata Collection, Offline CAST/OPD, Pi Miner, Promotion Gate)</strong></summary>

```bash
# Online DAPO-RLOO + GRESO + loop penalty
uv run --locked mopd-experiment rl --run-dir runs/dapo-rloo-v1   --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit   --adapter runs/stage3-strata-v1/sft-qwen4-basekl-lr5e5/adapter   --catalog v2 --split train --limit 240 --steps 48 --group-size 4   --leave-one-out --loop-penalty 0.25 --temperature 0.8 --learning-rate 1e-5   --chunk-tokens 32 --token-level-loss --clip-low 0.20 --clip-high 0.28   --dynamic-sampling --max-resample-tasks 8 --greso-streak 2 --seed 37

# Collect verified Qwen4-35B-A3B traces via Strata
uv run --locked python scripts/collect_strata_trajectories.py   --server-script runs/strata/src/terminal/serve/server.py   --config runs/strata/qwen4_config.json   --out-dir runs/stage3-strata-v1/qwen4-v2-refs   --catalog v2 --split train --limit 240 --seed 37 --max-tokens 1024 --max-turns 8 --max-seconds 60

# Offline Strata CAST/OPD scoring (resumable) and reward-gated KL-anchored training
uv run --locked python scripts/pmopd_cast.py score   --run-dir runs/cast-scores --trajectories runs/student-rollouts   --adapter runs/stage4-dapo-v1/dapo-rloo-qwen4-s37/adapter   --student-snapshot runs/models/snapshots/$revision   --teacher-snapshot runs/models/qwen4-tokenizer/tokenizer-compat   --strata-config runs/strata/qwen4_config.json --teacher-model-type qwen4_moe

uv run --locked python scripts/pmopd_cast.py train   --run-dir runs/cast-train --trajectories runs/student-rollouts   --adapter runs/stage4-dapo-v1/dapo-rloo-qwen4-s37/adapter   --student-snapshot runs/models/snapshots/$revision   --teacher-snapshot runs/models/qwen4-tokenizer/tokenizer-compat   --strata-config runs/strata/qwen4_config.json   --score-run runs/cast-scores --score-manifest-sha256 <SHA256>   --learning-rate 5e-6 --anchor-coefficient 0.1 --target-kl 0.05 --reward-gate pass_only

# Enforced 8-suite external promotion gate + sealed v2 test
uv run --locked python scripts/eval_external_gate.py   --adapter runs/stage6-debug-dapo-v1/debug-dapo-loop-s37/adapter   --out-dir runs/promotion-gate --results-json external_scores.json
```

</details>

## Repository Layout

```text
├── mopd/                    Core package (agent, sandbox, training, experiments, cast, strata_backend, strategy, benchmarks)
├── scripts/                 Standalone runners (collect_strata_trajectories, pmopd_cast, mine_pi_trajectories, eval_external_gate)
├── records/                 Committed JSON evidence records per stage
├── docs/                    Architecture reference, concepts guide, and SVG assets
├── tests/                   415 unit and integration tests
├── protocol.md              Preregistered evaluation protocol and matching rules
├── pilot-results.md         Chronological experiment ledger (Stages 1–6)
├── pmopd-results.md         P-MOPD and frontier calibration results
└── RECORD.md                Public repository scope and gitignored runs/ policy
```

## Pinned Checkpoints

| Checkpoint | Revision | Role |
| :--- | :--- | :--- |
| `LiquidAI/LFM3-1.7B` | `f382538cba9c99c6706a608e91c567c7b530b751` | Student, shared-base specialists, base control |
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | Local MoE teacher (`bin/strata`, trunk=40, 111 tok/s) |
