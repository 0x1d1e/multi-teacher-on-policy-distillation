<div align="center">

<img src="docs/assets/banner.svg" alt="MOPD Local Coding Agent" width="100%" />

<p>
  <a href="#live-results"><img src="https://img.shields.io/badge/v2%20dev%20Best-23%2F48%20(47.9%25)-10b981?style=for-the-badge" alt="Best Score"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/Hardware-1×%20RTX%205070%20Ti%2016GB-38bdf8?style=for-the-badge" alt="Hardware"></a>
  <a href="https://github.com/niko1221/strata"><img src="https://img.shields.io/badge/Teacher-Qwen4--35B--A3B%20via%20Strata-a855f7?style=for-the-badge" alt="Teacher"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Pytest-112%2B%20Passing-22c55e?style=for-the-badge" alt="Tests"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%20·%20uv-3b82f6?style=for-the-badge" alt="Python"></a>
</p>

<p>
  <a href="#-explain-like-im-new"><strong>Explain Like I'm New</strong></a> ·
  <a href="#-live-results"><strong>Live Results</strong></a> ·
  <a href="#-how-the-pipeline-works"><strong>Architecture</strong></a> ·
  <a href="#-5-minute-quickstart"><strong>Quickstart</strong></a> ·
  <a href="docs/CONCEPTS.md"><strong>Visual Concepts Guide</strong></a> ·
  <a href="docs/ARCHITECTURE.md"><strong>Deep Dive</strong></a>
</p>

</div>

---

## 💡 Explain Like I'm New

**Big coding AIs are smart, slow, and expensive. Tiny coding AIs are fast and run on your own PC — but make silly mistakes.**

This project solves that gap on **one consumer 16 GB GPU (RTX 5070 Ti)** by running an automated apprenticeship:

1. **The Giant Teacher (`Qwen4-35B-A3B`)** solves real coding, debugging, and Linux command-line tasks inside isolated Docker containers — running locally at **111 tokens/sec** using [Strata](https://github.com/niko1221/strata) MoE expert offloading.
2. **The Tiny Student (`LFM3-1.7B`)** is **20× smaller** (fits in ~2.5 GB VRAM!). It learns from the teacher's verified solutions while anchored with a **Base-KL leash** so it never forgets how to code.
3. **Practice Under Real Tests (On-Policy RL & Distillation):** Instead of only memorizing teacher answers, the student writes code in real Docker sandboxes, runs `pytest`, sees its own tracebacks, and gets rewarded with **DAPO-RLOO** or corrected token-by-token by the teacher (**CAST**).
4. **Think Twice Before Answering (`Adaptive k=2`):** At test time, if the student's first patch fails the public smoke test, it reads the error message and tries a second fix under the same strict time and token cap.

> **New to terms like MOPD, Base-KL, CAST, DAPO, GRESO, or StraTA?** Read the beginner-friendly [**Visual Concepts Guide (`docs/CONCEPTS.md`)**](docs/CONCEPTS.md) — every concept is explained in plain English with diagrams.

---

## 📊 Live Results

<div align="center">
  <img src="docs/assets/results_chart.svg" alt="Benchmark Results" width="100%" />
</div>

### Local Coding Agent (`v2 dev` · 48 Docker-Graded Tasks)

All student runs use the pinned `LiquidAI/LFM3-1.7B` checkpoint (`4-bit` CUDA, `seed=37`, greedy `t=0`) under matched per-task token, turn, and wall-time caps:

| Stage & Checkpoint | Inference Policy | Public Pass | Private Pass | Coding (20) | Commands (12) | Debugging (16) | Record |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 2 Base SFT (`sft-s37`) | `pass@1` (8t / 45s) | 13/48 | 11/48 (22.9%) | 7 | 4 | 0 | [stage2-budget-v1](records/stage2-budget-v1.json) |
| Stage 2 Base SFT (`sft-s37`) | `adaptive k=2` (16t / 90s) | 15/48 | 14/48 (29.2%) | 9 | 4 | 1 | [stage2-budget-v1](records/stage2-budget-v1.json) |
| Stage 2 Mix + Base-KL (`lr=5e-5`) | `pass@1` (8t / 45s) | 18/48 | 13/48 (27.1%) | 10 | 3 | 0 | [stage2-next-v1](records/stage2-next-v1.json) |
| Stage 2 Mix + Base-KL (`lr=5e-5`) | `adaptive k=2` (16t / 90s) | 20/48 | 15/48 (31.3%) | 11 | 3 | 1 | [stage2-next-v1](records/stage2-next-v1.json) |
| Stage 2 Base-KL v2 (`base-kl-s37`) | `adaptive k=2` (16t / 90s) | 16/48 | 16/48 (33.3%) | 15 | 0 | 1 | [stage2-next-v1](records/stage2-next-v1.json) |
| **Stage 3 Qwen4-35B SFT (`base_kl=0.1`)** | **`pass@1` (8t / 45s)** | **18/48** | **17/48 (35.4%)** | **11** | **6** | **0** | **[stage3-strata-v1](records/stage3-strata-v1.json)** |
| Stage 3 Qwen4-35B SFT (`base_kl=0.1`) | `adaptive k=2` (16t / 90s) | 20/48 | 19/48 (39.6%) | 13 | 6 | 0 | [stage3-strata-v1](records/stage3-strata-v1.json) |
| **Stage 4 DAPO-RLOO + GRESO (`48 steps`)** | **`pass@1` (8t / 45s)** | **23/48** | **21/48 (43.8%)** | **11** | **6** | **4** | **[stage4-dapo-v1](records/stage4-dapo-v1.json)** |
| **Stage 4 DAPO-RLOO + GRESO (`48 steps`)** | **`adaptive k=2` (16t / 90s)** | **26/48** | **23/48 (47.9%)** | **12** | **6** | **5** | **[stage4-dapo-v1](records/stage4-dapo-v1.json)** |

> **Key Takeaway:** **48 steps** of online **DAPO-RLOO + GRESO** (`48/48` active updates, `0` skipped, **2.87 GiB** peak VRAM, **759s**) on top of Stage 3 Qwen4 SFT shattered the `Debugging 0/16` wall (`0 → 5/16`), pushing `pass@1` to **21/48 (43.8%)** and `adaptive k=2` to **23/48 private / 26/48 public (47.9% / 54.2%)** — more than **2×** the original `11/48` anchor.

### HumanEval+ Comparator Ladder (164 Pinned Prompts · Offline EvalPlus 0.3.1)

| Model | Quantization | Greedy `pass@1` | Score | Role |
| :--- | :--- | :---: | :---: | :--- |
| `LiquidAI/LFM3-1.7B` (frozen base) | `Q8_0` | 69 / 164 | 42.1% | Untrained student baseline |
| `LiquidAI/LFM3-1.7B` (merged SFT) | `Q8_0` | **98 / 164** | **59.8%** | **+29 tasks** from local SFT |
| `Qwen/Qwen3.5-4B` | `Q8_0` | 126 / 164 | 76.8% | Mid-size comparator & cross-teacher |
| `Qwen/Qwen3.5-9B` | `Q4_K_M` | 133 / 164 | 81.1% | Larger dense comparator |
| `Qwen/Qwen4-35B-A3B` | `Q4_K_M` | 143 / 164 | 87.2% | Fast MoE teacher (Strata) |

Full tables, bootstrap intervals, LiveCodeBench v6, and Harbor smokes live in [**`pilot-results.md`**](pilot-results.md) and [**`pmopd-results.md`**](pmopd-results.md).

---

## 🏗️ How the Pipeline Works

```mermaid
flowchart LR
    T["🧠 Qwen4-35B-A3B Teacher<br/>Strata MoE · 111 tok/s<br/>193/240 v2 · 40/48 v1"] -->|199 verified traces| SFT["📚 Stage 3: Base-KL SFT<br/>LFM3-1.7B 4-bit LoRA<br/>3.02 GiB VRAM · 585s"]
    SFT -->|17/48 pass@1| RL["⚡ Stage 4: DAPO-RLOO + GRESO<br/>Clip-Higher 0.20/0.28 · Dynamic Sampling<br/>Unnormalized LOO · Streak Skip"]
    SFT -.->|STRATA_LOGPOS FP32| CAST["🎯 Offline Qwen4 CAST<br/>UTF-8 Byte-Span Alignment<br/>Cross-Tokenizer Credit"]
    RL --> INF["🔄 Adaptive k=2 Inference<br/>Docker Sandbox · Public Smoke Feedback<br/>23/48 Private (47.9%)"]
    CAST -.-> INF
    PI["🛠️ Pi Repair Miner<br/>1,215 local fail→fix traces<br/>0 secrets · holdout excluded"] -.-> SFT
```

---

## 🚀 5-Minute Quickstart

### Prerequisites
- **OS & Python:** Linux, Python `3.12`, [`uv`](https://docs.astral.sh/uv/)
- **GPU:** NVIDIA CUDA GPU with native BF16 (developed on **1× RTX 5070 Ti 16 GB**, 12 CPU cores)
- **Sandbox:** Running Docker daemon + `python:3.12-slim` image

### 1. Install & Verify
```bash
uv sync --locked --python 3.12
docker pull python:3.12-slim
uv run --locked pytest -q
```

### 2. Run a Fast CPU Reference Smoke + Student Baseline
```bash
# Replay 3 local Docker tasks to verify sandbox integrity
uv run --locked mopd-experiment references --run-dir runs/reference-smoke   --split train --limit 3 --seed 42 --max-tokens 1024 --max-turns 12 --max-seconds 180

# Pin the student model
model=LiquidAI/LFM3-1.7B
revision=f382538cba9c99c6706a608e91c567c7b530b751

# Evaluate frozen baseline vs pass@1 / fixed / adaptive policies
uv run --locked mopd-experiment evaluate --run-dir runs/lfm-dev-policies   --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit   --split dev --limit 3 --seed 42 --max-tokens 1024 --max-turns 12   --max-seconds 180 --temperature 0.2 --policy all --k 2

uv run --locked mopd-experiment report runs/lfm-dev-policies
```

### 3. Train a Base-KL SFT Student (3 GB VRAM)
```bash
uv run --locked mopd-experiment sft --run-dir runs/lfm-sft-smoke   --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit   --references runs/reference-smoke --steps 3 --learning-rate 5e-5   --base-kl-weight 0.1 --seed 37
```

<details>
<summary><strong>🔧 Advanced Recipes (DAPO-RLOO + GRESO · Strata Qwen4 Collection · Offline CAST · Pi Miner · Benchmarks)</strong></summary>

#### DAPO-RLOO + GRESO Online RLVR
```bash
uv run --locked mopd-experiment rl --run-dir runs/dapo-rloo-v1   --model "$model" --revision "$revision" --device cuda:0 --quantization 4bit   --adapter runs/stage3-strata-v1/sft-qwen4-basekl-lr5e5/adapter   --catalog v2 --split train --limit 240 --steps 48 --group-size 4   --leave-one-out --temperature 0.8 --learning-rate 1e-5 --chunk-tokens 32   --token-level-loss --clip-low 0.20 --clip-high 0.28   --dynamic-sampling --max-resample-tasks 8   --greso-streak 2 --greso-keep-prob 0.15 --seed 37
```

#### Collect Verified Qwen4-35B-A3B Trajectories via Strata
```bash
uv run --locked python scripts/collect_strata_trajectories.py   --server-script runs/strata/src/terminal/serve/server.py   --config runs/strata/qwen4_config.json   --out-dir runs/stage3-strata-v1/qwen4-v2-refs   --catalog v2 --split train --limit 240 --seed 37 --max-tokens 1024 --max-turns 8 --max-seconds 60
```

#### Offline Cross-Tokenizer CAST Scoring via Strata (`STRATA_LOGPOS`)
```bash
uv run --locked python scripts/pmopd_cast.py score   --run-dir runs/cast-qwen4-score   --trajectories runs/student-train-rollouts   --adapter runs/stage3-strata-v1/sft-qwen4-basekl-lr5e5/adapter   --student-snapshot runs/models/snapshots/$revision   --teacher-snapshot runs/models/qwen4-tokenizer   --strata-config runs/strata/qwen4_config.json   --teacher-model-type qwen3_moe
```

#### Mine Local Failure-Recovery Trajectories (CPU-only, Secret-Redacted)
```bash
uv run --locked python scripts/mine_pi_trajectories.py   --output runs/pi-repair-v1/pi_repair.jsonl
```

#### External Benchmark Handoff Contracts
```bash
uv run --locked python -m mopd.benchmarks contract humaneval-plus
uv run --locked python -m mopd.benchmarks contract livecodebench
uv run --locked python -m mopd.benchmarks contract swe-verified
uv run --locked python -m mopd.benchmarks contract deepswe
uv run --locked python -m mopd.benchmarks contract terminal-bench
```

</details>

---

## 🗺️ Repository Map

```text
multi-teacher-on-policy-distillation/
├── mopd/                         # Core Python package
│   ├── agent.py                  # Multi-turn Docker coding agent + loop guards
│   ├── sandbox.py                # Isolated Docker workspace & public/private grader
│   ├── training.py               # SFT, Base-KL, MOPD, Cached OPD, DAPO-RLOO trainer
│   ├── experiments.py            # Main CLI (`mopd-experiment`) + provenance manifests
│   ├── strategy.py               # StraTA <strategy> FPS selector + GRESO streak filter
│   ├── strata_backend.py         # Strata HTTP teacher + STRATA_LOGPOS exact FP32 scorer
│   ├── cast.py                   # Cross-tokenizer UTF-8 byte-span CAST credit assignment
│   ├── data.py / frontier_data.py# v1 (88 tasks) & v2 (312 tasks) executable corpora
│   └── benchmarks.py             # HumanEval+, LiveCodeBench, SWE-bench, DeepSWE, Terminal-Bench
├── scripts/                      # Standalone runners & utilities
│   ├── collect_strata_trajectories.py  # Verified Qwen4-35B-A3B trace collector
│   ├── pmopd_cast.py             # Two-phase offline CAST scorer & trainer
│   └── mine_pi_trajectories.py   # Local failure-recovery trajectory miner
├── records/                      # Committed JSON evidence records for every stage
├── docs/                         # Visual guides, SVG charts, and architecture deep-dives
│   ├── CONCEPTS.md               # Beginner-friendly plain-English concepts guide
│   ├── ARCHITECTURE.md           # System internals, VRAM budget, Strata & CLI reference
│   └── assets/                   # Vector SVG banner & benchmark progression charts
├── tests/                        # 112+ unit & integration tests
├── protocol.md                   # Preregistered evaluation protocol & matching rules
├── pilot-results.md              # Full chronological experiment ledger
├── pmopd-results.md              # P-MOPD & frontier calibration results
└── RECORD.md                     # Public repo scope & gitignored `runs/` policy
```

---

## 📌 Pinned Checkpoints

| Hub Checkpoint | Commit Revision | Role |
| :--- | :--- | :--- |
| `LiquidAI/LFM3-1.7B` | `f382538cba9c99c6706a608e91c567c7b530b751` | Student, shared-base specialists, base control |
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | Fast MoE teacher (Strata trunk=40, 111 tok/s) |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `06c1bf24df22f0045948928730f4ac8169a81f30` | Q4_K_M GGUF teacher & HumanEval+ comparator |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Cross-tokenizer teacher & Q8_0 comparator |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Dense comparator provenance |
| `unsloth/Qwen3.5-9B-GGUF` | `3885219b6810b007914f3a7950a8d1b469d598a5` | Q4_K_M artifact for HumanEval+ |

---

## 📚 Research & References

- **Strata MoE Engine:** [niko1221/strata](https://github.com/niko1221/strata) — resident expert offloading & `STRATA_LOGPOS` exact FP32 logprob scoring on 16 GB VRAM.
- **DAPO:** [An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476)](https://arxiv.org/html/2503.14476v1) — Dynamic Sampling, Clip-Higher (`0.20 / 0.28`), and token-level policy gradient loss.
- **Dr. GRPO / Unnormalized LOO:** [Group-Std-Dev Identity (arXiv:2607.00152)](https://arxiv.org/abs/2607.00152) — unnormalized leave-one-out advantages to prevent length-jitter blowup.
- **GRESO:** [Online Rollout Filtering via Zero-Variance Streaks (arXiv:2506.02177)](https://arxiv.org/abs/2506.02177) — per-task streak skipping to save sandbox rollouts.
- **StraTA:** [Strategy-Guided Agentic RL (arXiv:2605.06642)](https://arxiv.org/abs/2605.06642) ([official code](https://github.com/xxyQwQ/StraTA)) — pre-turn `<strategy>` Farthest Point Sampling & `top-δ` strategy rewards.
- **Original MOPD Reference:** [Liquid AI LFM3 MOPD Notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_mopd_with_trl.ipynb) (retained locally as [`lfm3_mopd_with_trl.ipynb`](lfm3_mopd_with_trl.ipynb)).
