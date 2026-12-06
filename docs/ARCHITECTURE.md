<div align="center">
  <p><a href="../README.md">⬅️ Back to README</a> · <a href="CONCEPTS.md">⬅️ Visual Concepts Guide</a></p>
  <h1>🏗️ System Architecture & Engineering Reference</h1>
  <p><em>Hardware budgets, Docker grading contracts, Strata integration, and provenance rules.</em></p>
</div>

---

## 1. Hardware & Memory Envelope

Everything in this repository is engineered to run locally on **one NVIDIA RTX 5070 Ti (16 GB VRAM)** and **12 CPU cores (`taskset -c 0-11`)**:

| Workload | Precision / Engine | Peak VRAM | Throughput / Wall Time |
| :--- | :--- | :---: | :---: |
| `LFM3-1.7B` 4-bit LoRA SFT + Base-KL (`chunk=64`) | NF4 + BF16 (`bitsandbytes`) | **3.02 GiB** | 199 steps in 585s (~2.9s/step) |
| `LFM3-1.7B` 4-bit Eval (`pass@1` / `adaptive k=2`) | NF4 + BF16 | **2.35–2.41 GiB** | 48 tasks in 884s (`pass@1`) / 1,514s (`adaptive2`) |
| `LFM3-1.7B` DAPO-RLOO (`g=4`, `chunk=32`) | NF4 + BF16 LoRA | **< 7.0 GiB** | Online Docker rollouts + clipped PG |
| `Qwen4-35B-A3B` Teacher Inference | `bin/strata` (`trunk=40`, 5,875/10,240 experts in VRAM) | **~15.2 GiB** (779 MiB free) | **98.8–111.4 tok/s** (~5.8s/task) |
| `Qwen4-35B-A3B` CAST Teacher Logprobs | `bin/strata --serve` + `STRATA_LOGPOS` (`TOPK=0`) | **~15.2 GiB** (offline phase 1) | Exact FP32 full-vocab logprobs |

---

## 2. Docker Sandbox & Action Protocol

Every local coding, debugging, and command task runs inside a fresh ephemeral Docker container (`python:3.12-slim` by default):

```mermaid
sequenceDiagram
    participant A as Student / Teacher Model
    participant H as Host Agent Loop (mopd/agent.py)
    participant D as Ephemeral Docker Container
    A->>H: JSON Action (read / edit / write / run / test / submit)
    H->>D: Execute inside workspace (timeout + output cap)
    D-->>H: stdout / stderr / exit code
    H-->>A: Observation appended to conversation
    Note over H,D: On submit: trusted host runs immutable public & private test suites
```

- **Strict Anti-Cheating:** Private tests never enter the container during the episode; the trusted host checks that original smoke tests remain intact (`public_test_intact`) before grading.
- **Provenance & Reproducibility:** Every run directory writes a tamper-evident `manifest.json` containing SHA-256 digests of all `mopd/*.py` files, system prompts, adapters, datasets, and exact CLI arguments. See [`protocol.md`](../protocol.md) for the full preregistered rules.

---

## 3. Strata Integration (`mopd/strata_backend.py`)

We integrate [niko1221/strata](https://github.com/niko1221/strata) in two modes:

1. **Fast Trajectory Generation (`StrataBackend`)**:
   - Launches `server.py` wrapping `bin/strata` with `qwen4_config.json` (packed `trunk=40` arena + `expert-profile.bin`).
   - Serves OpenAI-compatible `/v1/chat/completions` at **~111 tok/s** for `scripts/collect_strata_trajectories.py`.
2. **Exact Teacher-Forced Logprobs (`StrataLogprobScorer`)**:
   - Note: `bin/strata-q4-lite` (`q4s_engine=True`) rejects logprobs; **`bin/strata`** (`q4s_engine=False`) supports resident `--serve --short-read 1024` with `STRATA_LOGPOS=<tsv>` + `STRATA_LOGPOS_TOPK=0`.
   - Performs a 2-step `GEN 0 prefill=1` (warm `prompt[:-1]` → `ckpt=0` full `prompt+target`) and parses exact FP32 action logprobs via `parse_strata_logpos()` directly into `scripts/pmopd_cast.py`.

---

## 4. Training & Evaluation CLI Matrix

| Command (`mopd-experiment <stage>`) | Purpose | Key Flags |
| :--- | :--- | :--- |
| `references` | Replay & verify ground-truth reference trajectories | `--catalog v2 --split train --limit 240` |
| `sft` | Supervised fine-tuning on verified traces, teacher labels, or external JSONL | `--references`, `--base-kl-weight 0.1`, `--learning-rate 5e-5` |
| `specialist` | Train domain-specific teacher adapters (`coding`, `debugging`, `commands`) | `--domain`, `--adapter` |
| `offline-distill` | Score frozen student rollouts with domain teachers | `--trajectories`, `--teacher DOMAIN=ADAPTER`, `--kl forward\|reverse` |
| `onpolicy-distill` | Live on-policy multi-teacher KL distillation | `--teacher-routing domain\|feedback`, `--platonic-cache` |
| `cross-onpolicy` | Live cross-tokenizer distillation via UTF-8 spans | `--teacher-model`, `--teacher-revision` |
| `rl` | Online RLVR (RLOO / Dr. GRPO / DAPO + GRESO) | `--group-size 4 --leave-one-out --dynamic-sampling --clip-low 0.20 --clip-high 0.28 --token-level-loss --greso-streak 2` |
| `evaluate` | Compare `pass@1`, `fixed`, and `adaptive` under shared caps | `--policy pass@1\|fixed\|adaptive\|all --k 2` |
| `report` | Compute paired private pass deltas across completed runs | `run_dir_1 run_dir_2 ...` |

---

## 5. Pi Failure-Recovery Corpus (`scripts/mine_pi_trajectories.py`)

Mines local coding-agent session logs into clean `fail → edit/cmd → pass` recovery examples:
- **Holdout Hygiene:** Excludes `--home-kosal-mopd--` by default so benchmark holdouts never leak into training.
- **Secret Hygiene:** Hard-drops any snippet matching GitHub (`ghp_`, `github_pat_`), OpenAI (`sk-`), or AWS (`AKIA`) token patterns (verified `SECRET_HITS=0` across **1,215** exported repair trajectories).
