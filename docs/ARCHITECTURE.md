<p><a href="../README.md">README</a> · <a href="CONCEPTS.md">Concepts</a> · <a href="../protocol.md">Protocol</a> · <a href="../pilot-results.md">Pilot Results</a></p>

# System Architecture & Engineering Reference

Hardware envelopes, Docker grading contracts, Strata integration, provenance rules, and promotion gates.

## 1. Hardware & Memory Envelope

All local runs execute on **1x NVIDIA RTX 5070 Ti (16 GB VRAM)** and **12 CPU cores (`taskset -c 0-11`)**.

| Workload | Precision / Engine | Peak VRAM | Observed Throughput / Wall Time |
| :--- | :--- | :---: | :--- |
| `LFM3-1.7B` 4-bit LoRA SFT + Base-KL (`r=16`, `chunk=64`) | NF4 + BF16 (`bitsandbytes`) | **3.02 GiB** | 199 steps in 585s (~2.9s/step) |
| `LFM3-1.7B` 4-bit DAPO-RLOO (`r=16`, `g=4`, `chunk=32`) | NF4 + BF16 LoRA | **2.87–3.00 GiB** | 48–64 steps in 565–759s train |
| `LFM3-1.7B` 4-bit Eval (`pass@1` / `adaptive k=2`) | NF4 + BF16 | **2.35–2.50 GiB** | 48 tasks in ~790s (`pass@1`) / ~1,350s (`adaptive2`) |
| `Qwen4-35B-A3B` Teacher Inference | `bin/strata` (`trunk=40`, 5,875/10,240 experts in VRAM) | **~15.2 GiB** | **98.8–111.4 tok/s** (~5.8s/task) |
| `Qwen4-35B-A3B` Teacher Logprobs | `bin/strata --serve` + `STRATA_LOGPOS` (`TOPK=0`) | **~15.2 GiB** | 120 rollouts (623 actions) in 509s |

Current `r=16` training uses ~3 GiB of the 16 GiB budget. `--lora-rank` and `--lora-alpha` are exposed in `mopd.experiments` to scale adapter capacity (`r=32/64`) without hitting VRAM limits.

## 2. Docker Sandbox & Action Contract

Each coding, debugging, and command task runs inside a fresh ephemeral Docker container (`python:3.12-slim`):

```mermaid
sequenceDiagram
    participant M as Model
    participant H as Host Agent Loop (mopd/agent.py)
    participant D as Ephemeral Docker Container
    M->>H: JSON Action (read / edit / write / exec / test / submit)
    H->>D: Execute inside /workspace (timeout + output cap)
    D-->>H: stdout / stderr / exit code
    H-->>M: Observation appended to history
    Note over H,D: On submit: trusted host runs immutable public & private suites
```

- **Isolation:** Private tests never enter the container during an episode. The trusted host verifies `public_test_intact` before grading.
- **Provenance:** Every run writes `manifest.json` with SHA-256 digests of `mopd/*.py`, system prompts, starting adapters, datasets, and exact CLI flags. See [`protocol.md`](../protocol.md).

## 3. Strata Integration (`mopd/strata_backend.py`)

[niko1221/strata](https://github.com/niko1221/strata) runs locally in two modes:

1. **Trajectory Generation (`StrataBackend`):** Wraps `bin/strata` (`qwen4_config.json`, packed `trunk=40` arena + `expert-profile.bin`) behind an OpenAI-compatible `/v1/chat/completions` server at ~111 tok/s for `scripts/collect_strata_trajectories.py`.
2. **Teacher-Forced Logprobs (`StrataLogprobScorer`):** Runs resident `bin/strata --serve --short-read 1024` with `STRATA_LOGPOS=<tsv>` and `STRATA_LOGPOS_TOPK=0` (with stderr redirected to a temp file to prevent 64 KB pipe deadlocks). `scripts/pmopd_cast.py score` supports `--resume-from` for exact token/span-verified checkpointing.

## 4. CLI Matrix

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `mopd-experiment references` | Replay and verify ground-truth reference traces | `--catalog v2 --split train --limit 240` |
| `mopd-experiment sft` | Supervised fine-tuning with Base-KL anchor | `--references`, `--base-kl-weight 0.1`, `--lora-rank`, `--lora-alpha` |
| `mopd-experiment rl` | Online DAPO-RLOO + GRESO + loop penalty | `--group-size 4 --leave-one-out --loop-penalty 0.25 --dynamic-sampling --clip-low 0.20 --clip-high 0.28 --token-level-loss --greso-streak 2` |
| `mopd-experiment evaluate` | Matched-budget `pass@1`, `fixed`, and `adaptive` evals | `--policy pass@1\|fixed\|adaptive\|all --k 2` |
| `mopd-experiment report` | Paired private pass deltas across runs | `run_dir_1 run_dir_2 ...` |
| `scripts/pmopd_cast.py` | Two-phase offline CAST / uniform OPD | `score --strata-config --resume-from`, `train --anchor-coefficient --target-kl --reward-gate pass_only` |
| `scripts/mine_pi_trajectories.py` | Secret-redacted local fail-to-fix session miner | Strict post-fix verifier regex, holdout exclusion |
| `scripts/eval_external_gate.py` | Enforced promotion gate | Sealed `v2 test` + 8 external suites (`deepswe`, `swe-bench-verified`, `terminal-bench`, `livecodebench`, `bigcodebench`, `humanbench`, `bfcl`, `repobench`) |
