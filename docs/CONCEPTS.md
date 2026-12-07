<p><a href="../README.md">README</a> · <a href="ARCHITECTURE.md">Architecture</a> · <a href="../protocol.md">Protocol</a> · <a href="../pilot-results.md">Pilot Results</a></p>

# Core Concepts

Technical summary of the distillation, RL, and verification methods implemented in this repository.

## 1. Off-Policy SFT vs. On-Policy RL & Distillation

- **Off-Policy SFT:** Trains `LFM3-1.7B` on verified `Qwen4-35B-A3B` solutions. Strong on single-path coding (`11/20`) and commands (`6/12`), but weak on multi-step debugging (`0/16`) due to exposure bias when the student deviates from teacher trajectories.
- **On-Policy RLVR (`DAPO-RLOO`) & OPD:** Generates rollouts directly from the evolving student inside Docker sandboxes, grading against real test execution (`DAPO-RLOO`) or scoring student actions with teacher log-probabilities (`CAST` / `uniform OPD`).

## 2. Base-KL Anchoring

Fine-tuning a 1.7B model on ~200–300 traces without a KL tether causes catastrophic forgetting (`sft-mix-s37` collapsed from `7/20` to `1/20` coding). Adding forward KL to the frozen base model (`--base-kl-weight 0.1`, `lr=5e-5`) recovered mixed SFT from `5/48 → 13/48` and pushed Stage 3 Qwen4 SFT to `17/48 pass@1`.

For offline OPD (`mopd/cast.py`), `--anchor-coefficient` applies a Schulman k3 KL penalty (`expm1(log_r) - log_r`) toward the frozen starting adapter, with optional `--target-kl` adaptive scaling.

## 3. Strata MoE Offloading (`mopd/strata_backend.py`)

`Qwen4-35B-A3B` is a 35B Mixture-of-Experts model with 3B active parameters per token. [Strata](https://github.com/niko1221/strata) caches the hottest experts (5,875 / 10,240) in 16 GB VRAM and streams cold experts from host RAM, sustaining ~111 tok/s locally while also exposing exact FP32 teacher logprobs via `STRATA_LOGPOS`.

## 4. Cross-Tokenizer CAST & Empirical Findings (`mopd/cast.py`)

`Qwen4-35B-A3B` (248K vocab) and `LFM3-1.7B` use different tokenizers. CAST aligns both tokenizations on shared UTF-8 byte boundaries, projects teacher span logprobs onto student tokens, and weights token advantages by local entropy/divergence chunks.

**Empirical status (Stages 5 & 5b):**
- Unanchored offline OPD at `lr=1e-5` (`anchor_kl=0`) regressed both CAST and uniform identically (`21/48 → 14/48`).
- Lowering LR to `2e-6` with `anchor_kl=0.1` fully recovered uniform OPD to `21/48` (exact tie with Stage 4 DAPO), while un-gated CAST scored `19/48` (`-2` debugging).
- Stage 7a tests `--reward-gate pass_only` + `--target-kl 0.05` to determine whether outcome-conditioned credit makes CAST beat simpler uniform OPD / DAPO.

## 5. DAPO-RLOO + GRESO + Loop Penalty (`mopd/training.py`, `mopd/strategy.py`)

Standard RLOO skips groups where all attempts receive identical rewards (`31/36` steps skipped in Stage 2). Combining four mechanisms eliminated dead steps (`0` skipped) and pushed `v2 dev` from `17/48` to `22/48 pass@1` / `23/48 adaptive k=2`:

| Mechanism | Role | Flag |
| :--- | :--- | :--- |
| **Dynamic Sampling** | Resamples a fresh task when all `g=4` rewards are identical | `--dynamic-sampling` |
| **Clip-Higher (`0.20 / 0.28`)** | Wider upward ratio clip on rare breakthrough tokens | `--clip-low 0.20 --clip-high 0.28` |
| **Token-Level PG + Unnormalized LOO** | Normalizes by total tokens without std-division jitter | `--token-level-loss --leave-one-out` |
| **GRESO Streak Filter** | Probabilistic skip on repeated zero-variance tasks | `--greso-streak 2 --greso-keep-prob 0.15` |
| **Loop Penalty** | Penalizes repeated identical actions / no-op edit loops | `--loop-penalty 0.25` |

## 6. Adaptive `k=2` & StraTA

- **Adaptive `k=2`:** Stops immediately if attempt 1 passes the public smoke test; otherwise feeds back the exact stdout/stderr for one retry under the shared token/turn/wall cap.
- **StraTA (`mopd/strategy.py`):** Samples short `<strategy>` plans, selects diverse plans via Farthest Point Sampling, and ranks them by `top-δ` rollout outcomes.
