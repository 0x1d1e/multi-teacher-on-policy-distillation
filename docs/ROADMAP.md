<p><a href="../README.md">README</a> · <a href="CONCEPTS.md">Concepts</a> · <a href="ARCHITECTURE.md">Architecture</a> · <a href="../protocol.md">Protocol</a> · <a href="../pilot-results.md">Pilot Results</a></p>

# Research & Engineering Roadmap

**Status:** Paused at Stage 9 (step 55/64 interrupted cleanly; GPU idle).
**Current Anchor:** Stage 6 `debug-dapo-loop-s37` (`22/48` private `v2 dev pass@1`, `r=16`) / Stage 4 `dapo-rloo-qwen4-s37` (`23/48` `adaptive k=2`, `r=16`).
**Promotion Objective:** Break the `22/48` private `v2 dev pass@1` plateau to **>= 30/48** before external promotion, then prioritize **DeepSWE**, **Terminal-Bench**, **SWE-bench Verified**, **LiveCodeBench**, and **BFCL** tool calling.
**Hardware Envelope:** 1x RTX 5070 Ti (16 GB VRAM), max 12 CPU cores (`taskset -c 0-11`), `LiquidAI/LFM3-1.7B` student.

## Guiding Rules

- **Capability retention first:** Stages 5, 5b, 7a, 7b, and 8 proved repeated catastrophic forgetting under unanchored off-policy updates and overfitting at `r=64` on 199 traces—not merely insufficient adapter capacity. Start from Stage 6 (`22/48`), keep `r=16`, and prioritize anchored replay, balanced domain sampling, and interference-aware delta merging.
- **Suspended mechanisms:** **CAST** (0 wins, 1 tie, 2 losses across Stages 5/5b/7a), **Platonic alignment**, and **JEPA** remain suspended unless new controlled evidence justifies reopening them.
- **Strict scientific discipline:** Preregister experiments, verify estimator/implementation invariants before combining mechanisms, never present efficiency gains as capability gains, evaluate across multiple seeds with paired task-level `+gained/-lost`, keep sealed tests strictly outside training/tuning, and commit negative results as rigorously as positive ones.

## Phase 1: Research Integrations (Preregistered, Compute-Matched)

| Track | Reference | Planned Work & Evaluation Gate |
| :--- | :--- | :--- |
| **VISTA** | `arXiv:2612.07534` | Extend prefix-feedback routing with importance-sampled teacher-pool aggregation. Compare hard routing, exact-pool aggregation, uniform sampling, and VISTA under matched teacher-query, token, and wall-clock budgets. Verify estimator unbiasedness against the existing KL implementation before full runs. |
| **Cross-Source OPD** | `arXiv:2612.06556` | Train independent `coding`, `debugging`, `tool-calling`, and `reasoning` adapters from the same Stage 6 checkpoint. Measure effective weight-delta interference and compare interference-aware delta merging against joint and sequential MOPD. |
| **DWC** | `arXiv:2612.07748` | Independently ablate restricted candidate KL (`k=16, 64, 256`) and windowed rollout training. Resolve cross-tokenizer compatibility, policy staleness, and reward-gating constraints before combining them. |
| **CASE** | `arXiv:2612.06757` | Generate targeted failure curricula from verified student failures—prioritizing debugging, tool misuse, and failed recovery (building on Stage 6's no-op edit-loop diagnosis). |
| **Loop2Vec** | `arXiv:2612.07682` | Benchmark recurrent depth against compute-matched thinking tokens only after establishing a stronger conventional baseline (`>= 30/48` `pass@1`). |

## Phase 2: Data Scale, Infrastructure & External Promotion

1. **Reward-Gated Online Multi-Teacher Distillation:** Combine DAPO-RLOO, outcome-conditioned teacher guidance, and adaptive KL anchoring while regenerating fresh rollouts from the evolving student (no stale-rollout refitting).
2. **Real-Repository Training Corpora (>1K Verified Traces):** Expand beyond synthetic fixtures using verified Open-SWE trajectories, SWE-smith/SWE-gym replays, and strict Pi sessions (`1,163` mined, secret-scrubbed, holdout-excluded)—paired with KL anchoring and replay mixing so new domains do not erase existing skills.
3. **Failure-Recovery Curricula:** Broken patches, misleading errors, dependency conflicts, unfamiliar repositories, multi-step debugging, and long-horizon tool execution.
4. **VRAM & Capacity Scaling (Post-1K Corpus):** Re-test controlled LoRA rank (`r=32/64`), layer coverage, context length, and batch size once verified training data exceeds 1K traces.
5. **Infrastructure Hardening:** Fix teacher-cache provenance, resolve remaining 5–6/48 inference wall-deadline overruns, and add CI regression coverage for all 415+ pytest tests.
6. **Enforced External Promotion Gate (`scripts/eval_external_gate.py`):** Require multi-seed paired evaluation and non-regression across sealed `v2 test` plus all 8 external suites (`deepswe`, `swe-bench-verified`, `terminal-bench`, `livecodebench`, `bigcodebench`, `humanbench`, `bfcl`, `repobench`).
