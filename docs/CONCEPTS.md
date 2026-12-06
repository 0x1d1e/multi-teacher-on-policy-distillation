<div align="center">
  <p><a href="../README.md">⬅️ Back to README</a> · <a href="ARCHITECTURE.md">Architecture Deep Dive ➡️</a></p>
  <h1>🧠 Visual Concepts Guide</h1>
  <p><em>Every training trick in this repo explained in plain English — no PhD required.</em></p>
</div>

---

## 1. Why Distill a 35B Model into a 1.7B Model?

Think of **Qwen4-35B-A3B** as a senior staff engineer and **LFM3-1.7B** as a sharp intern who types **5× faster** and fits inside **2.5 GB of GPU memory**.

- **Off-Policy SFT (Supervised Fine-Tuning):** The intern reads the senior engineer's finished solutions and copies them.
  - *Problem:* When the intern makes a tiny mistake on Turn 2 in a real terminal, they enter a state they never saw in the textbook — and panic (**exposure bias**). That's why our Stage 3 SFT hit **65% on Coding** and **50% on Commands**, yet **0/16 on Debugging**!
- **On-Policy Distillation (MOPD) & RL:** The intern writes code **themselves** in a real Docker sandbox. Whenever they stumble, either the test suite grades them (**RL**) or the senior engineer points to the exact token where they went wrong (**CAST**).

---

## 2. Base-KL Anchor (The "Don't Forget How to Code" Leash)

When you fine-tune a tiny 1.7B model on ~200 examples with a normal learning rate, it easily overfits and forgets general Python fluency (our `sft-mix-s37` collapsed from `7/20` to `1/20` coding!).

```mermaid
flowchart LR
    X["Student Action"] --> CE["Cross-Entropy Loss<br/>(Copy Teacher)"]
    X --> KL["Forward KL to Frozen Base<br/>(weight = 0.1)"]
    CE --> TOT["Total Loss<br/>Learns New Skills Without Forgetting"]
    KL --> TOT
```

- **Plain English:** Every step, we nudge the student toward the teacher's action *while gently pulling its probabilities back toward the original LFM3 base model* (`--base-kl-weight 0.1`, `lr=5e-5`).
- **Proof it works:** Same dataset, adding Base-KL + `lr=5e-5` jumped `v2 dev pass@1` from **5/48 → 13/48**, and with Qwen4 traces to **17/48**.
- **Code:** `mopd/training.py` (`ActionTrainer._update`, `base_kl_weight`).

---

## 3. Strata MoE Offloading (Running a 35B Teacher on a 16 GB GPU)

Normally, a 35B model won't fit on a 16 GB RTX 5070 Ti. **Qwen4-35B-A3B** is a **Mixture-of-Experts (MoE)** model — only **3B** parameters are active per token.

- **Plain English:** [Strata](https://github.com/niko1221/strata) keeps the most frequently used experts (~5,875 / 10,240) hot in VRAM and streams the rare ones from RAM, hitting **111 tokens/sec** locally while leaving 779 MiB VRAM free!
- **Bonus superpower (`STRATA_LOGPOS`):** Resident `bin/strata --serve` can also dump **exact FP32 teacher log-probabilities** for any prompt+action pair so we can run token-level distillation without needing a second GPU.
- **Code:** `mopd/strata_backend.py` (`StrataBackend`, `StrataLogprobScorer`).

---

## 4. Cross-Tokenizer CAST (Translating Between Two Different Vocabularies)

`Qwen4-35B-A3B` (248K vocab) and `LFM3-1.7B` split code into **different token pieces** — you cannot compare token #5 of Qwen with token #5 of LFM3 directly.

```mermaid
flowchart LR
    S["Student Tokens:<br/>['def', ' fib', '(n):']"] --> B["Shared UTF-8 Byte Boundaries<br/>'def' | ' fib' | '(n):'"]
    T["Teacher Tokens:<br/>['def', ' ', 'fib', '(n', '):']"] --> B
    B --> P["Project Teacher Logprobs<br/>Uniformly Across Aligned Spans"]
    P --> U["Token-Level Advantage Update"]
```

- **Plain English:** Align both tokenizers at exact **UTF-8 byte boundaries** where both models agree a chunk starts and ends, project the teacher's probability onto the student's tokens inside each span, and update the student offline in two phases (never loading both models on the 16 GB GPU at once).
- **Code:** `mopd/cast.py` + `scripts/pmopd_cast.py` (`--strata-config`).

---

## 5. DAPO-RLOO + GRESO (Fixing Dead RL Updates)

In standard RL (`rl-v2-rloo-s37`), if the student tries a task twice and fails both times (`rewards = [0, 0]`), the group has **zero variance** — the update is skipped. Our Stage 2 RL skipped **31 out of 36 steps**!

We fixed this with three research-backed upgrades:

| Technique | Plain-English Idea | Paper | Flag |
| :--- | :--- | :--- | :--- |
| **Dynamic Sampling** | If all `g=4` attempts get identical rewards, immediately grab the next task so every GPU step actually learns | [DAPO](https://arxiv.org/html/2503.14476v1) | `--dynamic-sampling` |
| **Clip-Higher (`0.20 / 0.28`)** | Allow a wider upward probability step (`+28%`) on rare breakthrough tokens while keeping downward clips tight (`-20%`) | [DAPO](https://arxiv.org/html/2503.14476v1) | `--clip-low 0.20 --clip-high 0.28` |
| **Token-Level PG + Unnormalized LOO** | Normalize loss by total tokens (no length bias) and never divide advantages by `std` (prevents jitter blowup) | [DAPO](https://arxiv.org/html/2503.14476v1) · [Dr. GRPO](https://arxiv.org/abs/2607.00152) | `--token-level-loss --leave-one-out` |
| **GRESO Streak Filter** | If a task hits 2+ zero-variance streaks in a row, skip it 85% of the time to save Docker cycles | [GRESO](https://arxiv.org/abs/2506.02177) | `--greso-streak 2 --greso-keep-prob 0.15` |

- **Code:** `mopd/training.py` (`rl_step`), `mopd/experiments.py`, `mopd/strategy.py` (`GresoStreakFilter`).

---

## 6. StraTA & Adaptive Test-Time Scaling (`adaptive k=2`)

- **Adaptive `k=2`:** Give the model one shot; if the public smoke test passes, **stop early** and save compute. If it fails, show the exact stderr/traceback and let it try once more within the shared token/time cap. This alone boosts `sft-qwen4-basekl-lr5e5` from **17/48 → 19/48**.
- **StraTA (`mopd/strategy.py`):** Before touching files, draft short `<strategy>...</strategy>` plans (≤160 tokens), select maximally diverse plans with **Farthest Point Sampling (FPS)**, and score strategies by their `top-δ` rollout outcomes ([StraTA, arXiv:2605.06642](https://arxiv.org/abs/2605.06642)).
