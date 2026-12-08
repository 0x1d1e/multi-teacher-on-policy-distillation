> 🧭 **Navigation:** [README](README.md) · [Visual Concepts](docs/CONCEPTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Protocol](protocol.md) · [Pilot Results](pilot-results.md) · [P-MOPD Results](pmopd-results.md)

# Pilot results

Evaluation status as of 2026-12-05. The evidence covers development fixtures, training feasibility, strict APPS replay, five graded GGUF runs each for HumanEval+ and LiveCodeBench v6, and single-task Harbor smokes with two offline frozen regrades. The `runs/` links require the local run archive, which Git ignores. [Evaluation protocol](protocol.md) · [Ignore rules](.gitignore)

## Local one-shot dev

The LFM3-1.7B runs used the pinned checkpoint, 4-bit CUDA inference, seed 37, temperature 0, and per-task caps of 768 generated tokens, 8 turns, and 45 seconds. Public and private columns count passes of the selected candidate. A task with no submitted candidate counts as a failure. JSON base had 16 turn-limit terminations. Native-tools base had 13 turn-limit and 3 token-limit terminations. Neither base submitted a candidate. [JSON candidates](runs/lfm3-base-dev-v1/candidates.jsonl) · [Native-tool candidates](runs/lfm3-base-native-dev-v1/candidates.jsonl)

| 16 dev tasks | Selected public | Selected private | Evidence |
| --- | ---: | ---: | --- |
| Frozen base, JSON actions | 0/16 | 0/16 | [Results](runs/lfm3-base-dev-v1/results.jsonl) |
| Frozen base, native tools | 0/16 | 0/16 | [Results](runs/lfm3-base-native-dev-v1/results.jsonl) |
| Shared action-only SFT | 9/16 | 6/16 | [Results](runs/lfm3-sft-dev-v1/results.jsonl) |

| Same eight dev task IDs | Selected public | Selected private | Evidence |
| --- | ---: | ---: | --- |
| Shared SFT, first eight manifest task IDs | 4/8 | 1/8 | [Manifest](runs/lfm3-sft-dev-v1/manifest.json) · [Results](runs/lfm3-sft-dev-v1/results.jsonl) |
| Frozen-trajectory distillation | 2/8 | 0/8 | [Results](runs/lfm3-offline-dev8-v1/results.jsonl) |
| On-policy MOPD, domain routing | 3/8 | 0/8 | [Results](runs/lfm3-mopd-dev8-v1/results.jsonl) |
| Public-reward RL | 3/8 | 0/8 | [Results](runs/lfm3-rl-dev8-v1/results.jsonl) |
| Specialists routed by task domain | 2/8 | 2/8 | [Results](runs/lfm3-routed-dev8-v1/results.jsonl) |
| SFT with constrained JSON actions | 2/8 | 1/8 | [Results](runs/lfm3-sft-constrained-dev8-v1/results.jsonl) |
| SFT continued on SWE-Gym, then SWE-smith | 4/8 | 1/8 | [Results](runs/lfm3-upstream-dev8-v1/results.jsonl) |

Pairing routed specialists with shared SFT by task ID gives two gains, one loss, and a selected-private delta of **+12.5 percentage points**. The 95% percentile bootstrap interval is **[−25, +50] percentage points** from 10,000 paired task resamples with seed 0. These eight diagnostic tasks span four fixture families and one generation seed. Task-level resampling does not account for within-family dependence. The saved runs also span runner and corpus source hashes, so the pairing controls task IDs and the recorded caps only. The interval spans zero. [Bootstrap implementation](mopd/evaluation.py) · [SFT manifest](runs/lfm3-sft-dev-v1/manifest.json) · [Routed manifest](runs/lfm3-routed-dev8-v1/manifest.json)

### Successor runs on the same eight tasks

The comparison uses the first eight task IDs from the original shared SFT manifest and the same recorded `pass@1` settings, seed, and caps as above. Generated tokens and seconds are summed over the eight task rows. The snapshot rerun used the same SFT adapter with snapshot recovery enabled and matched the original grade on each of the eight tasks. Across all 16 tasks, it scored 10/16 public and 6/16 private, compared with the original 9/16 public and 6/16 private. [Snapshot manifest](runs/lfm3-sft-snapshot-dev-v1/manifest.json) · [Snapshot results](runs/lfm3-sft-snapshot-dev-v1/results.jsonl)

| Same eight dev task IDs | Selected public | Selected private | Generated tokens | Task seconds | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Original shared SFT | 4/8 | 1/8 | 1,669 | 123.59 | [Results](runs/lfm3-sft-dev-v1/results.jsonl) |
| Qwen4-35B-A3B hard-label SFT | 1/8 | 0/8 | 2,157 | 133.80 | [Results](runs/lfm3-qwen4-hard-sft-dev8-v1/results.jsonl) |
| Qwen3.5-4B cross-tokenizer MOPD | 1/8 | 0/8 | 2,127 | 130.02 | [Results](runs/lfm3-qwen4b-cross-dev8-v1/results.jsonl) |
| Qwen4-35B-A3B cached-score cross-tokenizer | 1/8 | 0/8 | 2,509 | 162.97 | [Manifest](runs/lfm3-qwen4-cached-cross-dev8-v1/manifest.json) |
| Episode feedback-routed MOPD | 2/8 | 0/8 | 1,855 | 111.75 | [Results](runs/lfm3-mopd-feedback-dev8-v1/results.jsonl) |
| Prefix feedback-routed MOPD | 2/8 | 0/8 | 2,013 | 122.61 | [Results](runs/lfm3-mopd-prefix-feedback-dev8-v1/results.jsonl) |
| SWE-Gym then SWE-smith, standard scale96 | 2/8 | 1/8 | 2,128 | 126.98 | [Results](runs/lfm3-upstream96-dev8-v1/results.jsonl) |
| SWE-Gym then SWE-smith, balanced scale96 | 3/8 | 2/8 | 1,819 | 114.62 | [Results](runs/lfm3-upstream96-balanced-dev8-v1/results.jsonl) |
| Balanced SWE-Gym then expanded SWE-smith | 2/8 | 1/8 | 2,872 | 165.76 | [Results](runs/lfm3-swe-smith-sft384-expanded-dev8-v1/results.jsonl) |
| Balanced SWE-Gym then repeated SWE-smith | 1/8 | 1/8 | 3,424 | 194.84 | [Results](runs/lfm3-swe-smith-sft384-repeat-dev8-v1/results.jsonl) |

A single task moves either pass rate by 12.5 percentage points in this one-seed fixture slice. Public benchmark transfer and locked-test grades for the successor adapters remain pending.

The Qwen4 cached-score cross-tokenizer arm used 12 optimizer steps, 1,167 aligned spans, and 1,224 target tokens in 40.33 training seconds. Its dev run reported a peak device allocation of 2,474,183,168 bytes. [Manifest](runs/lfm3-qwen4-cached-cross-dev8-v1/manifest.json)

## Inference scaling on eight dev tasks

All three policies reloaded the shared SFT adapter with seed 37, temperature 0.2, and the same per-task cap of 1,024 generated tokens, 16 turns, and 70 seconds. One-shot uses one candidate. Fixed and adaptive allow up to two, dividing remaining budgets among the remaining slots. Adaptive can use the previous public result and stop on a public pass. Time sums the per-task attempt loop, including generation, tool execution, and public verification. Model loading and later private grading are outside that timer. [Manifest](runs/lfm3-sft-scaling-dev8-v1/manifest.json) · [Results](runs/lfm3-sft-scaling-dev8-v1/results.jsonl) · [Private grades](runs/lfm3-sft-scaling-dev8-v1/private_grades.jsonl)

| Policy | Selected public | Selected private | Attempts | Seconds |
| --- | ---: | ---: | ---: | ---: |
| One-shot (`pass@1`) | 3/8 | 1/8 | 8 | 200.31 |
| Fixed (`k=2`) | 3/8 | 1/8 | 16 | 242.84 |
| Adaptive (`k=2`) | 3/8 | 1/8 | 13 | 216.31 |

All three selected a private pass on the same task. The table uses the frozen public selection even though the run privately graded every attempt. This sample measures realized retry cost under the pilot caps at one seed. [Selections](runs/lfm3-sft-scaling-dev8-v1/selections.jsonl)

## Training and data

The local GPU log identifies one RTX 5070 Ti. The protocol targets 16 GB VRAM and 12 CPUs. The local pilot scripts select one GPU and set six threads each for OpenMP, MKL, and OpenBLAS. The manifests omit process CPU affinity. Stage wall time below uses `elapsed_seconds`, which includes work inside that invocation, such as model load, live rollouts where applicable, updates, and adapter save. Setup, downloads, and separate prerequisite runs sit outside those times. The offline rollout collection has its own stage time. [GPU log](runs/lfm3-base-dev-v1.log) · [Training harness](runs/lfm3-posttrain-pilot.bash)

| Stage | Completed optimizer steps | Stage wall seconds | Evidence |
| --- | ---: | ---: | --- |
| Train reference replay | — | 137.06 | [Manifest](runs/reference-seed37-v2/manifest.json) · [48 verified traces](runs/reference-seed37-v2/references.jsonl) |
| Shared action-only SFT | 48 | 111.81 | [Manifest](runs/lfm3-sft-v1/manifest.json) |
| Coding / debugging / command specialists | 16 each | 30.89 / 32.66 / 28.24 | [Coding](runs/lfm3-specialist-coding-v1/manifest.json) · [Debugging](runs/lfm3-specialist-debugging-v1/manifest.json) · [Commands](runs/lfm3-specialist-commands-v1/manifest.json) |
| Frozen-trajectory collection | — | 117.25 | [Manifest](runs/lfm3-frozen-train-v1/manifest.json) |
| Frozen-trajectory distillation, reverse KL | 12 | 29.78 | [Manifest](runs/lfm3-offline-v1/manifest.json) |
| On-policy MOPD, reverse KL | 12 | 123.80 | [Manifest](runs/lfm3-mopd-v1/manifest.json) |
| Public-reward RL, group size 1 | 12 | 119.15 | [Manifest](runs/lfm3-rl-v1/manifest.json) |
| SWE-Gym SFT continuation | 24 | 16.00 | [Manifest](runs/lfm3-swe-gym-sft-v1/manifest.json) |
| SWE-smith SFT continuation | 24 | 15.05 | [Manifest](runs/lfm3-swe-smith-sft-v1/manifest.json) |
| Cross-tokenizer on-policy, Qwen3.5-4B teacher | 6 | 73.92 | [Manifest](runs/lfm3-qwen4b-cross-v1/manifest.json) |
| On-policy MOPD, feedback teacher routing | 12 | 125.31 | [Manifest](runs/lfm3-mopd-feedback-v1/manifest.json) |
| Qwen4-35B-A3B hard-label SFT | 12 | 24.63 | [Manifest](runs/lfm3-qwen4-hard-sft-v1/manifest.json) |
| On-policy MOPD, prefix feedback routing | 12 | 130.04 | [Manifest](runs/lfm3-mopd-prefix-feedback-v1/manifest.json) |
| Expanded SWE-smith SFT continuation | 384 | 282.40 | [Manifest](runs/lfm3-swe-smith-sft384-expanded-v1/manifest.json) |
| Repeated balanced SWE-smith SFT continuation | 384 | 245.40 | [Manifest](runs/lfm3-swe-smith-sft384-repeat-v1/manifest.json) |

Offline distillation, domain-routed MOPD, and RL started from the shared SFT adapter and used the same 12 train task IDs in the same order, one rollout per update. The rollout caps were 768 tokens, 8 turns, and 45 seconds at temperature 0.2. Each recorded 25,685 prompt tokens and 1,286 target tokens. The frozen rollout already had 11/12 selected private passes on these training tasks. The arms match on recorded exposure and have different stage costs. The feedback-routing training log flags visible failures on 8 of 12 updates. All four commands-domain episodes switched to the debugging teacher after a visible failure. The paired diagnostic experiment with and without the observation is pending. [Frozen rollout](runs/lfm3-frozen-train-v1/results.jsonl) · [Offline updates](runs/lfm3-offline-v1/updates.jsonl) · [MOPD updates](runs/lfm3-mopd-v1/updates.jsonl) · [RL updates](runs/lfm3-rl-v1/updates.jsonl) · [Feedback-routing updates](runs/lfm3-mopd-feedback-v1/updates.jsonl)

Prefix-routed MOPD collected 12 live rollouts, with teacher switches within four episodes. It routed 62 actions across the debugging (42), coding (16), and commands (4) teachers, with 1,286 target tokens and a reported peak training allocation of 2.978 GiB. [Rollouts](runs/lfm3-mopd-prefix-feedback-v1/candidates.jsonl) · [Routing updates](runs/lfm3-mopd-prefix-feedback-v1/updates.jsonl)

The SWE-Gym and SWE-smith continuations used 24 audited action windows per source. The windows come from upstream-resolved trajectories and were never replayed locally. The recorded audit screened repository names, available base commits, patch fingerprints, and near-duplicate public prompts. Pretraining overlap is unknown. The 48 local train references were replay-verified separately. [SWE-Gym audit](runs/lineage/imports/swe-gym-pilot-audited.summary.json) · [SWE-smith audit](runs/lineage/imports/swe-smith-pilot-audited.summary.json) · [Audit script](runs/lineage/audit_pilot.py)

The frozen 4-bit Qwen3.5-4B teacher run completed six cross-tokenizer on-policy updates with 612 aligned spans. The `qwen4b-cross` folder name refers to Qwen3.5-4B. Peak reported PyTorch CUDA allocation during updates was 7.74 GB (7,738,879,488 bytes). [Alignment rows](runs/lfm3-qwen4b-cross-v1/cross_alignment.jsonl) · [Manifest](runs/lfm3-qwen4b-cross-v1/manifest.json)

The separate Qwen4-35B-A3B hard-label path returned schema-valid JSON actions for all 12 recorded student prefixes with zero label-collection timeouts. Action-only `sft --teacher-labels` used 240 target tokens and reached a reported peak training allocation of 2.589 GiB. On the same 12 frozen train tasks, paired replay compared the Qwen4 action with the recorded student action before continuing with the student. Seven pairs had identical branch actions. Both arms passed the public test on 10 tasks, and each arm uniquely passed one task, for 11/12 each with zero replay drift. [Label summary](runs/lineage/imports/qwen4-train-recovery-v1.summary.json) · [Paired action replay](runs/qwen4-train-action-replay-v1.json) · [Label collection and training](README.md#collect-and-train-on-teacher-actions)

A follow-up static audit compared 142 matching LoRA operators using fp64 rank-space Gram products. The Frobenius norm of the difference from the SFT effective update, divided by the SFT update norm, was 6.6–7.2% for offline distillation, MOPD, RL, and feedback-routed MOPD, and 4.69% for the Qwen cross-tokenizer adapter. Measured the same way against the shared SFT adapter, the newer arms moved 7.45% for Qwen4 hard-label SFT (cosine 0.9972), 7.21% for prefix-feedback MOPD (0.9974), 34.31% for balanced SWE-Gym then SWE-smith scale96 (0.9445), 49.95% for expanded 384-step SWE-smith (0.8916), 55.21% for repeated 384-step SWE-smith (0.8731), and 27.83% for the APPS adapter (0.9631). These are the same 142 matched LoRA operators in fp64 rank space. This is a static weight diagnostic only, not a performance claim. MOPD, RL, and feedback-routed MOPD recorded identical sampled action-token sequences on all 12 task-ID-paired train rollouts. These diagnostics cover adapter weights and recorded training actions. [Static audit](runs/lfm3-lora-static-audit.json) · [MOPD rollouts](runs/lfm3-mopd-v1/candidates.jsonl) · [RL rollouts](runs/lfm3-rl-v1/candidates.jsonl) · [Feedback-routed rollouts](runs/lfm3-mopd-feedback-v1/candidates.jsonl)

### Balanced action sources

The `scale96` and `scale96-balanced` exports contain the same ordered task IDs within each source, with one window per task. The balanced sampler chooses among eligible action groups using weights of 30 navigation, 35 modification, 25 execution, and 10 submission. The counts below were checked against the exported JSONL. [Sampling code](runs/lineage/audit_pilot.py) · [Balanced audit log](runs/lineage/audit-scale96-balanced.log) · [Successor harness](runs/lfm3-successor-pilot.bash)

| Source | Task IDs in each export | Standard target counts | Balanced target counts |
| --- | ---: | --- | --- |
| SWE-Gym | 96 | 61 list, 7 read, 7 edit, 2 write, 18 exec, 1 submit | 28 list, 5 read, 16 edit, 13 write, 25 exec, 9 submit |
| SWE-smith | 77 | 58 read, 3 edit, 3 write, 11 exec, 2 submit | 45 read, 7 edit, 8 write, 14 exec, 3 submit |

The two pairs of JSONL exports preserve the inputs to this check. [SWE-Gym standard](runs/lineage/imports/swe-gym-scale96-audited.jsonl) · [SWE-Gym balanced](runs/lineage/imports/swe-gym-scale96-balanced-audited.jsonl) · [SWE-smith standard](runs/lineage/imports/swe-smith-scale96-audited.jsonl) · [SWE-smith balanced](runs/lineage/imports/swe-smith-scale96-balanced-audited.jsonl)

Both continuations took 96 SWE-Gym steps followed by 77 SWE-smith steps. The standard arm used 5,265 target tokens in 85.63 stage seconds summed across the two sources. The balanced arm used 11,048 in 127.00 seconds. The one-private-pass difference on eight dev tasks therefore compares arms with matched ordered IDs and step counts, with different action mixes and token exposure. [Standard SWE-Gym](runs/lfm3-swe-gym-sft96-v1/manifest.json) · [Standard SWE-smith](runs/lfm3-swe-smith-sft96-v1/manifest.json) · [Balanced SWE-Gym](runs/lfm3-swe-gym-sft96-balanced-v1/manifest.json) · [Balanced SWE-smith](runs/lfm3-swe-smith-sft96-balanced-v1/manifest.json)

Both 384-step SWE-smith runs started from the balanced SWE-Gym adapter. The expanded arm used 384 distinct task IDs, 26,659 target tokens, and a reported peak training allocation of 3.294 GiB. The repeat arm cycled through 77 balanced SWE-smith rows, sharing 31 task IDs with the expanded arm, and used 23,404 target tokens with a peak of 3.155 GiB. The runs matched optimizer steps and differed in token exposure and task repetition. [Expanded inputs](runs/lineage/imports/swe-smith-expanded384-audited.jsonl) · [Repeat updates](runs/lfm3-swe-smith-sft384-repeat-v1/updates.jsonl)

### APPS replay

Strict APPS replay v2 accepted 128 training and 32 holdout examples on the same ordered replay plan as v1, with zero infrastructure retries. [v1 replay summary](runs/lineage/apps-replay-v1/summary.json) · [v2 replay summary](runs/lineage/apps-replay-v2/summary.json)

The completed APPS training ran 128 steps over those 128 examples with no sequence exclusions. It used 79,108 prompt and 38,032 target tokens and took 145.85 seconds. Reported peaks were 3,237,593,600 bytes allocated (3.015 GiB) and 3,483,369,472 bytes reserved (3.244 GiB). [Training summary](runs/lineage/apps-sft-train-v1/summary.json) · [Steps](runs/lineage/apps-sft-train-v1/steps.jsonl)

Matched holdout grading is complete. The control, using the initial SFT adapter, passed 0/32 tasks. The APPS-trained adapter passed 1/32 (pass@1 0.03125), a difference of one task (+3.125 percentage points). The summary counts candidates rejected by APPS solution parsing as failures; 31 control and 4 comparison candidates were screened out before case execution. Only the APPS-trained arm passed `apps/55`, which has one test case. Grading took 74.41 seconds; each case ran in a fresh workspace with no network and a 2-second child cap. Generation used 768 max new tokens and 45 seconds per task with zero timeouts in either arm. The control used 24,576 generated tokens over 1,264.31 seconds and the comparison 6,447 over 337.24 seconds. A one-task difference on 32 tasks is not evidence of transfer. Public transfer remains pending. [Grade summary](runs/lineage/apps-sft-grade-v1/summary.json) · [Grades](runs/lineage/apps-sft-grade-v1/grades.jsonl)

## HumanEval+

All five runs generated standalone code completions from the same 164 HumanEval+ v0.1.10 public prompts, with one greedy candidate per task at temperature 0 and seed 37. Each candidate had a cap of 768 generated tokens and 45 seconds. The archived Qwen4 run records the same generation settings and llama-server binary as the other four runs. The shared GGUF backend used each model's embedded chat template, thinking disabled, an 8,192-token context, automatic GPU offload, and 12 threads on one RTX 5070 Ti. The public prompt artifact SHA-256 is `ad17fa4aa9cf0c437741252e7c73c4e08c60eda7bc5038ca7e92ee31299d25eb`. [Public prompts](runs/benchmarks/public/humaneval-plus.json) · [Qwen4 run](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/run.json) · [SFT run](runs/benchmarks/humaneval-plus-lfm3-sft-gguf-v1/run.json)

EvalPlus 0.3.1 graded the unselected samples offline with Docker networking disabled. The judge manifests pin the image ID, dataset, run, samples, and grades by SHA-256. [Judge image recipe](runs/evalplus-image/Dockerfile) · [Qwen4 judge manifest](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/judge-manifest.json) · [Qwen4 grades](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/samples_eval_results.json)

| GGUF arm | Quantization | HumanEval+ pass@1 | Mean latency (s) | Mean completion tokens | Total throughput (completion tokens/s) | Peak sampled device memory (MiB) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Frozen LFM3-1.7B | Q8_0 | 69/164 (42.07%) | 2.197 | 627.14 | 285.51 | 5,184 | [Summary](runs/benchmarks/humaneval-plus-lfm3-base-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/humaneval-plus-lfm3-base-gguf-v1/device-use.csv) |
| Merged LFM3-1.7B SFT | Q8_0 | 98/164 (59.76%) | 0.869 | 239.70 | 275.84 | 4,830 | [Summary](runs/benchmarks/humaneval-plus-lfm3-sft-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/humaneval-plus-lfm3-sft-gguf-v1/device-use.csv) |
| Frozen Qwen3.5-4B | Q8_0 | 126/164 (76.83%) | 2.042 | 267.21 | 130.86 | 7,586 | [Summary](runs/benchmarks/humaneval-plus-qwen3.5-4b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/humaneval-plus-qwen3.5-4b-gguf-v1/device-use.csv) |
| Frozen Qwen3.5-9B | Q4_K_M | 133/164 (81.10%) | 2.314 | 265.99 | 114.93 | 8,188 | [Summary](runs/benchmarks/humaneval-plus-qwen3.5-9b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/humaneval-plus-qwen3.5-9b-gguf-v1/device-use.csv) |
| Frozen Qwen4-35B-A3B | Q4_K_M | 143/164 (87.20%) | 4.887 | 256.06 | 52.40 | 15,403 | [Summary](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/device-use.csv) |

Latency and token counts use all candidate attempts. Total throughput divides all completion tokens by summed candidate wall time, excluding model load, separately timed restarts, and grading. Memory is the maximum `nvidia-smi memory.used` sample at 500 ms intervals and includes other GPU activity. The summaries track allocator peak separately and report no allocator measurements for these GGUF runs. [Usage calculation](mopd/benchmarks.py) · [Sampling harness](runs/public-code-pilot.bash)

| GGUF artifact | SHA-256 |
| --- | --- |
| `lfm3-base-q8.gguf` | `250822691ff2d8949296d0bddb1ac12e04d4b3a38e1d7aca9e91c77f5653a721` |
| `lfm3-sft-q8.gguf` | `519595ec6d32442acd68ff1619a4c893235b904dec16bf1582b6c78b65745291` |
| `qwen3.5-4b-q8.gguf` | `8b6dd797293ad9ce112c6ef30e26eea47f9522c9d36fe0fa008afca1c9da521b` |
| `Qwen3.5-9B-Q4_K_M.gguf` | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

The archived conversion script produced the three Q8_0 files, merging the shared SFT adapter for the SFT arm. The 9B arm used the pinned Unsloth Q4_K_M release. The Qwen4 arm used three shards from the pinned `ggml-org` Q4_K_M release, with all three hashes recorded under `model.backend_options.gguf_sha256` in the run. The common `llama-server` binary SHA-256 is `8a9068efa04c6ecb7d4247adcc5d0b92164b1a2f23f693a710948a17bbcddf41` (llama.cpp v1.1.1). [Conversion script](runs/convert-pilot-gguf.bash) · [Checkpoint pins](README.md#checkpoint-pins) · [Qwen4 run](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/run.json)

The saved comparisons pair each task against the same task in the other arm. Deltas are SFT minus the comparison arm, in percentage points. The percentile intervals use 10,000 paired task resamples with seed 37 and 95% confidence. They describe these specific artifacts and this prompt set. [Bootstrap implementation](mopd/evaluation.py)

| Comparison | Delta (pp) | 95% interval (pp) | Evidence |
| --- | ---: | ---: | --- |
| SFT minus frozen LFM3 | +17.68 | [+9.15, +26.22] | [Paired results](runs/benchmarks/humaneval-plus-lfm3-paired-v1.json) |
| SFT minus Qwen3.5-4B | −17.07 | [−24.39, −9.76] | [Paired results](runs/benchmarks/humaneval-plus-qwen3.5-4b-vs-lfm3-sft-v1.json) |
| SFT minus Qwen3.5-9B | −21.34 | [−29.27, −13.41] | [Paired results](runs/benchmarks/humaneval-plus-qwen3.5-9b-vs-lfm3-sft-v1.json) |
| SFT minus Qwen4-35B-A3B | −27.44 | [−34.76, −20.73] | [Paired results](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-vs-lfm3-sft-v1.json) |

The r4 wrapper exited with status 1 after the initial frozen-base HumanEval+ grades failed the pinned dataset check. A complete frozen-base summary is available. [Wrapper log](runs/public-code-pilot-gguf-r4.log) · [Frozen-base summary](runs/benchmarks/humaneval-plus-lfm3-base-gguf-v1/summary.json)

## LiveCodeBench v6

All five GGUF arms used the same 175 prompts from the `livecodebench/code_generation_lite` v6 test split (`test6.jsonl`), pinned at revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`. The source SHA-256 is `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5` and the public prompt SHA-256 is `8fd304b0289cb4ca5e8b601ddb0ab073f21faabd62049651e3df17d51ded02a8`. The runs used the same GGUF artifacts and `llama-server` settings as HumanEval+, with one greedy candidate per task at temperature 0 and seed 37 and caps of 768 generated tokens and 45 seconds. [Pinned dataset](runs/benchmarks/judge-assets/livecodebench-v6-pinned.jsonl) · [Public prompts](runs/benchmarks/public/livecodebench-v6.json)

The official LiveCodeBench grader at revision `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` graded the samples offline with Docker networking disabled. The judge manifests record the image ID and the dataset, run, sample, and grade hashes. [Frozen-base judge manifest](runs/benchmarks/livecodebench-v6-lfm3-base-gguf-v1/judge-manifest.json) · [SFT judge manifest](runs/benchmarks/livecodebench-v6-lfm3-sft-gguf-v1/judge-manifest.json) · [Qwen4 judge manifest](runs/benchmarks/livecodebench-v6-qwen4-35b-a3b-gguf-v1/judge-manifest.json)

| GGUF arm | Quantization | LiveCodeBench v6 pass@1 | Mean latency (s) | Mean completion tokens | Total throughput (completion tokens/s) | Peak sampled device memory (MiB) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Frozen LFM3-1.7B | Q8_0 | 10/175 (5.71%) | 2.618 | 753.02 | 287.59 | 3,635 | [Summary](runs/benchmarks/livecodebench-v6-lfm3-base-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/livecodebench-v6-lfm3-base-gguf-v1/device-use.csv) |
| Merged LFM3-1.7B SFT | Q8_0 | 11/175 (6.29%) | 2.587 | 744.70 | 287.84 | 3,869 | [Summary](runs/benchmarks/livecodebench-v6-lfm3-sft-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/livecodebench-v6-lfm3-sft-gguf-v1/device-use.csv) |
| Frozen Qwen3.5-4B | Q8_0 | 47/175 (26.86%) | 4.401 | 575.60 | 130.79 | 6,395 | [Summary](runs/benchmarks/livecodebench-v6-qwen3.5-4b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/livecodebench-v6-qwen3.5-4b-gguf-v1/device-use.csv) |
| Frozen Qwen3.5-9B | Q4_K_M | 49/175 (28.00%) | 4.900 | 559.04 | 114.09 | 7,247 | [Summary](runs/benchmarks/livecodebench-v6-qwen3.5-9b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/livecodebench-v6-qwen3.5-9b-gguf-v1/device-use.csv) |
| Frozen Qwen4-35B-A3B | Q4_K_M | 59/175 (33.71%) | 13.280 | 571.85 | 43.06 | 15,429 | [Summary](runs/benchmarks/livecodebench-v6-qwen4-35b-a3b-gguf-v1/summary.json) · [GPU samples](runs/benchmarks/livecodebench-v6-qwen4-35b-a3b-gguf-v1/device-use.csv) |

Latency, completion tokens, throughput, and peak sampled device memory use the same definitions as HumanEval+. Both LFM3 arms averaged more than 744 of the 768 allowed completion tokens.

Deltas are SFT minus the comparison arm in percentage points. The 95% percentile bootstrap intervals use 10,000 paired task resamples, with seed 37 for the frozen LFM3 comparison and seed 0 for the three Qwen comparisons. [Bootstrap implementation](mopd/evaluation.py)

| Comparison | Delta (pp) | 95% interval (pp) | Evidence |
| --- | ---: | ---: | --- |
| SFT minus frozen LFM3 | +0.57 | [−2.86, +4.00] | [Paired results](runs/benchmarks/livecodebench-v6-lfm3-paired-v1.json) |
| SFT minus Qwen3.5-4B | −20.57 | [−26.86, −14.86] | [Paired results](runs/benchmarks/livecodebench-v6-qwen3.5-4b-vs-lfm3-sft-v1.json) |
| SFT minus Qwen3.5-9B | −21.71 | [−28.00, −16.00] | [Paired results](runs/benchmarks/livecodebench-v6-qwen3.5-9b-vs-lfm3-sft-v1.json) |
| SFT minus Qwen4-35B-A3B | −27.43 | [−34.29, −20.57] | [Paired results](runs/benchmarks/livecodebench-v6-qwen4-35b-a3b-vs-lfm3-sft-v1.json) |

### Code-prefix, transfer, and k=2 checks

The matched code-prefix sweep forces the assistant prompt to open a Python fence for both LFM3-1.7B Q8_0 GGUFs and the frozen Qwen4 HumanEval+ control. It uses the pinned tasks, judge images, and datasets from the main tables, with one candidate per task, 768 max new tokens, temperature 0, seed 37, and a 45-second cap. The 95% percentile bootstrap intervals use 10,000 paired task resamples with seed 37. The APPS rows compare the APPS-trained adapter against the unprefixed merged SFT arm.

| Run change | Benchmark | Pass@1 before | Pass@1 after | Delta (pp) | 95% interval (pp) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Code prefix, frozen LFM3 | HumanEval+ | 42.07% (69/164) | 72.56% (119/164) | +30.49 | [+22.56, +37.80] | [Paired results](runs/benchmarks/humaneval-plus-lfm3-base-public-code-prefix-gguf-v1/paired-summary.json) |
| Code prefix, merged LFM3 SFT | HumanEval+ | 59.76% (98/164) | 66.46% (109/164) | +6.71 | [+1.83, +12.20] | [Paired results](runs/benchmarks/humaneval-plus-lfm3-sft-public-code-prefix-gguf-v1/paired-summary.json) |
| Code prefix, frozen Qwen4-35B-A3B | HumanEval+ | 87.20% (143/164) | 88.41% (145/164) | +1.22 | [−2.44, +4.88] | [Paired results](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-public-code-prefix-gguf-v1/paired-summary.json) |
| Code prefix, frozen LFM3 | LiveCodeBench v6 | 5.71% (10/175) | 19.43% (34/175) | +13.71 | [+9.14, +18.86] | [Paired results](runs/benchmarks/livecodebench-v6-lfm3-base-public-code-prefix-gguf-v1/paired-summary.json) |
| Code prefix, merged LFM3 SFT | LiveCodeBench v6 | 6.29% (11/175) | 21.71% (38/175) | +15.43 | [+9.71, +21.14] | [Paired results](runs/benchmarks/livecodebench-v6-lfm3-sft-public-code-prefix-gguf-v1/paired-summary.json) |
| APPS adapter | HumanEval+ | 59.76% (98/164) | 53.66% (88/164) | −6.10 | [−12.80, +0.61] | [Paired results](runs/benchmarks/apps-public-transfer-v1/humaneval-plus/paired-summary.json) |
| APPS adapter | LiveCodeBench v6 | 6.29% (11/175) | 9.71% (17/175) | +3.43 | [−0.57, +7.43] | [Paired results](runs/benchmarks/apps-public-transfer-v1/livecodebench-v6/paired-summary.json) |

On the 164 HumanEval+ tasks at this seed, forcing the fence puts frozen LFM3 ahead of merged SFT (72.56% vs 66.46%). SFT lowers the HumanEval+ score under the forced format, even though it raises the unprefixed score from 42.07% to 59.76%. In the initial SFT-only ablation, most unprefixed completions that hit the 768-token cap were non-code (21/164 completions hit the cap on HumanEval+ and 162/175 on LiveCodeBench v6). With the prefix, mean HumanEval+ completion tokens fell from 239.7 to 170.2 and total candidate wall time from 142.5 to 98.2 seconds. [Initial HumanEval+ pairing](runs/benchmarks/humaneval-plus-lfm3-sft-code-prefix-gguf-v1/paired-summary.json) · [Initial LiveCodeBench pairing](runs/benchmarks/livecodebench-v6-lfm3-sft-code-prefix-gguf-v1/paired-summary.json)

At this seed on 164 HumanEval+ tasks, Qwen4 already opened with a Python fence on 157 tasks. Forcing the fence changed its score by +1.22 percentage points, with an interval that includes zero. Frozen LFM3 gained 30.49 points. The pattern is consistent with the prefix mainly repairing output-format noncompliance and offers little evidence of a gain in general code ability. [Unprefixed Qwen4 run](runs/benchmarks/humaneval-plus-qwen4-35b-a3b-gguf-v1/run.json)

Both Qwen3.5 arms rejected `code_prefix` on both suites with `code_prefix must append tokens without changing the original prompt token IDs`. Their main-table scores use unprefixed prompts, including Frozen Qwen3.5-4B at 76.83% on HumanEval+, so the prefixed student runs lack a matched Qwen3.5 comparison. [Qwen3.5-4B log](runs/benchmarks/humaneval-plus-qwen3.5-4b-public-code-prefix-gguf-v1/generate.log) · [Qwen3.5-9B log](runs/benchmarks/humaneval-plus-qwen3.5-9b-public-code-prefix-gguf-v1/generate.log)

Both APPS transfer intervals include or nearly include zero. HumanEval+ fell while LiveCodeBench rose. The 1/32 holdout gain therefore does not transfer.

The fixed k=2 public-selection pilot on HumanEval+ used two candidates per task, 384 tokens each, temperature 0.3, seed 37, and 20 seconds per candidate. Across 164 tasks and 328 candidates, pass@1 was 55.79%, pass@2 60.98%, and selected pass 57.32% (first public pass, else the first candidate), with 187.98 mean completion tokens and 271.48 seconds of total candidate wall time. This sampling protocol differs from the greedy table and is not directly comparable to it. [k=2 summary](runs/benchmarks/humaneval-plus-lfm3-sft-k2-v1/summary.json)

## External harness smokes

Harbor ran one Docker trial per row with the merged LFM3 SFT Q8_0 GGUF, llama.cpp CPU inference (four threads, zero GPU layers), a four-CPU container limit, and agent caps of 1,024 tokens, 16 turns, and 90 seconds. [GGUF conversion](runs/convert-pilot-gguf.bash) · [SFT GGUF checksum](runs/gguf-pilot/lfm3-sft-q8.sha256) · [Harbor harness](runs/harbor-model-smoke.bash)

| Single task and run | Harbor trial errors | Verifier outcome | Task score | Evidence |
| --- | ---: | --- | ---: | --- |
| Terminal-Bench 2.1 `cancel-async-tasks` r2 | 0 | Infrastructure failure | Unavailable | [Job result](runs/benchmarks/harbor/terminal-bench-2-1-lfm3-sft-cpu-smoke-r2/result.json) |
| DeepSWE GitHub `abs-module-cache-flags` r2 | 0 | Graded | 0 | [Job result](runs/benchmarks/harbor/deepswe-github-lfm3-sft-cpu-smoke-r2/result.json) · [Official CTRF report](runs/benchmarks/harbor/deepswe-github-lfm3-sft-cpu-smoke-r2/abs-module-cache-flags__9LooByi/verifier/ctrf.json) · [Verifier reward](runs/benchmarks/harbor/deepswe-github-lfm3-sft-cpu-smoke-r2/abs-module-cache-flags__9LooByi/verifier/reward.json) |
| SWE-bench Verified `pytest-dev__pytest-6202` r3 | 0 | Infrastructure failure | Unavailable | [Job result](runs/benchmarks/harbor/swe-bench-verified-lfm3-sft-cpu-smoke-r3/result.json) · [Trial result](runs/benchmarks/harbor/swe-bench-verified-lfm3-sft-cpu-smoke-r3/pytest-dev__pytest-6202__7jsEiQZ/result.json) |

In Terminal-Bench r2, `apt-get` could not fetch the package indexes or install `curl`. Both `curl` and `uvx` were unavailable, so pytest never ran and no CTRF report was produced. The wrapper wrote a fallback `0` to `reward.txt`. [Verifier output](runs/benchmarks/harbor/terminal-bench-2-1-lfm3-sft-cpu-smoke-r2/cancel-async-tasks__SXvNkyV/verifier/test-stdout.txt) · [Fallback reward](runs/benchmarks/harbor/terminal-bench-2-1-lfm3-sft-cpu-smoke-r2/cancel-async-tasks__SXvNkyV/verifier/reward.txt)

In SWE-bench Verified r3, raw pytest reported **72 passed, 1 failed, 1 xfailed**. The final SWE-bench parser failed to install `datasets` and produced no `report.json`. The wrapper wrote a fallback `0` to `reward.txt`. [Verifier output](runs/benchmarks/harbor/swe-bench-verified-lfm3-sft-cpu-smoke-r3/pytest-dev__pytest-6202__7jsEiQZ/verifier/test-stdout.txt) · [Fallback reward](runs/benchmarks/harbor/swe-bench-verified-lfm3-sft-cpu-smoke-r3/pytest-dev__pytest-6202__7jsEiQZ/verifier/reward.txt)

That pytest trial used `swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-6202@sha256:d2d9f0bf1ed8a5f50799291be86144768c3f7ad9400482d6dab7f05830f3e226`. Its Dockerfile staged version-pinned pip build wheels in `/opt/mopd-build-wheels`, which the verifier used with `PIP_NO_INDEX=1` to install pytest. The CPU agent reached its time limit without a submission. [Task Dockerfile](runs/benchmarks/harbor-tasks/swe-bench-verified/pytest-dev__pytest-6202/environment/Dockerfile) · [Task config](runs/benchmarks/harbor-tasks/swe-bench-verified/pytest-dev__pytest-6202/task.toml)

### Offline frozen regrades

The offline verifiers graded the saved state from the two infrastructure failures with networking disabled. The replay manifests identify the original action traces by SHA-256 and record the verifier environment image IDs.

| Frozen task | State graded | Verifier result | Reward | Evidence |
| --- | --- | --- | ---: | --- |
| Terminal-Bench 2.1 `cancel-async-tasks` | `run.py` from the last successful write at turn 14 | 1/6 tests passed | 0 | [Replay manifest](runs/benchmarks/terminal-bench-2-1-lfm3-sft-frozen-regrade-v1/replay-manifest.json) · [CTRF report](runs/benchmarks/terminal-bench-2-1-lfm3-sft-frozen-regrade-v1/ctrf.json) · [Reward](runs/benchmarks/terminal-bench-2-1-lfm3-sft-frozen-regrade-v1/reward.txt) |
| SWE-bench Verified `pytest-dev__pytest-6202` | Unchanged tree after a read-only trace | 0/1 fail-to-pass and 72/72 pass-to-pass | 0 | [Replay manifest](runs/benchmarks/swe-bench-verified-lfm3-sft-frozen-regrade-v1/replay-manifest.json) · [SWE-bench report](runs/benchmarks/swe-bench-verified-lfm3-sft-frozen-regrade-v1/report.json) · [Reward](runs/benchmarks/swe-bench-verified-lfm3-sft-frozen-regrade-v1/reward.txt) |

The Terminal-Bench regrade retained its CTRF report on the second offline attempt. The first attempt's report was lost when its temporary filesystem was discarded. The SWE-bench verifier wrote its report and exited with status 1 for an unresolved task. [Terminal first log](runs/benchmarks/terminal-bench-2-1-lfm3-sft-frozen-regrade-v1/grade.log) · [Terminal retained report log](runs/benchmarks/terminal-bench-2-1-lfm3-sft-frozen-regrade-v1/grade-r2.log) · [SWE-bench verifier log](runs/benchmarks/swe-bench-verified-lfm3-sft-frozen-regrade-v1/grade.log)

### Isolated verifier qualification

The isolated offline qualifier completed 12 trials over four migrated tasks in separate agent and verifier containers, with no network and zero GPUs. Each task's no-op case verdicts matched the archived runs at reward 0. A harmless source trial and the recorded negative probes also passed. Cython scoring parity on solved submissions is unverified and is documented in the evidence README. [Qualification manifest](runs/benchmarks/harbor-offline-isolated-v1/manifest.json) · [Evidence README](runs/benchmarks/harbor-offline-isolated-v1/README.md)

### Harbor six-task slice

Five arms attempted six fixed, screened tasks, two per suite, with one greedy seed and one trial per arm and task (30 trials). Inference used host-local llama-server. Both Docker phases ran with networking disabled and no GPU. The four migrated tasks used a separate verifier with an allowlisted handoff, and DeepSWE kept its original patch handoff. The agent caps were 16 turns, 1,024 max tokens, 90 seconds per command, and a 90-second request timeout. [QA report](runs/benchmarks/harbor-slice-eval-v1/20261205T135719455104Z/qa.md)

| Arm | Passes | Scored / fixed |
| --- | ---: | ---: |
| `lfm3-base` | 0 | 6/6 |
| `lfm3-sft` | 0 | 5/6 |
| `qwen3.5-4b` | 1 | 6/6 |
| `qwen3.5-9b` | 0 | 6/6 |
| `qwen4-35b-a3b` | 0 | 6/6 |

The turn cap dominated this slice. Of 29 unsubmitted trials, 21 reached the turn cap, seven reached the token cap, and one reached the time cap. The only submission was also the only pass, from `qwen3.5-4b` on `pytest-dev__pytest-8399`. The slice gives little evidence about relative model quality. For `lfm3-sft`, one candidate build failure scored zero and another trial was incomplete because no complete export preceded verifier startup. The evaluator wrote the QA report and exited with status 1, its expected outcome when a trial is unscored. [QA records](runs/benchmarks/harbor-slice-eval-v1/20261205T135719455104Z/qa.json)

The larger-budget rerun completed 30 trials on the same six tasks and five arms, with one trial per arm and task and the same isolation and handoff rules. The caps were 48 turns, 4,096 max tokens, 600 seconds per command, and a 600-second request timeout, with seed 37 and temperature 0.0. [Rerun QA report](runs/benchmarks/harbor-slice-eval-v1/20261205T150415634426Z/qa.md)

| Arm | Passes | Scored / fixed | Incomplete |
| --- | ---: | ---: | ---: |
| `lfm3-base` | 0 | 6/6 | 0 |
| `lfm3-sft` | 0 | 4/6 | 2 |
| `qwen3.5-4b` | 1 | 5/6 | 1 |
| `qwen3.5-9b` | 1 | 6/6 | 0 |
| `qwen4-35b-a3b` | 2 | 6/6 | 0 |

Four trials passed. `qwen3.5-4b` submitted `pytest-dev__pytest-8399` in 8 turns. `qwen3.5-9b` and `qwen4-35b-a3b` submitted passing `portfolio-optimization` solutions in 13 and 15 turns, respectively. `qwen4-35b-a3b` also earned reward 1 on `pytest-dev__pytest-8399` when the verifier graded its workspace after it reached the 48-turn cap without submitting.

Both incomplete `lfm3-sft` trials reached 48 turns without submitting. The `build-cython-ext` export failed before verifier startup. On `portfolio-optimization`, `lfm3-sft` and the token-capped `qwen3.5-4b` both exported files, but their verifier builds failed without a confirmed source diagnostic or a reward.

With the larger budget, `qwen3.5-9b` and `qwen4-35b-a3b` moved from zero passes to one and two, respectively. Both LFM3 arms still had zero passes. The slice shows no student advantage and gives too little evidence to rank the student against the baselines. Each `lfm3-sft` pairing has only four matched tasks.

The full SWE-bench Verified, DeepSWE, and Terminal-Bench evaluations and the locked 24-task local test remain pending. [Locked-test harness](runs/lfm3-locked-pilot.bash)

## Stage 2 objective matrix

On 2026-12-06, five whole-action cached-OPD arms, a 240-step retention SFT, a grammar-constrained decode, and a snapshot-recovery decode were evaluated on the same 48 v2 dev tasks with seed 37, greedy decoding, 1,024 generated tokens, 8 turns, and a 45-second cap. Every arm started from the shared SFT adapter; whole-action arms used 12 optimizer steps on the same 12-task rollout cache. Private pass counts the selected candidate; public counts its visible grade. [Record](records/stage2-objective-matrix-v1.json)

| Arm | Private pass | Public pass | Budget exhaustions |
| --- | ---: | ---: | ---: |
| Shared SFT | 11/48 | 13/48 | 5 |
| Reverse KL | 11/48 | 14/48 | 2 |
| Cached endpoint OPD | 11/48 | 13/48 | 2 |
| Teacher-relative shift | 10/48 | 13/48 | 12 |
| SFT plus base KL 0.1, 240 steps | 12/48 | 12/48 | 7 |
| SFT, action grammar | 11/48 | 15/48 | 13 |
| SFT, snapshot recovery | 11/48 | 13/48 | 5 |
| Base, native XML tools | 0/48 | 0/48 | 0 |
| Base KL adapter, native XML tools | 0/48 | 0/48 | 0 |

No arm improved private pass beyond one task. The retention arm gained six tasks and lost five (exact family sign-flip p = 1.0); its coding pass rose from 7/20 to 12/20 while commands fell from 4/12 to 0/12, a capability trade rather than a gain. Reverse and endpoint arms reproduced the SFT private set exactly, grammar added two public passes without a private flip, and shift lost one private task while exhausting budgets on 12 tasks. On domain subsets, the debugging specialist passed 2/16 versus 0/16 for SFT, and the coding specialist passed 4/20 versus 7/20.

A matched retry comparison also failed its compute gate. Native and recurrent-bridge retries flipped no private outcome on 32 tasks, but bridge retry generated 3,495 tokens versus 3,173 for native on dev and 306 versus 371 on calibration, so no single retry cap matched both cohorts. The recurrence line has no behavioral gain to report and its compute-matched test remains open. [Recurrence dev](runs/recurrence-matched-retry-v1/run-v1/dev/manifest.json) · [Calibration](runs/recurrence-matched-retry-v1/run-v1/calibration/manifest.json)

## Reproduce the pilot

From the repository root, use the [setup and checkpoint pins](README.md), a pinned local sandbox image, and fresh output directories. The manifest arguments and source hashes identify each observed invocation. The commands below rerun shared SFT and the two evaluation settings with the current checkout. The harness scripts preserve the flags for routed specialists, distillation, RL, and the two external continuations, including their input dependencies. [Post-training harness](runs/lfm3-posttrain-pilot.bash) · [Ablation harness](runs/lfm3-ablation-pilot.bash) · [Extension harness](runs/lfm3-extension-pilot.bash)

```bash
revision=f382538cba9c99c6706a608e91c567c7b530b751
model=(--model LiquidAI/LFM3-1.7B --revision "$revision" --device cuda:0 --quantization 4bit)
experiment() { uv run --locked mopd-experiment "$@"; }

experiment references --run-dir runs/repro-references --split train --limit 48 \
  --seed 37 --max-tokens 1024 --max-turns 8 --max-seconds 60
experiment sft --run-dir runs/repro-sft "${model[@]}" --references runs/repro-references \
  --steps 48 --learning-rate 1.5e-4 --chunk-tokens 64 --seed 37 --use-trl-sft

dev=(--split dev --limit 16 --seed 37 --max-tokens 768 --max-turns 8 --max-seconds 45 --temperature 0)
experiment baseline --run-dir runs/repro-base-json "${model[@]}" "${dev[@]}"
experiment baseline --run-dir runs/repro-base-native "${model[@]}" "${dev[@]}" --native-tools
experiment evaluate --run-dir runs/repro-sft-dev "${model[@]}" "${dev[@]}" \
  --adapter runs/repro-sft/adapter --policy pass@1
experiment evaluate --run-dir runs/repro-sft-scaling "${model[@]}" \
  --adapter runs/repro-sft/adapter --split dev --limit 8 --seed 37 --policy all --k 2 \
  --max-tokens 1024 --max-turns 16 --max-seconds 70 --temperature 0.2 --grade-all-attempts
```

Recompute the reported routed delta from the saved results. The report CLI summarizes saved runs. Its automatic pairing requires equal task sets and matching corpus and prompt provenance. For this descriptive slice, the script below selects the first eight manifest task IDs and joins explicitly. [Report implementation](mopd/experiments.py)

```bash
uv run --locked mopd-experiment report runs/lfm3-sft-dev-v1 runs/lfm3-routed-dev8-v1 runs/lfm3-sft-scaling-dev8-v1
uv run --locked python - <<'PY'
import json
from pathlib import Path
from mopd.evaluation import paired_task_delta

sft = Path('runs/lfm3-sft-dev-v1')
routed = Path('runs/lfm3-routed-dev8-v1')
first_eight = set(json.loads((sft / 'manifest.json').read_text())['task_ids'][:8])

def private_passes(run):
    rows = map(json.loads, (run / 'results.jsonl').read_text().splitlines())
    return {row['task_id']: float(row['private_passed']) for row in rows}

baseline = private_passes(sft)
print(paired_task_delta({task: baseline[task] for task in first_eight}, private_passes(routed)))
PY
```

## Reproduce public evaluations

To repeat HumanEval+ generation in a fresh directory, use the pinned public prompt file, GGUF artifacts and model revisions above, and the shared flags below. The example uses merged SFT. The archive harness records the model arguments for all five arms and the GPU sampler command. For Qwen4, set `model_path` to the first shard and keep all three shards in the same directory. Export `samples.jsonl` and run the saved `docker_argv` from the corresponding judge manifest with the bind paths updated for the new run. The archived EvalPlus image ID is `sha256:d51f774de7229611797aa04c5a80822e7059a5424bda637be3364089739901b8` and the dataset gzip SHA-256 is `272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101`. [Generation and grading harness](runs/public-code-pilot.bash) · [Pinned dataset archive](runs/benchmarks/judge-assets/HumanEvalPlus-v0.1.10.jsonl.gz) · [SFT judge manifest](runs/benchmarks/humaneval-plus-lfm3-sft-gguf-v1/judge-manifest.json)

```bash
output=runs/repro-humaneval-plus-sft
mkdir -p "$output"
bench() { uv run --locked python -m mopd.benchmarks "$@"; }
bench generate --tasks runs/benchmarks/public/humaneval-plus.json \
  --model LiquidAI/LFM3-1.7B --revision f382538cba9c99c6706a608e91c567c7b530b751 \
  --backend mopd.gguf:GGUFBackend \
  --backend-options '{"server_path":"runs/llama/build/bin/llama-server","model_path":"runs/gguf-pilot/lfm3-sft-q8.gguf","ctx_size":8192,"gpu_layers":"auto","threads":12,"enable_thinking":false,"request_timeout":45}' \
  --n 1 --temperature 0 --max-new-tokens 768 --max-seconds 45 --seed 37 \
  --output "$output/run.json"
bench export --run "$output/run.json" --output "$output/samples.jsonl"
```

For device memory, start the sampler in a second terminal after creating the output directory and just before `generate`. Stop it when generation completes. Use the maximum of the second CSV column for the reported MiB.

```bash
nvidia-smi --id=0 --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits --loop-ms=500 > runs/repro-humaneval-plus-sft/device-use.csv
```

Recompute pass@1 and the paired intervals directly from the saved generation and EvalPlus files. Each pair reports scores for both arms and uses SFT as its comparison.

```bash
bench() { uv run --locked python -m mopd.benchmarks "$@"; }
sft=runs/benchmarks/humaneval-plus-lfm3-sft-gguf-v1
for arm in lfm3-base qwen3.5-4b qwen3.5-9b qwen4-35b-a3b; do
  other="runs/benchmarks/humaneval-plus-$arm-gguf-v1"
  bench summarize --run "$other/run.json" --grades "$other/samples_eval_results.json" \
    --compare-run "$sft/run.json" --compare-grades "$sft/samples_eval_results.json" \
    --k 1 --resamples 10000 --bootstrap-seed 37
done
```

For the Harbor reruns, use the prepared task directories, Harbor environment, SFT GGUF, and llama-server build expected by the harness. In CPU mode, `0` occupies the GPU-prerequisite argument. The third argument sets a fresh job suffix and the fourth selects one suite. [Harbor harness](runs/harbor-model-smoke.bash)

```bash
bash runs/harbor-model-smoke.bash cpu 0 repro-terminal terminal-bench-2-1
bash runs/harbor-model-smoke.bash cpu 0 repro-deepswe deepswe-github
bash runs/harbor-model-smoke.bash cpu 0 repro-swe-verified swe-bench-verified
```

## Stage 2 budget scaling and adaptive retry (48-task v2 dev)

Testing the same `sft-s37` adapter on the 48-task v2 dev split (seed 37, temperature 0) separated raw turn budget from feedback-guided retries. Doubling the budget to 16 turns / 120 s produced the exact same 11/48 private pass set because all 18 turn-limit tasks looped on repeated failing `test` calls. Switching to `--policy adaptive --k 2` (2048 total tokens, 16 total turns, 90 s total) raised selected private pass from **11/48 to 14/48** (+3 gains, 0 losses, exact two-sided sign-flip p = 0.25; coding 7→9/20, debugging 0→1/16, commands 4→4/12). Every remaining `turn_limit` failure (7/7) still ended in 5–8 consecutive identical `test` actions without modifying any file. [Budget and adaptive record](records/stage2-budget-v1.json)

| Arm (`sft-s37`, v2 dev, seed 37) | Policy | Public | Private | Budget exhausted | Wall seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Anchor (8 turns, 45 s) | `pass@1` | 13/48 | 11/48 | 5 | 960.9 |
| Extended budget (16 turns, 120 s) | `pass@1` | 13/48 | 11/48 | 0 | 1,096.5 |
| Adaptive retry (k=2, 16 turns, 90 s) | `adaptive` | 15/48 | 14/48 | 9 | 1,902.2 |

### Loop-guard + retry-temperature ablation and 288-task mixed SFT (v2 dev)

Follow-up runs tested (1) adding the redundant-`test` loop guard with `--retry-temperature 0.2` on `sft-s37`, and (2) training a fresh 288-step LoRA (`sft-mix-s37`, lr `1.5e-4`, seed 37) on the disjoint union of 240 `v2` + 48 `v1` verified traces. Both regressed: `sft-s37` with loop guard + `retry_temp=0.2` dropped from 14/48 to **12/48** (0 gains, 2 losses: `dev-first-match-04`, `dev-roman-labels-03`), and `sft-mix-s37` collapsed coding from 7/20 to **1/20** (`pass@1` **5/48**, `adaptive k=2` **6/48**) without improving commands (4/12). Greedy `sft-s37` `adaptive k=2` (**14/48**) remains the best dev arm. [Mix and guard record](records/stage2-mix-v1.json)

| Arm (48-task v2 dev, seed 37) | Policy | Public | Private | Coding | Debugging | Commands |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sft-s37` greedy adaptive (baseline) | `adaptive` (`k=2`, `t=0`) | 15/48 | 14/48 | 9/20 | 1/16 | 4/12 |
| `sft-s37` guard + `retry_temp=0.2` | `adaptive` (`k=2`, `t=0/0.2`) | 14/48 | 12/48 | 8/20 | 0/16 | 4/12 |
| `sft-mix-s37` (288 `v2+v1` refs) | `pass@1` (`t=0`) | 8/48 | 5/48 | 1/20 | 0/16 | 4/12 |
| `sft-mix-s37` (288 `v2+v1` refs) | `adaptive` (`k=2`, `t=0/0.2`) | 9/48 | 6/48 | 2/20 | 0/16 | 4/12 |

### Base-KL retention, low-LR mixed SFT, and v2 frontier RLOO (v2 dev)

Testing `base-kl-s37` under greedy `adaptive k=2` raised selected private dev pass to **16/48** (33.33%, **15/20 coding**, 1/16 debugging, 0/12 commands; +6/−4 vs `sft-s37` adaptive2). Adding `--base-kl-weight 0.1` and lowering LR to `5e-5` on the 288-task `v2+v1` mix (`sft-mix-basekl-lr5e5`) recovered the mixed-SFT collapse from 5/48 to **13/48 private / 18/48 public** on `pass@1` (10/20 coding, 3/12 commands) — the highest `pass@1` score so far. A 36-step `g=2` RLOO run on `v2 train` skipped 31/36 zero-variance groups (5 optimizer steps) and tied the 11/48 anchor (+0/−0). [Stage 2 next record](records/stage2-next-v1.json)

| Arm (48-task v2 dev, seed 37) | Policy | Public | Private | Coding | Debugging | Commands |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `base-kl-s37` greedy adaptive | `adaptive` (`k=2`, `t=0`) | 16/48 | **16/48** | 15/20 | 1/16 | 0/12 |
| `sft-mix-basekl-lr5e5` (288 refs) | `pass@1` (`t=0`) | **18/48** | **13/48** | 10/20 | 0/16 | 3/12 |
| `sft-mix-basekl-lr5e5` (288 refs) | `adaptive` (`k=2`, `t=0`) | **20/48** | 15/48 | 11/20 | 1/16 | 3/12 |
| `rl-v2-rloo-s37` (5/36 steps) | `pass@1` (`t=0`) | 12/48 | 11/48 | 7/20 | 0/16 | 4/12 |

### Stage 3 Strata Qwen4-35B-A3B Distillation (`records/stage3-strata-v1.json`)
- **Teacher**: `Qwen4-35B-A3B` via `strata` (`bin/strata`, trunk=40) collected **193/240 (80.4%)** private-verified on `v2 train` (1,381.6s) and **40/48 (83.3%)** on `v1 train` (232.6s) → **199** strictly schema-clean references (`v2=167, v1=32`).
- **Student (`sft-qwen4-basekl-lr5e5`, 199 steps, `base_kl=0.1`, `lr=5e-5`, seed 37, 585.1s, 3.02 GiB peak VRAM)**:
  - `pass@1` (`t=0`, 8t/45s): **18/48 pub / 17/48 priv (35.4%)** — `coding 11/20`, `commands 6/12`, `debugging 0/16` (**+4 priv** over prior `pass@1` best `13/48`).
  - `adaptive k=2` (`t=0`, 16t/90s): **20/48 pub / 19/48 priv (39.6%)** — `coding 13/20`, `commands 6/12`, `debugging 0/16` (**+3 priv** over prior overall best `16/48`).

### Stage 4 DAPO-RLOO + GRESO on Qwen4 SFT (`records/stage4-dapo-v1.json`)
- **Init**: `sft-qwen4-basekl-lr5e5` (`17/48` `pass@1`, `19/48` `adaptive k=2`, `debugging 0/16`).
- **Training (`dapo-rloo-qwen4-s37`, 48 steps, `g=4`, `t=0.8`, `lr=1e-5`, `--token-level-loss --clip-low 0.20 --clip-high 0.28 --dynamic-sampling --greso-streak 2`, seed 37)**: **48/48 optimizer steps** (`skipped_steps=0`), 759.3s, **2.87 GiB** peak VRAM.
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `pass@1` (8t/45s): **23/48 pub (47.9%) / 21/48 priv (43.8%)** — `coding 11/20`, `commands 6/12`, **`debugging 4/16`** (**+4 priv** over Stage 3 `pass@1`).
  - `adaptive k=2` (16t/90s): **26/48 pub (54.2%) / 23/48 priv (47.9%)** — `coding 12/20`, `commands 6/12`, **`debugging 5/16`** (**+4 priv** over Stage 3 `adaptive k=2`, **+109%** vs original `11/48` anchor).

### Stage 4b Scaled DAPO-RLOO + GRESO (`records/stage4b-dapo-v2.json`)
- **Init**: `dapo-rloo-qwen4-s37` (`21/48` `pass@1`, `23/48` `adaptive k=2`).
- **Training (`dapo-rloo-qwen4-s137-96`, `--task-offset 48`, 96 unseen steps, `g=4`, `t=0.8`, `lr=5e-6`, seed 137)**: **96/96 active steps** (`skipped_steps=0`), 1,464.5s, **2.99 GiB** peak VRAM.
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `pass@1` (8t/45s): **22/48 pub (45.8%) / 20/48 priv (41.7%)** — `coding 11/20`, `commands 5/12`, `debugging 4/16` (`-1` priv vs Stage 4).
  - `adaptive k=2` (16t/90s): **25/48 pub (52.1%) / 23/48 priv (47.9%)** — `coding 12/20`, `commands 6/12`, `debugging 5/16` (exact tie on private `23/48` — binary-reward RLVR plateaued; next lever is dense token-level teacher credit via Offline Qwen4 CAST).

### Stage 5 Offline Strata Qwen4-35B-A3B CAST vs Uniform Credit OPD (`records/stage5-cast-strata-v1.json`)
- **Init**: `dapo-rloo-qwen4-s37` (`21/48` `pass@1`, `23/48` `adaptive k=2`) on fixed 120-episode `v2 train` rollouts (`rollouts-train-120`).
- **Teacher Scoring (`strata-qwen4-scores`, offline local Strata `Qwen4-35B-A3B` Q4_K_M `trunk40`, 509.2s)**: 120/120 rollouts, **623/666** aligned actions, **33,215** student tokens / **32,501** scored teacher tokens (43 actions excluded by byte-alignment visible nonspecial token rule).
- **Training (`cast-train-lr1e5`, `lr=1e-5`, `anchor_coefficient=0`, 116 steps per arm, 694.8s)**:
  - `cast-dev` (`pass@1`, 8t/45s): **17/48 pub (35.4%) / 14/48 priv (29.2%)** — `coding 9/20`, `commands 3/12`, `debugging 2/16` (**-7 priv** vs Stage 4 init).
  - `uniform-dev` (`pass@1`, 8t/45s): **19/48 pub (39.6%) / 14/48 priv (29.2%)** — `coding 7/20`, `commands 6/12`, `debugging 1/16` (**-7 priv** vs Stage 4 init; exact tie on private with `cast-dev`, with `cast` ahead `+2 coding / +1 debugging` and behind `-3 commands`).
  - `cast-adaptive2` (`adaptive k=2`, 16t/90s): **25/48 pub (52.1%) / 17/48 priv (35.4%)** — `coding 9/20`, `commands 4/12`, `debugging 4/16` (**-6 priv** vs Stage 4 init; 8-task pub→priv generalization gap).
- **Takeaway**: Both unanchored (`anchor_coefficient=0`) offline OPD arms at `lr=1e-5` regressed `-7 priv` from the Stage 4 DAPO-RLOO policy (`21/48` → `14/48`), indicating `lr=1e-5` without KL anchoring or outcome-reward gating overwrote DAPO gains.

### Stage 5b KL-Anchored Low-LR Offline Strata Qwen4 CAST vs Uniform (`records/stage5b-cast-strata-lr2e6-kl01.json`)
- **Init / Scores**: Reused exact cached `strata-qwen4-scores` (`d5ef3c63...`, 120 rollouts, 623 aligned actions) on `dapo-rloo-qwen4-s37` with `lr=2e-6` and Schulman k3 init-KL `--anchor-coefficient 0.1` (`cast-train-lr2e6-kl01`, 116 steps per arm, 643.0s).
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `uniform-dev` (`pass@1`, 8t/45s): **23/48 pub (47.9%) / 21/48 priv (43.8%)** — `coding 11/20`, `commands 6/12`, `debugging 4/16` (**+7 priv** recovery over Stage 5 `14/48`; exact tie with Stage 4 `21/48`).
  - `cast-dev` (`pass@1`, 8t/45s): **21/48 pub (43.8%) / 19/48 priv (39.6%)** — `coding 11/20`, `commands 6/12`, `debugging 2/16` (**+5 priv** recovery over Stage 5 `14/48`; `-2` vs uniform/Stage 4, both in `debugging`).
  - `cast-adaptive2` (`adaptive k=2`, 16t/90s): **24/48 pub (50.0%) / 20/48 priv (41.7%)** — `coding 12/20`, `commands 6/12`, `debugging 2/16` (`+3` vs Stage 5 `17/48`, `-3` vs Stage 4 `23/48`).
- **Takeaway**: Lowering LR (`1e-5 → 2e-6`) + adding `anchor_kl=0.1` fully eliminated the Stage 5 collapse (`14/48 → 21/48`), but un-gated offline teacher OPD (both uniform and CAST) still does not improve over Stage 4 DAPO-RLOO (`21/48`), and CAST's chunk-weighted teacher credit selectively degrades DAPO-learned `debugging` (`4/16 → 2/16`).

### Stage 6 Debugging-Focused DAPO-RLOO + Loop Penalty (`records/stage6-debug-dapo-v1.json`)
- **Init**: `dapo-rloo-qwen4-s37` (`21/48` `pass@1`, `23/48` `adaptive k=2`).
- **Training (`debug-dapo-loop-s37`, `--domain debugging`, 64 steps, `g=4`, `t=0.8`, `lr=1e-5`, `--loop-penalty 0.25`, `--token-level-loss --clip-low 0.20 --clip-high 0.28 --dynamic-sampling --greso-streak 2`, seed 37)**: **64/64 optimizer steps** (`skipped_steps=0`), 565.2s training / 3,389.7s total, **2.91 GiB** peak VRAM.
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `pass@1` (8t/45s): **24/48 pub (50.0%) / 22/48 priv (45.8%)** — `coding 12/20` (+1), `commands 7/12` (+1), `debugging 3/16` (-1) (**+3/-2 = +1 net priv**, **new all-time `pass@1` high**).
  - `adaptive k=2` (16t/90s): **25/48 pub (52.1%) / 22/48 priv (45.8%)** — `coding 12/20`, `commands 7/12`, `debugging 3/16` (`+2/-3` vs Stage 4 `23/48`; loop penalty sharpened greedy `pass@1` to 22/48 while reducing attempt-2 exploration diversity).

### Stage 7a Pass-Only Reward-Gated CAST vs Uniform (`records/stage7a-passonly-cast.json`) — CAST Retired
- **Setup**: Filtered cached `strata-qwen4-scores` to the **48/120 passing rollouts** (`--reward-gate pass_only`), `lr=5e-6`, `--anchor-coefficient 0.1`, `--target-kl 0.05` (48 steps per arm, 240.8s).
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`, `pass@1`)**:
  - `uniform-dev`: **22/48 pub (45.8%) / 21/48 priv (43.8%)** — **`coding 13/20`** (+2 vs Stage 4), `commands 6/12`, `debugging 2/16` (`+3/-3` vs Stage 4 `21/48`).
  - `cast-dev`: **21/48 pub (43.8%) / 19/48 priv (39.6%)** — `coding 12/20`, `commands 5/12`, `debugging 2/16` (`+1/-3` vs Stage 4 `21/48`, `-2` behind uniform).
- **Decision**: Across 3/3 controlled ablations (Stages 5, 5b, 7a), CAST recorded 0 wins, 1 tie, and 2 losses (`-2`) against simpler uniform OPD. **CAST is formally retired** in favor of online DAPO-RLOO + capacity scaling (`r=64`) and simpler uniform/reward-gated objectives.

### Stage 7b LoRA Capacity Scaling `r=64, alpha=128` (`records/stage7b-lora-r64.json`)
- **Setup**: Scaled LoRA rank `r=16 → 64`, `alpha=32 → 128` on identical Stage 3 199 Qwen4-35B traces (`lr=5e-5`, `base_kl=0.1`, 552.8s, **3.79 GiB** peak VRAM), followed by 64 steps online DAPO-RLOO + GRESO + `loop_penalty=0.25` (3.76 GiB peak VRAM).
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `sft-r64-dev` (`pass@1`): **16/48 pub / 14/48 priv (29.2%)** — `coding 9/20`, `commands 4/12`, `debugging 1/16` (**-3 priv** vs Stage 3 `r=16` SFT `17/48`).
  - `dapo-r64-dev` (`pass@1`): **18/48 pub / 16/48 priv (33.3%)** — `coding 12/20`, `commands 4/12`, `debugging 0/16` (**-6 priv** vs Stage 6 `r=16` `22/48`).
  - `dapo-r64-adaptive2` (`adaptive k=2`): **20/48 pub / 17/48 priv (35.4%)** — `coding 12/20`, `commands 5/12`, `debugging 0/16` (**-6 priv** vs Stage 4 `r=16` `23/48`).
- **Takeaway**: 4× LoRA capacity (`r=64`) overfits on 199 SFT traces; data diversity and real failure-recovery volume—not adapter rank at 199 examples—is the binding bottleneck. Keep `r=16` until training corpus scales well past 1K verified traces.

### Stage 8 Unanchored Strict Pi Failure-Recovery SFT (`records/stage8-pi-strict.json`)
- **Init / Data**: Started from Stage 6 best (`22/48` `pass@1`) on 150 steps of strictly-verified local Pi repair traces (`1,163` exported from 375 sessions, 0 secrets, holdout excluded, `lr=1e-5`, `base_kl=0`, 715.9s, **5.14 GiB** peak VRAM).
- **Evaluations (`v2 dev`, 48 tasks, greedy `t=0`)**:
  - `pass@1`: **17/48 pub / 14/48 priv (29.2%)** — `coding 9/20`, `commands 4/12`, `debugging 1/16` (`+2/-10` vs Stage 6 `22/48`; gained previously unsolved `dev-delimiters-02`).
  - `adaptive k=2`: **22/48 pub / 19/48 priv (39.6%)** — `coding 10/20`, `commands 6/12`, `debugging 3/16` (`+3/-7` vs Stage 4 `23/48`, **+5** jump from `pass@1` showing strong retry recovery despite unanchored forgetting).
- **Takeaway**: Confirms the universal pattern across Stages 2, 5, and 8—unanchored off-policy SFT/OPD on top of an RL checkpoint forgets `7–8` tasks. External Pi traces must be mixed with replay/KL-anchoring rather than run unanchored.
