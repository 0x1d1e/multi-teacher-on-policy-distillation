> 🧭 **Navigation:** [README](README.md) · [Visual Concepts](docs/CONCEPTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Protocol](protocol.md) · [Pilot Results](pilot-results.md) · [P-MOPD Results](pmopd-results.md)

# P-MOPD pilot

P-MOPD adds relational distillation and action-conditioned observation prediction to domain-routed on-policy distillation. The hypothesis is that these auxiliary targets improve the private pass rate of the saved student under the same inference caps. The original standard run remains archived at `runs/lfm3-mopd-v1`. The matched pilot has its own standard MOPD runs under `runs/pmopd-v1`. [Base protocol](protocol.md) · [Original MOPD manifest](runs/lfm3-mopd-v1/manifest.json)

## Stage 1 frontier calibration

On 2026-12-06, the frozen LFM3-1.7B base and existing SFT Q8_0 models each attempted all 240 v2 train tasks (12 families of 20, split evenly between coding and debugging). Each prompt supplied the task and starter module. Both arms generated three attempts per task with paired task-and-attempt seeds (root seed 37), temperature 0.45, a 512-new-token cap, and a grammar for one complete Python code fence. Complete valid replacements received private Docker grading. Incomplete or invalid responses counted as unsuccessful attempts. [Stage 1 result record](records/stage1-frontier-v2.json)

| Arm | Passing attempts (pass@1) | Tasks with any pass (pass@3) | Incomplete | Invalid format | Token cap hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 134/720 (18.61%) | 71/240 (29.58%) | 181 | 0 | 183 |
| SFT | 98/720 (13.61%) | 56/240 (23.33%) | 25 | 0 | 25 |

On matched tasks, SFT had 13 gains, 28 losses, and 199 ties for a −6.25 percentage-point pass@3 delta. Base passed the overall 20–70% calibration gate. `bounded-routes` and `paragraph-layouts` had zero base passes. Every incomplete response hit the token cap, as did two complete base responses.

All 240 starters failed public grading, and all 240 references passed public and private grading in the final combined runner. The suite recorded 333 tests passed, 1 skipped, and 184 subtests passed. Independent verification checked all 1,440 sample hashes and bindings and reproduced the aggregate counts. Archived holdout plan and report checksums and 80 preexisting fixture fingerprints matched.

The calibration describes these frozen train tasks, model snapshots, and inference budget only. The v2 dev catalog has 48 tasks across 12 families of four (20 coding, 16 debugging, 12 commands). A synthetic exact two-sided sign-flip check with six same-direction nonzero family effects returned p = 0.03125, demonstrating attainable resolution for the dev design. Dev power and efficacy remain unmeasured.

From the repository root, use the recorded source and pinned local assets. Run preflight with `--check`, then run the calibration or reopen completed evidence under the same frozen plan. [Calibration runner](scripts/pmopd_frontier.py)

```bash
.venv/bin/python -B -m scripts.pmopd_frontier --assets-root "$PWD" --run-dir "$PWD/runs/stage1-frontier-v2" --check
.venv/bin/python -B -m scripts.pmopd_frontier --assets-root "$PWD" --run-dir "$PWD/runs/stage1-frontier-v2"
```

## Results and status

As of 2026-12-06, all 14 train/dev pairs in the fixed seven-arm, two-seed comparison were complete. Each training run took 12 optimizer updates with zero skips. All seven seed-37 arms passed the same two private dev tasks. Across both seeds, none of the 15 planned private-pass contrasts reached statistical significance (all Holm-adjusted p = 1). Alignment and shuffled alignment passed exactly the same tasks at both seeds. JEPA gained one private pass over shuffled JEPA at seed 43 with no losses, a paired delta of +3.125 percentage points (95% family bootstrap interval 0 to +9.375, exact p = 1). Combined had a 0-point delta against both stock and compute. [Full paired matrix report](runs/pmopd-v1/report.json)

Train wall time includes rollouts, updates, and adapter save. Dev tokens count generated tokens. Dev task time sums episode and public verification time.

| Arm and training seed | Selected public | Selected private | Dev tokens | Dev task time | Train wall time | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Stock 37 | 5/16 | 2/16 | 3,194 | 199.38 s | 135.46 s | [Train](runs/pmopd-v1/mopd-s37/manifest.json) · [Dev](runs/pmopd-v1/mopd-s37-dev/manifest.json) |
| Compute 37 | 5/16 | 2/16 | 3,447 | 210.67 s | 160.43 s | [Train](runs/pmopd-v1/compute-s37/manifest.json) · [Dev](runs/pmopd-v1/compute-s37-dev/manifest.json) |
| Alignment 37 | 5/16 | 2/16 | 3,212 | 199.73 s | 149.99 s | [Train](runs/pmopd-v1/alignment-s37/manifest.json) · [Dev](runs/pmopd-v1/alignment-s37-dev/manifest.json) |
| JEPA 37 | 4/16 | 2/16 | 3,465 | 222.86 s | 153.56 s | [Train](runs/pmopd-v1/jepa-s37/manifest.json) · [Dev](runs/pmopd-v1/jepa-s37-dev/manifest.json) |
| Combined 37 | 5/16 | 2/16 | 3,142 | 190.22 s | 163.69 s | [Train](runs/pmopd-v1/combined-s37/manifest.json) · [Dev](runs/pmopd-v1/combined-s37-dev/manifest.json) |
| Shuffled alignment 37 | 4/16 | 2/16 | 3,571 | 218.10 s | 163.26 s | [Train](runs/pmopd-v1/shuffle-alignment-s37/manifest.json) · [Dev](runs/pmopd-v1/shuffle-alignment-s37-dev/manifest.json) |
| Shuffled JEPA 37 | 5/16 | 2/16 | 3,192 | 196.62 s | 159.16 s | [Train](runs/pmopd-v1/shuffle-jepa-s37/manifest.json) · [Dev](runs/pmopd-v1/shuffle-jepa-s37-dev/manifest.json) |
| Stock 43 | 4/16 | 2/16 | 3,670 | 238.81 s | 133.97 s | [Train](runs/pmopd-v1/mopd-s43/manifest.json) · [Dev](runs/pmopd-v1/mopd-s43-dev/manifest.json) |
| Compute 43 | 4/16 | 2/16 | 3,556 | 213.58 s | 153.20 s | [Train](runs/pmopd-v1/compute-s43/manifest.json) · [Dev](runs/pmopd-v1/compute-s43-dev/manifest.json) |
| Alignment 43 | 6/16 | 3/16 | 3,315 | 213.03 s | 156.14 s | [Train](runs/pmopd-v1/alignment-s43/manifest.json) · [Dev](runs/pmopd-v1/alignment-s43-dev/manifest.json) |
| JEPA 43 | 7/16 | 3/16 | 3,330 | 206.10 s | 167.67 s | [Train](runs/pmopd-v1/jepa-s43/manifest.json) · [Dev](runs/pmopd-v1/jepa-s43-dev/manifest.json) |
| Combined 43 | 5/16 | 2/16 | 3,558 | 214.82 s | 164.62 s | [Train](runs/pmopd-v1/combined-s43/manifest.json) · [Dev](runs/pmopd-v1/combined-s43-dev/manifest.json) |
| Shuffled alignment 43 | 6/16 | 3/16 | 3,442 | 207.31 s | 154.03 s | [Train](runs/pmopd-v1/shuffle-alignment-s43/manifest.json) · [Dev](runs/pmopd-v1/shuffle-alignment-s43-dev/manifest.json) |
| Shuffled JEPA 43 | 6/16 | 2/16 | 3,414 | 219.16 s | 157.82 s | [Train](runs/pmopd-v1/shuffle-jepa-s43/manifest.json) · [Dev](runs/pmopd-v1/shuffle-jepa-s43-dev/manifest.json) |

Across both seeds, each arm used 127 live KL teacher forwards and 127 KL student forwards on 2,629 sampled action tokens. All six auxiliary-path arms shared one frozen cache built with 528 teacher forwards. In dev traces with an observed failure, a later public test pass was visible in 4/26 stock, 5/26 combined, and 6/27 shuffled alignment traces. These are descriptive trace counts. The whole-device memory trace covering Q8 evaluation and matrix training peaked at 5,064 MiB. [Full matrix report](runs/pmopd-v1/report.json) · [Teacher cache](runs/pmopd-v1/teacher-cache.json) · [Matrix device samples](runs/pmopd-v1/matrix-device-use.csv)

The first combined report paired seed 37 with stock on all 16 dev tasks. The private-pass delta was 0 pp (family bootstrap 95% interval [0, 0], exact sign-flip and Holm p = 1). Both arms used 63 live KL teacher calls and 63 student calls on 1,286 sampled action tokens each. Combined used 144 cached alignment examples and 12 JEPA loss examples, eight targeting failed `exec` or `test` transitions. Among dev traces with an observed failure, 2/13 combined and 3/13 stock later showed a public test pass. [First combined report](runs/pmopd-v1/report-first-combined.json) · [Combined updates](runs/pmopd-v1/combined-s37/updates.jsonl)

The exact-protocol SFT dev evaluation passed 6/16 private and 9/16 public tasks. A later public test pass was visible in 6/13 traces with an observed failure. Stock-12 and combined-12 each passed 2/16 private tasks at both seeds. Each arm was 25 percentage points below SFT in the descriptive paired comparison (exact family sign-flip p = 1). The same single SFT evaluation was reused across seeds and arm comparisons. SFT submitted on 9/16 tasks, while the 12-update stock and combined runs submitted on 4–5/16 per seed. [Matched follow-up and retention report](runs/pmopd-v1/followups-and-retention.json) · [Matched SFT manifest](runs/pmopd-v1/sft-matched-dev/manifest.json) · [Matched SFT log](runs/pmopd-v1/sft-matched.log)

The historical SFT snapshot also passed 6/16 private dev tasks. Its task-ID comparison with either stock seed gave four losses and zero gains for stock. Those flips are descriptive across different evaluation settings because the snapshot used `recover_snapshot: true` and the pilot used `false`. The original historical SFT dev archive also used a different corpus SHA-256. [SFT snapshot manifest](runs/lfm3-sft-snapshot-dev-v1/manifest.json) · [SFT snapshot grades](runs/lfm3-sft-snapshot-dev-v1/results.jsonl) · [Historical SFT manifest](runs/lfm3-sft-dev-v1/manifest.json)

The completed follow-up compares five arms on the same dev tasks. Training totals sum seeds 37 and 43 and cover live routed KL teacher forwards and sampled action tokens only. The shared frozen cache cost 528 teacher forwards, 58,229 teacher input tokens, and 41.09 s before serialization. [Follow-up and retention report](runs/pmopd-v1/followups-and-retention.json) · [Follow-up log](runs/pmopd-v1/followups.log)

| Follow-up arm | Private (seed 37) | Private (seed 43) | Private (total) | Live KL teacher forwards | Sampled action tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock-12 | 2/16 | 2/16 | 4/32 | 127 | 2,629 |
| Combined-12 (0.05 per loss) | 2/16 | 2/16 | 4/32 | 127 | 2,629 |
| Stock-6 | 3/16 | 4/16 | 7/32 | 62 | 1,275 |
| Combined-6 (0.05 per loss) | 2/16 | 4/16 | 6/32 | 62 | 1,275 |
| Combined-low-12 (0.005 per loss) | 3/16 | 3/16 | 6/32 | 127 | 2,629 |

Combined-6 trailed stock-6 by 3.125 percentage points on the paired private endpoint (exploratory exact p = 1), with identical tracked training source hashes. Compared with historical stock-12, stock-6 gained 9.375 points and combined-6 gained 6.25 points. Those comparisons also changed the recorded versions of `agent.py`, `experiments.py`, `model.py`, `pmopd.py`, `sandbox.py`, and `training.py`, so the gains cannot be attributed to the shorter budget alone. [Paired contrasts and source differences](runs/pmopd-v1/followups-and-retention.json)

Combined-low-12 gained 6.25 percentage points over combined-12 at 0.05 per loss (95% family bootstrap interval [0, +12.5], exploratory exact p = 0.50). Both seeds had identical tracked training source hashes across the two arms. Maximum auxiliary-to-KL gradient norm ratios were 2.26× and 1.96× at seeds 37 and 43, respectively, down from 23.49× and 13.76× at 0.05. [Paired contrasts and gradient summaries](runs/pmopd-v1/followups-and-retention.json)

The original seed-37 MOPD run took 123.80 s for 12 updates and scored 3/8 public and 0/8 private on the older eight-task dev slice. [Original MOPD dev results](runs/lfm3-mopd-dev8-v1/results.jsonl)

Stock and combined seed-37 GGUF evaluations finished on both pinned suites. Deltas are in percentage points with 95% paired task bootstrap intervals. Exact two-sided McNemar tests for combined versus stock gave p = 0.7744 (7 gains, 5 losses) on HumanEval+ and p = 1 (3 gains, 2 losses) on LiveCodeBench v6. Holm p = 1 for both. [Paired public significance](runs/pmopd-v1/public-paired-significance.json) · [HumanEval+ Qwen4 reference](runs/pmopd-v1/public-mopd-s37/humaneval-plus/vs-qwen4-35b-a3b.json) · [LiveCodeBench v6 Qwen4 reference](runs/pmopd-v1/public-mopd-s37/livecodebench-v6/vs-qwen4-35b-a3b.json)

| Suite | Stock | Combined | SFT | Qwen4-35B-A3B | Combined − stock (95% interval) | Stock − SFT (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| HumanEval+ | 101/164 | 103/164 | 98/164 | 143/164 | +1.22 (−3.05 to +5.49) | [+1.83 (−1.83 to +5.49)](runs/pmopd-v1/public-mopd-s37/humaneval-plus/vs-lfm3-sft.json) |
| LiveCodeBench v6 | 9/175 | 10/175 | 11/175 | 59/175 | +0.57 (−1.71 to +2.86) | [−1.14 (−3.43 to +1.14)](runs/pmopd-v1/public-mopd-s37/livecodebench-v6/vs-lfm3-sft.json) |

Under the same greedy 768-token, 45 s caps, Qwen3.5-4B scored 126/164 on HumanEval+ and 47/175 on LiveCodeBench v6. Qwen3.5-9B scored 133/164 and 49/175, respectively. [HumanEval+ 4B](runs/pmopd-v1/public-mopd-s37/humaneval-plus/vs-qwen3.5-4b.json) · [HumanEval+ 9B](runs/pmopd-v1/public-mopd-s37/humaneval-plus/vs-qwen3.5-9b.json) · [LiveCodeBench v6 4B](runs/pmopd-v1/public-mopd-s37/livecodebench-v6/vs-qwen3.5-4b.json) · [LiveCodeBench v6 9B](runs/pmopd-v1/public-mopd-s37/livecodebench-v6/vs-qwen3.5-9b.json)

Within each seed, all seven saved LoRA adapters had the same 284 tensor keys, dtypes, and shapes. The stock and combined public runs used the same Q8_0 inference graph with merged LoRA weights and no auxiliary heads. HumanEval+ mean generated tokens were 239.76 for stock and 264.29 for combined. Total generation time was 140.64 s and 153.29 s, with sampled whole-device memory peaks of 3,423 MiB and 3,416 MiB, respectively. LiveCodeBench v6 peaked at 3,430 MiB for both. [Stock adapter, seed 37](runs/pmopd-v1/mopd-s37/adapter/adapter_model.safetensors) · [Stock adapter, seed 43](runs/pmopd-v1/mopd-s43/adapter/adapter_model.safetensors) · [Q8 conversion](scripts/pmopd_public.py) · [HumanEval+ stock](runs/pmopd-v1/public-mopd-s37/humaneval-plus/summary.json) · [HumanEval+ combined](runs/pmopd-v1/public-combined-s37/humaneval-plus/summary.json) · [LiveCodeBench v6 stock](runs/pmopd-v1/public-mopd-s37/livecodebench-v6/summary.json) · [LiveCodeBench v6 combined](runs/pmopd-v1/public-combined-s37/livecodebench-v6/summary.json)

The matched Harbor run recorded all 30 scheduled trials on six tasks from Terminal-Bench 2.1, DeepSWE GitHub, and SWE-bench Verified. All arms used greedy seed 37, 48 turns, 4,096 tokens, and 600 s per trial and request. The LFM3 arms and Qwen3.5-4B used Q8_0, Qwen4 used Q4_K_M, and chat templates differed by model family. [Harbor QA](runs/benchmarks/harbor-slice-eval-v1/20261205T181613255051Z/qa.json) · [Pinned Harbor plan](runs/benchmarks/harbor-slice-eval-v1/20261205T181613255051Z/plan.json) · [Harbor log](runs/pmopd-v1/harbor-matched.log)

| Harbor arm | Passes / valid trials | Incomplete | Peak sampled device memory |
| --- | ---: | ---: | ---: |
| Stock 37 | 0/5 | 1 | 3,546 MiB |
| Combined 37 | 0/5 | 1 | 3,552 MiB |
| LFM3 SFT | 0/4 | 2 | 3,552 MiB |
| Qwen3.5-4B | 1/5 | 1 | 6,448 MiB |
| Qwen4-35B-A3B | 2/6 | 0 | 15,383 MiB |

On tasks with valid grades for both arms, stock and combined each passed 0/4. Qwen4 passed 2/5 against stock and 1/5 against combined, on different sets of five tasks. These counts are conditional on valid grades in the six-task slice. Stock deleted the staged `pyknotid` checkout on `build-cython-ext` amid conflicting clone and offline instructions, and the handoff failed. The combined verifier produced no reward file for `portfolio-optimization`. [Harbor QA](runs/benchmarks/harbor-slice-eval-v1/20261205T181613255051Z/qa.json) · [Cython task instruction](runs/benchmarks/harbor-offline-isolated-v1/tasks/terminal-bench-2-1/build-cython-ext/instruction.md) · [Stock action trace](runs/benchmarks/harbor-slice-eval-v1/20261205T181613255051Z/jobs/stock-s37--build-cython-ext/build-cython-ext__BjGjP8R/agent/mopd-actions.jsonl) · [Portfolio verifier exception](runs/benchmarks/harbor-slice-eval-v1/20261205T181613255051Z/jobs/combined-s37--portfolio-optimization/portfolio-optimization__vm26qTZ/exception.txt) · [Matrix log](runs/pmopd-v1/matrix.log) · [Follow-up log](runs/pmopd-v1/followups.log)

The queued GPU extraction completed on retry after an `Invalid device argument` error. The BF16 cache covers 48 train tasks and took 41.09 s before serialization, with 9,749 MiB peak sampled whole-device memory. LFM3 processed 264 queries and 29,811 tokens in 11.6 s. Qwen3.5-4B processed 264 queries and 28,418 tokens in 28.1 s. Cache SHA-256 is `3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00`. [First attempt](runs/pmopd-v1/cache.log) · [Retry log](runs/pmopd-v1/cache-r2.log) · [GPU samples](runs/pmopd-v1/cache-device-use.csv) · [Teacher cache](runs/pmopd-v1/teacher-cache.json)

The first one-update GPU smoke failed its exact adapter-parity assertion. In the corrected seed-37 smoke, the original stock, stock repeat, compute, and combined runs matched on visible rollout and KL loss. Compute's auxiliary LoRA gradient norm was 0. Saved adapter tensors still differed, with L2 distances of 0.00479 from original stock to stock repeat, 0.00553 from stock repeat to compute, and 0.10184 from stock repeat to combined. One stock repeat shows run-to-run variation under these settings and gives a single observation of its magnitude. The smoke records one confirmed command and three eligible JEPA transitions each for compute and combined. [First smoke log](runs/pmopd-v1/smoke.log) · [Corrected GPU smoke](runs/pmopd-v1/smoke-r2.json)

The earlier leave-family-out probe on 48 train tasks from 12 families gave 34/48 correct domain labels with its lexical Jaccard nearest-neighbor method and 28/48 with mean teacher cosine similarity. Same-view teacher pair correlations ranged from 0.579 to 0.958. In four-candidate retrieval within the same family, source and AST top-1 were 25% for both teachers, matching random choice. Replay top-1 was 39.6% for LFM3 and 37.5% for Qwen3.5-4B. Linear residualization for family, domain, lexical overlap and length gap reduced specification correlation from 0.579 to 0.183. The original permutation pooled tasks across families, and the residualization accounts for the measured covariates only. [Representation probes](runs/pmopd-v1/representation-probes.json) · [Confound diagnostics](runs/pmopd-v1/representation-confounds.json)

A follow-up centered teacher similarities within each family and permuted Qwen3.5-4B variant labels within families. Specifications varied in 12/12 families (Pearson r = 0.412, Holm-adjusted p = 0.000120), and replay execution varied in 5/12 (r = 0.802, Holm-adjusted p = 0.00108). Verified source and AST were each exactly constant within every family, so variant retrieval from those views is unidentifiable. The permutation retains lexical and other within-family covariation. [Blocked permutation report](runs/pmopd-v1/representation-blocked-permutation.json)

A nested leave-family-out routing probe on those 48 training specifications tuned ridge settings within the training families of each fold. Semantic ridge and mixed lexical/semantic ridge each predicted 41/48 fixture-domain labels correctly, versus 22/48 for lexical ridge. With the new casefolded Unicode word-and-punctuation tokenizer, lexical 1-nearest-neighbor scored 31/48, while semantic 1-nearest-neighbor scored 28/48. The earlier 34/48 lexical score used a different tokenization method. These exploratory scores measure task-domain classification. Specialist utility remains unmeasured. [Nested routing report](runs/pmopd-v1/routing-nested-probe.json) · [Earlier routing probe](runs/pmopd-v1/representation-probes.json)

Across both combined seeds, the largest opposing component that projection would remove was 2.33% of the measured pre-clip auxiliary LoRA gradient norm. The maximum auxiliary-to-KL gradient norm ratio was 23.5×. Projection was evaluated offline on recorded gradients only. Training used the fixed weighted loss sum. [Gradient conflict report](runs/pmopd-v1/gradient-conflict-probe.json) · [Combined updates, seed 37](runs/pmopd-v1/combined-s37/updates.jsonl) · [Combined updates, seed 43](runs/pmopd-v1/combined-s43/updates.jsonl)

Across both seeds, the combined arm's mean training-target alignment correlation was 0.912 and its mean JEPA cosine was 0.151, versus 0.875 and −0.006 in the zero-weight compute arm. JEPA-only and shuffled JEPA averaged 0.163 and 0.223 on their assigned targets, respectively. Shuffled JEPA saw 2/24 failed target observations versus 16/24 for matched JEPA. Only 2/24 shuffled alternates matched both tool and outcome, so the fallback rule also changed the target failure mix. These are training-loop measurements. [Auxiliary target diagnostics](runs/pmopd-v1/auxiliary-target-diagnostics.json)

The Docker test fixture now merges its output streams to make the assertion deterministic. The corrected suite was reported at 238 passed and 1 skipped. A CPU rerun during the matrix recorded 237 passed, 1 skipped, and a Docker startup timeout in the public checker. Both the stream-order test and the public checker passed when rerun together. [Original stream-order failure](runs/pmopd-v1/pytest-reviewed.log) · [Corrected test fixture](tests/test_agent.py#L405)

## Design and decision rule

All arms start from the shared action-only SFT adapter on pinned LFM3-1.7B, with frozen coding, debugging, and commands specialists routing native full-vocabulary reverse KL. At training seeds 37 and 43, each arm gets 12 scheduled train rollouts, one per update, at temperature 0.2. Within each seed the schedule, starting adapter, teachers, and caps are shared. Reload every saved adapter on the same 16 held-out dev tasks from four families using evaluation seed 37, greedy `pass@1`, and no retries. Local rollout and dev caps are 768 generated tokens, 8 turns, and 45 seconds per task. [Pilot runner](scripts/pmopd-pilot.bash) · [Base protocol](protocol.md)

| Arm | Alignment weight | JEPA weight | Auxiliary targets |
| --- | ---: | ---: | --- |
| `mopd` | 0 | 0 | Stock reverse KL only |
| `compute` | 0 | 0 | Runs both auxiliary paths and their applicable backward passes at zero weight |
| `alignment` | 0.05 | 0 | Matching train-view relations |
| `jepa` | 0 | 0.05 | Observed tool outcomes |
| `combined` | 0.05 | 0.05 | Both matched targets |
| `shuffle-alignment` | 0.05 | 0 | Permuted task groups, with each group’s views kept together |
| `shuffle-jepa` | 0 | 0.05 | Distinct observations from the current rollout, prioritized by tool and outcome match. Falls back to prior observations from the same tool. |

Alignment matches calibrated off-diagonal cosine relations across train-task views, averaging the targets from the two frozen cache teachers. JEPA predicts a projected frozen-base embedding of the actual next tool observation from the causal prefix and sampled action. Prereview flagged command attribution in the earlier smoke. The repair opts cache arms into confirmed shell exit status for command observations and makes matched and shuffled JEPA both skip the loss when a distinct alternate is unavailable. The auxiliary projection and transport heads are training-only. Evaluation loads only the saved LoRA adapter. The zero-weight arm matches the planned auxiliary computation. Compare realized cache preparation, rollout and update time, tokens, queries, and transition coverage because live rollouts and eligible targets can differ. [Auxiliary objectives](mopd/pmopd.py) · [Training integration](mopd/experiments.py)

The endpoint is paired private pass of the selected candidate, with missing submissions counted as failures and infrastructure failures tracked separately. Compare with both MOPD controls and compare each single auxiliary arm with its corresponding shuffle. The combined arm’s comparisons with the single shuffled arms change two factors. Pair by task and training seed, average seed deltas within task, bootstrap whole fixture families for a 95% interval, and use a two-sided family-level sign-flip test with Holm adjustment over all 15 planned contrasts. Four dev families give the exact two-sided test a minimum p-value of 0.125. Use dev as a feasibility check and require a positive paired private-pass effect in an adequately powered locked evaluation for an improvement claim. Embedding agreement, prediction loss, and gradient geometry diagnose training. [Report implementation](mopd/pmopd_report.py) · [Locked evaluation protocol](protocol.md#freeze-before-gpu-comparisons)

All five frozen holdout evaluations passed the same 5/24 private tasks across six families. Combined and stock had zero gains and zero losses across 48 paired seed-task outcomes (seeds 37 and 43), for a 0-point delta and exact two-sided family sign-flip p = 1. The 95% percentile family bootstrap interval collapsed to [0, 0] because every observed paired delta was zero. That interval describes only the observed flips. Both descriptive comparisons against the single SFT run also gave a 0-point delta on the same tasks under the same inference caps. [Published holdout aggregate](runs/pmopd-v1/holdout/report.json) · [Sealed holdout plan](runs/pmopd-v1/holdout/plan.json)

The first combined seed-43 attempt recorded an added `recurrence.py` in its evaluator manifest. The source check rejected the attempt before issuing a receipt, and the attempt was preserved in private quarantine outside the published aggregate. After restoring the original source inventory, the runner reused the first three receipts, reran combined seed 43, then evaluated SFT. The plan SHA-256 stayed `057de9be6ccca7b48fb49983508cfbfc12e65534daaa77bc172a8f6f34595b9e`. Preflight with the original source inventory before `recurrence.py` was added back reported 5/5 completed evaluations. The runner binds the package source inventory, so later additions trigger a plan mismatch. [Holdout retry log](runs/pmopd-v1/holdout-retry1.log) · [Published holdout aggregate](runs/pmopd-v1/holdout/report.json) · [Frozen holdout runner](scripts/pmopd_holdout.py)

The finite program-equivalence probe evaluated 48 original/refactor/near-miss triples in both option orders, for 96 prompts each on the pinned LFM3 SFT, stock seed-37, and combined seed-37 Q8_0 models. All three arms returned 96/96 invalid labels and scored 0/48 triples under the strict rule requiring correct `A` or `B` answers in both orders. All 288 completions began with `We need` and filled the 32-token cap. Native rendering and the recorded prompt tokens both ended with `<think></think>` even with thinking disabled. The scores measure response format under the generation cap. Program-equivalence reasoning remains unmeasured. [Equivalence aggregate](runs/pmopd-equivalence-v1/report.json) · [Frozen equivalence plan](runs/pmopd-equivalence-v1/plan.json) · [Equivalence driver](scripts/pmopd_equivalence.py)

The published equivalence report matches the frozen plan, and rebuilding the corpus reproduced the prompts and labels exactly. CPU preflight exhaustively checked 31,932 inputs across the declared finite domains. The overlap screen of all 144 code variants against the pinned teacher cache found zero exact matches and zero seven-token shingle flags at Jaccard ≥0.30. The archived screen pins an earlier driver hash. A repeat using the current templates yielded the same counts. [Frozen equivalence plan](runs/pmopd-equivalence-v1/plan.json) · [Cache overlap audit](runs/pmopd-v1/equivalence-cache-overlap.json)

## Research basis

- PRH v5 motivates comparing representations through shared relations. Relational Knowledge Distillation provides the teacher–student precedent. Gröger et al. show that depth and width can inflate representational similarity and propose permutation-based null calibration. The pilot uses its own relation standardization and shuffled controls. [PRH v5](https://arxiv.org/abs/2405.07987v5) · [RKD](https://arxiv.org/abs/1904.05068) · [Calibration](https://proceedings.mlr.press/v306/groger26a.html)
- Balestriero and LeCun prove alignment up to rotation for population optima on a finite shared world with injective renderings, a shared positive-pair distribution, and minimizers unique up to rotation. Their reported 42× is sample efficiency to reach comparable alignment on the measured image–text corpus (21.6M versus 900M training samples). Coding performance was outside that comparison. [Platonic Representation Theorem and §4.2](https://arxiv.org/html/2610.39302v1)
- NExT uses execution traces for code reasoning, CWM trains on interpreter and Docker observations and actions, and V-JEPA 2 uses action-conditioned latent prediction for planning. Counterfactual work found weak action sensitivity even when interventions visibly changed outcomes. UWM-JEPA trains on simulator targets for independently sampled counterfactual actions from the same context. The pilot shuffles observed targets to probe the effect of observation pairing. [NExT](https://proceedings.mlr.press/v235/ni24a.html) · [CWM](https://arxiv.org/abs/2510.02387) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [Counterfactual action evaluation](https://arxiv.org/html/2610.02860) · [UWM-JEPA](https://arxiv.org/html/2605.25313#S4)
- Open-MOPD motivates checking realized domain token shares alongside matched task schedules. PerSyn labels the most useful teacher for synthetic responses by combining student learnability and response quality. This pilot's routing probe predicts fixture-domain labels only. [Open-MOPD](https://arxiv.org/html/2608.19098) · [PerSyn v2](https://arxiv.org/html/2510.10925v2)
- GradNorm tests dynamic balancing of loss gradient magnitudes. The follow-up uses 0.005 per auxiliary loss in the lower fixed-weight arm. Any follow-up evaluating PCGrad should compare it with tuned scalarization under a matched search and compute budget. [GradNorm](https://proceedings.mlr.press/v80/chen18a.html) · [PCGrad](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) · [Scalarization comparison](https://proceedings.neurips.cc/paper_files/paper/2022/file/580c4ec4738ff61d5862a122cdf139b6-Paper-Conference.pdf)
- Ding et al. test whether similarity measures track perturbations that change model behavior, motivating behavioral checks on the alignment diagnostic. EquiBench motivates the use of program equivalence judgments as a separate semantic transfer diagnostic. [Grounding Representation Similarity](https://arxiv.org/abs/2108.01661) · [EquiBench](https://arxiv.org/abs/2502.12466)

## Inputs and overlap audit

The fresh replay completed 48 real train reference verifications in 161.08 s. Cache preflight confirmed the current fixture-source hash and the archived reference pin. It found 48 examples each for specification, verified source, verified AST, and replay execution, plus 36 each for verified patches and AST roundtrips. AST roundtrips were derived from parsed source. [Reference manifest](runs/pmopd-v1/references/manifest.json) · [Reference rows](runs/pmopd-v1/references/references.jsonl) · [Cache builder](mopd/pmopd_cache.py)

The saved overlap audit used 127 unique eligible local training materials, including reference outputs from the earlier `reference-seed37-v2` archive. It found zero exact matches and zero flags at seven-token shingle Jaccard ≥0.30 against eligible local dev (39 materials) and test (48), 164 HumanEval+ prompts and their 164 canonical solutions, 175 LiveCodeBench v6 prompts, and six Harbor instructions. The audit also recorded zero train/dev and train/test family intersections. It excludes strings under 24 normalized tokens and covers visible material under the recorded input hashes. Paraphrase overlap and model pretraining exposure are unknown. Private grader contents were outside the audit. [Reference audit JSON](runs/pmopd-v1/contamination-audit.json)

A separate audit checked the pinned teacher cache directly. It found zero exact matches and zero shingle flags across visible local dev and test material, HumanEval+ prompts and canonical solutions, LiveCodeBench v6 prompts, and the six Harbor instructions. The cache contained 264 views, with 109 unique normalized views checked for exact overlap and 107 eligible for the seven-token Jaccard screen at 0.30. Exact matching covered all lengths. The shingle screen required at least 24 tokens. [Teacher-cache audit JSON](runs/pmopd-v1/cache-contamination-audit.json)

The local session check located Pi records pointing to already archived evidence. No matching records surfaced in the inspected Gemini Antigravity conversation index, Claude project logs and history, or OpenCode session database. Session contents were excluded from experiment data.

## Reproduce from the repository root

Use the pinned local checkpoint, adapters, dependencies, and sandbox from the setup. Run stages sequentially with the intended host CPU allocation `0–11`. [Setup and checkpoint pins](README.md#setup-and-pilot) · [Pilot runner](scripts/pmopd-pilot.bash)

```bash
set -euo pipefail
root=runs/pmopd-v1
revision=f382538cba9c99c6706a608e91c567c7b530b751
refs_sha=2ead2b2f5c9eefb88a2c8712d59eeedecd86da42bd61894dbc0cc0c4836c6011
cache_sha=3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00
py() { taskset -c 0-11 .venv/bin/python -B "$@"; }

# Optional fresh replay. The cache command uses the pinned archive below.
# py -m mopd.experiments references --run-dir "$root/references-repro" \
#   --split train --limit 48 --seed 37 --max-tokens 1024 --max-turns 8 --max-seconds 60

cache_args=(--references "$root/references" --references-sha256 "$refs_sha"
  --teacher "runs/models/snapshots/$revision"
  --teacher runs/qwen3.5-4b/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --limit 48 --extra-views)
py -m mopd.pmopd_cache "${cache_args[@]}" --validate-only
if [[ ! -e "$root/teacher-cache.json" ]]; then
  py -m mopd.pmopd_cache "${cache_args[@]}" --device cuda:0 --output "$root/teacher-cache.json"
  cache_sha=$(sha256sum < "$root/teacher-cache.json")
  cache_sha=${cache_sha%% *}
fi

taskset -c 0-11 bash scripts/pmopd-pilot.bash - --root "$root" --arm mopd
taskset -c 0-11 bash scripts/pmopd-pilot.bash "$root/teacher-cache.json" --cache-sha256 "$cache_sha" --root "$root" \
  --arm compute --arm alignment --arm jepa --arm combined --arm shuffle-alignment --arm shuffle-jepa \
  --seed 37 --seed 43
py -m mopd.pmopd_report "$root" --draws 10000 --random-seed 73043 > "$root/report.json"
```

The local runner validates existing completed stages and saves each adapter, training manifest and updates under `<arm>-s<seed>`, with selections, grades and costs under `<arm>-s<seed>-dev`. Add `--check` to validate the CLI, cache digest, and existing runs before training. Use fresh output directories for new transfer runs. The public driver merges the adapter in BF16 on CPU, converts to Q8_0, and uses the archived public prompts, judges and generation settings (one greedy sample, seed 37, 768 tokens, 45 s). This example pairs the combined seed-37 run with stock seed 37 once both adapters exist. The driver also pairs each output with archived SFT and three Qwen controls. Use `--check-inputs` in place of `--output-dir DIR` for a read-only preflight. [Public driver](scripts/pmopd_public.py)

```bash
stock_sha=$(sha256sum < "$root/mopd-s37/manifest.json")
stock_sha=${stock_sha%% *}
stock_public="$root/public-mopd-s37-repro"
combined_public="$root/public-combined-s37-repro"
py scripts/pmopd_public.py --train-dir "$root/mopd-s37" --train-sha256 "$stock_sha" \
  --suite all --output-dir "$stock_public"
py scripts/pmopd_public.py --train-dir "$root/combined-s37" --suite all \
  --baseline-output "$stock_public" --output-dir "$combined_public"
```

Public outputs contain `provenance.json`, `conversion.json`, `lfm3-onpolicy-q8.gguf`, and per-suite runs, samples, offline grades, cost summaries and pairings. Each public driver run converts its input adapter in a fresh output directory. For Harbor, reuse archived Q8_0 conversions by pointing `stock_public` and `combined_public` at their existing output directories. The Harbor harness checks the GGUFs against their supplied conversion digests. The two local arms and the three pinned archived comparators attempt the same six Harbor tasks under extended caps (48 turns, 4,096 tokens, 600 s per trial and per request, greedy seed 37). The harness uses the reviewed task and verifier manifests and writes `plan.json`, per-trial evidence and `qa.json` under `runs/benchmarks/harbor-slice-eval-v1/<timestamp>/`. Omit `--run` to check the selected arms. [Harbor harness](runs/harbor-slice-eval.py) · [Original qualification](runs/benchmarks/harbor-offline-slice-v1/manifest.json) · [Isolated qualification](runs/benchmarks/harbor-offline-isolated-v1/manifest.json)

```bash
stock_gguf="$stock_public/lfm3-onpolicy-q8.gguf"
combined_gguf="$combined_public/lfm3-onpolicy-q8.gguf"
q8_digest() { py -c 'import json, sys; print(json.load(open(sys.argv[1]))["gguf"]["sha256"])' "$1"; }
taskset -c 0-11 runs/harbor-venv/bin/python -B -m runs.harbor-slice-eval --run \
  --manifest-sha256 d88e76d7bfc4274f8f8d4cc7cb484460d1340201380f5b46c9b51352ba4f035f \
  --isolated-manifest-sha256 c09a6eb1fb72ef0ea209d56c338000f4e8b07e7dcd6e2f85f8c27479a7d73c6d \
  --local-arm "stock-s37=$stock_gguf@$(q8_digest "$stock_public/conversion.json")" \
  --local-arm "combined-s37=$combined_gguf@$(q8_digest "$combined_public/conversion.json")" \
  --archived-arm lfm3-sft --archived-arm qwen3.5-4b --archived-arm qwen4-35b-a3b
```

After Harbor, the follow-up runner uses the pinned existing cache for both seeds. It compares stock and combined at six updates with the original 0.05 auxiliary weights for combined, and runs combined at 0.005 per loss for 12 updates. `--check` performs a read-only preflight. [Follow-up runner](scripts/pmopd-followups.bash)

```bash
taskset -c 0-11 bash scripts/pmopd-followups.bash "$root/teacher-cache.json" \
  --cache-sha256 "$cache_sha" --root "$root"
```

Once the follow-up runs and exact-protocol SFT dev evaluation are complete, generate the paired report. [Follow-up report implementation](scripts/pmopd_followups_report.py)

```bash
.venv/bin/python -B -m scripts.pmopd_followups_report runs/pmopd-v1 --sft-dir runs/pmopd-v1/sft-matched-dev
```

The CPU diagnostics replay exactly to the archived JSON values. [Diagnostic CLI](scripts/pmopd_diagnostics.py) · [Routing JSON](runs/pmopd-v1/routing-nested-probe.json) · [Gradient JSON](runs/pmopd-v1/gradient-conflict-probe.json) · [Blocked permutation JSON](runs/pmopd-v1/representation-blocked-permutation.json) · [Auxiliary targets JSON](runs/pmopd-v1/auxiliary-target-diagnostics.json)

```bash
.venv/bin/python -B -m scripts.pmopd_diagnostics routing runs/pmopd-v1
.venv/bin/python -B -m scripts.pmopd_diagnostics gradient runs/pmopd-v1
.venv/bin/python -B -m scripts.pmopd_diagnostics block-permutation runs/pmopd-v1
.venv/bin/python -B -m scripts.pmopd_diagnostics auxiliary-targets runs/pmopd-v1
```

Run the frozen holdout and finite-equivalence stages sequentially. Use the package source inventory sealed in the holdout plan. `--check` preflights inputs and protocol. The invocations without `--check` run the evaluations. [Holdout runner](scripts/pmopd_holdout.py) · [Equivalence driver](scripts/pmopd_equivalence.py)

```bash
.venv/bin/python -B -m scripts.pmopd_holdout --check
.venv/bin/python -B -m scripts.pmopd_holdout

.venv/bin/python -B -m scripts.pmopd_equivalence --check
.venv/bin/python -B -m scripts.pmopd_equivalence
```
