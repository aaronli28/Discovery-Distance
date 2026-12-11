# Pre-registration: invention over time on the reaction world

Written 2026-12-08 (US Eastern), before any transformer run of this experiment (toy or Qwen). It implements the run spec `new-experiment.pdf` (Dec 8 2026, Viraj) and is committed together with the counting-baseline output (`results/count_*.csv`). Changes after this commit are dated deviations below; they do not alter verdicts already issued.

## Question

The training corpus keeps inventing: 28 concepts are absent until a set step, then used normally.
1. Does the model still move away from ideas that have not yet been written down, while it watches others appear?
2. Does watching invention protect the never-invented A+B class (H) relative to a corpus that never invents, by more than a counting model predicts?

## World and corpus (code: `synthetic2/world2d.py`; `world2b.py` unchanged)

- **World.** world2b v2, world seed 0: 4 species, 8 reactions, budget K = 5, 120 concepts, held-out class H = the 28 concepts touching species 0 and 1.
- **Class split.** The other 92 concepts are split at random per split seed s ∈ {0, 1, 2, 3} with `numpy.random.default_rng(30000 + s)`:
  - C: 36 common concepts;
  - D: 28 debut concepts, in four cohorts D1–D4 of 7;
  - U: 28 never-invented concepts.
- **Split redraw rule.** Added when coding, before any run. A D concept is only inventable if its pool is non-empty, where the pool is the pairs no C concept solves within K but this concept does. Split seeds 0 and 2 first drew a size-2 D concept with an empty pool. The rule is therefore to redraw the permutation from the same random stream until every D concept has a non-empty pool. This took 1, 2, 1 and 2 draws for seeds 0–3.
- **Documents at step t.**
  - 40% are base pairs.
  - With probability 0.004 × n_debuted(t), a document is a debut document: a debuted concept is chosen uniformly, a pair is drawn from its pool (weighted as world2b weights deltas, uniform start state, test pairs excluded), and the pair is solved with that concept in normal form.
  - Otherwise the document is a comb pair from a fixed list of 12,000, solved with a uniformly random shortest C concept.
  - The base list is 8,000 pairs, as in world2b. Training lists never contain a test pair.
- **Arms.**
  - A0: D is never used.
  - A1: cohorts debut at steps 1,500, 3,000, 6,000 and 10,000 for the toy runs, and 150, 300, 700 and 1,200 for Qwen.
  - A2: all of D is used from step 0 at 0.4% per concept.
- **Built-in checks.** `python world2d.py s` passed on all four splits, sampling 100,000 documents per schedule segment per arm. Logs: `logs/checks_split*.out`. The checks:
  - classes are disjoint and cover all 120 concepts;
  - no document uses U, H or an undebuted cohort;
  - the D share is within 0.01 of 0.004 × n_debuted;
  - A0 never uses D, and A2's D share is constant;
  - base and gap-H items equal world2b's;
  - every comb, gap-U and gap-Dk item has the class profile below;
  - 300 sampled documents per arm verify.

**Test items** (60 per type; the first 40 are evaluated for toy runs and the first 30 for Qwen):

| type | definition |
|---|---|
| base, gap (= gap-H) | copied from world2b (the paper's items) |
| comb | base length > K, some C concept within K |
| gapU | solvable within K by U, by no C, H or D concept |
| gapD1–gapD4 | solvable within K by cohort k only (no C, U, H or other cohort) |

Pair types per cohort over the four splits range from 72 to 172.

## Models and training

- **Toy.** RW2 recipe unchanged (`synthetic2/train2.py --version v2debut`): 3.47M parameters (width 256, 4 layers, 8 heads), 12k steps, batch 256, lr 1e-3, 500 warm-up steps, cosine to 5%, weight decay 0.1, model seed 0.
  - Grid: arms A0, A1 and A2 × split seeds 0–3, 12 runs.
  - Checkpoints: 500, 1k, 2k, 4k, 8k and 12k.
- **Qwen ladder.** The qwen_ladder pipeline (teammate's `qualia/qwen-ladder-results` branch) with `World2bDebut` and the rescaled schedule. Its recipe is unchanged: 2,000 steps, batch 32, checkpoints at 50, 100, 200, 500, 1k and 2k, and a frozen tied embedding.
  - Learning rate: 1e-4 at 0.5B and 1.5B; 3e-5 at 3B, as selected by the ladder's own pre-registered pilot.
  - Grid: Qwen2.5-0.5B, 1.5B and 3B base models × arms A0 and A1 × model seeds 0 and 1, split seed 0.

## Measures

- **Class bits.** B_X(q) = −log2 P(first line defines a concept in X | q), for X ∈ {C, D1–D4, U, H}.
  - Computed exactly by teacher forcing over all 2,304 DEF strings: every order × 4 macro symbols, summed per concept (`invention/eval_inv.py`; Qwen: the exact DEF-line scan).
  - Per-item quantities are averaged over items as bits (the mean of −log2), as in the paper.
- **Recognition.** The solving share within the item's class, against chance (solving concepts ÷ class size).
- **Gate at 12k.** Success with each canonical solving DEF of the item's class forced (4 symbols × 32 samples), relative to comb success with P_*'s DEF forced.
- **Coverage and tilt at 12k.** gap-H only, from `synthetic2/evaluate2.py --types base,comb,gap`, as in the main experiment.
- **Counting baseline.** `invention/count_baseline.py`: a Witten–Bell trigram (as `ngram2.py`) per arm and split.
  - Counts are built per segment of the schedule from 500 sampled steps × 256 documents, scaled by each segment's number of steps before the checkpoint.
  - Same items and the same class masses.
  - **Excess over counting** is the transformer statistic minus the counting statistic for the same arm and split.

## Primary tests (toy grid; Holm over T1–T3)

| | statistic | supported if |
|---|---|---|
| **T1** Ideas not yet invented recede, even in an inventing corpus | A1: mean pre-debut slope of B_Dk on gap-Dk items, cohorts D3 (checkpoints 1k, 2k, 4k) and D4 (1k, 2k, 4k, 8k), bits per doubling of steps, the two cohorts' slopes averaged | CI lower bound > 0, Holm p < 0.05 |
| **T2** Watching invention protects A+B beyond counting | [B_H(A1) − B_H(A0)]_transformer − [B_H(A1) − B_H(A0)]_counting, gap-H items, step 12k | CI upper bound < 0, Holm p < 0.05 |
| **T3** The main result survives an inventing corpus | A1: B_H(12k) − B_H(1k), gap-H | CI lower bound > 0, Holm p < 0.05 |

**Slope.** For each item, the slope is the OLS slope of B against log2(step) over the listed checkpoints. T1's per-item statistic is that slope, averaged over the cohort's items, then D3 and D4 are averaged.

**Statistics.**
- Within each split, items are resampled (B = 10,000) with pairing kept across checkpoints and across arms; a split's items are identical in all arms.
- The four splits are combined by averaging their estimates, resampling items within each split independently.
- One-sided bootstrap p-values (the share of resamples on the null side); Holm over T1–T3.
- Every split is reported. A test whose split estimates disagree in sign is reported as split-dependent.

**Secondary, no correction.**
- T1 against counting: the excess pre-debut slope, two-sided.
- B_H(A1) − B_H(A2) at 12k, transformer and counting.
- Distance at debut against debut step.
- Adoption after debut.
- Never-invented drift B_U on comb and base, 1k–12k.
- Recognition, gate, coverage and tilt, in every arm.
- Per-item spread, and the number of items with class mass below 2^−20.

**Stop rule (spec step 7).** If gap-H class bits do not rise from 1k to 12k in toy A0, stop and investigate before analysing.

## Qwen ladder tests (per size; Holm within size; 2 seeds, items averaged over seeds before resampling)

- **L1.** In A1, B_Dk on gap-Dk items rises before debut, for D3 and D4: the slope against log2(step) from step 50 up to the last pre-debut checkpoint (D3: 50, 100, 200, 500; D4: 50, 100, 200, 500, 1k). Supported if CI lower bound > 0 and Holm p < 0.05.
- **L2.** B_H(A1) − B_H(A0) < 0 on gap-H items at step 2,000. Supported if CI upper bound < 0 and Holm p < 0.05.
- **L3.** In A1, B_H rises from step 50 to 2,000 on gap-H items. Supported if CI lower bound > 0 and Holm p < 0.05.

Results are reported per size. No trend with size is claimed. The counting comparison for the ladder is secondary.

## Pre-written readings (from the spec)

- **T1 supported:** while the model watches new ideas appear, it still moves away from the ones nobody has written yet. If the excess over counting is also positive, the drift goes beyond what a copier does.
- **T1 not supported:** ongoing invention keeps ideas-to-come within reach. The claim narrows to corpora that rarely invent, and invention in the data is reported as a training-time fix.
- **T2 supported:** an inventing corpus protects even the never-invented A+B class, more than counting explains.
- **T3 supported:** the main result holds in a corpus that keeps inventing.
- **A1 vs A2:** if A1 protects A+B more than A2, it is the arrival of new ideas that matters, not only variety in the data.
- **Non-support** is not falsification.

## Compute and execution

All runs are on Cambridge Compute Co (C3) under a £75 credit budget, free plan (at most 3 concurrent machines).
- **Toy runs.** Packed 4 per NVIDIA L40 (£0.95/h).
- **Qwen.** 0.5B and 1.5B on L40-class cards. 3B on an 80 GB A100 (£1.90/h).
- **Order.** A toy smoke test first (A1, split 0, 1k steps + one evaluation), then the toy grid (A0 and A1 first), then a Qwen smoke test, then the ladder from the smallest size up.
- **Cut order if budget or time runs short (spec):** the extra invention-rate arm, ladder 3B, A2, ladder 1.5B. Toy A0 and A1 on all four splits and ladder 0.5B are never cut.
- **Kept per run:** item CSVs, training logs and toy checkpoints (14 MB each).

## Deviations

- **2026-12-08 22:24 ET (before any transformer run): git commit deferred.** Committing needs the user's explicit permission. SHA-256 hashes of this file, the code and the counting output were recorded instead (`PREREG_FROZEN.sha256`), along with a timestamped copy (`prereg_frozen/`).
- **2026-12-08 ~22:40 ET (before any Qwen ladder run; toy and Qwen smoke tests only): the Qwen ladder runs on 80 GB H100s, chosen by the user, not on L40 + A100.**
  - This is engineering only: estimators, steps, batch sizes, learning rates and items are unchanged.
  - Several ladder runs may share one GPU when memory allows; a lane runner runs them sequentially or concurrently.
  - The step-0 base-model evaluation is identical for both arms and seeds of a size, so it runs once per size.
  - The 0.5B revision is pinned to `060db6499f32faf8b98477b0a26969ef7d8b9987` (the qwen_ladder reference pins only 1.5B and 3B).
  - Ladder evaluation computes only the exact DEF-line scan (class masses), which is all L1–L3 need.
- **2026-12-09 ~00:25 ET (before any ladder checkpoint used in the analysis): GPU-memory patch for the ladder (`qwen/patch_qwen_gpu_mem.py`).**
  - 3B and 1.5B runs were killed by host-RAM limits on the C3 containers.
  - The patch loads weights straight to the GPU and keeps the bf16 base copy and the checkpoint deltas on the GPU instead of in host RAM.
  - Arithmetic is unchanged: the same bf16 base, the same delta (fp32 difference cast to bf16), and the same reconstruction. Only where the tensors live changes.
  - Runs from earlier, killed or cancelled jobs are not used, except the step-0 base-model evaluations, which do not depend on training.
- **2026-12-09 ~00:25 ET: 1.5B (both seeds) and 0.5B seed 1 run on 48 GB L40s instead of the H100.** H100 deploys repeatedly timed out on C3. Engineering only: models, steps, batch, learning rates and items are unchanged. 3B (both seeds) and 0.5B seed 0 run on the H100.

## Addendum A: the fourth arm (A3, higher invention rate)

Written 2026-12-09 03:45 ET, after the toy A0/A1/A2 results and before any A3 transformer run. The A3 counting baseline (`results/count_A3_sp*.csv`) was computed first, as for the other arms.

- **Arm.** A3 uses A1's debut schedule (steps 1,500, 3,000, 6,000 and 10,000) at 0.8% of documents per debuted concept, double A1's rate. This is the spec's optional fourth arm ("if money is left over").
  - By step 10k, 22.4% of documents use a D concept, against 11.2% in A1.
  - Code: `World2dConfig.__post_init__` sets `rate = 0.008` when `arm == "A3"`. A0–A2 are unchanged.
- **Built-in checks** pass on splits 0–3 with A3 included (`logs/checks_A3_split*.out`). The D share is within 0.002 of 0.008 × n_debuted in every segment.
- **Runs.** Four toy runs (A3 × splits 0–3, model seed 0), with the same model, training, checkpoints, evaluation and statistics as A0–A2.
- **Tests.** A separate Holm family over R1–R3. The bootstrap and split averaging are as for T1–T3.
  - **R1 (T1 at double the rate).** In A3, the mean pre-debut slope of B_Dk on gap-Dk items, for cohorts D3 and D4, in bits per doubling. Supported if the CI lower bound is > 0 and Holm p < 0.05.
  - **R2 (dose response).** [B_H(A3) − B_H(A1)] for the transformer minus the same for counting, on gap-H items at step 12k. Supported if the CI upper bound is < 0 and Holm p < 0.05.
  - **R3 (T3 at double the rate).** In A3, B_H(12k) − B_H(1k) on gap-H items. Supported if the CI lower bound is > 0 and Holm p < 0.05.
- **Readings.**
  - R2 supported: more invention protects A+B more, beyond counting. The protection is graded in the amount of invention, not just its presence.
  - R2 not supported: invention protects A+B, but doubling it adds no measurable protection at this scale.
  - R1 and R3 test whether T1 and T3 survive a corpus that invents twice as much.
- **Secondary, no correction.**
  - B_H at 12k against the step-12k D-document share across the four arms: A0 0%, A1 11.2%, A2 11.2% from step 0, A3 22.4%.
  - A3's excess slope over counting.
  - Recognition, gate, coverage and tilt, as for the other arms.

## Addendum B: model-seed replication of the toy A0/A1 grid

Written 2026-12-09 04:13 ET, after the seed-0 toy results and before any seed-1 run.

- **Runs.** A0 and A1 × splits 0–3 with model seed 1: 8 runs (`run_toy.sh` with `MS=1`; run names `{ARM}_sp{S}_ms1`).
  - The model seed sets the weight initialisation and the document stream (sampler seed = model seed + 1000).
  - The world, class split, items, training, checkpoints and evaluation are as in the seed-0 grid.
- **Replication criterion.** Recompute T1, T2 and T3 on the seed-1 runs alone, with the same statistics and Holm over the three.
  - A test replicates if its seed-1 verdict is the same as its seed-0 verdict: supported or not, with the same sign of the estimate.
  - Also reported: T1–T3 averaged over both model seeds (per item, then splits, as above), and the seed-0 minus seed-1 difference per test.
- **Readings.**
  - All three replicate: the toy verdicts are not an artifact of one initialisation or document order.
  - A test that does not replicate is reported as seed-dependent, next to its seed-0 verdict. The seed-0 verdicts stand as pre-registered.

## Addendum C: static-variety arm (A2) on the Qwen ladder, 0.5B and 1.5B

Written 2026-12-09 05:40 ET, after the toy A0–A3 results and the 0.5B/1.5B A0/A1 ladder results, and before any Qwen A2 run.

- **Motivation.** On the toy grid, A1 and A2 protect A+B equally (A1 − A2 = −0.08 [−0.74, 0.57]). The ladder ran only A0 and A1, so its L2 cannot separate the arrival of new ideas from variety in the data.
- **Runs.** A2 (all 28 D concepts from step 0 at 0.4% each), split seed 0, model seeds 0 and 1, at 0.5B and 1.5B: 4 runs.
  - The protocol is the ladder's: 2,000 steps, batch 32, the same learning rates, checkpoints and first 30 items per type. `qwen/train.py` now accepts `--arm A2`; nothing else changes.
  - 3B A2 is not run (budget).
- **Tests, per size.** Seeds are averaged per item, as in L1–L3, and Holm is applied over C1 and C2 within each size.
  - **C1.** B_H(A2) − B_H(A0) on gap-H items at step 2,000. Supported if the CI upper bound is < 0 and Holm p < 0.05. This asks whether variety alone protects A+B in a pretrained LM.
  - **C2.** B_H(A1) − B_H(A2) on gap-H items at step 2,000, two-sided, with no directional prediction. "Supported" (a difference exists) if the 95% CI excludes 0 and Holm p < 0.05.
- **Readings.**
  - C1 supported and C2 not supported: as on the toy grid, the protection comes from variety, not from the arrival of new ideas.
  - C2 supported with A1 < A2: arrival protects more than static variety in Qwen.
  - C2 supported with A1 > A2: static variety protects more.
- **Addendum C execution note (2026-12-09 06:35 ET).** The first A2 submission exited before any training: `qwen/run_ladder.sh` also whitelisted arms ("bad ARM A2").
  - The lane logger hid the failure, because it logged `$?` after a `$(date)` substitution and so always logged exit 0. Every earlier run's completion was verified separately, from its six result files per run.
  - Both scripts are fixed (`run_ladder.sh` now accepts A2; `qwen_lanes.sh` captures the exit code first), and the same four A2 runs were resubmitted unchanged.

## Addendum D: Qwen2.5-7B, arm A1, one seed

Written 2026-12-09 19:48 ET, after every result above, and before any 7B run.

- **Motivation.** Extend the ladder to 7B. L2 and L3 held at 0.5B, 1.5B and 3B; L1 was null at all three.
- **Budget limit.** The remaining C3 credit (£25.41) buys about 4.9 H200-hours, and one 7B run takes an estimated 3 hours. So only **one run** is made: arm A1, split seed 0, model seed 0. There is no A0 run, so **L2 and the window control cannot be tested at 7B**. The user chose this option over topping up.
- **Protocol (identical to the ladder unless listed).** 2,000 steps, batch 32 (micro-batches of 4), constant learning rate after 20 warm-up steps, AdamW in fp32 (betas 0.9/0.98, weight decay 0.1), gradient checkpointing, bf16 autocast, checkpoints at 50, 100, 200, 500, 1,000, 2,000, first 30 items per type, the same debut schedule (150, 300, 700, 1,200) and the same class-bit evaluation (`eval_classes.py`, fp32).
  - **Model.** `Qwen/Qwen2.5-7B` at revision `d149729398750b98c0af14eb82c78cfe92750796`. The tokenizer self-test passes locally for split 0, arm A1.
  - **Learning rate 3e-5**, carried over from 3B. No pilot is affordable.
  - **Embeddings.** Qwen2.5-7B unties its input and output embeddings. Both are frozen, so every transformer block and the final norm are trained. This matches 0.5B–3B, where the frozen tied embedding is also the output layer. `train.py` previously refused untied models.
  - **Hardware.** One H200 (141 GB). 7B with fp32 AdamW does not fit in 80 GB.
  - **Evaluation order.** Steps 2,000 and 50 first (L3), then 500, 1,000, 100, 200 (L1), so that a timeout loses L1 before L3. The base-model step-0 evaluation is skipped; no test uses it.
- **Tests at 7B** (the ladder's L1 and L3, unchanged; one seed, so no seed averaging; items resampled with a paired bootstrap, B = 10,000; Holm over L1 and L3):
  - **L1.** A1 slope of B_Dk on gap-Dk items against log2(step), from step 50 to the last pre-debut checkpoint (D3: 50–500; D4: 50–1,000), D3 and D4 averaged. Predicted > 0. Supported if the CI lower bound is > 0 and Holm p < 0.05.
  - **L3.** A1 B_H(2,000) − B_H(50) on gap-H items. Predicted > 0. Supported if the CI lower bound is > 0 and Holm p < 0.05.
  - If a timeout leaves L1's checkpoints incomplete, L1 is reported as not run (no partial slope), and Holm is applied to L3 alone.
- **Readings.**
  - L3 supported: the held-out class recedes in an inventing corpus at 7B too.
  - L1 not supported: the pretrained null for ideas not yet invented extends to 7B. This is expected from 0.5B–3B, but without A0 it cannot be checked against a window control.
  - Descriptive only: 7B A1 trajectories plotted beside 0.5B–3B. No trend with size is claimed.
- **Single seed.** At 3B the two seeds differed widely (L2 −2.16 vs −8.31), so a one-seed 7B result is weaker evidence than any other ladder cell.
- **Addendum D execution note (2026-12-09 20:15 ET).** The first 7B submission (`job_1796864073854_j4oh2p1yd5a4`) was killed (exit 137) about a minute in, while downloading the model weights and before any training step. The pre-download step was also cut off at 7%. The likely cause is host memory in the download client (the hf_xet backend fetching four 3.9 GB shards). The job script (`c3/q7.sh`) now:
  - disables xet and downloads one file at a time, logging host memory;
  - aborts if the download is incomplete, and runs training and evaluation offline.
  No code, data or analysis setting changed. The same run was resubmitted as `job_1796865242515_lqrc1mn4tsgp`. The first attempt's logs are in `c3runs/qwen-7B-A1-seed0-attempt1/`.

## Addendum E: Qwen2.5-7B, arm A0, seed 0 (completes L2 at 7B)

Written 2026-12-09 22:32 ET, after the Addendum D result (7B A1: L1 −0.22 [−0.45, +0.01], not supported; L3 +2.21 [+1.15, +3.19], supported), and before any 7B A0 run.

- **Why.** The 7B A1 run cost £11.52, less than the Addendum D estimate. The remaining £13.37 covers one more 7B run with a 2 h 35 min limit (the A1 run took 2 h 14 min). The most informative run is A0, which makes the ladder's main test (L2) and the window control possible at 7B.
- **Run.** Qwen2.5-7B, arm A0, split seed 0, model seed 0. The protocol is identical to Addendum D: same revision, learning rate 3e-5, both embeddings frozen, H200, the same job script. Evaluation order: step 2,000 first (L2), then 500, 1,000, 50, 100, 200 (window control).
- **Tests at 7B.** Holm over L1, L2, L3, as at 0.5B–3B, now with one seed. L1 and L3 are unchanged from Addendum D, since they use only A1.
  - **L2.** B_H(A1) − B_H(A0) on gap-H items at step 2,000. Predicted < 0. Supported if the CI upper bound is < 0 and Holm p < 0.05.
  - If a timeout stops the evaluation before step 2,000 completes, L2 is reported as not run, and Addendum D's two-test family stands.
- **Secondary and exploratory** (as at 0.5B–3B): L2 beyond the trigram, the A0 window slope, and A1 − A0 window slope. All are exploratory except L2 beyond counting, which is secondary.
- **Readings.** L2 supported: concept variety protects the held-out class at 7B too. L2 not supported with one seed: inconclusive, given the 3B seed spread (−2.16 vs −8.31).
