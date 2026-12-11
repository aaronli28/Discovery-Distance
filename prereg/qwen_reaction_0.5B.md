# Pre-registration: pretrained-LM arm of the reaction world (Qwen2.5-0.5B, text world2b)

Written 2026-11-25, **before any fine-tuning result exists** (only a ≤ 5-step CPU smoke test and a 3-item
smoke evaluation have been run; their numbers are not used below). Changes after data must be logged as deviations
at the end of this file.

## Design

- **World.** world2b (v2, world_seed 0; `experiments/synthetic2/world2b.py`), imported unchanged: 4 species,
  counts 0..9, 8 base reactions, budget K = 5, 120 compositions (DEF lines of 2–3 reactions), held-out class =
  the 28 compositions touching species 0 and 1 (never composed by P_*). Rendered as text by `textworld2.py`
  (round trip and verification checked on 5000 P_* traces, every test item, every solving trace and all 2304
  DEF lines). The DEF line is the delimited first line `Define alpha as: stir, shake, grind.`
- **Model / training.** Qwen2.5-0.5B base. `train.py`: AdamW (lr 1e-4 constant after 20 warm-up steps,
  wd 0.1, betas 0.9/0.98), batch 32 documents (P_* traces of train pairs, fresh derivation each draw), loss on
  the trace only, 2000 steps (64k documents). All transformer blocks trained in fp32; the tied embedding is
  frozen (memory; see train.py). Seeds 0 and 1 (`QRW0`, `QRW1`; seed = data order). Checkpoints at
  50, 100, 200, 500, 1000, 2000; step 0 = base model.
- **Evaluation.** `evaluate.py`, first 30 test items of each type (gap / comb / base), identical for all runs.
  Fine-tuned checkpoints are queried zero-shot. **Step 0 uses an 8-document few-shot prompt** (3 base + 5 comb
  corpus documents; all DEFs in it are known compositions). This is a confound: step 0 differs from the
  fine-tuned checkpoints in conditioning context as well as weights, so **every primary contrast below starts
  at step 50**, not at step 0; step-0 contrasts are secondary/descriptive.
- **Quantities** (per item; see evaluate.py): any-new DEF bits = −log2 P(first line is a DEF of a new-class
  composition | gap query), exact by teacher forcing over all 2304 DEF lines; recognition share_dir = solving
  share of the new-class DEF mass that falls on direction-consistent compositions, chance_dir = |solving| /
  |direction-consistent new| (≈ 0.24 on world2b's gap items); reachability under top-p 0.95 = some solving DEF
  line keeps every token in the nucleus; novelty tilt = `novelty_tilt.py` closed form (first line drawn from
  the model tilted by 2^β on new-class DEF lines; gap p_β = 2^β p_strat / Z, comb/base retention ≥ 1/Z), with
  β* = the largest β (grid step 0.25) whose mean comb+base retention is ≥ 0.99, chosen without gap labels;
  coverage at N = 1024 = 1 − (1 − p_β)^1024 per gap item.
- **Statistics.** Per-item quantities are averaged over the two seeds, then the 30 gap items are resampled
  (item bootstrap, B = 10 000, paired across checkpoints, 95% percentile CI). One-sided bootstrap p-values,
  Holm-adjusted over the four primary tests. A prediction is **supported** iff its CI lower bound is > 0 and
  its Holm-adjusted p < 0.05 (plus the stated side conditions). Implemented in `analyze.py`
  (`results/QRW_tests.json`).

## Predictions

| | prediction | test (analyze.py key) | supported iff |
|---|---|---|---|
| **P1** | Any-new DEF bits on gap queries **rise** with fine-tuning (the pretrained prior's mass on absent compositions recedes). | mean over gap items of new_bits(2000) − new_bits(50) (`P1_new_bits_rise`) | CI lower > 0, Holm p < 0.05 |
| **P2** | Recognition survives: at step 2000 the within-direction-filter solving share stays **above its chance level** (~0.24). | mean of share_dir − chance_dir at step 2000 (`P2_share_dir_above_chance`) | CI lower > 0, Holm p < 0.05 |
| **P3** | Under top-p 0.95, the share of **reachable** gap items **falls** from step 50 to 2000, while comb items' own DEF lines stay reachable (≥ 0.95 at every fine-tuned checkpoint, seed-averaged). | reach(50) − reach(2000), item indicators (`P3_gap_reach_topp0.95_falls`); comb min (`P3_comb_reach_topp0.95_min_over_finetuned_steps`) | CI lower > 0, Holm p < 0.05, and comb ≥ 0.95 |
| **P4** | At step 2000, novelty tilt with β* chosen on comb+base (≥ 99% retention) **raises gap coverage at N = 1024** over plain T = 1 sampling. | per-item cov_tilt − cov_T1 at 2000 (`P4_tilt_cov1024_gain`) | CI lower > 0, Holm p < 0.05, β* > 0 for both seeds |

Secondary (descriptive, not Holm-counted): P1 per seed; P1 from step 0 (few-shot) to 2000; per-item Spearman
of new_bits with log step over fine-tuned checkpoints; solving bits; gap distance by the stratified identity
(S_strat; censored items reported at their 95% bound); comb/base success and P(D | P_*'s DEF); the other
decoders (top-p 0.9/0.99, min-p 0.02/0.05/0.1); recognition share_all vs chance_all ≈ 0.04.

## Falsifiers

- **P1 falsified** if new_bits(2000) − new_bits(50) has a CI entirely **below** 0 (fine-tuning *raises* the mass on
  absent compositions). A CI straddling 0 is "not supported", not a falsification.
- **P2 falsified** if share_dir − chance_dir at 2000 has a CI entirely below 0 (selection among
  direction-consistent new compositions worse than chance), or if new-class DEF mass is so small that share_dir is
  undefined on > 1/3 of items (reported as "untestable").
- **P3 falsified** if reach(2000) − reach(50) has a CI entirely **above** 0 (gap items become *more* reachable),
  or if comb reachability under top-p 0.95 falls below 0.90 at step 2000 (the decoder then cuts imitation moves
  too, and the wall is not specific to discovery). If reach(50) < 0.2 (nothing to lose), P3 is reported as
  untestable rather than supported or falsified.
- **P4 falsified** if β* = 0 at step 2000 for either seed (no tilt keeps 99% of comb+base success), or if the
  coverage gain CI is entirely ≤ 0. Note: the closed form cannot lower gap coverage (2^β ≥ Z), so P4's real risk is
  a null gain (p_strat = 0 on all items, i.e. execution fails after a forced solving DEF, or β* too small).

## Threats to validity (stated in advance)

1. **Multi-token proposals.** A DEF line is 8 (two reactions) or 10 (three) tokens; the proposal's identity is
   carried by the 2–3 reaction tokens and the "," vs ".\n" length decision, the rest are deterministic after
   fine-tuning. "P(DEF)" is the product over all tokens; truncation reachability requires *every* token to
   survive. A few-shot base model may spread mass over format tokens too (step-0 confound).
2. **Canonical tokenisation.** DEF mass is computed over the canonical tokenisation of the 2304 DEF texts.
   Text that parses to the same DEF via a non-canonical tokenisation (or with extra spaces) is counted by the
   verifier but not by P(DEF), so the stratified identity is a lower bound on P(D | q). Expected negligible after
   fine-tuning; at step 0 the share of samples whose first line starts with "Define" but is off-grammar is
   reported (st_malformed).
3. **Precision mismatch.** P(DEF) and reachability are computed with the fp32 model; P(D | q, DEF) is estimated
   with a bf16 copy (speed), as in experiments/pretrained. Checkpoints are bf16 deltas over bf16 base weights.
4. **Frozen embedding.** The tied embedding/unembedding is frozen (memory). The model can still move every
   hidden state, but the output geometry of the reaction-name tokens is fixed at its pretrained value; this could
   slow or limit the collapse of new-class DEF mass relative to full fine-tuning (bias against P1/P3).
5. **Lexical priors.** Reaction names are neutral verbs without antonym pairs, digits encode counts. A pretrained
   model may still have priors over digit strings (e.g. arithmetic on "3072") that the from-scratch models lack.
6. **Two seeds only**, and seeds differ only in data order (the initial weights are shared). Item bootstrap
   ignores between-seed variance; per-seed results are reported.

## Deviations

**2026-11-25 (before any fine-tuned result exists; the only real-data output was one step-0 gap item, now
archived in `logs/smoke/aborted_run1/` and not used).** The first launch measured 466 s for one step-0 gap item on
MPS (~9 h per checkpoint, > 100 h in total), so evaluation cost was cut. Pre-registered quantities, tests and
decision rules are unchanged; only estimators and sample sizes change:

1. **DEF scan computed on the token trie** (`lm2.scan_trie`): every distinct prefix of the 2304 DEF lines is
   forwarded once (~2.6k tokens instead of ~21k). Outputs are identical up to float rounding (checked against the
   old `scan` on CPU: see `logs/profile/`). Any-new / solving / per-concept DEF mass, recognition shares and
   reachability are unchanged quantities. DEF masses, shares and S_strat are now also stored in log2 space
   (no underflow at late checkpoints); analyze.py uses the log2 columns.
2. **Stratified gap distance.** Same identity, P(D|q) = W · P(D | q, first line solving) with W = Σ_x P(x|q) over
   all solving lines (all orders × symbols, exact). The conditional is now estimated from N_strat = 64 forced
   samples whose DEF line is drawn from the model's own distribution over solving lines (x ∼ P(x|q)/W), instead
   of 32 samples on each of the ~24 solving lines. Both estimators are unbiased for the same quantity; the new one
   needs no assumption that orders or symbols are exchangeable (they are not, under the model: P_* writes only the
   canonical order). Censored items (0/64 successes) are reported at W · (1 − 0.05^{1/64}). The secondary
   "P(D | canonical solving DEF)" now uses symbol 0 only (16 samples per solving concept).
3. **Comb P(D | P_*'s DEF)**: 16 forced samples with lines drawn as P_* draws them (uniform concept among P_*'s
   minimal ones × uniform symbol, canonical order), instead of 8 per (concept, symbol). Same estimand.
4. **Unhinted samples N = 128** (was 256); **MC KL over 16 P_* traces** (was 32; KL is descriptive only).
5. Items per type stay at 30 (no change).

## Deviation 2026-11-26 01:25 (engineering only)
- `lm2.seq_log2p` logit budget per batch lowered from 2^30 to 2^28 bytes after an MPS OOM at the 8 GB cap during the step-0 KL computation (item 17). This changes batching only; the results are unchanged.

## Addendum: secondary analyses and pre-written readings (added 2026-11-26 02:25 EST, before any fine-tuned checkpoint exists)

At the time of writing, `ckpt/` is empty, QRW0 has not started training, and only the step-0 few-shot evaluation is partly done (`results/QRW_s0_fs_items.jsonl`). These analyses are **secondary**: they are outside the Holm family of P1–P4 and are reported with 95% item-bootstrap CIs and no multiplicity correction.

- **S1. Label-free tilt.** P4 uses the class tilt, which needs the held-out class's identity. S1 repeats P4 with the tilt set to every DEF line whose composition never occurs in the training corpus: new-class lines plus non-concept lines (`p_def_new + p_def_zero`). β\* is chosen by the same rule (≥ 99% comb+base retention). Report the coverage gain at N = 1024 and 16384 at step 2000.
  - Non-canonical orderings of known compositions are not separable in the stored fields, so this is a concept-level, conservative version of the absent tilt used in the synthetic arm.
- **S2. Gate.** At steps 500 and 1000, the ratio of mean P(D | forced solving new-class DEF) on gap items to mean P(D | P_*'s DEF) on comb items. "Pass" means ≥ 0.5, as in the synthetic worlds.
- **S3. Coverage peak.** For each seed, the step at which mean gap coverage at N = 1024 and at 16384 peaks over {50, 100, 200, 500, 1000, 2000}. Prediction: the peak is not at 2000.
- **S4. Need detection.** At step 2000, mean `p_def_new` on gap queries divided by its mean on comb+base queries. Prediction: > 1. Report it with the bootstrap CI of its log.
- **Interim rule.** If only seed QRW0 is complete when results are first reported, report seed 0 alone, labelled interim, with the same tests. Seed 1 is added when it finishes, and the interim verdicts may not be revised in the meantime.

### Pre-written readings (to be used verbatim in tone)
- **P1–P4 hold, the P4 gain is ≥ 0.2 at N = 1024, S1 also helps, and S2 passes:** the from-scratch findings (proposal suppression, preserved recognition, truncation wall, tilt rescue) transfer to a pretrained 0.5B model fine-tuned on the snapshot.
- **P1–P3 hold, but P4 holds only for the class tilt or with a gain < 0.2:** suppression and recognition transfer. The label-free remedy does not transfer at useful size, and the paper says the remedy is shown only in from-scratch models.
- **P2 at chance or untestable:** the recognition claim is scoped to models trained from scratch.
- **P4 null because S2 fails** (the model cannot execute new definitions): the pretrained model has the graph world's exploitation gap. The tilt cannot help, and the paper reports this as a limit of the remedy, not of the measurement.
- **P1 not supported** (CI includes 0): the abstract says "trained from scratch" for the suppression claim.
- **P1 falsified** (any-new bits fall with fine-tuning): fine-tuning a pretrained prior does not suppress proposal. This contradicts the thesis for pretrained models and must be stated in the abstract.

## Deviation 2026-11-26 03:05 (engineering only)
- Training of QRW0 hit the 8 GB MPS cap on its first optimiser step with micro-batch 4. Both seeds now train with `--micro 2` (16 micro-batches of 2; the effective batch stays 32, as `train.py` documents). Optimisation is unchanged; training is slower. No fine-tuned results existed.

## Deviation 2026-11-26 06:55 (engineering only)
- QRW0 training with micro 2 reached step 50 (17.5 s/step while sharing the GPU), then hit the 0.45 (8 GB) MPS cap again. Training now runs at watermark 0.6 (about 10.6 GB). Evaluation keeps 0.45. QRW0 restarts from step 0, since no resume file had been written. The step-50 checkpoint from the crashed attempt is discarded, unevaluated. No fine-tuned results had been examined.
- Expected timing: seed QRW0 completes today. Per the interim rule above, QRW0 is reported first, and QRW1 follows when it finishes.

## Deviation 2026-11-26 11:55 (engineering only)
- The step-50 evaluation of QRW0 hit the 0.45 (8 GB) MPS cap in the DEF-scan edge statistics at 09:47. Evaluation now also uses watermark 0.6 (about 10.6 GB); no other large GPU job runs concurrently. Completed items are kept (item-level resume); estimators are unchanged.

## Extension 2026-11-26 ~21:55 (not pre-registered)
- An extra seed QRW2 (`run_seed2.sh`) was launched after the two-seed pre-registered analysis was complete. It is reported separately as a robustness addition and does not change any pre-registered verdict.
- 2026-11-27 ~03:20: two more extension seeds, QRW3 and QRW4 (`run_seedN.sh`, `supervise_more.sh`). Same status as QRW2: not pre-registered, reported separately, and outside Q1–Q4. They estimate the seed-to-seed spread of the rescue size.
