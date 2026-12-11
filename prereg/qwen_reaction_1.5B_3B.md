# Preregistration: Qwen2.5 reaction-world size ladder

This plan is written before any ladder fine-tuning or learning-rate pilot. It extends the completed 0.5B preregistration in `../pretrained2/PREREG.md` at repository commit `c0c0bef9c8835acbe710d8aa226f9139cee11d6c`. The accompanying run specification defines this experiment. Changes made after the plan is committed must be dated and recorded below; they do not retroactively change preregistered verdicts.

## Question and model revisions

Does the pattern measured at Qwen2.5-0.5B recur at 1.5B, 3B, and 7B in the same text-rendered reaction world? Use base models, not instruction-tuned models, and load the following exact revisions for weights and tokenizers:

| Model | Hugging Face ID | Revision |
| --- | --- | --- |
| 1.5B | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` |
| 3B | `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` |
| 7B | `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` |

The existing 0.5B results provide the fourth size; they are not recomputed for the primary ladder. Verify each model's configuration, tokenizer, and embedding-tie status before training. Qwen2.5's private pretraining data do not permit a pretraining-data leak check for this world. Check the 3B model's research licence before releasing its weights.

## World, data, and held-out items

Use the unchanged `../synthetic2/world2b.py` world2b v2, seed 0: four species with counts 0–9, eight base reactions, a five-step budget, and 120 composition concepts. The held-out class contains the 28 concepts touching species 0 and 1. `textworld2.py` is the 0.5B rendering: mixtures remain plain digits. Draw uniformly from training pairs, with the original 40% base and 60% comb pair mixture and a fresh corpus-process derivation for every document. Apply training loss to the definition and path trace only, not the query. Use the first 30 world2b test items of each of the gap, comb, and base types for evaluation.

Run the original tokenizer, round-trip and verifier self-test separately for every pinned tokenizer. Stop if any test fails; do not alter the representation to make a model pass. The tokenizer checks on the original archive preceded this preregistration; no ladder fine-tuning or pilot was run.

## Training and pilot selection

Train all transformer blocks and the final normalization with fp32 weights and fp32 AdamW optimizer state, bf16 autocast, gradient checkpointing, effective batch size 32 documents, gradient clipping at 1.0, AdamW betas 0.9 and 0.98, weight decay 0.1 on matrices and zero on vectors, and 20 warmup steps followed by a constant learning rate. Run 2,000 optimizer steps per seed, with seeds 0 and 1 for the data order and checkpoints at 50, 100, 200, 500, 1,000, and 2,000. Freeze tied input/output embeddings; for untied embeddings freeze both the input embedding and output projection. Assert the expected tie status rather than assuming it.

At 1.5B use learning rate `1e-4`. At 3B and 7B, before the core seed runs, train two 200-step pilots at `1e-4` and `3e-5` using seed 0 data and the same held-out base-plus-comb monitor. Select the rate with lower monitor loss at step 200. If `1e-4` spikes or is non-finite, select `3e-5`. Do not use gap results to choose a rate. Pilot checkpoints and metrics are separate from the core seeds.

Use 80 GB A100 GPUs: one GPU for 1.5B and 3B and two GPUs with full-shard FSDP for 7B training, with one GPU for evaluation. If the specified 7B fallback becomes necessary, fp32 weights plus 8-bit AdamW on one GPU is a dated deviation, not the default. Each seed is run and evaluated independently. Report per-seed results. The planned third seed is optional and does not alter the two-seed preregistered verdicts.

## Evaluation

For each size evaluate the base model at step 0 with the existing eight-document few-shot prompt and every fine-tuned checkpoint zero-shot. Use the existing evaluation defaults: 128 free samples per item, 64 forced samples per gap item, and the exact scan over 2,304 definition lines, along with the baseline's other forced-sampling and KL defaults. Because step 0 differs in prompt as well as model weights, all primary contrasts begin at step 50; step-0 comparisons are descriptive only.

Compute per-item quantities, average corresponding items over seeds 0 and 1, and apply a 10,000-resample paired item bootstrap with 95% percentile intervals. Calculate one-sided bootstrap p-values and apply Holm correction across the four primary tests separately at each size. These intervals represent item uncertainty and do not account for between-seed variance.

1. **P1:** gap any-new-definition surprisal in bits rises from step 50 to step 2,000. Support requires a positive lower confidence bound and Holm-adjusted p < 0.05.
2. **P2:** at step 2,000 the gap recognition share among direction-consistent new concepts exceeds its item-specific chance share. Support requires a positive lower confidence bound and Holm-adjusted p < 0.05.
3. **P3:** under top-p 0.95, gap reachability falls from step 50 to step 2,000. Support also requires comb reachability of at least 0.95 at every fine-tuned checkpoint after averaging over seeds, a positive lower confidence bound, and Holm-adjusted p < 0.05.
4. **P4:** at step 2,000 the class novelty tilt chosen on base-plus-comb items to retain at least 99% of their mass increases gap coverage at N = 1,024. Support requires a positive lower confidence bound, Holm-adjusted p < 0.05, and positive selected tilt for each seed.

Apply the falsifiers, untestable conditions, secondary analyses S1–S4, and pre-written interpretation rules in the 0.5B preregistration unchanged. In particular, non-support is not the same as falsification.

## Scaling analysis and budget

When all four sizes are complete, fit an item-level slope against log2(parameter count) for each of the P1 effect, P2 margin, P3 reachability drop, and P4 coverage gain. Report the mean slope and two-sided paired item-bootstrap 95% interval, without Holm correction, and plot per-size effects and intervals. Do not compute or report a four-size trend if a required rung is missing.

The original maximum total compute spend was $50; see the dated budget revision below. The first GPU run is a 20-step 1.5B smoke test and a three-item evaluation; record timing, parser behavior, peak memory, and a revised cost estimate before core runs. Finish sizes in ascending order and do not omit either core seed within a reported rung. If the full ladder is projected not to fit, report completed sizes as interim and publish an eligible interim model, within the cap. Do not revise an issued interim verdict later. Extra seeds are attempted only if the cap permits.

## Deviations

**2026-12-02, before the GPU smoke test or any fine-tuning.** The user replaced the earlier $50 cap with the available GPU credit balance, which was $54 at authorization. Use the available balance without requesting an overage; the staged-stop and interim-reporting rules remain unchanged.

**2026-12-02, before either learning-rate pilot.** For the pilot safety override, a monitor-loss spike means held-out base-plus-comb cross-entropy exceeding twice the smallest earlier monitor value, evaluated at steps 0, 100, and 200; non-finite loss or gradient norm also triggers the override. If the lower-rate pilot itself fails, stop rather than select a rate.

**2026-12-02, after the 3B pilots and before 3B core runs.** The fixed-monitor step-200 losses were 0.0640 nats/token at 3e-5 and 0.1373 nats/token at 1e-4, so the preregistered rule selects 3e-5. Scaling the completed 1.5B timings by the selected 3B pilot and three paired step-0 item timings gives an approximate remaining core cost of $23.54 (8.20 A100 GPU-hours), excluding load-time differences. This projection is uncertain and is not a spending guarantee. The timing probe evaluated one step-0 item of each type and the full step-0 evaluation resumes those items; the original evaluator resets its random stream on resume, so the remaining draws are not bit-identical to an uninterrupted run. Step 0 is descriptive and excluded from the primary tests. The post-cleanup workspace storage preflight passed with a 2 GiB safety reserve.

**2026-12-02, after the completed 1.5B rung and before 3B core runs.** The user authorized retaining each seed's final checkpoint while deleting intermediate checkpoints after their full evaluation and evidence records have been verified. This changes the original plan to retain every checkpoint until the paper is finished; deleted checkpoints cannot be re-evaluated directly. Record hashes before removal and retain the per-item evaluations and training logs.

**2026-12-02, after the 1.5B smoke test.** The 20-step training and three-item evaluation completed with parseable continuations for every item type. Extrapolating the mean training step time and one item per type to both 2,000-step seeds and 13 evaluations gives about 6.05 A100 GPU-hours, or $17.37 at $2.87 per hour, for the 1.5B rung. This is a rough lower estimate: it excludes model loading and checkpoint overhead, uses only three evaluation items, and does not represent the longer step-0 few-shot prompt. Timings for larger sizes remain unmeasured. The smoke log's `maxrss_gb` used a macOS unit conversion on Linux; the host-memory conversion was corrected before the core training runs. GPU peak-memory reporting was unaffected.
