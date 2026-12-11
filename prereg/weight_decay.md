# Pre-registration: does the proposal horizon saturate under AdamW weight decay? (Prop 14(e))

Written 2026-11-25 ~07:30, before any data beyond step 12k of RW2c_wd0.1 and before any data of RW2c_wd0 or RW2c_wd0.03.
Already seen: RW2c_wd0.1 at 0.5k–12k, with any-new bits 6.08 / 7.24 / 9.81 / 11.62 / 11.26 / 13.01. These are excluded from the test window.

## Runs
Same world and model seed as RW2 (3.47M params, AdamW, lr 1e-3, constant after a 500-step warmup):
- RW2c_wd0.1: wd 0.1, to 48k;
- RW2c_wd0: wd 0, to 24k;
- RW2c_wd0.03: wd 0.03, to 24k.

Weight decay applies only to parameters with dim ≥ 2. Biases and LayerNorm parameters are undecayed, so Prop 14(e)(iv) need not apply to these networks (see `notes/theorems.md`). This is a test of whether it does.

## Measure
`wd_eval.py`: any-new bits = mean over the 40 gap queries of −log2 P(first line is a new-class DEF), teacher-forced, at every saved checkpoint.

## Primary statistic
The **late slope**: the OLS slope of per-item any-new bits on log2(step) over each run's test window, averaged over items. The 95% CI comes from an item bootstrap (B = 4000), resampling items and refitting.
- RW2c_wd0.1 window: 12k, 16k, 24k, 32k, 40k, 48k.
- RW2c_wd0 and RW2c_wd0.03 window: 8k, 12k, 16k, 24k.

## Predictions (Prop 14(e), isolated-offset model)
- **H1.** Slope(wd 0) > slope(wd 0.1). Item-paired bootstrap of the difference over the common window 12k–24k; CI above 0.
- **H2.** RW2c_wd0.1 plateaus: the late-slope CI includes 0 and its upper bound is < 0.75 bits/doubling.
- **H3.** RW2c_wd0 keeps rising: its late-slope lower CI bound is > 0.75 bits/doubling.
- **H4 (ordering).** The late slopes are ordered wd 0 > wd 0.03 > wd 0.1 (point estimates; reported descriptively).

## Interpretation, fixed in advance
- **H1, H2 and H3 all hold:** weight decay bounds the horizon in these networks, so "recede without bound" holds only for unregularised training.
- **Both wd 0.1 and wd 0 keep rising (H2 fails, H3 holds):** the undecayed parameters carry the offset, and (e)(iv) does not apply to these networks. The horizon is unbounded in practice.
- **Both plateau (H3 fails):** the recession in these networks is bounded over this window regardless of weight decay, and the paper must not claim unbounded recession for trained transformers.

## Results (added 2026-11-25 16:45; `wd_analyze.py`, per-item files `results/wd_items_*.csv`)

| run | window | mean any-new bits across the window | late slope, bits/doubling [95% CI] |
|---|---|---|---|
| RW2c_wd0.1 | 12k–48k | 13.01, 12.23, 13.53, 12.65, 12.79, 12.88 | +0.04 [−0.40, +0.52] |
| RW2c_wd0 | 8k–24k | 12.85, 13.52, 14.83, 16.39 | +2.29 [+1.30, +3.41] |
| RW2c_wd0.03 | 8k–24k | 12.61, 15.28, 14.36, 15.48 | +1.55 [+0.75, +2.42] |

- **H1** slope(wd 0) − slope(wd 0.1) over 12k–24k: +2.22 [+1.01, +3.55]. **Supported.** (The final run of `wd_analyze.py`; the CI moved slightly from [+1.02, +3.60] because the bootstrap's random stream is shared across runs and wd 0.03 is now resampled first.)
- **H2** wd 0.1 plateaus. **Supported.**
- **H3** wd 0 keeps rising. **Supported.**
- **H4** ordering wd 0 > wd 0.03 > wd 0.1 (+2.29 > +1.55 > +0.04). **Holds.**

**Interpretation, as fixed in advance:** weight decay bounds the horizon in these networks, so "recede without bound" holds only for unregularised training. This confirms Prop 14(e)'s *shape*, not its level formula: the isolated-offset levels do not apply to networks whose biases and LayerNorm parameters are undecayed.

## Secondary analysis (NOT pre-registered; added 2026-11-26 after the round-6 review)

Within-filter recognition, over the same windows and per-item files (chance 0.24):

| run | window | within-filter recognition | any-new bits | Spearman ρ(per-item recognition erosion, per-item Δ any-new) [95% CI] |
|---|---|---|---|---|
| RW2c_wd0.1 | 12k → 48k | 0.67 → 0.68 | 13.01 → 12.88 | −0.08 [−0.36, +0.21] |
| RW2c_wd0 | 8k → 24k | 0.66 → 0.57 | 12.85 → 16.39 | +0.21 [−0.15, +0.53] |
| RW2c_wd0.03 | 8k → 24k | 0.65 → 0.53 | 12.61 → 15.48 | +0.06 [−0.27, +0.42] |

**Reading.**
- Where suppression saturates (wd 0.1), recognition is flat. Where suppression keeps growing (wd 0 and wd 0.03), recognition erodes slowly but stays above twice chance by 24k.
- The per-item association is not significant. The coupling shows at the run level only, which is consistent with, but not evidence for, Prop 14's "what sharing buys" drift.
- "Recognition survives" therefore holds over the paper's training horizon and under weight decay. Under unbounded suppression it erodes slowly.
- Caveat: one seed per arm.
