"""Pre-registered tests P1-P4 for Qwen2.5 on the reaction world, the per-step summary, and the Table 1
numbers (paper Sec. 4, Table 1, App. B "Qwen2.5").

    python -m discovery_distance.qwen.analyze --prefix Q1.5B --runs Q1.5B_seed0 Q1.5B_seed1 [--results DIR]

Inputs: <results>/<run>_s<step>_items.csv from `qwen.evaluate` (step 0: <prefix>_s0_fs_items.csv, shared by
the seeds); default results directory runs/qwen_reaction/results. Outputs there: <prefix>_summary.csv (run x
step) and <prefix>_tests.json.

Tests (step 50 -> 2,000; per-question values averaged over seeds, then the 30 gap questions resampled, B =
10,000, one-sided bootstrap p, Holm over P1-P4):
  P1  proposal bits -log2 P(first line declares a new shortcut) rise;
  P2  recognition at 2,000 (solving share of the right-direction new-shortcut mass) exceeds its chance level;
  P3  reachability under top-p 0.95 falls, provided comb questions stay reachable (>= 0.95, seed-averaged,
      at every fine-tuned checkpoint);
  P4  the family tilt (first line drawn with new-shortcut lines up-weighted by 2^beta, beta* the largest beta
      on a 0.25 grid keeping >= 99% of comb+base success, chosen without gap labels) raises coverage at
      N = 1,024; beta* > 0 in every seed.
A test is supported iff its interval excludes 0 on the predicted side, Holm p < 0.05 and its side conditions
hold. Falsifiers and untestable conditions follow the pre-registration.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from ..common.stats import holm

BETAS = np.arange(0, 40.25, 0.25)
B = 10000
STEPS = [0, 50, 100, 200, 500, 1000, 2000]
PRIMARY = ["P1_new_bits_rise", "P2_share_dir_above_chance", "P3_gap_reach_topp0.95_falls", "P4_tilt_cov1024_gain"]


def tilt(d, eps=0.01, N=1024):
    """Family tilt in closed form: beta*, comb+base retention at beta*, and per-gap-question coverage at N
    without (T = 1) and with the tilt."""
    g, o = d[d.type == "gap"], d[d.type != "gap"]
    p_gap = np.nan_to_num(g.p_strat.to_numpy(float), nan=0.0)
    pn_g, pn_o = g.p_def_new.to_numpy(float), o.p_def_new.to_numpy(float)
    ret = np.array([np.mean(1 / (1 - pn_o + 2 ** b * pn_o)) for b in BETAS])
    pb = np.array([np.minimum(2 ** b * p_gap / (1 - pn_g + 2 ** b * pn_g), 1.0) for b in BETAS])
    bi = int(np.nonzero(ret >= 1 - eps)[0].max())
    return dict(beta_star=float(BETAS[bi]), retain=float(ret[bi]), cov_T1=1 - (1 - pb[0]) ** N,
                cov_tilt=1 - (1 - pb[bi]) ** N)


def item_frame(d, step, run):
    """Per-gap-question quantities of one checkpoint."""
    g = d[d.type == "gap"].reset_index(drop=True)
    out = pd.DataFrame(dict(run=run, step=step, item=g.s + "->" + g.t, new_bits=-g.log2_p_def_new,
                            solving_bits=-g.log2_p_def_solving, share_dir=g.share_dir, chance_dir=g.chance_dir,
                            share_all=g.share_all, chance_all=g.chance_all,
                            S_strat=np.where(g.S_strat.notna(), g.S_strat, g.S_strat_lb_if_zero),
                            strat_censored=g.S_strat.isna().to_numpy(), p_strat=g.p_strat.fillna(0.0)))
    for c in [c for c in g.columns if c.startswith("reach_")]:
        out[c] = g[c].astype(float)
    return out


def summary_row(d, it, tl, run, step) -> dict:
    g, c, b = (d[d.type == x] for x in ["gap", "comb", "base"])
    r = dict(run=run, step=step, n_gap=len(g), gap_new_bits=it.new_bits.mean(), gap_solving_bits=it.solving_bits.mean(),
             gap_S_strat=it.S_strat.mean(), gap_strat_censored=it.strat_censored.mean(),
             gap_p_def_any=g.p_def_any.mean(), gap_p_first_define=g.p_first_define.mean(),
             share_all=it.share_all.mean(), chance_all=it.chance_all.mean(),
             share_dir=it.share_dir.mean(), chance_dir=it.chance_dir.mean(),
             gap_unhinted_succ=int(g.succ.sum()), gap_pD_solving_def=g.p_D_given_solving_def.mean(),
             comb_succ=(c.succ / c.N).mean(), base_succ=(b.succ / b.N).mean(),
             comb_pD_pstar_def=c.p_D_given_pstar_def.mean(),
             comb_p_def_new=c.p_def_new.mean(), base_p_def_new=b.p_def_new.mean(),
             KL_gap=g.KL_star_bits.mean(), KL_comb=c.KL_star_bits.mean(), KL_base=b.KL_star_bits.mean(),
             beta_star=tl["beta_star"], tilt_retain=tl["retain"],
             cov1024_T1=float(np.mean(tl["cov_T1"])), cov1024_tilt=float(np.mean(tl["cov_tilt"])))
    for k in [k for k in g.columns if k.startswith("reach_")]:
        r[f"gap_{k}"] = g[k].astype(float).mean()
        if k in c:
            r[f"comb_{k}"] = c[k].astype(float).mean()
    return r


def boot_mean(v, rng):
    v = np.asarray(v, float)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_le0=float(np.mean(bs <= 0)), n=len(v))


def load_checkpoints(results, prefix, runs, steps):
    """{(run, step): item frame}, checking that every file holds the same 30 questions per type."""
    frames, ref = {}, None
    for run in runs:
        for st in steps:
            f = os.path.join(results, f"{prefix}_s0_fs_items.csv" if st == 0 else f"{run}_s{st}_items.csv")
            if not os.path.exists(f):
                raise FileNotFoundError(f"missing evaluation: {f}")
            d = pd.read_csv(f)
            keys = frozenset(map(tuple, d[["type", "s", "t"]].itertuples(index=False, name=None)))
            if len(d) != 90 or len(keys) != 90 or set(d.groupby("type").size()) != {30}:
                raise ValueError(f"expected 30 distinct gap, comb and base questions in {f}")
            if ref is not None and keys != ref:
                raise ValueError(f"questions differ across checkpoints or seeds: {f}")
            frames[(run, st)], ref = d, keys
    return frames


def analyze(frames, runs, first=50, last=2000):
    rng = np.random.default_rng(0)
    rows, items, tilts = [], [], []
    for (run, st), d in frames.items():
        it, tl = item_frame(d, st, run), tilt(d)
        items.append(it)
        tilts.append(pd.DataFrame(dict(run=run, step=st, item=it.item, dcov=tl["cov_tilt"] - tl["cov_T1"],
                                       beta_star=tl["beta_star"])))
        rows.append(summary_row(d, it, tl, run, st))
    S, per_item, T = pd.DataFrame(rows), pd.concat(items), pd.concat(tilts)

    def per(col, st):   # seed-averaged per question
        return per_item[per_item.step == st].groupby("item")[col].mean()

    tests = {"P1_new_bits_rise": boot_mean((per("new_bits", last) - per("new_bits", first)).dropna(), rng),
             "P2_share_dir_above_chance": boot_mean((per("share_dir", last) - per("chance_dir", last)).dropna(), rng),
             "P3_gap_reach_topp0.95_falls":
                 boot_mean((per("reach_topp0.95", first) - per("reach_topp0.95", last)).dropna(), rng)}
    cr = S[S.step > 0].groupby("step")["comb_reach_topp0.95"].mean()
    tests["P3_comb_reach_topp0.95_min_over_finetuned_steps"] = float(cr.min())
    tests["P3_comb_ok"] = bool(cr.min() >= 0.95)
    tests["P4_tilt_cov1024_gain"] = boot_mean(T[T.step == last].groupby("item").dcov.mean(), rng)
    tests["P4_beta_star_by_run"] = {r: float(v) for r, v in T[T.step == last].groupby("run").beta_star.first().items()}
    for k, p in zip(PRIMARY, holm([tests[k]["p_le0"] for k in PRIMARY])):
        tests[k]["p_holm"] = float(p)
        tests[k]["supported"] = bool(tests[k]["lo"] > 0 and p < 0.05)
    p1, p2, p3, p4 = (tests[k] for k in PRIMARY)
    tests["P2_untestable"] = bool(per("share_dir", last).isna().mean() > 1 / 3)
    tests["P3_gap_reach_at_first"] = float(per("reach_topp0.95", first).mean())
    tests["P3_untestable"] = tests["P3_gap_reach_at_first"] < 0.2
    min_beta = min(tests["P4_beta_star_by_run"].values())
    p2["supported"] = p2["supported"] and not tests["P2_untestable"]
    tests["P3_supported"] = bool(p3["supported"] and tests["P3_comb_ok"] and not tests["P3_untestable"])
    tests["P4_supported"] = bool(p4["supported"] and min_beta > 0)
    tests["P1_falsified"] = p1["hi"] < 0
    tests["P2_falsified"] = bool(not tests["P2_untestable"] and p2["hi"] < 0)
    tests["P3_falsified"] = bool(not tests["P3_untestable"] and (p3["hi"] < 0 or cr.loc[last] < 0.90))
    tests["P4_falsified"] = bool(min_beta == 0 or p4["hi"] <= 0)
    return S, tests


def table1(S, tests, first=50, last=2000) -> str:
    """The Table 1 column of one size: seed-averaged start -> end values and the tilt gain."""
    m = S.groupby("step").mean(numeric_only=True)
    f = lambda col, fmt: f"{m.loc[first, col]:{fmt}} -> {m.loc[last, col]:{fmt}}"
    return (f"proposal bits A {f('gap_new_bits', '.1f')} | recognition {f('share_dir', '.2f')} | "
            f"reachable top-p 0.95 {f('gap_reach_topp0.95', '.2f')} | tilt gain at {last} "
            f"{tests['P4_tilt_cov1024_gain']['mean']:+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", required=True, help="step-0 file prefix and output name, e.g. Q1.5B")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--results", default=None, help="default: runs/qwen_reaction/results")
    ap.add_argument("--steps", nargs="+", type=int, default=STEPS)
    args = ap.parse_args()
    results = args.results or run_dir("qwen_reaction", "results")
    S, tests = analyze(load_checkpoints(results, args.prefix, args.runs, args.steps), args.runs)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(S.round(3).to_string(index=False))
    S.to_csv(os.path.join(results, f"{args.prefix}_summary.csv"), index=False)
    print(json.dumps(tests, indent=1))
    with open(os.path.join(results, f"{args.prefix}_tests.json"), "w") as f:
        json.dump(tests, f, indent=1)
    print("Table 1:", table1(S, tests))


if __name__ == "__main__":
    main()
