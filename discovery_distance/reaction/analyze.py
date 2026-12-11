"""The reaction-world numbers of Section 4 and Appendix B, from the per-question measurements.

    python -m discovery_distance.reaction.analyze

Reads runs/reaction/results/<run>[_s<step>]_items.csv (evaluate.py), counting_*_items.csv (counting.py),
truncation_<run>.csv and temperature_<run>.csv (decoding.py) where present, and writes summary.json and
decomposition.csv. Gap distance uses the exact stratified estimate, with the one-sided 95% bound when no
forced sample succeeds. Eq. (1) is split per question as

    S_M = A (propose any never-used shortcut) + B (it moves the right species the right way, given A)
        + C (it solves the question, given B) + E (execute, given a solving shortcut),

and recognition is the solving share of the right-direction mass against the chance |solving| / |right direction|.
Intervals are paired item-bootstrap 95% intervals (4,000 resamples).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from ..common.paths import items_path, run_dir
from ..common.stats import bootstrap_mean, coverage

STEPS = [500, 1000, 2000, 4000, 8000, 12000]
MAIN_RUNS = ["RW2", "RW2r1", "RW2s2", "RW2r2"]
ROBUSTNESS_RUNS = ["RW2t", "RW2tr1", "RW2S", "RW2Sr1", "RW2L", "RW2Lr1", "RW2ls"]
STREAM = {"RW2": "w0m0", "RW2r1": "w1m1", "RW2s2": "w0m2", "RW2r2": "w2m2"}   # counted training streams
COUNTERS = ["WB2", "WB3", "WB4", "WB5", "WB6", "WBinf", "PPMC"]
N_BOOT = 4000


def terms(items: pd.DataFrame) -> pd.DataFrame:
    """Per gap question: distance, the four terms of Eq. (1), invention bits and their chance levels."""
    g = items[items.type == "gap"].reset_index(drop=True)
    p_strat = np.where(g.p_strat > 0, g.p_strat, np.nan)
    return pd.DataFrame(dict(
        S=np.where(np.isfinite(g.S_strat), g.S_strat, g.S_strat_lb_if_zero),
        A=-np.log2(g.p_def_new), B=-np.log2(g.p_def_right_dir / g.p_def_new),
        C=-np.log2(g.p_def_solving / g.p_def_right_dir), E=-np.log2(p_strat / g.p_def_solving),
        invention=-np.log2(g.p_def_solving), right_dir_share=g.p_def_right_dir / g.p_def_new,
        recognition=g.p_def_solving / g.p_def_right_dir, chance=g.n_solving / g.n_right_dir,
        B_chance=-np.log2(g.n_right_dir / g.n_new), C_chance=-np.log2(g.n_solving / g.n_right_dir),
        p_strat=g.p_strat.fillna(0)))


def load_run(run):
    """step -> (all items, gap-question terms), for steps whose measurements exist."""
    out = {}
    for s in STEPS:
        f = items_path("reaction", run, s)
        if os.path.exists(f):
            d = pd.read_csv(f)
            out[s] = (d, terms(d))
    return out


def comb_distance(items):
    c = items[items.type == "comb"]
    return float((-np.log2((c.succ / c.N).clip(lower=0.5 / c.N))).mean())


def run_summary(run, D) -> dict:
    rng = np.random.default_rng(0)
    a, b = 1000, 12000
    Ta, Tb = D[a][1], D[b][1]
    m, lo, hi = bootstrap_mean(Tb.S - Ta.S, N_BOOT, rng)
    out = dict(gap_S_1k=Ta.S.mean(), gap_S_12k=Tb.S.mean(), dS_1k_12k=[m, lo, hi],
               questions_rising=f"{int((Tb.S > Ta.S).sum())}/{len(Ta)}",
               comb_S_12k=comb_distance(D[b][0]),
               invention_rate_per_doubling=float(((Tb.invention - Ta.invention) / np.log2(b / a)).mean()))
    for k in "ABCE":
        out[f"{k}_1k"], out[f"{k}_12k"] = float(np.nanmean(Ta[k])), float(np.nanmean(Tb[k]))
    out["B_chance"], out["C_chance"] = float(Ta.B_chance.mean()), float(Ta.C_chance.mean())
    for s, label in ((500, "500"), (12000, "12k")):
        T = D[s][1]
        out[f"right_dir_share_{label}"] = float(T.right_dir_share.mean())
        out[f"recognition_{label}"] = float(T.recognition.mean())
        out[f"recognition_chance_{label}"] = float(T.chance.mean())
        out[f"coverage16384_{label}"] = coverage(T.p_strat, 16384)
    return out


def counter_summary(run, D) -> dict:
    f = os.path.join(run_dir("reaction", "results"), f"counting_{STREAM[run]}_items.csv")
    if not os.path.exists(f):
        return {}
    c = pd.read_csv(f)
    c = c[c.item < len(D[1000][1])]
    inv = c.groupby(["model", "step"]).inv.mean().unstack()
    rate = (inv[12000] - inv[1000]) / np.log2(12)
    gap_to_ppmc = inv.loc["PPMC"] - pd.Series({s: D[s][1].invention.mean() for s in STEPS})
    return dict(counter_rate_per_doubling=rate.round(2).to_dict(),
                closer_than_PPMC_bits_12k=float(gap_to_ppmc[12000]),
                closer_than_PPMC_bits_range=[float(gap_to_ppmc.min()), float(gap_to_ppmc.max())])


def decoding_summary(run) -> dict:
    out, R = {}, run_dir("reaction", "results")
    f = os.path.join(R, f"truncation_{run}.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        final = t[t.step == t.step.max()]
        out["reachable_final"] = {typ: final[final.type == typ][["topp0.95", "minp0.05"]].mean().round(3).to_dict()
                                  for typ in ["gap", "comb"]}
    f = os.path.join(R, f"temperature_{run}.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        comb = t[t.type == "comb"]
        gap = t[t.type == "gap"]
        out["temperature"] = {float(T): dict(comb_success=float((g.succ / g.N).mean()),
                                             coverage16384=coverage(gap[gap["T"] == T].p_strat, 16384))
                              for T, g in comb.groupby("T")}
    return out


def main():
    summary, rows = {}, []
    for run in MAIN_RUNS + ROBUSTNESS_RUNS:
        D = load_run(run)
        if 1000 not in D or 12000 not in D:
            continue
        r = run_summary(run, D) if run in MAIN_RUNS else dict(
            dS_1k_12k=bootstrap_mean(D[12000][1].S - D[1000][1].S, N_BOOT, np.random.default_rng(0)))
        if run in STREAM:
            r.update(counter_summary(run, D))
        r.update(decoding_summary(run))
        summary[run] = r
        if run in MAIN_RUNS:
            rows.append(dict(run=run, **{k: v for k, v in r.items() if not isinstance(v, (list, dict))}))
    seeds = [summary[r]["invention_rate_per_doubling"] for r in MAIN_RUNS if r in summary]
    if len(seeds) >= 2:
        v = np.array(seeds)
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        summary["seed_mean_invention_rate"] = [float(v.mean()), float(v.mean() - half), float(v.mean() + half)]
    R = run_dir("reaction", "results")
    pd.DataFrame(rows).to_csv(os.path.join(R, "decomposition.csv"), index=False)
    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    pd.set_option("display.width", 220)
    if rows:
        cols = ["run", "gap_S_1k", "gap_S_12k", "questions_rising", "A_1k", "A_12k", "B_1k", "B_12k", "C_1k", "C_12k",
                "comb_S_12k", "recognition_500", "recognition_12k", "recognition_chance_500",
                "coverage16384_500", "coverage16384_12k", "invention_rate_per_doubling"]
        print(pd.DataFrame(rows)[cols].round(2).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in MAIN_RUNS}, indent=1, default=float))
    for run in MAIN_RUNS:
        if run in summary:
            print(run, "dS 1k->12k", np.round(summary[run]["dS_1k_12k"], 2),
                  {k: summary[run][k] for k in summary[run] if k.startswith(("counter", "closer", "reach", "temp"))})


if __name__ == "__main__":
    main()
