"""Summary of the graph world's pretrained arm (Appendix C): Qwen2.5-0.5B vs the from-scratch XM3 model.

    python -m discovery_distance.graph.qwen.analyze [--name Q05]

Inputs: runs/graph/results/<name>_s<step>_items.csv from `graph.qwen.evaluate` (step 0: few-shot base
model) and XM3[_s<step>]_items.csv from `graph.evaluate` (same world, same 30 gap questions).
Per gap question: invention bits -log2 P(solving DEF line); execution bits -log2 max(P(D | solving DEF
forced), 0.5/64) (censored floor); S = invention + execution; invention given any DEF line
-log2 [P(solving DEF line) / P(any DEF line)]. Base and comb distances are -log2 max(succ/N, 0.5/N).
Reported: the per-checkpoint table; paired changes from every checkpoint to the last; the head start
of the few-shot prior over each XM3 checkpoint (paper: step 0 vs XM3 step 500). All intervals are
item-bootstrap 95% intervals (4,000 resamples) drawn from one generator in a fixed order, so they
reproduce exactly. Writes qwen_<name>_by_step.csv and qwen_<name>_tests.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ...common.paths import run_dir

STEPS = [0, 50, 100, 200, 500, 1000]
XM3_STEPS = [500, 1000, 2000, 4000, 8000, 12000]
EXECUTION_FLOOR = 0.5 / 64
B_BOOT = 4000
KEYS = ["inv", "exe", "S", "inv_given_def"]


def gap_items(d) -> pd.DataFrame:
    g = d[d.type == "gap"].reset_index(drop=True)
    inv = -np.log2(g.p_def_solving)
    exe = -np.log2(g.p_D_given_solving_def.clip(lower=EXECUTION_FLOOR))
    return pd.DataFrame(dict(A=g.A, B=g.B, inv=inv, exe=exe, S=inv + exe, inv_given_def=-np.log2(g.p_def_solving / g.p_def_any),
                             censored=g.p_D_given_solving_def == 0, KL=g.KL_star_bits))


def distance(d, typ):
    x = d[d.type == typ]
    return -np.log2((x.succ / x.N).clip(lower=0.5 / x.N))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Q05")
    args = ap.parse_args()
    res = run_dir("graph", "results")
    rng = np.random.default_rng(0)

    def boot(v):
        v = np.asarray(v, float)
        draws = v[rng.integers(0, len(v), (B_BOOT, len(v)))].mean(1)
        return float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    steps = [s for s in STEPS if os.path.exists(os.path.join(res, f"{args.name}_s{s}_items.csv"))]
    rows, items = [], {}
    for s in steps:
        d = pd.read_csv(os.path.join(res, f"{args.name}_s{s}_items.csv"))
        it = items[s] = gap_items(d)
        r = dict(step=s, KL_gap=it.KL.mean(), KL_base=d[d.type == "base"].KL_star_bits.mean(),
                 KL_comb=d[d.type == "comb"].KL_star_bits.mean(), p_def_new_gap=d[d.type == "gap"].p_def_new.mean(),
                 p_D_solving_def=d[d.type == "gap"].p_D_given_solving_def.mean(),
                 p_D_pstar_def=d[d.type == "comb"].p_D_given_pstar_def.mean(),
                 placebo_succ=int(d.placebo_succ.sum()), placebo_N=int(d.placebo_N.sum()))
        for k in KEYS:
            r[k], r[k + "_lo"], r[k + "_hi"] = boot(it[k])
        for k, typ in [("base_S", "base"), ("comb_S", "comb")]:
            r[k], r[k + "_lo"], r[k + "_hi"] = boot(distance(d, typ))
        rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(res, f"qwen_{args.name}_by_step.csv"), index=False)
    pd.set_option("display.width", 200)
    print(table[["step", "base_S", "comb_S", "inv", "inv_given_def", "exe", "S", "KL_gap", "p_D_solving_def",
                 "p_D_pstar_def", "placebo_succ", "placebo_N"]].round(3).to_string(index=False))

    tests, last = {}, steps[-1]
    for a in steps[:-1]:
        for k in KEYS:
            m = items[a].merge(items[last], on=["A", "B"], suffixes=("_a", "_b"))
            delta = (m[k + "_b"] - m[k + "_a"]).values
            tests[f"paired_{k}_{a}->{last}"] = dict(delta=boot(delta), rising=int((delta > 0).sum()),
                                                    falling=int((delta < 0).sum()), n=len(delta))
    tuned = [s for s in steps if s > 0]
    rhos = [spearmanr(np.log(tuned), [items[s].inv.iloc[i] for s in tuned]).statistic for i in range(len(items[tuned[0]]))]
    tests["per_item_spearman_inv_vs_log_step"] = boot(np.nan_to_num(rhos))
    for s in XM3_STEPS:
        path = os.path.join(res, f"XM3_s{s}_items.csv" if s != XM3_STEPS[-1] else "XM3_items.csv")
        if 0 in items and os.path.exists(path):
            m = items[0].merge(gap_items(pd.read_csv(path)), on=["A", "B"], suffixes=("_pt", "_xm"))
            tests[f"inv_step0_minus_XM3_s{s}"] = dict(delta=boot(m.inv_pt - m.inv_xm),
                                                      lower=int((m.inv_pt < m.inv_xm).sum()), n=len(m))
    with open(os.path.join(res, f"qwen_{args.name}_tests.json"), "w") as f:
        json.dump(tests, f, indent=1)

    def fmt(t):
        return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    if "inv_step0_minus_XM3_s500" in tests:
        h = tests["inv_step0_minus_XM3_s500"]
        print(f"few-shot prior vs XM3 at step 500: invention bits {fmt(h['delta'])} ({h['lower']}/{h['n']} lower)")
    for a in [0, 50]:
        if f"paired_inv_{a}->{last}" in tests:
            t = tests[f"paired_inv_{a}->{last}"]
            print(f"invention bits, step {a} -> {last}: {fmt(t['delta'])} ({t['rising']}/{t['n']} rising)")


if __name__ == "__main__":
    main()
