"""Graph-world summary numbers and tables (Appendix C; dashed lines of the coverage figure).

    python -m discovery_distance.graph.analyze

Inputs: runs/graph/results/<run>[_s<step>]_items.csv from `graph.evaluate` and counting.csv from
`graph.counting`. Conventions:
  * gap distance S_M: the stratified estimate S_strat, or its one-sided 95% bound when no forced
    sample succeeded (then the item counts as censored);
  * invention bits -log2 P_M(solving DEF line); any-new bits -log2 P_M(never-used DEF line);
    selection bits = invention - any-new, against the chance level -log2(n_solving / 18);
  * base and comb distance: mean over items of -log2 max(succ / N, 0.5 / N);
  * coverage at budget N: mean over gap items of 1 - (1 - p_strat)^N; comb success: mean succ / N;
  * receding rate: invention bits per doubling of training steps, (I(12k) - I(1k)) / log2(12);
  * changes from 1k to 12k are paired over items, with item-bootstrap 95% intervals.
Writes runs/graph/results/graph_by_step.csv (one row per run and checkpoint) and graph_summary.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from ..common.stats import bootstrap_mean, coverage

STEPS = [500, 1000, 2000, 4000, 8000, 12000]
INTERPOLATING = ["XM3", "XM3s2", "XM3r1", "XM3L", "XM3wd5"]
CONTROLS = ["XM3ls"]
COVERAGE_RUNS = ["XM3", "XM3s2", "XM3r1", "XM3L"]
BUDGETS = [64, 1024, 16384]
N_NEW = 18
B_BOOT = 4000


def items(run, step, results=None):
    results = results or run_dir("graph", "results")
    return pd.read_csv(os.path.join(results, f"{run}_items.csv" if step == STEPS[-1] else f"{run}_s{step}_items.csv"))


def gap_distance(g):
    return np.where(g.p_strat > 0, g.S_strat, g.S_strat_lb_if_zero)


def plugin_distance(d):
    return float((-np.log2((d.succ / d.N).clip(lower=0.5 / d.N))).mean())


def per_item(d) -> pd.DataFrame:
    """Gap-question quantities of one checkpoint, one row per item."""
    g = d[d.type == "gap"].reset_index(drop=True)
    inv, new = -np.log2(g.p_def_solving), -np.log2(g.p_def_new)
    return pd.DataFrame(dict(A=g.A, B=g.B, S=gap_distance(g), censored=~(g.p_strat > 0), inv=inv, any_new=new,
                             selection=inv - new, chance=-np.log2(g.n_solving / N_NEW), KL=g.KL_star_bits,
                             logit_gap=g.first_logit_gap_nats, p=g.p_strat.fillna(0)))


def by_step(run, results=None) -> pd.DataFrame:
    rows = []
    for s in STEPS:
        d = items(run, s, results)
        it = per_item(d)
        comb = d[d.type == "comb"]
        row = dict(run=run, step=s, gap_S=it.S.mean(), n_censored=int(it.censored.sum()), inv=it.inv.mean(),
                   any_new=it.any_new.mean(), selection=it.selection.mean(), selection_chance=it.chance.mean(),
                   base_S=plugin_distance(d[d.type == "base"]), comb_S=plugin_distance(comb),
                   KL_gap=it.KL.mean(), logit_gap=it.logit_gap.mean(), param_norm=d.param_norm.iloc[0],
                   comb_success=float((comb.succ / comb.N).mean()))
        row.update({f"cov_{N}": coverage(it.p, N) for N in BUDGETS})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_change(run, key, a=1000, b=12000, results=None, seed=0):
    """Mean paired change of a per-item gap quantity from step a to b, its 95% interval and rising count."""
    x, y = per_item(items(run, a, results)), per_item(items(run, b, results))
    assert (x[["A", "B"]].values == y[["A", "B"]].values).all()
    delta = (y[key] - x[key]).values
    est, lo, hi = bootstrap_mean(delta, B_BOOT, np.random.default_rng(seed))
    return dict(delta=float(est), ci=[float(lo), float(hi)], rising=int((delta > 0).sum()), n=len(delta))


def per_doubling(v, steps):
    return float((v[-1] - v[0]) / np.log2(steps[-1] / steps[0]))


def summarize(results=None) -> tuple[pd.DataFrame, dict]:
    results = results or run_dir("graph", "results")
    runs = [r for r in INTERPOLATING + CONTROLS if os.path.exists(os.path.join(results, f"{r}_items.csv"))]
    table = pd.concat([by_step(r, results) for r in runs], ignore_index=True)
    out = {}
    for r in runs:
        t = table[table.run == r].set_index("step")
        out[r] = dict(
            gap_S_1k_to_12k=[t.gap_S[1000], t.gap_S[12000]], change_S=paired_change(r, "S", results=results),
            change_inv=paired_change(r, "inv", results=results),
            censored_1k_12k=[int(t.n_censored[1000]), int(t.n_censored[12000])],
            inv_per_doubling_1k_12k=per_doubling(t.inv[[1000, 12000]].values, [1000, 12000]),
            inv_per_doubling_by_interval=(np.diff(t.inv.values) / np.diff(np.log2(STEPS))).tolist(),
            KL_gap_500_2k_12k=[t.KL_gap[500], t.KL_gap[2000], t.KL_gap[12000]],
            base_S_500_12k=[t.base_S[500], t.base_S[12000]], comb_S_500_12k=[t.comb_S[500], t.comb_S[12000]],
            gap_S_500_12k=[t.gap_S[500], t.gap_S[12000]],
            selection_500_12k=[t.selection[500], t.selection[12000]], selection_chance=t.selection_chance[500],
            selection_above_chance_12k=t.selection[12000] - t.selection_chance[12000],
            any_new_change_500_12k=t.any_new[12000] - t.any_new[500],
            cov_16384_500_12k=[t.cov_16384[500], t.cov_16384[12000]],
            best_step_cov_16384=int(t.cov_16384.idxmax()), best_step_cov_1024=int(t.cov_1024.idxmax()),
            comb_success_500_12k=[t.comb_success[500], t.comb_success[12000]],
            logit_gap_500_12k=[t.logit_gap[500], t.logit_gap[12000]])
    interp = [r for r in INTERPOLATING if r in out]
    out["interpolating_runs"] = dict(
        change_S_range=[min(out[r]["change_S"]["delta"] for r in interp), max(out[r]["change_S"]["delta"] for r in interp)],
        rising_range=[min(out[r]["change_S"]["rising"] for r in interp), max(out[r]["change_S"]["rising"] for r in interp)],
        inv_per_doubling_range=[min(out[r]["inv_per_doubling_1k_12k"] for r in interp),
                                max(out[r]["inv_per_doubling_1k_12k"] for r in interp)])
    cov = [r for r in COVERAGE_RUNS if r in out]
    out["coverage_runs"] = dict(cov_16384_at_500=[out[r]["cov_16384_500_12k"][0] for r in cov],
                                cov_16384_at_12k=[out[r]["cov_16384_500_12k"][1] for r in cov], runs=cov)
    counting = os.path.join(results, "counting.csv")
    if os.path.exists(counting):
        c = pd.read_csv(counting)
        out["counting"] = {int(k): dict(inv=g.inv.tolist(),
                                        per_doubling_by_interval=(np.diff(g.inv) / np.diff(np.log2(g.step))).tolist(),
                                        per_doubling_1k_12k=per_doubling(g.set_index("step").inv[[1000, 12000]].values,
                                                                         [1000, 12000]))
                           for k, g in c.groupby("order")}
    return table, out


def report(out):
    for r in INTERPOLATING + CONTROLS:
        if r not in out:
            continue
        o = out[r]
        print(f"{r:7s} gap S {o['gap_S_1k_to_12k'][0]:.1f} -> {o['gap_S_1k_to_12k'][1]:.1f} "
              f"({o['change_S']['delta']:+.1f} [{o['change_S']['ci'][0]:+.1f}, {o['change_S']['ci'][1]:+.1f}], "
              f"{o['change_S']['rising']}/{o['change_S']['n']} rising); invention {o['change_inv']['delta']:+.1f}; "
              f"{o['inv_per_doubling_1k_12k']:.2f} bits/doubling; censored {o['censored_1k_12k']}")
    if "XM3" in out:
        o = out["XM3"]
        print(f"XM3 500 -> 12k: gap {o['gap_S_500_12k'][0]:.1f} -> {o['gap_S_500_12k'][1]:.1f}, base "
              f"{o['base_S_500_12k'][0]:.1f} -> {o['base_S_500_12k'][1]:.1f}, comb {o['comb_S_500_12k'][0]:.1f} -> "
              f"{o['comb_S_500_12k'][1]:.1f}; selection {o['selection_500_12k'][0]:.2f} (chance "
              f"{o['selection_chance']:.2f}) -> {o['selection_500_12k'][1]:.2f}, "
              f"{o['selection_above_chance_12k']:.1f} above chance at 12k")
    print("interpolating runs:", json.dumps(out["interpolating_runs"]))
    print("coverage at N=16384, step 500 -> 12k:", json.dumps(out["coverage_runs"]))
    for k, c in out.get("counting", {}).items():
        print(f"Witten-Bell order {k}: per doubling {np.round(c['per_doubling_by_interval'], 2)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    table, out = summarize()
    res = run_dir("graph", "results")
    table.to_csv(os.path.join(res, "graph_by_step.csv"), index=False)
    with open(os.path.join(res, "graph_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    report(out)


if __name__ == "__main__":
    main()
