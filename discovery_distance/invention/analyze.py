"""Pre-registered analysis of the toy inventing-corpus runs (Section 5; prereg/invention.md).

    python -m discovery_distance.invention.analyze

Inputs: runs/invention/results/<corpus>_sp<split>[_ms1][_s<step>]_families.csv (evaluate.py) and
counting_<corpus>_sp<split>.csv (counting.py). B_X = -log2 mass_X is the bits to propose family X.

Primary tests (Holm over T1-T3; item bootstrap, 10,000 resamples, paired across checkpoints and
corpora; splits combined by averaging their estimates, resampling items within each split):
  T1  inventing: pre-debut slope of B_D3 and B_D4 (bits per doubling) on their own questions   > 0
  T2  [B_H(inventing) - B_H(fixed)] at 12k for the transformer minus the same for the counter   < 0
  T3  inventing: B_H(12k) - B_H(1k) on gap questions (the A+B shortcuts still recede)           > 0
Secondary: T1 beyond counting; B_H(inventing) - B_H(varied) at 12k for transformer and counter.
Addendum A (own Holm family R1-R3): T1-T3 with inventing2x in place of inventing / relative to it.
Addendum B: T1-T3 replicated with model seed 1.
Writes analysis.json and trajectories.csv (mean bits per corpus, question type and step).
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from ..common.paths import run_dir
from ..common.stats import bootstrap_splits, holm
from .world import FAMILIES, TYPE_FAMILY

STEPS = [500, 1000, 2000, 4000, 8000, 12000]
PRE_DEBUT = {"D3": [1000, 2000, 4000], "D4": [1000, 2000, 4000, 8000]}
CORPORA = ["fixed", "inventing", "varied", "inventing2x"]
SPLITS = [0, 1, 2, 3]
FLOOR = 2.0 ** -60       # family masses below this are clipped
B = 10000


def with_bits(d):
    bits = pd.DataFrame({f"B_{f}": -np.log2(np.maximum(d[f"mass_{f}"], FLOOR)) for f in FAMILIES}, index=d.index)
    return pd.concat([d, bits], axis=1)


def load_transformer(corpus, split, model_seed=0):
    tag = f"{corpus}_sp{split}" + (f"_ms{model_seed}" if model_seed else "")
    files = [f for f in glob.glob(os.path.join(run_dir("invention", "results"), f"{tag}*_families.csv"))
             if re.fullmatch(re.escape(tag) + r"(_s\d+)?_families\.csv", os.path.basename(f))]
    return with_bits(pd.concat([pd.read_csv(f) for f in sorted(files)])) if files else None


def load_counter(corpus, split):
    f = os.path.join(run_dir("invention", "results"), f"counting_{corpus}_sp{split}.csv")
    return with_bits(pd.read_csv(f)) if os.path.exists(f) else None


def matrix(d, typ, col, steps):
    """Questions x steps matrix of `col` on question type `typ`."""
    return d[d.type == typ].pivot_table(index="item", columns="step", values=col)[steps].to_numpy()


def slope(Y, steps):
    x = np.log2(np.array(steps, float))
    x = x - x.mean()
    return (Y - Y.mean(1, keepdims=True)) @ x / (x @ x)


def pre_debut_slopes(src, split, corpus):
    d = src[(corpus, split)]
    return tuple(slope(matrix(d, f"gap{k}", f"B_{k}", PRE_DEBUT[k]), PRE_DEBUT[k]) for k in ("D3", "D4"))


def bits_H(src, corpus, split, step=12000):
    return matrix(src[(corpus, split)], "gap", "B_H", [step])[:, 0]


def test_family(named, rng):
    """named: [(name, per-split value arrays, sign of H1)]. Bootstrap, one-sided p, Holm."""
    out, ps = {}, []
    for name, vals, sign, splits in named:
        est, ci, draws = bootstrap_splits(vals, B, rng)
        per_split = {s: float(v.mean()) for s, v in zip(splits, vals)}
        out[name] = dict(estimate=float(est), ci95=[float(ci[0]), float(ci[1])],
                         p_one_sided=float(np.mean(sign * draws <= 0)), per_split=per_split,
                         split_dependent=bool(len({np.sign(x) for x in per_split.values()}) > 1))
        ps.append(out[name]["p_one_sided"])
    for r, p_adj, (_, _, sign, _) in zip(out.values(), holm(ps), named):
        r["p_holm"] = float(p_adj)
        r["supported"] = bool((r["ci95"][0] > 0 if sign > 0 else r["ci95"][1] < 0) and p_adj < 0.05)
    return out


def two_sided_p(draws):
    return float(2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))


def summary_interval(vals, rng):
    est, ci, draws = bootstrap_splits(vals, B, rng)
    return dict(estimate=float(est), ci95=[float(ci[0]), float(ci[1])], draws=draws)


def primary_tests(TF, CT, splits, rng, corpus="inventing"):
    t1 = [sum(pre_debut_slopes(TF, s, corpus)) / 2 for s in splits]
    t2 = [(bits_H(TF, corpus, s) - bits_H(TF, "fixed", s)) - (bits_H(CT, corpus, s) - bits_H(CT, "fixed", s))
          for s in splits]
    t3 = [bits_H(TF, corpus, s) - bits_H(TF, corpus, s, 1000) for s in splits]
    return test_family([("T1", t1, +1, splits), ("T2", t2, -1, splits), ("T3", t3, +1, splits)], rng)


def trajectories(TF, CT):
    rows = []
    for (corpus, split), d in TF.items():
        for src, model in ((d, "transformer"), (CT.get((corpus, split)), "counter")):
            if src is None:
                continue
            for typ in ["gap", "gapU", "gapD1", "gapD2", "gapD3", "gapD4", "comb", "base"]:
                fam = TYPE_FAMILY.get(typ, "U")
                for step, v in src[src.type == typ].groupby("step")[f"B_{fam}"].mean().items():
                    rows.append(dict(corpus=corpus, split=split, type=typ, family=fam, step=int(step),
                                     model=model, bits=float(v)))
    return pd.DataFrame(rows)


def main():
    TF = {(c, s): load_transformer(c, s) for c in CORPORA for s in SPLITS}
    CT = {(c, s): load_counter(c, s) for c in CORPORA for s in SPLITS}
    have = [s for s in SPLITS if TF[("inventing", s)] is not None and TF[("fixed", s)] is not None]
    report = {"splits_used": have}
    rng = np.random.default_rng(0)
    report["primary"] = primary_tests(TF, CT, have, rng)

    sec = {}
    excess = [sum(pre_debut_slopes(TF, s, "inventing")) / 2 - sum(pre_debut_slopes(CT, s, "inventing")) / 2
              for s in have]
    r = summary_interval(excess, rng)
    sec["T1_excess_over_counting"] = dict(estimate=r["estimate"], ci95=r["ci95"],
                                          p_two_sided=two_sided_p(r["draws"]))
    with_varied = [s for s in have if TF[("varied", s)] is not None]
    for model, src in (("transformer", TF), ("counter", CT)):
        if with_varied:
            r = summary_interval([bits_H(src, "inventing", s) - bits_H(src, "varied", s) for s in with_varied], rng)
            sec[f"BH_inventing_minus_varied_12k_{model}"] = dict(estimate=r["estimate"], ci95=r["ci95"])
    sec["BH_12k"] = {c: dict(transformer=float(np.mean([bits_H(TF, c, s).mean() for s in have])),
                             counter=float(np.mean([bits_H(CT, c, s).mean() for s in have])))
                     for c in CORPORA if all(TF[(c, s)] is not None and CT[(c, s)] is not None for s in have)}
    report["secondary"] = sec

    have2x = [s for s in have if TF[("inventing2x", s)] is not None and CT[("inventing2x", s)] is not None]
    if have2x:
        rng_a = np.random.default_rng(1)
        r1 = [sum(pre_debut_slopes(TF, s, "inventing2x")) / 2 for s in have2x]

        def vs_inventing(src, s):
            return bits_H(src, "inventing2x", s) - bits_H(src, "inventing", s)
        r2 = [vs_inventing(TF, s) - vs_inventing(CT, s) for s in have2x]
        r3 = [bits_H(TF, "inventing2x", s) - bits_H(TF, "inventing2x", s, 1000) for s in have2x]
        tests = test_family([("R1", r1, +1, have2x), ("R2", r2, -1, have2x), ("R3", r3, +1, have2x)], rng_a)
        extra = {}
        r = summary_interval([x - sum(pre_debut_slopes(CT, s, "inventing2x")) / 2 for x, s in zip(r1, have2x)], rng_a)
        extra["R1_excess_over_counting"] = dict(estimate=r["estimate"], ci95=r["ci95"],
                                                p_two_sided=two_sided_p(r["draws"]))
        for model, src in (("transformer", TF), ("counter", CT)):
            r = summary_interval([vs_inventing(src, s) for s in have2x], rng_a)
            extra[f"BH_inventing2x_minus_inventing_12k_{model}"] = dict(estimate=r["estimate"], ci95=r["ci95"])
        report["addendum_A_inventing2x"] = dict(splits_used=have2x, tests=tests, secondary=extra)

    TF1 = {(c, s): load_transformer(c, s, model_seed=1) for c in ["fixed", "inventing"] for s in SPLITS}
    have_b = [s for s in have if TF1[("fixed", s)] is not None and TF1[("inventing", s)] is not None]
    if have_b:
        seed1 = primary_tests({**TF1}, CT, have_b, np.random.default_rng(2))
        runs = {n: np.array([report["primary"][n]["per_split"][s] for s in have_b]
                            + [seed1[n]["per_split"][s] for s in have_b]) for n in ("T1", "T2", "T3")}
        run_level = {}
        for n, xs in runs.items():   # exploratory: t interval over the (split, seed) runs
            se, tq = xs.std(ddof=1) / np.sqrt(len(xs)), stats.t.ppf(0.975, len(xs) - 1)
            run_level[n] = dict(mean=float(xs.mean()), ci95_t=[float(xs.mean() - tq * se), float(xs.mean() + tq * se)])
        report["addendum_B_model_seed"] = dict(splits_used=have_b, seed1=seed1, run_level_exploratory=run_level)

    results = run_dir("invention", "results")
    trajectories(TF, CT).to_csv(os.path.join(results, "trajectories.csv"), index=False)
    with open(os.path.join(results, "analysis.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
