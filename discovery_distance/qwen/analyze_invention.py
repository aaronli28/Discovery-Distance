"""Pre-registered tests L1-L3 and C1-C2 for Qwen2.5 on the inventing corpus, the exploratory comparisons,
and the trajectories behind Fig. 2b-e, Fig. D.4 and Table D.1 (paper Sec. 5, App. D).

    python -m discovery_distance.qwen.analyze_invention [--results DIR] [--trigram FIXED.csv INVENTING.csv]

Inputs: every Q<size>_<corpus>_seed<seed>_s<step>_families.csv under --results (searched recursively;
default runs/qwen_invention/results) from `qwen.evaluate_families`. Bits to propose family X on a question:
B_X = -log2 P(first line declares a shortcut of family X), floored at 60 bits; every comparison uses the
first 30 questions of the type that only family X solves (gap: H, gapU: U, gapDk: Dk). Per-question values
are averaged over the seeds, then questions are resampled (B = 10,000, paired across checkpoints and
corpora, 95% percentile intervals).

Pre-registered, per size (Holm over L1-L3; at 7B one seed per corpus):
  L1  inventing corpus: slope of B_D3 and B_D4 per doubling of steps before their debut (D3: steps
      50-500, D4: 50-1,000), averaged                                   -> > 0
  L2  B_H(inventing) - B_H(fixed) at step 2,000                         -> < 0
  L3  inventing corpus: B_H(2,000) - B_H(50)                            -> > 0
  C1  B_H(varied) - B_H(fixed) at 2,000 (0.5B, 1.5B; Holm over C1-C2)  -> < 0
  C2  B_H(inventing) - B_H(varied) at 2,000, two-sided
Secondary (with --trigram, the Witten-Bell trigram on the same document streams, from
`python -m discovery_distance.invention.counting --corpus {fixed,inventing} --split_seed 0 --qwen_schedule`,
i.e. runs/invention/results/counting_qwen_{fixed,inventing}_sp0.csv): the trigram's L1 and L2 and the Qwen
excess over them. The bootstrap draws of the trigram comparisons share one random stream
with L1-L3 of the following sizes, so the paper's intervals for 1.5B-7B are reproduced only with the
trigram files given.
Exploratory: the window control (L1's slope in the fixed corpus, where D3 and D4 never appear, and
inventing minus fixed) and family U (inventing - fixed at 2,000, inventing 2,000 - 50, varied - inventing).

Outputs in --results: qwen_invention_tests.json, qwen_invention_trajectories.csv (per seed),
qwen_invention_bands.csv (seed-averaged with 95% bands, every family, corpus and step: Fig. 2b-e, Fig. D.4),
qwen_invention_table.csv (start and end values per size, corpus and family: Table D.1).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from ..common.stats import holm, slope_per_doubling
from ..invention.world import FAMILIES, TYPE_FAMILY

SIZES = ["0.5B", "1.5B", "3B", "7B"]
CORPORA = ["fixed", "inventing", "varied"]
WINDOW = {"D3": [50, 100, 200, 500], "D4": [50, 100, 200, 500, 1000]}
FLOOR = 2.0 ** -60
N_ITEMS = 30
PATTERN = re.compile(r"Q(?P<size>[0-9.]+B)_(?P<corpus>fixed|inventing|varied)_seed(?P<seed>\d+)"
                     r"_s(?P<step>\d+)_families\.csv$")
FAMILY_TYPE = {f: typ for typ, f in TYPE_FAMILY.items()}


def with_bits(d):
    bits = {f"B_{f}": -np.log2(np.maximum(d[f"mass_{f}"], FLOOR)) for f in FAMILIES}
    return pd.concat([d, pd.DataFrame(bits)], axis=1)


def load_runs(results) -> dict:
    """{(size, corpus, seed, step): frame} for every fine-tuned checkpoint found."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(results, "**", "*_families.csv"), recursive=True)):
        m = PATTERN.search(os.path.basename(f))
        key = m and (m["size"], m["corpus"], int(m["seed"]), int(m["step"]))
        if key and key not in rows:
            rows[key] = with_bits(pd.read_csv(f))
    return rows


def load_trigram(fixed, inventing) -> dict:
    """{("trigram", corpus, 0, step): frame} from the trigram's per-question family masses."""
    out = {}
    for corpus, path in (("fixed", fixed), ("inventing", inventing)):
        for step, g in with_bits(pd.read_csv(path)).groupby("step"):
            out[("trigram", corpus, 0, int(step))] = g
    return out


def item_vec(rows, size, corpus, family, step, seeds=(0, 1)):
    """B_family on the first 30 questions only `family` solves, averaged over the seeds present."""
    vs = [d[d.type == FAMILY_TYPE[family]].sort_values("item")[f"B_{family}"].to_numpy()[:N_ITEMS]
          for s in seeds if (d := rows.get((size, corpus, s, step))) is not None]
    return (np.mean(vs, 0), len(vs)) if vs else (None, 0)


def window_slope(rows, size, corpus, seeds=(0, 1)):
    """Per question, slope of B_Dk per doubling over Dk's pre-debut window, for D3 and D4 (None if missing)."""
    out, n = [], []
    for fam, steps in WINDOW.items():
        ys = [item_vec(rows, size, corpus, fam, st, seeds) for st in steps]
        if any(y is None for y, _ in ys):
            return None, None, 0
        out.append(slope_per_doubling(np.stack([y for y, _ in ys], 1), steps))
        n += [k for _, k in ys]
    return out[0], out[1], min(n)


def boot(v, B, rng, sign):
    """Mean, 95% interval and one-sided p (share of resamples on the wrong side of 0 for `sign`)."""
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return dict(estimate=float(v.mean()), ci95=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                p_one_sided=float(np.mean(sign * bs <= 0)))


def two_sided(r):
    p = r.pop("p_one_sided")
    r["p_two_sided"] = float(min(1, 2 * min(p, 1 - p)))
    return r


def holm_family(tests, size, want_negative=()):
    pkey = lambda r: "p_one_sided" if "p_one_sided" in r else "p_two_sided"
    for (name, r), padj in zip(tests.items(), holm([r[pkey(r)] for r in tests.values()])):
        lo, hi = r["ci95"]
        ok = hi < 0 if name in want_negative else (lo > 0 or (pkey(r) == "p_two_sided" and hi < 0))
        r.update(p_holm=float(padj), supported=bool(ok and padj < 0.05),
                 complete=r["seeds"] == (1 if size == "7B" else 2))


def size_tests(rows, trig, size, rng, B) -> dict:
    res = {}
    s3, s4, n1 = window_slope(rows, size, "inventing")
    if s3 is not None:
        res["L1"] = dict(**boot((s3 + s4) / 2, B, rng, +1), D3=float(s3.mean()), D4=float(s4.mean()), seeds=n1)
    h_inv, k_inv = item_vec(rows, size, "inventing", "H", 2000)
    h_fix, k_fix = item_vec(rows, size, "fixed", "H", 2000)
    h_var, k_var = item_vec(rows, size, "varied", "H", 2000)
    if h_inv is not None and h_fix is not None:
        res["L2"] = dict(**boot(h_inv - h_fix, B, rng, -1), seeds=min(k_inv, k_fix))
    h50, k50 = item_vec(rows, size, "inventing", "H", 50)
    if h_inv is not None and h50 is not None:
        res["L3"] = dict(**boot(h_inv - h50, B, rng, +1), seeds=min(k_inv, k50))
    holm_family(res, size, want_negative=("L2",))
    if trig:
        c3, c4, _ = window_slope(trig, "trigram", "inventing", seeds=(0,))
        t_inv, _ = item_vec(trig, "trigram", "inventing", "H", 2000, seeds=(0,))
        t_fix, _ = item_vec(trig, "trigram", "fixed", "H", 2000, seeds=(0,))
        sec = {"L1_trigram": dict(estimate=float(((c3 + c4) / 2).mean()), D3=float(c3.mean()), D4=float(c4.mean())),
               "L2_trigram": dict(estimate=float((t_inv - t_fix).mean()))}
        if "L1" in res:
            sec["L1_excess_over_trigram"] = two_sided(boot((s3 + s4) / 2 - (c3 + c4) / 2, B, rng, +1))
        if "L2" in res:
            sec["L2_excess_over_trigram"] = two_sided(boot((h_inv - h_fix) - (t_inv - t_fix), B, rng, -1))
        res["trigram"] = sec
    f3, f4, _ = window_slope(rows, size, "fixed")
    if f3 is not None and s3 is not None:
        rng_w = np.random.default_rng(5)
        fixed_slope = (f3 + f4) / 2
        res["window_control"] = {"fixed_slope": boot(fixed_slope, B, rng_w, +1),
                                 "inventing_minus_fixed": boot((s3 + s4) / 2 - fixed_slope, B, rng_w, +1)}
        for r in res["window_control"].values():
            r.pop("p_one_sided")
    if h_var is not None and h_fix is not None and h_inv is not None:
        rng_c = np.random.default_rng(3)
        c = {"C1_varied_minus_fixed": dict(**boot(h_var - h_fix, B, rng_c, -1), seeds=min(k_var, k_fix)),
             "C2_inventing_minus_varied": dict(**two_sided(boot(h_inv - h_var, B, rng_c, +1)), seeds=min(k_inv, k_var))}
        holm_family(c, size, want_negative=("C1_varied_minus_fixed",))
        res["varied"] = c
    res["U"] = family_u(rows, size, B)
    return res


def family_u(rows, size, B, seed=11) -> dict:
    """Exploratory: is the never-used family U protected too, and does it still recede?"""
    rng = np.random.default_rng(seed)
    u = {(c, st): item_vec(rows, size, c, "U", st)[0] for c in CORPORA for st in (50, 2000)}
    out = {}
    for name, a, b in [("inventing_minus_fixed_2000", ("inventing", 2000), ("fixed", 2000)),
                       ("inventing_2000_minus_50", ("inventing", 2000), ("inventing", 50)),
                       ("varied_minus_inventing_2000", ("varied", 2000), ("inventing", 2000))]:
        if u[a] is not None and u[b] is not None:
            out[name] = boot(u[a] - u[b], B, rng, +1)
            out[name].pop("p_one_sided")
    return out


def trajectories(rows) -> pd.DataFrame:
    """Per run and checkpoint: mean B_X over the first 30 questions of each family's own gap type."""
    return pd.DataFrame([dict(size=size, corpus=corpus, seed=seed, step=step, type=typ,
                              bits=float(d[d.type == typ][f"B_{f}"].head(N_ITEMS).mean()))
                         for (size, corpus, seed, step), d in rows.items() for typ, f in TYPE_FAMILY.items()]
                        ).sort_values(["size", "corpus", "seed", "type", "step"])


def bands(rows, B, seed=7) -> pd.DataFrame:
    """Seed-averaged B_X per family, corpus and checkpoint with 95% question-bootstrap bands."""
    rng, out = np.random.default_rng(seed), []
    for size in SIZES:
        for corpus in CORPORA:
            have = [k for k in rows if k[:2] == (size, corpus)]
            if not have:
                continue
            seeds = tuple(sorted({k[2] for k in have}))
            for fam in TYPE_FAMILY.values():
                for step in sorted({k[3] for k in have}):
                    v, n = item_vec(rows, size, corpus, fam, step, seeds)
                    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
                    out.append(dict(size=size, corpus=corpus, family=fam, step=step, seeds=n, bits=v.mean(),
                                    lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    return pd.DataFrame(out)


def start_end_table(rows, start=50, end=2000) -> pd.DataFrame:
    """Seed-averaged B_X at the first and last checkpoint, per size, corpus and family (Table D.1)."""
    out = []
    for size in SIZES:
        for corpus in CORPORA:
            for fam in TYPE_FAMILY.values():
                a, n = item_vec(rows, size, corpus, fam, start)
                b, _ = item_vec(rows, size, corpus, fam, end)
                if a is not None and b is not None:
                    out.append(dict(size=size, corpus=corpus, family=fam, seeds=n, start=a.mean(), end=b.mean(),
                                    change=(b - a).mean()))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=None, help="default: runs/qwen_invention/results")
    ap.add_argument("--trigram", nargs=2, metavar=("FIXED_CSV", "INVENTING_CSV"), default=None,
                    help="trigram family masses on the fixed and inventing streams (Qwen schedule, split 0)")
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()
    results = args.results or run_dir("qwen_invention", "results")
    rows = {k: d for k, d in load_runs(results).items() if k[3] > 0}   # step 0 (few-shot base model) is not comparable
    trig = load_trigram(*args.trigram) if args.trigram else {}
    rng = np.random.default_rng(0)
    report = {"runs_found": sorted({f"{s}_{c}_seed{sd}" for s, c, sd, _ in rows}),
              "tests": {size: size_tests(rows, trig, size, rng, args.B) for size in SIZES}}
    with open(os.path.join(results, "qwen_invention_tests.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    trajectories({**rows, **trig}).to_csv(os.path.join(results, "qwen_invention_trajectories.csv"), index=False)
    bands(rows, args.B).to_csv(os.path.join(results, "qwen_invention_bands.csv"), index=False)
    table = start_end_table(rows)
    table.to_csv(os.path.join(results, "qwen_invention_table.csv"), index=False)
    print(table[table.family.isin(["H", "U"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
