"""A counting learner on the inventing corpora (Section 5, Figure D.2c).

    python -m discovery_distance.invention.counting --corpus inventing --split_seed 0
    python -m discovery_distance.invention.counting --corpus inventing --split_seed 0 --qwen_schedule

An interpolated Witten-Bell trigram with an add-one unigram base, over the solution tokens of the
training documents. It cannot generalise from one shortcut to another, so the difference between
corpora that it shows is what counting alone explains. The document mix changes only at debut steps,
so counts are built per segment of the schedule (500 steps x 256 documents drawn under the segment's
fixed mix) and scaled by the number of training steps each segment contributes before a checkpoint;
this is exact in expectation.

Writes the family masses in the same columns as evaluate.py, at the toy checkpoints (or, with
--qwen_schedule, the Qwen schedule: debuts at 150/300/700/1,200, batch 32, checkpoints 50..2000,
first 30 questions). Output: runs/invention/results/counting[_qwen]_<corpus>_sp<split>.csv.
"""
from __future__ import annotations

import argparse
import collections
import os
import time

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from .world import (
    DEBUT_STEPS_QWEN,
    DEBUT_STEPS_TOY,
    FAMILIES,
    PAD,
    TYPE_FAMILY,
    InventingConfig,
    InventingSampler,
    InventingWorld,
)


def segments(w, total):
    """(start, end) step ranges over which the document mix is fixed."""
    if w.icfg.corpus in ("inventing", "inventing2x"):
        cuts = sorted({0, total + 1} | {d for d in w.icfg.debut_steps if 0 < d <= total})
    else:
        cuts = [0, total + 1]
    return list(zip(cuts[:-1], cuts[1:]))


def count_segment(w, step, n_steps, batch, seed):
    """Unigram, bigram and trigram counts of solution tokens under the mix at `step`."""
    sampler = InventingSampler(w, seed=seed)
    uni, bi, tri = collections.Counter(), collections.Counter(), collections.Counter()
    for _ in range(n_steps):
        X, M = sampler.batch(batch, step)
        for row, m in zip(X, M):
            toks = [int(t) for t in row if t != PAD]
            for i in range(max(int(np.argmax(m > 0)), 2), len(toks)):
                a, b, c = toks[i - 2], toks[i - 1], toks[i]
                uni[c] += 1
                bi[(b, c)] += 1
                tri[(a, b, c)] += 1
    return uni, bi, tri


def weighted(parts):
    """Sum count tables with weights: parts = [(weight, (uni, bi, tri)), ...]."""
    U, B, T = collections.Counter(), collections.Counter(), collections.Counter()
    for wt, (u, b, t) in parts:
        if wt <= 0:
            continue
        for src, dst in ((u, U), (b, B), (t, T)):
            for k, v in src.items():
                dst[k] += wt * v
    return U, B, T


def witten_bell(U, B, T, V):
    """P(c | a, b) of the interpolated Witten-Bell trigram."""
    n_uni = sum(U.values())
    c_bi, t_bi, c_tri, t_tri = (collections.Counter() for _ in range(4))
    for (b, _), v in B.items():
        c_bi[b] += v
        t_bi[b] += 1
    for (a, b, _), v in T.items():
        c_tri[(a, b)] += v
        t_tri[(a, b)] += 1
    cache = {}

    def p_uni(c):
        return (U.get(c, 0.0) + 1.0) / (n_uni + V)

    def p_bi(b, c):
        n, C = t_bi.get(b, 0), c_bi.get(b, 0.0)
        return p_uni(c) if C == 0 else (B.get((b, c), 0.0) + n * p_uni(c)) / (C + n)

    def p_tri(a, b, c):
        if (a, b, c) not in cache:
            n, C = t_tri.get((a, b), 0), c_tri.get((a, b), 0.0)
            cache[(a, b, c)] = p_bi(b, c) if C == 0 else (T.get((a, b, c), 0.0) + n * p_bi(b, c)) / (C + n)
        return cache[(a, b, c)]
    return p_tri


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, choices=["fixed", "inventing", "varied", "inventing2x"])
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--model_seed", type=int, default=0)
    ap.add_argument("--steps_per_segment", type=int, default=500)
    ap.add_argument("--qwen_schedule", action="store_true")
    args = ap.parse_args()
    if args.qwen_schedule:
        batch, ckpts, max_items, debut = 32, [50, 100, 200, 500, 1000, 2000], 30, DEBUT_STEPS_QWEN
    else:
        batch, ckpts, max_items, debut = 256, [500, 1000, 2000, 4000, 8000, 12000], 40, DEBUT_STEPS_TOY
    t0 = time.time()
    w = InventingWorld(InventingConfig(split_seed=args.split_seed, corpus=args.corpus, debut_steps=debut))
    segs = segments(w, max(ckpts))
    counts = {s0: count_segment(w, s0, args.steps_per_segment, batch, seed=args.model_seed + 1000 + 17 * i)
              for i, (s0, _) in enumerate(segs)}
    print(f"counted {len(segs)} segment(s) in {time.time() - t0:.0f}s", flush=True)
    lines = w.def_lines()
    line_shortcut = np.array([c for _, c, _ in lines])
    ok = line_shortcut >= 0
    rows = []
    for ck in ckpts:
        parts = [(max(0, min(ck, s1 - 1) - max(s0, 1) + 1) / args.steps_per_segment, counts[s0]) for s0, s1 in segs]
        p_tri = witten_bell(*weighted(parts), w.vocab_size)
        by_context = {}   # a trigram sees the query only through its last two tokens
        for typ, pairs in w.test.items():
            for i, (s, t) in enumerate(pairs[:max_items]):
                q = w.query(s, t)
                if (q[-2], q[-1]) not in by_context:
                    p = np.empty(len(lines))
                    for j, (toks, _, _) in enumerate(lines):
                        a, b, prob = q[-2], q[-1], 1.0
                        for tok in toks:
                            prob *= p_tri(a, b, tok)
                            a, b = b, tok
                        p[j] = prob
                    by_context[(q[-2], q[-1])] = p
                p = by_context[(q[-2], q[-1])]
                pc = np.bincount(line_shortcut[ok], weights=p[ok], minlength=len(w.shortcuts))
                row = dict(corpus=args.corpus, split=args.split_seed, step=ck, type=typ, item=i,
                           p_def_any=float(p.sum()), **{f"mass_{f}": float(pc[w.members(f)].sum()) for f in FAMILIES})
                family = TYPE_FAMILY.get(typ)
                if family:
                    solving = w.solving_set_family(s, t, family)
                    row.update(family=family, n_solving=len(solving), solving_mass=float(pc[solving].sum()),
                               recognition=float(pc[solving].sum() / max(row[f"mass_{family}"], 1e-300)),
                               recognition_chance=len(solving) / len(w.members(family)))
                rows.append(row)
        print(f"step {ck} done ({time.time() - t0:.0f}s)", flush=True)
    name = f"counting{'_qwen' if args.qwen_schedule else ''}_{args.corpus}_sp{args.split_seed}.csv"
    pd.DataFrame(rows).to_csv(os.path.join(run_dir("invention", "results"), name), index=False)


if __name__ == "__main__":
    main()
