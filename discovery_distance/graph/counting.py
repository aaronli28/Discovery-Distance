"""Counting imitators on the graph-world corpus: Witten-Bell n-gram models (Appendix C, Figure C.1b).

    python -m discovery_distance.graph.counting [--max_order 6]

A Witten-Bell interpolated n-gram model is the rational "evidence of absence" baseline:
    P(w | h) = (c(h, w) + T(h) P(w | h')) / (c(h) + T(h)),
with T(h) the number of distinct continuations seen after h, backing off to an add-one unigram.
Counts come from exactly the documents and positions `graph.train` trains on: the first 500 batches
of 256 documents of the XM3 sampler (world seed 0, data seed 1000), positions with a training loss
only. Counts at step s are those counts scaled by s / 500, which is exact in expectation because P_*
never emits the unseen events (their counts stay 0) while the distinct-continuation counts saturate.

For every order 2..max_order and step it writes the invention bits -log2 sum P(DEF line of a solving
shortcut | q) and the any-new bits -log2 sum P(DEF line of a never-used shortcut | q), averaged over
the first 30 gap questions, to runs/graph/results/counting.csv. The trigram is the paper's counter.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from .world import N_SYMBOLS, PAD, GraphConfig, GraphSampler, GraphWorld

BATCH, COUNT_STEPS = 256, 500
STEPS = [500, 1000, 2000, 4000, 8000, 12000]


def count_ngrams(world, max_order, seed=1000):
    """counts[k][(context of k-1 tokens, token)] over the training positions of the first COUNT_STEPS batches."""
    sampler = GraphSampler(world, seed=seed)
    counts = [Counter() for _ in range(max_order + 1)]
    for _ in range(COUNT_STEPS):
        X, M = sampler.batch(BATCH)
        for row, m in zip(X, M):
            toks = [int(t) for t in row if t != PAD]
            lo = int(np.argmax(m > 0)) if m.any() else len(toks)
            for i in range(max(lo, 2), len(toks)):
                for k in range(1, max_order + 1):
                    if i - (k - 1) < 0:
                        break
                    counts[k][(tuple(toks[i - k + 1:i]), toks[i])] += 1
    return counts


class WittenBell:
    """Witten-Bell n-gram probabilities with every count multiplied by `scale`."""

    def __init__(self, counts, order, vocab_size, scale):
        self.counts, self.order, self.V, self.scale = counts, order, vocab_size, scale
        self.context_count = [Counter() for _ in range(order + 1)]
        self.context_types = [Counter() for _ in range(order + 1)]
        for k in range(2, order + 1):
            for (c, _), v in counts[k].items():
                self.context_count[k][c] += v
                self.context_types[k][c] += 1
        self.n_tokens = sum(counts[1].values())

    def prob(self, ctx, t, k=None):
        k = self.order if k is None else k
        s = self.scale
        if k == 1:
            return (self.counts[1].get(((), t), 0) * s + 1.0) / (self.n_tokens * s + self.V)
        c = tuple(ctx[-(k - 1):])
        C = self.context_count[k].get(c, 0)
        if C == 0:
            return self.prob(ctx, t, k - 1)
        T = self.context_types[k][c]
        return (self.counts[k].get((c, t), 0) * s + T * self.prob(ctx, t, k - 1)) / (C * s + T)

    def seq_prob(self, prefix, seq):
        ctx, p = list(prefix), 1.0
        for t in seq:
            p *= self.prob(ctx, t)
            ctx.append(t)
        return p


def invention_bits(lm, world, gap_pairs):
    """Mean invention bits and any-new bits of an n-gram model over gap questions."""
    inv, any_new = [], []
    for A, B in gap_pairs:
        q = world.query(A, B)
        solving = sum(lm.seq_prob(q, world.def_tokens(c, m)) for c in world.solving_set(A, B) for m in range(N_SYMBOLS))
        new = sum(lm.seq_prob(q, world.def_tokens(c, m)) for c in world.new for m in range(N_SYMBOLS))
        inv.append(-np.log2(solving))
        any_new.append(-np.log2(new))
    return float(np.mean(inv)), float(np.mean(any_new))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max_order", type=int, default=6)
    ap.add_argument("--n_items", type=int, default=30)
    args = ap.parse_args()
    world = GraphWorld(GraphConfig(seed=0))
    gap_pairs = world.test["gap"][:args.n_items]
    counts = count_ngrams(world, args.max_order)
    rows = []
    for order in range(2, args.max_order + 1):
        for s in STEPS:
            inv, any_new = invention_bits(WittenBell(counts, order, world.vocab_size, s / COUNT_STEPS), world, gap_pairs)
            rows.append(dict(order=order, step=s, inv=inv, any_new=any_new))
        d = pd.DataFrame(rows[-len(STEPS):])
        rate = np.diff(d.inv) / np.diff(np.log2(d.step))
        print(f"order {order}: invention bits {np.round(d.inv.values, 2)}, per doubling {np.round(rate, 2)}", flush=True)
    out = os.path.join(run_dir("graph", "results"), "counting.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
