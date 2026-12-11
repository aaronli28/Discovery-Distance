"""Counting learners on the exact training stream of a transformer run (Proposition 4, Figure 1c).

    python -m discovery_distance.reaction.counting --world_seed 0 --model_seed 0 [--held_out triad]

The counters see the very batches the transformer saw (same corpus sampler and seed, 256
solutions per step, solution positions only) and are read off at steps 500, 1k, 2k, 4k, 8k, 12k:
  * WB2..WB6: interpolated Witten-Bell of order n (context length n - 1) with an add-one unigram base;
  * WBinf:    the same recursion with unbounded context (deeper contexts are used once seen);
  * PPMC:     PPM with escape method C and symbol exclusion, unbounded order.
A counter cannot tell one unseen shortcut from another, so it is the reference for how fast a
learner that only counts should recede.

For every gap question and model: invention bits (-log2 of the mass on solving DEF lines),
proposal bits (any never-used shortcut), the mass on writing any DEF line, and the mass on each
shortcut. Output: runs/reaction/results/counting_w{ws}m{ms}[_triad]_items.csv (+ _pc.npz).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from .world import PAD, CorpusSampler, ReactionConfig, ReactionWorld

BATCH = 256
STEPS = [500, 1000, 2000, 4000, 8000, 12000]
MAX_CTX = 16                 # covers the whole prefix of every DEF-line position
ORDERS = [2, 3, 4, 5, 6]
M64 = (1 << 64) - 1
PMUL = 0x9E3779B97F4A7C15
SALT = 0xD6E8FEB86659FD93


def context_hashes(seq):
    """Hash of the length-k context ending at the end of seq, for k = 0..MAX_CTX (None if too short)."""
    out, h, pk = [0], 0, 1
    for k in range(1, MAX_CTX + 1):
        if k > len(seq):
            out.append(None)
            continue
        h = (h + (seq[-k] + 1) * pk) & M64
        pk = (pk * PMUL) & M64
        out.append(h ^ ((k * SALT) & M64))
    return out


class StreamCounts:
    """Next-token counts for every context that can occur while writing a DEF line after a test query."""

    def __init__(self, world: ReactionWorld, questions):
        self.V = world.vocab_size
        lines = world.def_lines()
        self.prefixes, index = [], {}
        for toks, _, _ in lines:
            for j in range(len(toks)):
                if tuple(toks[:j]) not in index:
                    index[tuple(toks[:j])] = len(self.prefixes)
                    self.prefixes.append(tuple(toks[:j]))
        self.line_shortcut = np.array([c for _, c, _ in lines])
        self.by_len = {}
        for i, (toks, _, _) in enumerate(lines):
            self.by_len.setdefault(len(toks), []).append(i)
        self.by_len = {L: (np.array(ix), np.stack([[index[tuple(lines[i][0][:j])] for j in range(L)] for i in ix]),
                           np.stack([lines[i][0] for i in ix])) for L, ix in self.by_len.items()}
        hashes = [[context_hashes(list(world.query(s, t)) + list(p)) for p in self.prefixes] for s, t in questions]
        self.contexts = np.array(sorted({x for hs in hashes for row in hs for x in row if x is not None}), np.uint64)
        self.item_ctx = []
        for hs in hashes:
            a = np.full((len(self.prefixes), MAX_CTX + 1), -1, np.int64)
            for i, row in enumerate(hs):
                for k, x in enumerate(row):
                    if x is not None:
                        a[i, k] = int(np.searchsorted(self.contexts, np.uint64(x)))
            self.item_ctx.append(a)
        self.counts = np.zeros(len(self.contexts) * self.V, np.int64)
        self._pk = [np.uint64(pow(PMUL, k - 1, 1 << 64)) for k in range(1, MAX_CTX + 1)]
        self._sk = [np.uint64((k * SALT) & M64) for k in range(MAX_CTX + 1)]
        self._buffer = []

    def add(self, X, M):
        """Count every (context, next token) pair at solution positions of a batch."""
        L = int((X != PAD).sum(1).max())
        X, M = X[:, :L].astype(np.uint64), M[:, :L] > 0
        h = np.zeros_like(X)
        target, pos, nc = X.astype(np.int64), np.arange(L)[None], len(self.contexts)
        for k in range(MAX_CTX + 1):
            if k >= 1:
                with np.errstate(over="ignore"):
                    h[:, k:] += (X[:, :L - k] + np.uint64(1)) * self._pk[k - 1]
            valid = M & (pos >= k)
            keys = (h ^ self._sk[k])[valid] if k else np.zeros(int(valid.sum()), np.uint64)
            ii = np.searchsorted(self.contexts, keys)
            ii[ii >= nc] = 0
            hit = self.contexts[ii] == keys
            self._buffer.append(ii[hit] * self.V + target[valid][hit])

    def flush(self):
        if self._buffer:
            u, c = np.unique(np.concatenate(self._buffer), return_counts=True)
            self.counts[u] += c
            self._buffer.clear()

    def distributions(self, item: int) -> dict:
        """Next-token distributions (n_prefixes, V) of every counter for one question."""
        V, ci = self.V, self.item_ctx[item]
        cnt = self.counts.reshape(len(self.contexts), V)
        G = np.where(ci[..., None] >= 0, cnt[np.maximum(ci, 0)], 0).astype(float)    # (prefix, k, V)
        C, T = G.sum(2), (G > 0).sum(2)
        out = {}
        p = (G[:, 0] + 1.0) / (C[:, :1] + V)
        for k in range(1, MAX_CTX + 1):
            pk = (G[:, k] + T[:, k:k + 1] * p) / np.maximum(C[:, k:k + 1] + T[:, k:k + 1], 1)
            p = np.where((C[:, k] > 0)[:, None], pk, p)
            if k + 1 in ORDERS:
                out[f"WB{k + 1}"] = p.copy()
        out["WBinf"] = p
        n = G.shape[0]
        P, mass, excluded = np.zeros((n, V)), np.ones(n), np.zeros((n, V), bool)
        for k in range(MAX_CTX, -1, -1):
            g = np.where(excluded, 0.0, G[:, k])
            Ck, Tk = g.sum(1), (g > 0).sum(1)
            active = Ck > 0
            den = np.where(active, Ck + Tk, 1.0)
            P += np.where(active[:, None], mass[:, None] * g / den[:, None], 0.0)
            mass = np.where(active, mass * Tk / den, mass)
            excluded |= G[:, k] > 0
        P += mass[:, None] * (~excluded) / np.maximum((~excluded).sum(1), 1)[:, None]
        out["PPMC"] = P
        return out

    def line_probs(self, P) -> np.ndarray:
        """Probability of every DEF line under next-token distributions P."""
        lp = np.zeros(len(self.line_shortcut))
        for ix, rows, toks in self.by_len.values():
            lp[ix] = np.log2(np.maximum(P[rows, toks], 1e-300)).sum(1)
        return 2.0 ** lp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world_seed", type=int, default=0)
    ap.add_argument("--model_seed", type=int, default=0, help="the transformer run whose stream is counted")
    ap.add_argument("--held_out", default="pair", choices=["pair", "triad"])
    args = ap.parse_args()
    w = ReactionWorld(ReactionConfig(seed=args.world_seed, held_out=args.held_out))
    tag = f"w{args.world_seed}m{args.model_seed}" + ("" if args.held_out == "pair" else f"_{args.held_out}")
    questions = w.test["gap"]
    t0 = time.time()
    counts = StreamCounts(w, questions)
    is_new = np.isin(counts.line_shortcut, w.new)
    sampler = CorpusSampler(w, seed=args.model_seed + 1000)
    rows, per_shortcut = [], {}
    for step in range(1, STEPS[-1] + 1):
        counts.add(*sampler.batch(BATCH))
        if step % 25 == 0 or step in STEPS:
            counts.flush()
        if step not in STEPS:
            continue
        for i, (s, t) in enumerate(questions):
            solving = np.isin(counts.line_shortcut, w.solving_set(s, t))
            for name, P in counts.distributions(i).items():
                pr = counts.line_probs(P)
                rows.append(dict(model=name, step=step, item=i, s=str(tuple(s)), t=str(tuple(t)),
                                 inv=-np.log2(pr[solving].sum()), any_new=-np.log2(pr[is_new].sum()),
                                 p_def_any=pr.sum(), n_solving=int(len(w.solving_set(s, t))), n_new=len(w.new)))
                ok = counts.line_shortcut >= 0
                per_shortcut[(name, step, i)] = np.bincount(counts.line_shortcut[ok], weights=pr[ok],
                                                            minlength=len(w.shortcuts))
        means = pd.DataFrame([r for r in rows if r["step"] == step]).groupby("model")[["inv", "any_new"]].mean()
        print(f"[{tag}] step {step} ({time.time() - t0:.0f}s)\n{means.round(2).T.to_string()}", flush=True)
    out = run_dir("reaction", "results")
    pd.DataFrame(rows).to_csv(os.path.join(out, f"counting_{tag}_items.csv"), index=False)
    keys = sorted(per_shortcut)
    np.savez_compressed(os.path.join(out, f"counting_{tag}_pc.npz"),
                        keys=np.array([f"{a}|{b}|{c}" for a, b, c in keys]),
                        pc=np.stack([per_shortcut[k] for k in keys]))


if __name__ == "__main__":
    main()
