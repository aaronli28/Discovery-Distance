"""Decoding controls (Corollary 6, Section 4 P4, Appendix B).

Truncation:
    python -m discovery_distance.reaction.decoding truncation --ckpts runs/reaction/ckpt/RW2_s500.pt ...
  For each gap question, every solving DEF line is teacher-forced and we ask whether each of its tokens
  survives top-p (0.9, 0.95, 0.99) or min-p (0.02, 0.05, 0.1) truncation. A gap question is reachable
  under a decoder iff at least one solving line survives entirely (necessary, since every solution of a
  gap question declares a never-used shortcut). Control: P_*'s own DEF lines on comb questions.
  Output: runs/reaction/results/truncation_<run>.csv.

Temperature:
    python -m discovery_distance.reaction.decoding temperature --ckpt runs/reaction/ckpt/RW2.pt --temps 1 1.5 2
  For each temperature T: unforced success on every question type (the imitation cost of raising T) and,
  on gap questions, the exact stratified P_T(D | q) under the tempered sampler.
  Output: runs/reaction/results/temperature_<ckpt>.csv.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from ..common.paths import run_dir
from ..common.sampling import DEVICE, seq_log2p
from .measure import DefTable, forced, load, sample

TOP_P = [0.9, 0.95, 0.99]
MIN_P = [0.02, 0.05, 0.1]


@torch.no_grad()
def survives(model, q, lines, bs=1024) -> dict:
    """For equal-length continuations: decoder name -> bool array (every token kept)."""
    out = []
    for s in range(0, len(lines), bs):
        chunk = lines[s:s + bs]
        x = torch.tensor([q + c for c in chunk], device=DEVICE)
        p = torch.softmax(model(x)[:, len(q) - 1:-1].float(), -1)
        p_tok = p.gather(2, x[:, len(q):, None])[..., 0]
        mass_above = (p * (p > p_tok[..., None])).sum(-1)     # nucleus keeps a token iff this is < top_p
        ratio = p_tok / p.max(-1).values
        r = {f"topp{tp}": (mass_above < tp).all(1).cpu().numpy() for tp in TOP_P}
        r.update({f"minp{mp}": (ratio >= mp).all(1).cpu().numpy() for mp in MIN_P})
        out.append(r)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def truncation(ckpts, max_items):
    rows = []
    for path in ckpts:
        model, w, ck = load(path)
        defs = DefTable.of(w)
        for typ in ["comb", "gap"]:
            for s, t in w.test[typ][:max_items]:
                target = w.solving_set(s, t) if typ == "gap" else w.pstar_shortcuts(s, t)
                idx = np.nonzero(defs.mask(target))[0]
                if not len(idx):
                    continue
                by_len = {}
                for i in idx:
                    by_len.setdefault(len(defs.tokens[i]), []).append(i)
                reach = {}
                for ii in by_len.values():
                    for k, v in survives(model, w.query(s, t), [defs.tokens[i] for i in ii]).items():
                        reach[k] = reach.get(k, False) or bool(v.any())
                rows.append(dict(ckpt=os.path.basename(path), step=int(ck["step"]), type=typ,
                                 s=str(tuple(s)), t=str(tuple(t)), n_lines=len(idx), **reach))
        df = pd.DataFrame([r for r in rows if r["ckpt"] == os.path.basename(path)])
        print(path, df.groupby("type")[[c for c in df if c.startswith(("topp", "minp"))]].mean().round(3).to_string(),
              flush=True)
    run = os.path.basename(ckpts[0]).split("_s")[0].removesuffix(".pt")
    pd.DataFrame(rows).to_csv(os.path.join(run_dir("reaction", "results"), f"truncation_{run}.csv"), index=False)


def temperature(path, temps, N, N_strat, max_items, seed):
    torch.manual_seed(seed)
    model, w, _ = load(path)
    defs = DefTable.of(w)
    rows = []
    for T in temps:
        for typ, pairs in w.test.items():
            for s, t in pairs[:max_items]:
                ok, sc, _, _ = sample(model, w, s, t, N, temp=T)
                r = dict(T=T, type=typ, s=str(tuple(s)), t=str(tuple(t)), N=N, succ=int(ok.sum()),
                         frac_sampled_new=float(np.isin(sc, w.new).mean()))
                if typ == "gap":
                    p = 2.0 ** seq_log2p(model, w.query(s, t), defs.tokens, temp=T)
                    idx = np.nonzero(defs.mask(w.solving_set(s, t)))[0]
                    succ, _ = forced(model, w, s, t, [defs.tokens[i] for i in idx], N_strat, temp=T)
                    p_strat = float((p[idx] * succ.mean(1)).sum())
                    r.update(p_def_new=float(p[defs.mask(w.new)].sum()), p_def_solving=float(p[idx].sum()),
                             p_strat=p_strat,
                             p_strat_lb_if_zero=float(p[idx].sum() * (1 - 0.05 ** (1 / (len(idx) * N_strat)))))
                rows.append(r)
            sub = [r for r in rows if r["T"] == T and r["type"] == typ]
            print(f"T={T} {typ}: success {np.mean([r['succ'] / r['N'] for r in sub]):.3f}", flush=True)
    tag = os.path.splitext(os.path.basename(path))[0]
    pd.DataFrame(rows).to_csv(os.path.join(run_dir("reaction", "results"), f"temperature_{tag}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("truncation")
    a.add_argument("--ckpts", nargs="+", required=True)
    a.add_argument("--max_items", type=int, default=40)
    b = sub.add_parser("temperature")
    b.add_argument("--ckpt", required=True)
    b.add_argument("--temps", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    b.add_argument("--N", type=int, default=256)
    b.add_argument("--N_strat", type=int, default=32)
    b.add_argument("--max_items", type=int, default=40)
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "truncation":
        truncation(args.ckpts, args.max_items)
    else:
        temperature(args.ckpt, args.temps, args.N, args.N_strat, args.max_items, args.seed)


if __name__ == "__main__":
    main()
