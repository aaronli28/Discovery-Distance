"""Measure one reaction-world checkpoint on the held-out questions (Section 4, Eq. 1).

    python -m discovery_distance.reaction.evaluate --ckpt runs/reaction/ckpt/RW2_s1000.pt

Per question (first --max_items of each type), written to runs/<experiment>/results/<ckpt>_items.csv:
  * distance S_M = -log2 P_M(D | q) from N unforced samples at temperature 1, with a Clopper-Pearson
    interval (a censored lower bound when no sample succeeds);
  * exact first-line masses by teacher forcing over every possible DEF line: any DEF line, a known
    shortcut, a never-used shortcut (p_def_new: the proposal term A = -log2 p_def_new), a solving one,
    a never-used one in the right direction, P_*'s own shortcuts, any line the corpus never writes
    (p_def_absent: everything but canonical known lines), and the mass on each shortcut (pc_<id>);
  * comb questions: success with P_*'s own canonical DEF line forced;
  * gap questions: the exact stratified distance
        P_M(D | q) = sum over solving DEF lines u of P_M(u | q) P_M(D | q, u),
    with P_M(u | q) teacher-forced and P_M(D | q, u) from N_strat forced samples per line. Dividing by
    the solving mass gives the execution term of Eq. (1).
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from ..common.paths import run_dir
from ..common.sampling import seq_log2p
from ..common.stats import surprisal_ci
from .measure import DefTable, forced, load, sample
from .world import INVALID_STATE, MALFORMED, OVER_BUDGET, WRONG_END


def measure_question(model, w, defs: DefTable, typ, s, t, N, N_strat) -> dict:
    q = w.query(s, t)
    ok, sc, _, status = sample(model, w, s, t, N)
    k = int(ok.sum())
    p = 2.0 ** seq_log2p(model, q, defs.tokens)
    solving = w.solving_set(s, t) if typ == "gap" else []
    right_dir = w.right_direction(s, t)
    pstar = w.pstar_shortcuts(s, t)
    row = dict(type=typ, s=str(tuple(s)), t=str(tuple(t)), L=int(np.abs(np.array(t) - np.array(s)).sum()),
               N=N, succ=k, **surprisal_ci(k, N),
               p_def_any=float(p.sum()), p_def_known=float(p[defs.mask(w.known)].sum()),
               p_def_new=float(p[defs.mask(w.new)].sum()), p_def_solving=float(p[defs.mask(solving)].sum()),
               p_def_right_dir=float(p[defs.mask(right_dir)].sum()), p_def_pstar=float(p[defs.mask(pstar)].sum()),
               p_def_not_shortcut=float(p[defs.shortcut == -2].sum()),
               p_def_absent=float(p[~(defs.mask(w.known) & defs.canonical)].sum()),
               n_solving=len(solving), n_right_dir=len(right_dir), n_new=len(w.new),
               frac_sampled_new=float(np.isin(sc, w.new).mean()),
               frac_sampled_known=float(np.isin(sc, w.known).mean()),
               over_budget=float(np.mean(status == OVER_BUDGET)), invalid=float(np.mean(status == INVALID_STATE)),
               malformed=float(np.mean(status == MALFORMED)), wrong_end=float(np.mean(status == WRONG_END)))
    for c, mass in enumerate(defs.per_shortcut(p, len(w.shortcuts))):
        row[f"pc_{c}"] = float(mass)
    if typ == "comb":
        idx = np.nonzero(defs.mask(pstar) & defs.canonical)[0]
        succ, _ = forced(model, w, s, t, [defs.tokens[i] for i in idx], N_strat)
        row["p_D_given_pstar_def"] = float(succ.mean())
    if typ == "gap" and solving:
        idx = np.nonzero(defs.mask(solving))[0]
        succ, st = forced(model, w, s, t, [defs.tokens[i] for i in idx], N_strat)
        p_line = succ.mean(1)
        mass = p[idx]
        p_strat = float((mass * p_line).sum())
        n_total = len(idx) * N_strat
        row.update(p_strat=p_strat, S_strat=-math.log2(p_strat) if p_strat > 0 else np.inf,
                   S_strat_lb_if_zero=float(-math.log2(mass.sum() * (1 - 0.05 ** (1 / n_total)))),
                   p_D_given_solving_def=float(p_line[defs.canonical[idx]].mean()),
                   p_D_given_solving_def_weighted=float(p_strat / mass.sum()),
                   forced_over_budget=float(np.mean(st[defs.canonical[idx]] == OVER_BUDGET)))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--N", type=int, default=512, help="unforced samples per question")
    ap.add_argument("--N_strat", type=int, default=64, help="forced samples per DEF line")
    ap.add_argument("--max_items", type=int, default=40)
    ap.add_argument("--types", default="base,comb,gap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, w, ck = load(args.ckpt)
    defs = DefTable.of(w)
    rows, t0 = [], time.time()
    for typ in args.types.split(","):
        for s, t in w.test[typ][:args.max_items]:
            rows.append(measure_question(model, w, defs, typ, s, t, args.N, args.N_strat))
        sub = [r for r in rows if r["type"] == typ]
        print(f"{typ}: mean S = {np.mean([r['S'] for r in sub]):.2f} bits "
              f"({time.time() - t0:.0f}s)", flush=True)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    out = os.path.join(run_dir("invention" if w.kind == "inventing" else "reaction", "results"), f"{tag}_items.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
