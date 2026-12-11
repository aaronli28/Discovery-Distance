"""Measure one graph-world checkpoint on the held-out questions (Appendix C, Figure C.1).

    python -m discovery_distance.graph.evaluate --ckpt runs/graph/ckpt/XM3_s1000.pt
    python -m discovery_distance.graph.evaluate --ckpt runs/graph/ckpt/XM3.pt --matrix

Per question (first --max_items of each type), written to runs/graph/results/<ckpt>_items.csv:
  * distance S_M = -log2 P_M(D | q) from N unforced samples at temperature 1, with a Clopper-Pearson
    interval (a censored lower bound when no sample succeeds);
  * exact KL(P_* || P_M | q) and cross-entropy over P_*'s support, by teacher forcing;
  * exact first-line masses over all 144 DEF lines: any shortcut, a known one, a never-used one
    (p_def_new) and a solving one (p_def_solving; invention bits are -log2 p_def_solving);
  * the first-token logit gap (top-1 minus top-2 logit, nats) and the parameter norm;
  * comb questions: success with P_*'s own DEF lines forced (p_D_given_pstar_def);
  * gap questions: the exact stratified distance
        P_M(D | q) = sum over solving DEF lines u of P_M(u | q) P_M(D | q, u)
    (p_strat, S_strat; S_strat_lb_if_zero is the one-sided bound when no forced sample succeeds), and
    the mean success with a solving line forced (p_D_given_solving_def, the gate's numerator).
With --matrix, every shortcut's DEF line (symbol 0) is forced on every gap question, N_hint samples
each, written to <ckpt>_matrix.csv.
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
from ..common.sampling import DEVICE, seq_log2p
from ..common.stats import surprisal_ci
from .measure import forced, load, sample
from .world import INVALID_EDGE, N_SYMBOLS, OVER_BUDGET

SCORE_BATCH = 4096   # continuations per teacher-forcing batch


def measure_question(model, w, typ, A, B, N, N_strat, param_norm) -> dict:
    q = w.query(A, B)
    C = len(w.shortcuts)
    ok, sc, _, status = sample(model, w, A, B, N)
    k = int(ok.sum())
    solving = w.solving_set(A, B) if typ == "gap" else []
    support = w.pstar_support(A, B)
    if support:
        ps = np.array([p for p, _ in support])
        lpm = seq_log2p(model, q, [t for _, t in support], bs=SCORE_BATCH)
        kl_bits, ce_bits = float(np.sum(ps * (np.log2(ps) - lpm))), float(-np.sum(ps * lpm))
    else:
        kl_bits = ce_bits = np.nan
    ld = seq_log2p(model, q, w.def_lines(), bs=SCORE_BATCH).reshape(C, N_SYMBOLS)
    p_def = (2.0 ** ld).sum(1)
    with torch.no_grad():
        logits = model(torch.tensor([q], device=DEVICE))[0, -1].float()
    top2 = torch.topk(logits, 2).values.cpu().numpy()
    row = dict(type=typ, A=A, B=B, d=int(w.dist[A, B]), N=N, succ=k, **surprisal_ci(k, N),
               KL_star_bits=kl_bits, CE_star_bits=ce_bits,
               p_def_any=float(p_def.sum()), p_def_known=float(p_def[w.known].sum()),
               p_def_new=float(p_def[w.new].sum()), p_def_solving=float(p_def[solving].sum()) if solving else 0.0,
               frac_def_new_sampled=float(np.isin(sc, w.new).mean()),
               frac_def_known_sampled=float(np.isin(sc, w.known).mean()),
               n_solving=len(solving), st_over_budget=float(np.mean(status == OVER_BUDGET)),
               st_invalid=float(np.mean(status == INVALID_EDGE)),
               param_norm=param_norm, first_logit_gap_nats=float(top2[0] - top2[1]))
    if typ == "comb":
        lines = [(c, m) for c in w.pstar_shortcuts(A, B) for m in range(N_SYMBOLS)]
        succ, _ = forced(model, w, A, B, [w.def_tokens(c, m) for c, m in lines], N_strat)
        row["p_D_given_pstar_def"] = float(succ.mean())
        row["p_def_pstar"] = float(sum(2.0 ** ld[c, m] for c, m in lines))
    if typ == "gap" and solving:
        lines = [(c, m) for c in solving for m in range(N_SYMBOLS)]
        succ, _ = forced(model, w, A, B, [w.def_tokens(c, m) for c, m in lines], N_strat)
        p_line = succ.mean(1)
        mass = np.array([2.0 ** ld[c, m] for c, m in lines])
        p_strat = float((mass * p_line).sum())
        row.update(p_strat=p_strat, S_strat=-math.log2(p_strat) if p_strat > 0 else np.inf,
                   p_D_given_solving_def=float(p_line.mean()),
                   S_strat_lb_if_zero=float(-math.log2(mass.sum() * (1 - 0.05 ** (1 / (len(lines) * N_strat))))))
    return row


def forcing_matrix(model, w, A, B, N_hint) -> list:
    """Success with each shortcut's DEF line forced (never-used first, then known) on gap question (A, B)."""
    shortcuts = w.new + w.known
    solving = w.solving_set(A, B)
    succ, _ = forced(model, w, A, B, [w.def_tokens(c, 0) for c in shortcuts], N_hint)
    return [dict(A=A, B=B, shortcut=c, known=c in w.known, solving=c in solving, succ_h=int(s.sum()), N_hint=N_hint,
                 **{f"{k}_h": v for k, v in surprisal_ci(int(s.sum()), N_hint).items()})
            for c, s in zip(shortcuts, succ)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--N", type=int, default=512, help="unforced samples per question")
    ap.add_argument("--N_strat", type=int, default=64, help="forced samples per DEF line")
    ap.add_argument("--max_items", type=int, default=30)
    ap.add_argument("--matrix", action="store_true", help="also force every shortcut on every gap question")
    ap.add_argument("--N_hint", type=int, default=64, help="forced samples per matrix cell")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, w, ck = load(args.ckpt)
    param_norm = float(torch.sqrt(sum((p.float() ** 2).sum() for p in model.parameters())).item())
    rows, matrix, t0 = [], [], time.time()
    for typ, pairs in w.test.items():
        for A, B in pairs[:args.max_items]:
            rows.append(measure_question(model, w, typ, A, B, args.N, args.N_strat, param_norm))
            if args.matrix and typ == "gap":
                matrix += forcing_matrix(model, w, A, B, args.N_hint)
        print(f"{typ}: mean S = {np.mean([r['S'] for r in rows if r['type'] == typ]):.2f} bits "
              f"({time.time() - t0:.0f}s)", flush=True)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    out = run_dir("graph", "results")
    pd.DataFrame(rows).to_csv(os.path.join(out, f"{tag}_items.csv"), index=False)
    if matrix:
        pd.DataFrame(matrix).to_csv(os.path.join(out, f"{tag}_matrix.csv"), index=False)
    print("wrote", os.path.join(out, f"{tag}_items.csv"))


if __name__ == "__main__":
    main()
