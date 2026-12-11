"""Bits to propose each shortcut family, for one inventing-corpus checkpoint (Section 5, Appendix D).

    python -m discovery_distance.invention.evaluate --ckpt runs/invention/ckpt/inventing_sp0_s4000.pt [--gate]

For the first --max_items questions of every type, the probability of every possible first line is
teacher-forced and summed per shortcut family:
    mass_X = P(first line declares a shortcut of family X | q),   X in C, D1..D4, U, H,
and B_X = -log2 mass_X are the "bits to propose" of Figure 2 and Table D.1 (taken on the question
type that needs X: gap for H, gapU for U, gapDk for Dk). On gap types, recognition is the share of
the family's mass on shortcuts that solve the question, against the chance |solving| / |family|.
With --gate (final checkpoints): success with each solving canonical DEF line of the question's own
family forced (4 symbols x N_gate samples), and with P_*'s C line forced on comb questions.
Output: runs/invention/results/<ckpt>_families.csv.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from ..common.paths import run_dir
from ..common.sampling import seq_log2p
from ..reaction.measure import DefTable, forced, load
from ..reaction.world import N_SYMBOLS, OVER_BUDGET
from .world import FAMILIES, TYPE_FAMILY


def forced_success(model, w, s, t, shortcuts, n):
    defs = [w.def_tokens(c, m) for c in shortcuts for m in range(N_SYMBOLS)]
    succ, status = forced(model, w, s, t, defs, n)
    return dict(gate_succ=float(succ.mean()), gate_over_budget=float(np.mean(status == OVER_BUDGET)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max_items", type=int, default=40)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--N_gate", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, w, ck = load(args.ckpt)
    defs = DefTable.of(w)
    members = {f: w.members(f) for f in FAMILIES}
    rows, t0 = [], time.time()
    for typ, pairs in w.test.items():
        for i, (s, t) in enumerate(pairs[:args.max_items]):
            p = 2.0 ** seq_log2p(model, w.query(s, t), defs.tokens)
            pc = defs.per_shortcut(p, len(w.shortcuts))
            row = dict(type=typ, item=i, s=str(tuple(s)), t=str(tuple(t)), step=ck["step"],
                       p_def_any=float(p.sum()), p_def_not_shortcut=float(p[defs.shortcut == -2].sum()),
                       **{f"mass_{f}": float(pc[members[f]].sum()) for f in FAMILIES})
            family = TYPE_FAMILY.get(typ)
            if family:
                solving = w.solving_set_family(s, t, family)
                row.update(family=family, n_solving=len(solving), family_size=len(members[family]),
                           solving_mass=float(pc[solving].sum()),
                           recognition=float(pc[solving].sum() / max(row[f"mass_{family}"], 1e-300)),
                           recognition_chance=len(solving) / len(members[family]))
                if args.gate and solving:
                    row.update(forced_success(model, w, s, t, solving, args.N_gate))
            if args.gate and typ == "comb":
                row.update(forced_success(model, w, s, t, w.pstar_shortcuts(s, t), args.N_gate))
            row.update({f"pc_{c}": float(pc[c]) for c in range(len(w.shortcuts))})
            rows.append(row)
        print(f"{typ} done ({time.time() - t0:.0f}s)", flush=True)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    out = os.path.join(run_dir("invention", "results"), f"{tag}_families.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
