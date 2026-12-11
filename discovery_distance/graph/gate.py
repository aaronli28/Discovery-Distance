"""The forced-shortcut results of the graph world (Appendix C).

    python -m discovery_distance.graph.gate [--runs XM3 ...] [--matrix_run XM3]

The pre-registered gate asks whether the model can use a never-used shortcut once its DEF line is
written down: forcing a solving never-used DEF line on gap questions must succeed at least 0.5x as
often as forcing P_*'s own (known) DEF line on comb questions. Both success rates come from
`graph.evaluate` (p_D_given_solving_def on gap questions, p_D_given_pstar_def on comb questions;
mean over the 4 symbols and over items). The gate was pre-registered for XM3 and is checked at each
of its checkpoints; the other runs are reported alongside.

The forcing matrix (`graph.evaluate --matrix`) forces each of the 36 shortcuts on each gap question;
we count successes in solving never-used cells and in the others (placebo never-used and known).
Writes runs/graph/results/gate.csv and prints the matrix counts.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from ..common.paths import run_dir
from .analyze import INTERPOLATING, STEPS, items

THRESHOLD = 0.5


def gate_table(runs, results=None) -> pd.DataFrame:
    rows = []
    for run in runs:
        for s in STEPS:
            d = items(run, s, results)
            new = d[d.type == "gap"].p_D_given_solving_def.mean()
            known = d[d.type == "comb"].p_D_given_pstar_def.mean()
            rows.append(dict(run=run, step=s, success_new_forced=new, success_known_forced=known,
                             ratio=new / known, passes=bool(new / known >= THRESHOLD)))
    return pd.DataFrame(rows)


def matrix_counts(path) -> dict:
    m = pd.read_csv(path)
    useful = m.solving & ~m.known
    return dict(n_questions=int(m[["A", "B"]].drop_duplicates().shape[0]), n_shortcuts=int(m.shortcut.nunique()),
                solving_cells=int(useful.sum()), solving_successes=int(m.succ_h[useful].sum()),
                other_cells=int((~useful).sum()), other_successes=int(m.succ_h[~useful].sum()),
                placebo_new_cells=int((~m.solving & ~m.known).sum()), known_cells=int(m.known.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=INTERPOLATING)
    ap.add_argument("--matrix_run", default="XM3", help="checkpoint whose forcing matrix to summarise (final step)")
    args = ap.parse_args()
    res = run_dir("graph", "results")
    runs = [r for r in args.runs if os.path.exists(os.path.join(res, f"{r}_items.csv"))]
    t = gate_table(runs)
    t.to_csv(os.path.join(res, "gate.csv"), index=False)
    print(t.round(3).to_string(index=False))
    for run, g in t.groupby("run", sort=False):
        passing = g.step[g.passes].tolist()
        print(f"{run}: gate {'passes at steps ' + str(passing) if passing else 'fails at every checkpoint'}; "
              f"final step {g.success_new_forced.iloc[-1]:.2f} vs {g.success_known_forced.iloc[-1]:.2f}")
    path = os.path.join(res, f"{args.matrix_run}_matrix.csv")
    if os.path.exists(path):
        print("forcing matrix:", matrix_counts(path))


if __name__ == "__main__":
    main()
