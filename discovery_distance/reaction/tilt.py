"""Tilting the first line toward shortcuts the corpus never writes (Section 4 P4, Appendix B, Figure B.1c).

    python -m discovery_distance.reaction.tilt --runs RW2 RW2r1 RW2s2 RW2r2

The tilted decoder multiplies the probability of a set of first lines by 2^beta, renormalises, and then
continues by ordinary sampling. Its success probabilities follow exactly from evaluate.py's measurements:

    Z(q) = 1 + (2^beta - 1) * p_tilted(q)
    gap:        P_beta(D | q) = 2^beta * p_strat(q) / Z(q)   (every solving line is tilted)
    comb/base:  P_beta(D | q) >= P(D | q) / Z(q)            (ignores successes through tilted lines)

Two tilted sets:
  * label-free: every DEF line the corpus never writes (non-canonical orders, never-used shortcuts,
    lines that declare no shortcut) - all a practitioner could know;
  * family: the never-used family's lines (needs to know the family; an upper reference).
beta is chosen without gap labels: the largest value keeping >= 99% of base and comb success.
Writes runs/reaction/results/tilt.csv (one row per run, step and tilt) and the beta sweep tilt_sweep.csv.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..common.paths import items_path, run_dir
from ..common.stats import coverage

STEPS = [500, 1000, 2000, 4000, 8000, 12000]
BETAS = np.arange(0, 30.5, 0.5)
TILTS = {"label_free": "p_def_absent", "family": "p_def_new"}


def sweep(items: pd.DataFrame, column: str) -> pd.DataFrame:
    gap, other, comb = items[items.type == "gap"], items[items.type != "gap"], items[items.type == "comb"]
    p_gap = gap.p_strat.fillna(0).clip(lower=0)
    rows = []
    for b in BETAS:
        z_gap, z_other, z_comb = (1 + (2 ** b - 1) * d[column] for d in (gap, other, comb))
        p = np.minimum(2 ** b * p_gap / z_gap, 1)
        rows.append(dict(beta=b, retain=float((1 / z_other).mean()), comb_success=float((comb.succ / comb.N / z_comb).mean()),
                         cov1024=coverage(p, 1024), cov16384=coverage(p, 16384)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["RW2", "RW2r1", "RW2s2", "RW2r2"])
    ap.add_argument("--keep", type=float, default=0.99, help="share of base and comb success that must be kept")
    args = ap.parse_args()
    rows, sweeps = [], []
    for run in args.runs:
        for step in STEPS:
            items = pd.read_csv(items_path("reaction", run, step))
            for tilt, column in TILTS.items():
                sw = sweep(items, column)
                best = sw[sw.retain >= args.keep].iloc[-1]
                untilted = sw.iloc[0]
                rows.append(dict(run=run, step=step, tilt=tilt, beta=best.beta, retain=best.retain,
                                 comb_success_untilted=untilted.comb_success, comb_success=best.comb_success,
                                 cov1024_untilted=untilted.cov1024, cov1024=best.cov1024,
                                 cov16384_untilted=untilted.cov16384, cov16384=best.cov16384))
                if step == STEPS[-1]:
                    sweeps.append(sw.assign(run=run, tilt=tilt))
    out = pd.DataFrame(rows)
    early = out[out.step == STEPS[0]].set_index(["run", "tilt"]).cov16384_untilted
    final = out[out.step == STEPS[-1]].set_index(["run", "tilt"])
    final["recovered_share"] = (final.cov16384 - final.cov16384_untilted) / (early - final.cov16384_untilted)
    results = run_dir("reaction", "results")
    out.to_csv(os.path.join(results, "tilt.csv"), index=False)
    pd.concat(sweeps).to_csv(os.path.join(results, "tilt_sweep.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"Final checkpoint, beta chosen to keep >= {args.keep:.0%} of base and comb success:")
    print(final[["beta", "comb_success_untilted", "comb_success", "cov16384_untilted", "cov16384",
                 "recovered_share"]].round(3).to_string())


if __name__ == "__main__":
    main()
