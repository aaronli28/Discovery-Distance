"""Pre-registered weight-decay test (Appendix A.4 "The optimizer sets the shape", Appendix B).

Three runs at a constant learning rate differ only in weight decay (0.1, 0.03, 0); see scripts/reaction.sh.

    python -m discovery_distance.reaction.weight_decay measure RW2c_wd0.1 RW2c_wd0.03 RW2c_wd0
    python -m discovery_distance.reaction.weight_decay analyze

`measure` teacher-forces each checkpoint in the pre-registered window on 40 gap questions (proposal bits
-log2 P(first line declares a never-used shortcut), recognition within the right direction) and 40 comb
questions (-log2 P(P_*'s canonical lines)). `analyze` fits per-question slopes of proposal bits against
log2(step) over each window and tests (item bootstrap, 4,000 resamples):
    H1  slope(wd 0) - slope(wd 0.1) over 12k-24k > 0
    H2  wd 0.1 plateaus: its interval contains 0 and its upper end is < 0.75 bits per doubling
    H3  wd 0 keeps rising: lower end > 0.75 bits per doubling
    H4  point estimates ordered wd 0 > wd 0.03 > wd 0.1
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..common.paths import ckpt_path, run_dir
from ..common.sampling import seq_log2p
from ..common.stats import bootstrap_mean, slope_per_doubling
from .measure import DefTable, load

WINDOWS = {"RW2c_wd0.1": [12000, 16000, 24000, 32000, 40000, 48000],
           "RW2c_wd0": [8000, 12000, 16000, 24000],
           "RW2c_wd0.03": [8000, 12000, 16000, 24000]}
FINAL_STEP = {"RW2c_wd0.1": 48000, "RW2c_wd0": 24000, "RW2c_wd0.03": 24000}


def per_question_path(run, step):
    return os.path.join(run_dir("reaction", "results"), f"wd_items_{run}_s{step}.csv")


def measure(run):
    for step in WINDOWS[run]:
        if os.path.exists(per_question_path(run, step)):
            continue
        model, w, _ = load(ckpt_path("reaction", run, step, final_step=FINAL_STEP[run]))
        defs = DefTable.of(w)
        proposal, recognition, comb_bits = [], [], []
        for s, t in w.test["gap"][:40]:
            p = 2.0 ** seq_log2p(model, w.query(s, t), defs.tokens)
            p_solving = p[defs.mask(w.solving_set(s, t))].sum()
            proposal.append(-np.log2(p[defs.mask(w.new)].sum()))
            recognition.append(p_solving / p[defs.mask(w.right_direction(s, t))].sum())
        for s, t in w.test["comb"][:40]:
            p = 2.0 ** seq_log2p(model, w.query(s, t), defs.tokens)
            comb_bits.append(-np.log2(p[defs.mask(w.pstar_shortcuts(s, t)) & defs.canonical].sum()))
        pd.DataFrame(dict(run=run, step=step, item=np.arange(40), proposal_bits=proposal,
                          recognition=recognition)).to_csv(per_question_path(run, step), index=False)
        print(f"{run} step {step}: proposal {np.mean(proposal):.2f} bits, recognition {np.mean(recognition):.2f}, "
              f"comb DEF {np.mean(comb_bits):.2f} bits", flush=True)


def window(run, steps):
    """Questions x steps matrix of proposal bits, or None if a checkpoint is missing."""
    paths = [per_question_path(run, s) for s in steps]
    if not all(map(os.path.exists, paths)):
        return None
    return np.stack([pd.read_csv(p).sort_values("item").proposal_bits.values for p in paths], 1)


def analyze():
    rng = np.random.default_rng(0)
    res = {}
    for run, steps in WINDOWS.items():
        M = window(run, steps)
        if M is None:
            print(f"{run}: window incomplete")
            continue
        res[run] = bootstrap_mean(slope_per_doubling(M, steps), 4000, rng)
        m, lo, hi = res[run]
        print(f"{run}: late slope {m:+.2f} [{lo:+.2f}, {hi:+.2f}] bits per doubling over steps {steps}")
    common = [12000, 16000, 24000]
    A, B = window("RW2c_wd0", common), window("RW2c_wd0.1", common)
    if A is not None and B is not None:
        m, lo, hi = bootstrap_mean(slope_per_doubling(A, common) - slope_per_doubling(B, common), 4000, rng)
        print(f"H1 slope(wd 0) - slope(wd 0.1), 12k-24k: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
              f"{'supported' if lo > 0 else 'not supported'}")
    if "RW2c_wd0.1" in res:
        _, lo, hi = res["RW2c_wd0.1"]
        print(f"H2 wd 0.1 plateaus: {'supported' if lo <= 0 <= hi and hi < 0.75 else 'not supported'}")
    if "RW2c_wd0" in res:
        print(f"H3 wd 0 keeps rising: {'supported' if res['RW2c_wd0'][1] > 0.75 else 'not supported'}")
    if len(res) == 3:
        print("H4 ordering wd 0 > wd 0.03 > wd 0.1:", res["RW2c_wd0"][0] > res["RW2c_wd0.03"][0] > res["RW2c_wd0.1"][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("runs", nargs="+", choices=list(WINDOWS))
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "measure":
        for run in args.runs:
            measure(run)
    else:
        analyze()


if __name__ == "__main__":
    main()
