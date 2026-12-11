"""Figure C.1: graph-world gap discoveries recede with training.

    python -m discovery_distance.graph.figure

(a) XM3: mean gap distance (stratified estimate; censored items at their one-sided bound), invention
    bits, and comb and base distance; grey: gap distance of the other interpolating runs.
(b) Invention bits (solid) and any-new-DEF bits (dashed) for XM3 and the label-smoothed XM3ls, against
    the Witten-Bell trigram counter.
(c) First-token logit gap on gap queries, all runs.
Inputs as `graph.analyze` (graph_by_step.csv is recomputed); writes runs/graph/results/fig_graph.pdf.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.paths import run_dir  # noqa: E402
from .analyze import STEPS, by_step  # noqa: E402

VERMILION, BLUE, GREEN, ORANGE, PURPLE, BLACK, GREY = (
    "#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#000000", "#9a9a9a")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    res = run_dir("graph", "results")
    t = {r: by_step(r) for r in ["XM3", "XM3s2", "XM3r1", "XM3L", "XM3wd5", "XM3ls"]}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.6, "lines.markersize": 4.5})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))

    a = ax[0]
    for r, ls in [("XM3s2", "-"), ("XM3r1", "--"), ("XM3L", "-."), ("XM3wd5", ":")]:
        a.plot(STEPS, t[r].gap_S, ls, c=GREY, lw=0.9, zorder=1, label=f"gap $S_M$, {r}")
    x = t["XM3"]
    a.plot(STEPS, x.gap_S, "o-", c=VERMILION, label="gap $S_M$, XM3")
    a.plot(STEPS, x.inv, "s--", c=ORANGE, label="gap: invention bits")
    a.plot(STEPS, x.comb_S, "^-", c=BLUE, label="comb $S_M$")
    a.plot(STEPS, x.base_S, "v-", c=GREEN, label="base $S_M$")
    a.set_ylim(-1, 41)
    a.set_ylabel("bits (mean over items)")
    a.set_title("(a) XM3: gap questions recede", fontsize=9)

    b = ax[1]
    counter = pd.read_csv(os.path.join(res, "counting.csv")).query("order == 3").set_index("step")
    b.plot(STEPS, counter.loc[STEPS, "inv"], "D:", c=BLACK, label="counting (WB trigram)")
    for r, c, m, lab in [("XM3", VERMILION, "o", "CE (XM3)"), ("XM3ls", BLUE, "s", "label smooth. (XM3ls)")]:
        b.plot(STEPS, t[r].inv, m + "-", c=c, label=lab + ": invention")
        b.plot(STEPS, t[r].any_new, m + "--", c=c, alpha=0.55, mfc="none", label=lab + ": any new DEF")
    b.set_ylim(6, 43)
    b.set_ylabel("bits (30 gap questions)")
    b.set_title("(b) invention bits by imitator", fontsize=9)

    c = ax[2]
    for r, col, m in [("XM3", VERMILION, "o"), ("XM3s2", GREEN, "+"), ("XM3r1", PURPLE, "x"),
                      ("XM3L", BLACK, "D"), ("XM3wd5", ORANGE, "v"), ("XM3ls", BLUE, "s")]:
        c.plot(STEPS, t[r].logit_gap, m + "-", c=col, label=r)
    c.set_ylim(0.8, 9.5)
    c.set_ylabel("first-token logit gap (nats)")
    c.set_title("(c) logit gap on gap queries", fontsize=9)

    for x in ax:
        x.set_xscale("log", base=2)
        x.set_xticks(STEPS)
        x.set_xticklabels(["0.5k", "1k", "2k", "4k", "8k", "12k"])
        x.minorticks_off()
        x.set_xlabel("training step")
        x.grid(alpha=0.25, lw=0.5)
        x.legend(fontsize=6.8, frameon=False, loc="upper left", ncol=2 if x is c else 1)
    plt.tight_layout()
    out = os.path.join(res, "fig_graph.pdf")
    plt.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
