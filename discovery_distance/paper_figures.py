"""Draw the paper's figures from the measurements under runs/ (nothing is simulated).

    python -m discovery_distance.paper_figures [names...]      # default: all; output in runs/figures/

  reaction        Figure 1    reaction world: proposal vs selection, distance, counters, Qwen2.5
  invention       Figure 2    bits to propose an A+B shortcut per corpus: toy and Qwen2.5
  coverage        Figure B.1  best-of-N coverage along training (both worlds) and the final-checkpoint trade-off
  graph           Figure C.1  graph world (drawn by discovery_distance.graph.figure)
  corpora         Figure D.1  share of documents using a debut shortcut, per corpus
  toy_invention   Figure D.2  toy models: what the inventing corpus changes
  decomposition   Figure D.3  toy models: proposing, choosing and executing, per corpus
  qwen_families   Figure D.4  every Qwen2.5 inventing-corpus run, family by family

A figure whose inputs are missing is skipped with a message.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common.paths import items_path, run_dir, runs_root  # noqa: E402
from .common.stats import coverage  # noqa: E402

INK, INK2, GRID = "#222222", "#6b6b6b", "#e4e4e4"
VERM, BLUE, GREEN, PURPLE, GREY = "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#9a9a9a"
CORPUS = {"fixed": ("#257de0", "o", "Fixed"), "inventing": ("#f47230", "s", "Inventing"),
          "varied": ("#00b894", "^", "Varied"), "inventing2x": ("#f2a600", "D", "Inventing, 2$\\times$ rate")}
TOY_STEPS = [500, 1000, 2000, 4000, 8000, 12000]
TOY_LABELS = ["0.5k", "1k", "2k", "4k", "8k", "12k"]
QWEN_STEPS = [50, 100, 200, 500, 1000, 2000]
QWEN_LABELS = ["50", "100", "200", "500", "1k", "2k"]
MAIN_RUNS = ["RW2", "RW2r1", "RW2s2", "RW2r2"]
MARKER = {"RW2": "o", "RW2r1": "s", "RW2s2": "^", "RW2r2": "D"}
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "legend.fontsize": 6.2,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "lines.linewidth": 1.2, "lines.markersize": 3.0, "pdf.fonttype": 42})


def out_path(name):
    d = os.path.join(runs_root(), "figures")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + ".pdf")


def log_x(ax, steps, labels):
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps, labels)
    ax.minorticks_off()


def reaction_series():
    """Per main run: a DataFrame indexed by step with the curves of Figure 1 (a)-(c)."""
    from .reaction.analyze import comb_distance, load_run
    out = {}
    for run in MAIN_RUNS:
        D = load_run(run)
        if len(D) < len(TOY_STEPS):
            continue
        rows = []
        for s in TOY_STEPS:
            items, T = D[s]
            base = items[items.type == "base"]
            rows.append(dict(step=s, propose=T.A.mean(), choose=(T.invention - T.A).mean(), invention=T.invention.mean(),
                             chance_all=(-np.log2(items[items.type == "gap"].n_solving / 28)).mean(),
                             chance_dir=(-np.log2(T.chance)).mean(), gap_S=T.S.mean(), comb_S=comb_distance(items),
                             base_S=(-np.log2((base.succ / base.N).clip(lower=0.5 / base.N))).mean()))
        out[run] = pd.DataFrame(rows).set_index("step")
    return out


# ----------------------------------------------------------------------------------------- Figure 1
def fig_reaction():
    series = reaction_series()
    if not series:
        return print("reaction: no reaction-world measurements yet")
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.8), gridspec_kw={"width_ratios": [1, 1, 1.05, 1]})
    a, b, c, d = ax
    first = next(iter(series))
    for run, h in series.items():
        lab = run == first
        a.plot(TOY_STEPS, h.propose, MARKER[run] + "-", c=VERM, alpha=0.85, label="propose any never-used" if lab else None)
        a.plot(TOY_STEPS, h.choose, MARKER[run] + "-", c=BLUE, alpha=0.85, label="pick a solving one" if lab else None)
        b.plot(TOY_STEPS, h.gap_S, MARKER[run] + "-", c=VERM, alpha=0.85, label="gap questions" if lab else None)
        b.plot(TOY_STEPS, h.comb_S, MARKER[run] + "-", c=GREEN, alpha=0.85, label="combinational" if lab else None)
        b.plot(TOY_STEPS, h.base_S, MARKER[run] + ":", c=GREY, alpha=0.9, label="base" if lab else None)
        c.plot(TOY_STEPS, h.invention, MARKER[run] + "-", c=VERM, alpha=0.85)
    a.axhline(series[first].chance_all.iloc[0], c=BLUE, ls="--", lw=0.8, label="picking at random")
    a.axhline(np.mean([h.chance_dir.loc[500] for h in series.values()]), c=BLUE, ls=":", lw=0.9,
              label="random, right direction")
    a.set_ylim(0, 21), a.set_ylabel("bits (40 gap questions)"), a.set_title("(a) proposal vs. selection")
    b.set_ylim(-0.5, 21), b.set_ylabel("distance $S_M$ (bits)"), b.set_title("(b) distance to a solution")
    f = os.path.join(run_dir("reaction", "results"), "counting_w0m0_items.csv")
    if os.path.exists(f):
        inv = pd.read_csv(f).query("item < 40").groupby(["model", "step"]).inv.mean().unstack()
        for i, n in enumerate([2, 3, 4, 5, 6]):
            c.plot(TOY_STEPS, inv.loc[f"WB{n}", TOY_STEPS], "-", c=INK, alpha=0.25 + 0.15 * i, lw=0.8)
            c.text(12000 * 1.1, inv.loc[f"WB{n}", 12000], f"order {n}", fontsize=5.4, va="center", color=INK2)
        c.plot(TOY_STEPS, inv.loc["PPMC", TOY_STEPS], "--", c=PURPLE, lw=1.1)
    c.text(560, 19, "transformers", fontsize=6.2, color=VERM)
    c.set_ylim(0, 85), c.set_xlim(420, 26000), c.set_ylabel("invention bits"), c.set_title("(c) vs. counting imitators")
    qwen = qwen_reaction_summary()
    for size, col in zip(["0.5B", "1.5B", "3B"], ["#F2A285", VERM, "#7A2E00"]):
        if size in qwen:
            d.plot(QWEN_STEPS, qwen[size].loc[QWEN_STEPS], "o-", c=col, label=f"Qwen2.5-{size}")
    d.set_ylim(0, 14), d.set_ylabel("bits to propose any never-used"), d.set_title("(d) Qwen2.5 (2 seeds)")
    log_x(d, QWEN_STEPS, ["50", "", "200", "500", "1k", "2k"])
    d.set_xlabel("fine-tuning step")
    for x in (a, b, c):
        log_x(x, TOY_STEPS, ["0.5k", "1k", "2k", "4k", "", "12k"])
        x.set_xlabel("training step")
    for x in (a, b, d):
        x.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.2)
    plt.tight_layout(w_pad=0.5)
    plt.savefig(out_path("fig_reaction"))
    plt.close()


def qwen_reaction_summary() -> dict:
    """Qwen2.5 on the reaction world: size -> mean proposal bits by fine-tuning step (seeds averaged)."""
    out = {}
    for size in ["0.5B", "1.5B", "3B"]:
        f = os.path.join(run_dir("qwen_reaction", "results"), f"Q{size}_summary.csv")
        if os.path.exists(f):
            s = pd.read_csv(f)
            out[size] = s[s.step > 0].groupby("step").gap_new_bits.mean()   # step 0 is the few-shot base model
    return out


# ----------------------------------------------------------------------------------------- Figure B.1
def fig_coverage():
    series = {}
    for run in MAIN_RUNS:
        if all(os.path.exists(items_path("reaction", run, s)) for s in TOY_STEPS):
            rows = []
            for s in TOY_STEPS:
                d = pd.read_csv(items_path("reaction", run, s))
                comb = d[d.type == "comb"]
                rows.append(dict(step=s, cov=coverage(d[d.type == "gap"].p_strat, 16384),
                                 comb=float((comb.succ / comb.N).mean())))
            series[run] = pd.DataFrame(rows)
    graph = os.path.join(run_dir("graph", "results"), "graph_by_step.csv")
    graph = pd.read_csv(graph).query("run in ['XM3', 'XM3s2', 'XM3r1', 'XM3L']") if os.path.exists(graph) else None
    if not series:
        return print("coverage: no reaction-world measurements yet")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    colors = dict(zip(MAIN_RUNS, [VERM, "#E69F00", PURPLE, INK]))
    for run, s in series.items():
        ax[0].plot(s.step, s["cov"], MARKER[run] + "-", c=colors[run], label=run)
        ax[1].plot(s.step, s.comb, MARKER[run] + "-", c=colors[run])
    if graph is not None:
        for (run, g), col, mk in zip(graph.groupby("run"), ["#56B4E9", GREEN, BLUE, GREY], "osv^"):
            ax[0].plot(g.step, g.cov_16384, mk + "--", c=col, mfc="white", label=run)
            ax[1].plot(g.step, g.comb_success, mk + "--", c=col, mfc="white")
    for a, title in zip(ax[:2], ["(a) gap items found, $N$ = 16,384", "(b) comb. success"]):
        log_x(a, TOY_STEPS, ["0.5k", "1k", "2k", "4k", "8k", "12k"])
        a.set_xlabel("training step"), a.set_title(title), a.set_ylim(0, 1.04)
    ax[0].set_ylabel("fraction")
    tradeoff(ax[2], colors)
    ax[2].legend(handles=[plt.Line2D([], [], c=INK, ls="-", label="solid: reaction"),
                          plt.Line2D([], [], c=INK, ls="--", label="dashed: graph")]
                 + ax[0].get_legend_handles_labels()[0], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    plt.savefig(out_path("fig_coverage"))
    plt.close()


def tradeoff(ax, colors):
    """Final checkpoint: coverage at N = 16,384 against error on comb questions, for each decoder."""
    R = run_dir("reaction", "results")
    sweep_f, tilt_f = os.path.join(R, "tilt_sweep.csv"), os.path.join(R, "tilt.csv")
    if not (os.path.exists(sweep_f) and os.path.exists(tilt_f)):
        return
    sweep, tilt = pd.read_csv(sweep_f), pd.read_csv(tilt_f)
    for run, col in colors.items():
        fam = sweep[(sweep.run == run) & (sweep.tilt == "family")]
        if not len(fam):
            continue
        ax.plot(1 - fam.comb_success, fam.cov16384, "-", c=col, lw=1)
        t = tilt[(tilt.run == run) & (tilt.step == 12000)].set_index("tilt")
        ax.plot(1 - t.loc["family", "comb_success_untilted"], t.loc["family", "cov16384_untilted"], "x", c=col, ms=6)
        ax.plot(1 - t.loc["label_free", "comb_success"], t.loc["label_free", "cov16384"], "o", c=col, mfc="white", ms=5)
        f = os.path.join(R, f"temperature_{run}.csv")
        if os.path.exists(f):
            temp = pd.read_csv(f)
            for T in (1.5, 2.0):
                g = temp[temp["T"] == T]
                comb = g[g.type == "comb"]
                ax.plot(1 - (comb.succ / comb.N).mean(), coverage(g[g.type == "gap"].p_strat, 16384), "s", c=col, ms=4)
        early = pd.read_csv(items_path("reaction", run, 1000))
        comb = early[early.type == "comb"]
        ax.plot(1 - (comb.succ / comb.N).mean(), coverage(early[early.type == "gap"].p_strat, 16384), "*", c=col, ms=7)
    ax.set_xscale("log"), ax.invert_xaxis(), ax.set_ylim(0, 1.04)
    ax.set_xlabel("1 $-$ comb. success (log; better $\\rightarrow$)"), ax.set_title("(c) final ckpt: gap found vs. imitation")


# ----------------------------------------------------------------------------------------- Figure 2
def qwen_family_bits(size, corpus, family):
    """Seed-averaged bits to propose `family` on its own questions, with 95% question-bootstrap bands
    (qwen/analyze_invention.py); None if that run is absent."""
    f = os.path.join(run_dir("qwen_invention", "results"), "qwen_invention_bands.csv")
    if not os.path.exists(f):
        return None
    b = pd.read_csv(f)
    b = b[(b["size"] == size) & (b.corpus == corpus) & (b.family == family)].set_index("step")
    if not len(b):
        return None
    b = b.loc[QWEN_STEPS]
    return b.bits.to_numpy(), b.lo.to_numpy(), b.hi.to_numpy()


def fig_invention():
    traj_f = os.path.join(run_dir("invention", "results"), "trajectories.csv")
    if not os.path.exists(traj_f):
        return print("invention: run discovery_distance.invention.analyze first")
    t = pd.read_csv(traj_f).query("model == 'transformer' and type == 'gap'")
    fig, ax = plt.subplots(1, 5, figsize=(7.0, 1.95), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
    a = ax[0]
    for corpus, (col, mk, lab) in CORPUS.items():
        g = t[t.corpus == corpus]
        if not len(g):
            continue
        for _, gg in g.groupby("split"):
            a.plot(TOY_STEPS, gg.set_index("step").bits.loc[TOY_STEPS], "-", c=col, lw=0.4, alpha=0.35)
        a.plot(TOY_STEPS, g.groupby("step").bits.mean().loc[TOY_STEPS], mk + "-", c=col, lw=1.4, label=lab, zorder=3)
    for s in (1500, 3000, 6000, 10000):
        a.axvline(s, color=INK2, lw=0.5, ls=":", zorder=0)
    log_x(a, TOY_STEPS, ["0.5k", "1k", "2k", "4k", "", "12k"])
    a.set_title("(a) toy, 4 splits"), a.set_xlabel("training step"), a.set_ylim(3, 17)
    a.set_ylabel("bits to propose\nan A+B shortcut")
    for j, size in enumerate(["0.5B", "1.5B", "3B", "7B"]):
        x = ax[j + 1]
        for corpus in ["fixed", "inventing", "varied"]:
            r = qwen_family_bits(size, corpus, "H")
            if r is None:
                continue
            col, mk, lab = CORPUS[corpus]
            x.fill_between(QWEN_STEPS, r[1], r[2], color=col, alpha=0.15, lw=0)
            x.plot(QWEN_STEPS, r[0], mk + "-", c=col, lw=1.3, label=lab)
        for s in (150, 300, 700, 1200):
            x.axvline(s, color=INK2, lw=0.5, ls=":", zorder=0)
        x.set_title(f"({'bcde'[j]}) Qwen {size}{', 1 seed' if size == '7B' else ''}")
        log_x(x, QWEN_STEPS, ["50", "", "200", "500", "1k", "2k"])
        x.set_xlabel("fine-tuning step"), x.set_ylim(3, 17)
        if j:
            x.set_yticklabels([])
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.3, label=lab) for c, m, lab in CORPUS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(w_pad=0.4, rect=(0, 0.075, 1, 1))
    plt.savefig(out_path("fig_invention"))
    plt.close()


# ----------------------------------------------------------------------------------------- Figure D.1
def fig_corpora():
    from .invention.world import DEBUT_STEPS_TOY, RATE
    steps = np.arange(0, 12001, 10)
    n_in_use = np.array([7 * sum(s >= d for d in DEBUT_STEPS_TOY) for s in steps])
    share = {"inventing2x": 200 * RATE * n_in_use, "varied": 100 * RATE * 28 + 0 * steps,
             "inventing": 100 * RATE * n_in_use, "fixed": 0 * steps}
    labels = {"inventing2x": "Inventing at 2$\\times$ rate", "varied": "Varied: all 64 from step 0",
              "inventing": "Inventing: 7 new shortcuts at each of 4 steps", "fixed": "Fixed: 36 shortcuts throughout"}
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    for corpus, y in share.items():
        ax.plot(steps, y, color=CORPUS[corpus][0], drawstyle="steps-post", label=labels[corpus], lw=1.8)
    for k, d in enumerate(DEBUT_STEPS_TOY):
        ax.axvline(d, color=INK2, lw=0.6, ls=":", zorder=0)
        ax.text(d + 120, 23.2, f"batch {k + 1}", fontsize=6.5, color=INK2, va="top")
    ax.set_xlim(0, 12000), ax.set_ylim(-0.8, 24)
    ax.set_ylabel("% of documents using\na shortcut from a batch")
    ax.set_xlabel("training step (toy schedule; Qwen: batches at 150, 300, 700, 1,200 of 2,000)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.savefig(out_path("fig_corpora"), bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------------------- Figures D.2, D.3
def toy_family_frames(corpus):
    """split -> per-question family measurements of a toy corpus (model seed 0), with the A, B, C terms."""
    from .invention.analyze import load_transformer
    from .invention.world import InventingConfig, InventingWorld
    out = {}
    for split in range(4):
        d = load_transformer(corpus, split)
        if d is None:
            continue
        w = InventingWorld(InventingConfig(split_seed=split, corpus=corpus))
        g = d[d.type == "gap"].copy()
        right = [w.right_direction(eval(s), eval(t)) for s, t in zip(g.s, g.t)]
        g["mass_right_dir"] = [r[[f"pc_{c}" for c in rd]].sum() for (_, r), rd in zip(g.iterrows(), right)]
        g["A"] = -np.log2(g.mass_H)
        g["B"] = -np.log2(g.mass_right_dir / g.mass_H)
        g["C"] = -np.log2(g.solving_mass / g.mass_right_dir)
        g["B_chance"] = -np.log2(np.array([len(r) for r in right]) / 28)
        g["C_chance"] = -np.log2(g.n_solving / np.array([len(r) for r in right]))
        out[split] = (d, g)
    return out


def mean_by_step(frames, column, typ=None):
    """Thick line (mean over splits) and thin lines (single splits) of a per-question column."""
    per = {}
    for split, (d, g) in frames.items():
        src = g if typ is None else d[d.type == typ]
        per[split] = src.groupby("step")[column].mean().loc[TOY_STEPS]
    return pd.DataFrame(per).mean(1), per


def fig_toy_invention():
    frames = {c: toy_family_frames(c) for c in ("fixed", "inventing")}
    if not frames["inventing"]:
        return print("toy_invention: no toy family measurements yet")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.0))
    fig.subplots_adjust(wspace=0.35)
    a, b, c = ax
    m, per = mean_by_step(frames["inventing"], "A")
    for v in per.values():
        a.plot(TOY_STEPS, v, "-", c=VERM, lw=0.4, alpha=0.35)
    a.plot(TOY_STEPS, m, "o-", c=VERM, lw=1.4, label="propose any A+B shortcut ($A$)")
    for f in frames["inventing"].values():
        f[1]["BC"] = f[1].B + f[1].C
    m, per = mean_by_step(frames["inventing"], "BC")
    for v in per.values():
        a.plot(TOY_STEPS, v, "-", c=BLUE, lw=0.4, alpha=0.35)
    a.plot(TOY_STEPS, m, "o-", c=BLUE, lw=1.4, label="pick a solving one, given\nit proposes one ($B + C$)")
    a.plot(TOY_STEPS, mean_by_step(frames["fixed"], "A")[0], "--", c=GREY, label="$A$ on the fixed corpus")
    chance = np.mean([(-np.log2(g.n_solving / 28)).mean() for _, g in frames["inventing"].values()])
    a.axhline(chance, c=BLUE, ls=":", lw=0.9, label="$B + C$ by random guessing")
    a.set_title("(a) Inventing corpus"), a.set_ylabel("bits (lower = closer)")
    shades = ["#f2b7a0", "#e8875a", "#d4602a", "#7a2e00"]
    for k, (col, deb) in enumerate(zip(shades, (1500, 3000, 6000, 10000))):
        m, _ = mean_by_step(frames["inventing"], f"B_D{k + 1}", typ=f"gapD{k + 1}")
        b.plot(TOY_STEPS, m, "o-", c=col, label=f"batch {k + 1}, first appears at {deb / 1000:g}k")
        b.axvline(deb, color=col, lw=0.8, ls=":")
    b.set_title("(b) New batches"), b.set_ylabel("bits to propose the batch")
    traj_f = os.path.join(run_dir("invention", "results"), "trajectories.csv")
    if os.path.exists(traj_f):
        t = pd.read_csv(traj_f).query("type == 'gap'")
        for corpus, model, style, col in (("fixed", "transformer", "o--", INK), ("fixed", "counter", "--", GREY),
                                          ("inventing", "transformer", "o-", VERM), ("inventing", "counter", "-", GREY)):
            g = t[(t.corpus == corpus) & (t.model == model)].groupby("step").bits.mean().loc[TOY_STEPS]
            c.plot(TOY_STEPS, g, style, c=col, label=f"{'transformer' if model == 'transformer' else 'trigram counter'}, {corpus} corpus")
    c.set_title("(c) vs a counting model"), c.set_ylabel("bits to propose any A+B shortcut"), c.set_ylim(0, 32)
    for x in ax:
        log_x(x, TOY_STEPS, ["0.5k", "1k", "2k", "4k", "8k", "12k"])
        x.set_xlabel("training step (log scale)")
        x.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=5.8)
    plt.savefig(out_path("fig_toy_invention"), bbox_inches="tight")
    plt.close()


def fig_decomposition():
    corpora = ("fixed", "inventing", "varied")
    frames = {c: toy_family_frames(c) for c in corpora}
    if not frames["inventing"]:
        return print("decomposition: no toy family measurements yet")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for x, corpus in zip(ax, corpora):
        for column, col, lab in (("A", VERM, "$A$: propose any A+B shortcut"),
                                 ("B", BLUE, "$B$: it moves the right species, given $A$"),
                                 ("C", GREEN, "$C$: it is a solving one, given $B$")):
            m, per = mean_by_step(frames[corpus], column)
            for v in per.values():
                x.plot(TOY_STEPS, v, "-", c=col, lw=0.4, alpha=0.35)
            x.plot(TOY_STEPS, m, "o-", c=col, lw=1.4, label=lab)
        for column, col, lab in (("B_chance", BLUE, "$B$ by random guessing"), ("C_chance", GREEN, "$C$ by random guessing")):
            x.axhline(np.mean([g[column].mean() for _, g in frames[corpus].values()]), c=col, ls=":", lw=0.9, label=lab)
        execution = []
        for split in frames[corpus]:
            f = os.path.join(run_dir("invention", "results"), f"{corpus}_sp{split}_items.csv")
            if os.path.exists(f):
                g = pd.read_csv(f).query("type == 'gap'")
                execution.append(np.nanmean(-np.log2(np.where(g.p_strat > 0, g.p_strat, np.nan) / g.p_def_solving)))
        if execution:
            x.plot([12000] * len(execution), execution, "D", c=PURPLE, ms=3, alpha=0.5)
            x.plot(12000, np.mean(execution), "D", c=PURPLE, ms=6, label="$E$: complete the solution (final step only)")
        x.set_title(f"({'abc'[corpora.index(corpus)]}) {CORPUS[corpus][2]} corpus")
        log_x(x, TOY_STEPS, ["0.5k", "1k", "2k", "4k", "8k", "12k"])
        x.set_xlabel("training step (log scale)")
    ax[0].set_ylabel("bits (lower = closer)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    plt.savefig(out_path("fig_decomposition"), bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------------------- Figure D.4
QWEN_FAMILIES = [("gap", "H", "A+B shortcuts", INK, "o"), ("gapU", "U", "shortcuts never used anywhere", GREY, "v"),
                 ("gapD1", "D1", "batch 1 (appears at step 150)", "#c4a8f0", "s"), ("gapD2", "D2", "batch 2 (step 300)", "#9572e0", "s"),
                 ("gapD3", "D3", "batch 3 (step 700)", "#6a43c4", "s"), ("gapD4", "D4", "batch 4 (step 1,200)", "#3f1f8a", "s")]


def fig_qwen_families():
    sizes, corpora = ["0.5B", "1.5B", "3B", "7B"], ["fixed", "inventing", "varied"]
    fig, axs = plt.subplots(len(sizes), 3, figsize=(6.3, 8.3), sharey=True, constrained_layout=True)
    drawn = False
    for i, size in enumerate(sizes):
        for j, corpus in enumerate(corpora):
            ax = axs[i, j]
            for _, fam, lab, col, mk in QWEN_FAMILIES:
                r = qwen_family_bits(size, corpus, fam)
                if r is None:
                    continue
                drawn = True
                ax.fill_between(QWEN_STEPS, r[1], r[2], color=col, alpha=0.10, lw=0)
                ax.plot(QWEN_STEPS, r[0], "-" + mk, color=col, ms=3.2, mec="white", mew=0.5,
                        lw=1.6 if fam == "H" else 1.1, label=lab)
                if corpus == "inventing" and fam.startswith("D"):
                    ax.axvline({"D1": 150, "D2": 300, "D3": 700, "D4": 1200}[fam], color=col, lw=0.8, ls=":")
            if not ax.lines:
                ax.axis("off")
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", color=INK2)
                continue
            log_x(ax, QWEN_STEPS, QWEN_LABELS)
            ax.set_ylim(0, 19)
            if i == 0:
                ax.set_title(f"{CORPUS[corpus][2]} corpus")
            if j == 0:
                ax.set_ylabel(f"Qwen2.5-{size}{' (1 seed)' if size == '7B' else ''}\nbits to propose")
            if i == len(sizes) - 1:
                ax.set_xlabel("fine-tuning step (log)")
    if not drawn:
        plt.close(fig)
        return print("qwen_families: no Qwen inventing-corpus measurements yet")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    plt.savefig(out_path("fig_qwen_families"))
    plt.close()


def fig_graph():
    import subprocess
    subprocess.run([sys.executable, "-m", "discovery_distance.graph.figure"], check=True)


FIGURES = {"reaction": fig_reaction, "invention": fig_invention, "coverage": fig_coverage, "graph": fig_graph,
           "corpora": fig_corpora, "toy_invention": fig_toy_invention, "decomposition": fig_decomposition,
           "qwen_families": fig_qwen_families}


def main():
    for name in sys.argv[1:] or FIGURES:
        try:
            FIGURES[name]()
        except FileNotFoundError as e:
            print(f"{name}: missing input ({e.filename})")
    print("figures in", os.path.join(runs_root(), "figures"))


if __name__ == "__main__":
    main()
