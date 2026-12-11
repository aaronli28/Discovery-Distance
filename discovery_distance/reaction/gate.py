"""The pre-registered gate: can the model use a never-used shortcut once it is written down? (Section 4)

    python -m discovery_distance.reaction.gate --ckpt runs/reaction/ckpt/RW2_s1000.pt

Forcing a solving never-used DEF line on gap questions must give at least 0.5x the success of forcing
P_*'s own known DEF line on comb questions (the paper reports 0.88x). Forced lines are canonical and
averaged over the 4 shortcut symbols. Controls: a never-used shortcut that does not solve the question
(placebo) and a random known shortcut, on gap and base questions.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from ..common.paths import run_dir
from .measure import forced, load, sample
from .world import N_SYMBOLS, STATUS


def forced_mean(model, w, s, t, shortcuts, n):
    """Mean success with each shortcut's canonical DEF line (x 4 symbols) forced, and the status mix."""
    if not len(shortcuts):
        return np.nan, np.zeros(len(STATUS))
    defs = [w.def_tokens(c, m) for c in shortcuts for m in range(N_SYMBOLS)]
    ok, st = forced(model, w, s, t, defs, n)
    return ok.mean(), np.bincount(st.ravel(), minlength=len(STATUS)) / st.size


def unforced(model, w, s, t, n=64):
    """Unforced success, share of samples whose declared shortcut would work, share declaring a new one."""
    ok, sc, _, _ = sample(model, w, s, t, n)
    dl = np.array(t) - np.array(s)
    works = [c >= 0 and w.length_with(c, dl) <= w.cfg.K for c in sc]
    return ok.mean(), np.mean(works), np.isin(sc, w.new).mean()


def gate(model, w, n_items=30, n=16, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    comb = []
    for s, t in w.test["comb"][:n_items]:
        p, st = forced_mean(model, w, s, t, w.pstar_shortcuts(s, t), n)
        comb.append((p, *unforced(model, w, s, t)[:2], *st))
    gap = []
    for s, t in w.test["gap"][:n_items]:
        solving = w.solving_set(s, t)
        placebo = [c for c in w.new if c not in solving]
        p_sol, st = forced_mean(model, w, s, t, solving, n)
        p_placebo, _ = forced_mean(model, w, s, t, list(rng.choice(placebo, 2, replace=False)), n // 2)
        p_known, _ = forced_mean(model, w, s, t, list(rng.choice(w.known, 2, replace=False)), n // 2)
        u, _, frac_new = unforced(model, w, s, t)
        gap.append((p_sol, p_placebo, p_known, u, frac_new, *st))
    base = []
    for s, t in w.test["base"][:n_items]:
        u = unforced(model, w, s, t)[0]
        p_placebo, _ = forced_mean(model, w, s, t, list(rng.choice(w.new, 2, replace=False)), n // 2)
        p_known, _ = forced_mean(model, w, s, t, list(rng.choice(w.known, 2, replace=False)), n // 2)
        base.append((u, p_placebo, p_known))
    comb, gap, base = np.array(comb), np.array(gap), np.array(base)
    ratio = gap[:, 0].mean() / comb[:, 0].mean()
    boot = []
    for _ in range(2000):
        i, j = rng.integers(0, len(gap), len(gap)), rng.integers(0, len(comb), len(comb))
        boot.append(gap[i, 0].mean() / max(comb[j, 0].mean(), 1e-9))
    res = dict(
        comb_success_known_forced=comb[:, 0].mean(), comb_success_unforced=comb[:, 1].mean(),
        comb_sampled_shortcut_works=comb[:, 2].mean(),
        comb_status_forced=dict(zip(STATUS, np.round(comb[:, 3:].mean(0), 3).tolist())),
        gap_success_solving_forced=gap[:, 0].mean(), gap_success_placebo_forced=gap[:, 1].mean(),
        gap_success_known_forced=gap[:, 2].mean(), gap_success_unforced=gap[:, 3].mean(),
        gap_sampled_declares_new=gap[:, 4].mean(),
        gap_status_forced=dict(zip(STATUS, np.round(gap[:, 5:].mean(0), 3).tolist())),
        gap_questions_any_forced_success=int((gap[:, 0] > 0).sum()),
        base_success_unforced=base[:, 0].mean(), base_success_placebo_forced=base[:, 1].mean(),
        base_success_known_forced=base[:, 2].mean(),
        ratio_new_over_known=ratio, ratio_ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        gate_pass=bool(ratio >= 0.5))
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_items", type=int, default=30)
    ap.add_argument("--n", type=int, default=16, help="forced samples per DEF line")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, w, ck = load(args.ckpt)
    res = {"ckpt": args.ckpt, "step": ck["step"], **gate(model, w, args.n_items, args.n, args.seed)}
    print(json.dumps(res, indent=1))
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    with open(os.path.join(run_dir("reaction", "results"), f"gate_{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
