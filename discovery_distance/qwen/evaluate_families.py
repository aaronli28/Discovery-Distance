"""Family masses for one Qwen2.5 checkpoint on the inventing corpus (paper Sec. 5, Fig. 2b-e, App. D).

    python -m discovery_distance.qwen.evaluate_families --size 0.5B --run Q0.5B_inventing_seed0 --step 500
    python -m discovery_distance.qwen.evaluate_families --size 0.5B --run Q0.5B --step 0     # base model, few-shot

For the first --n_items questions of every test type (base, comb, gap = needs an H shortcut, gapU,
gapD1..gapD4) the exact probability of each of the 2,304 DEF lines as the first line is summed per shortcut
(pc_<c>) and per family:

    mass_X = P(first line declares a shortcut of family X | q),   X in C, D1..D4, U, H,

and the bits to propose a family are B_X = -log2 mass_X (`qwen.analyze_invention`). On gap questions the
solving shortcuts of the question's own family give the recognition share solving_mass / mass_X against chance
|solving| / |X|. Step 0 is the base model with the 8-document few-shot prompt (which, like the test
questions, depends on the split seed only, so one step-0 evaluation serves every corpus and seed of a size);
fine-tuned checkpoints see the question only. Output: runs/qwen_invention/results/<run>_s<step>[_fs]_families.csv.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from ..common.paths import run_dir
from ..common.sampling import DEVICE
from ..invention.world import FAMILIES, TYPE_FAMILY
from .lm import SIZES, load_checkpoint, load_tokenizer, scan_trie
from .textworld import TextWorld, make_world


def family_rows(model, tok, tw, prompt, n_items, budget_gb=2.0) -> list:
    """One row of DEF-line masses per test question (see the module docstring)."""
    w = tw.w
    dl = tw.def_lines()
    lines = [tok.encode(x) for x in dl.text]
    onehot = np.zeros((len(lines), len(w.shortcuts)))
    ok = dl.shortcut >= 0
    onehot[np.nonzero(ok)[0], dl.shortcut[ok]] = 1.0
    members = {f: w.members(f) for f in FAMILIES}
    rows = []
    for typ, questions in w.test.items():
        for i, (s, t) in enumerate(questions[:n_items]):
            ti = time.time()
            ld, _ = scan_trie(model, tok.encode(prompt + tw.query(s, t)), lines, budget_gb=budget_gb)
            p = 2.0 ** ld
            pc = p @ onehot
            row = dict(type=typ, item=i, s=str(tuple(s)), t=str(tuple(t)),
                       p_def_any=float(p.sum()), p_def_not_shortcut=float(p[dl.shortcut == -2].sum()))
            row.update({f"mass_{f}": float(pc[members[f]].sum()) for f in FAMILIES})
            if typ in TYPE_FAMILY:
                f = TYPE_FAMILY[typ]
                sol = w.solving_set_family(s, t, f)
                row.update(family=f, n_solving=len(sol), family_size=len(members[f]), solving_mass=float(pc[sol].sum()),
                           recognition=float(pc[sol].sum() / max(row[f"mass_{f}"], 1e-300)),
                           recognition_chance=len(sol) / len(members[f]))
            row.update({f"pc_{c}": float(pc[c]) for c in range(len(w.shortcuts))})
            row["t_item"] = time.time() - ti
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--run", required=True, help="run name (step 0: the size's prefix, e.g. Q0.5B)")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--split_seed", type=int, default=0, help="step 0 only; otherwise read from the checkpoint")
    ap.add_argument("--n_items", type=int, default=30)
    ap.add_argument("--budget_gb", type=float, default=2.0, help="DEF-line scan KV budget (speed only)")
    args = ap.parse_args()
    t0 = time.time()
    fewshot = args.step == 0
    tag = f"{args.run}_s{args.step}" + ("_fs" if fewshot else "")
    ckpt = None if fewshot else os.path.join(run_dir("qwen_invention", "ckpt"), f"{tag}.pt")
    model, meta = load_checkpoint(args.size, ckpt)
    world = dict(corpus="inventing", split_seed=args.split_seed) if fewshot else meta["world"]
    tok = load_tokenizer(args.size)
    tw = TextWorld(make_world(**world))
    prompt = tw.fewshot_prompt() if fewshot else ""
    print(f"loaded {tag} on {DEVICE} in {time.time() - t0:.0f}s", flush=True)
    rows = family_rows(model, tok, tw, prompt, args.n_items, args.budget_gb)
    df = pd.DataFrame(rows).assign(run=args.run, size=args.size, corpus=None if fewshot else world["corpus"],
                                   split_seed=world["split_seed"], seed=None if fewshot else meta["seed"],
                                   step=args.step, fewshot=fewshot)
    out = os.path.join(run_dir("qwen_invention", "results"), f"{tag}_families.csv")
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    if fewshot:
        with open(out.replace("_families.csv", "_fewshot_prompt.txt"), "w") as f:
            f.write(prompt)
    print(f"wrote {out}: {len(df)} questions in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
