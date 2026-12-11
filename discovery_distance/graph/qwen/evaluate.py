"""Measure one Qwen2.5-0.5B checkpoint on the text-rendered graph world (Appendix C, pretrained arm).

    python -m discovery_distance.graph.qwen.evaluate --step 0       # base model with a few-shot prompt
    python -m discovery_distance.graph.qwen.evaluate --step 500     # runs/graph/ckpt/Q05_s500.pt, query only

Same questions (the first 30 of each type), P_*, verifier and estimators as `graph.evaluate`:
  * distance from N unforced samples (N_gap on gap questions);
  * exact KL(P_* || P_M | q) over P_*'s support and exact masses of all 144 DEF lines (teacher forcing);
  * gap: success with each solving DEF line forced (N_strat per line), the stratified estimate, and a
    placebo control (3 non-solving never-used shortcuts, symbol 0, N_placebo each);
  * comb: success with P_*'s own DEF lines forced (N_comb_forced per line).
Step 0 is the un-fine-tuned model prompted with corpus examples; later steps see the query only.
Rows are appended to runs/graph/results/<name>_s<step>_items.jsonl (resumable) and written to
<name>_s<step>_items.csv at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from ...common.paths import run_dir
from ...common.stats import surprisal_ci
from ..world import INVALID_EDGE, MALFORMED, N_SYMBOLS, OVER_BUDGET, WRONG_END
from .lm import Sampler, load_model, load_tok, seq_log2p
from .text import TextWorld

FORCED_MAX_NEW = 56


def load_checkpoint(name, step):
    """fp32 model (teacher forcing) and a bf16 copy (sampling); step 0 is the base model."""
    m32 = load_model(dtype=torch.float32)
    if step > 0:
        ck = torch.load(os.path.join(run_dir("graph", "ckpt"), f"{name}_s{step}.pt"), map_location="cpu",
                        weights_only=False)
        m32.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    m16 = load_model(dtype=torch.bfloat16)
    m16.load_state_dict({k: v.to(torch.bfloat16) for k, v in m32.state_dict().items()})
    return m32.eval(), m16.eval()


def measure_question(tw, sampler, m32, prompt, defs, typ, A, B, args, rng_item) -> dict:
    w, tok = tw.w, tw.tok
    C = len(w.shortcuts)
    pre = tok.encode(prompt + tw.query(A, B))
    N = args.N_gap if typ == "gap" else args.N
    ok, sc, _, status = tw.verify_texts(A, B, sampler.sample(pre, N))
    k = int(ok.sum())
    solving = w.solving_set(A, B) if typ == "gap" else []
    support = w.pstar_support(A, B)
    ps = np.array([p for p, _ in support])
    lpm = seq_log2p(m32, pre, [tok.encode(tw.render_solution(t)) for _, t in support])
    ld = seq_log2p(m32, pre, defs).reshape(C, N_SYMBOLS)
    p_def = (2.0 ** ld).sum(1)
    row = dict(type=typ, A=A, B=B, d=int(w.dist[A, B]), N=N, succ=k, **surprisal_ci(k, N),
               KL_star_bits=float(np.sum(ps * (np.log2(ps) - lpm))), CE_star_bits=float(-np.sum(ps * lpm)),
               p_def_any=float(p_def.sum()), p_def_known=float(p_def[w.known].sum()),
               p_def_new=float(p_def[w.new].sum()), p_def_solving=float(p_def[solving].sum()) if solving else 0.0,
               frac_def_any_sampled=float((sc >= 0).mean()), frac_def_new_sampled=float(np.isin(sc, w.new).mean()),
               frac_def_known_sampled=float(np.isin(sc, w.known).mean()), n_solving=len(solving),
               st_over_budget=float(np.mean(status == OVER_BUDGET)), st_invalid=float(np.mean(status == INVALID_EDGE)),
               st_malformed=float(np.mean(status == MALFORMED)))
    if typ == "comb":
        lines = [(c, m) for c in w.pstar_shortcuts(A, B) for m in range(N_SYMBOLS)]
        forced = [defs[c * N_SYMBOLS + m] for c, m in lines for _ in range(args.N_comb_forced)]
        succ, *_ = tw.verify_texts(A, B, sampler.sample(pre, len(forced), forced=forced, max_new=FORCED_MAX_NEW))
        row["p_D_given_pstar_def"] = float(succ.mean())
        row["p_def_pstar"] = float(sum(2.0 ** ld[c, m] for c, m in lines))
    if typ == "gap":
        lines = [(c, m) for c in solving for m in range(N_SYMBOLS)]
        forced = [defs[c * N_SYMBOLS + m] for c, m in lines for _ in range(args.N_strat)]
        succ, _, _, st = tw.verify_texts(A, B, sampler.sample(pre, len(forced), forced=forced, max_new=FORCED_MAX_NEW))
        p_line = succ.reshape(len(lines), args.N_strat).mean(1)
        mass = np.array([2.0 ** ld[c, m] for c, m in lines])
        p_strat = float((mass * p_line).sum())
        row.update(p_strat=p_strat, S_strat=-math.log2(p_strat) if p_strat > 0 else None,
                   p_D_given_solving_def=float(p_line.mean()), n_forced_solving=len(forced),
                   forced_st_over_budget=float(np.mean(st == OVER_BUDGET)),
                   forced_st_invalid=float(np.mean(st == INVALID_EDGE)),
                   forced_st_malformed=float(np.mean(st == MALFORMED)),
                   forced_st_wrong_end=float(np.mean(st == WRONG_END)))
        placebo = [c for c in w.new if c not in solving]
        chosen = list(rng_item.choice(placebo, min(3, len(placebo)), replace=False))
        forced = [defs[c * N_SYMBOLS] for c in chosen for _ in range(args.N_placebo)]
        succ, *_ = tw.verify_texts(A, B, sampler.sample(pre, len(forced), forced=forced, max_new=FORCED_MAX_NEW))
        row.update(p_D_given_placebo_def=float(succ.mean()), placebo_succ=int(succ.sum()), placebo_N=len(forced))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Q05")
    ap.add_argument("--step", type=int, required=True, help="0: base model with a few-shot prompt")
    ap.add_argument("--n_items", type=int, default=30)
    ap.add_argument("--N", type=int, default=256, help="unforced samples (base and comb questions)")
    ap.add_argument("--N_gap", type=int, default=128, help="unforced samples (gap questions)")
    ap.add_argument("--N_strat", type=int, default=32, help="forced samples per solving DEF line")
    ap.add_argument("--N_placebo", type=int, default=64)
    ap.add_argument("--N_comb_forced", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    tok = load_tok()
    tw = TextWorld(tok)
    m32, m16 = load_checkpoint(args.name, args.step)
    sampler = Sampler(m16, tok)
    prompt = tw.fewshot_prompt() if args.step == 0 else ""
    defs = [tok.encode(tw.def_line(c, m)) for c in range(len(tw.w.shortcuts)) for m in range(N_SYMBOLS)]
    res = run_dir("graph", "results")
    tag = f"{args.name}_s{args.step}"
    jl = os.path.join(res, f"{tag}_items.jsonl")
    done = {(r["type"], r["A"], r["B"]) for r in map(json.loads, open(jl))} if os.path.exists(jl) else set()
    t0 = time.time()
    with open(jl, "a") as out:
        for typ in ["gap", "comb", "base"]:
            for A, B in tw.w.test[typ][:args.n_items]:
                if (typ, A, B) in done:
                    continue
                row = measure_question(tw, sampler, m32, prompt, defs, typ, A, B, args,
                                       np.random.default_rng([args.seed, A, B]))
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{typ} ({A},{B}) succ={row['succ']}/{row['N']} KL={row['KL_star_bits']:.1f} "
                      f"p_def_solving={row['p_def_solving']:.2e} t={time.time() - t0:.0f}s", flush=True)
    pd.DataFrame([json.loads(line) for line in open(jl)]).to_csv(os.path.join(res, f"{tag}_items.csv"), index=False)
    if args.step == 0:
        with open(os.path.join(res, f"{tag}_fewshot_prompt.txt"), "w") as f:
            f.write(prompt)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
