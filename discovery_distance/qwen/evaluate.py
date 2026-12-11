"""Reaction-world measurements for one Qwen2.5 checkpoint (paper Sec. 4, Table 1, App. B "Qwen2.5").

    python -m discovery_distance.qwen.evaluate --size 0.5B --run Q0.5B --step 0           # base model, few-shot
    python -m discovery_distance.qwen.evaluate --size 0.5B --run Q0.5B_seed0 --step 500   # fine-tuned, zero-shot

Step 0 is the base model prompted with 8 corpus documents (3 base + 5 comb; every DEF in them is a known
shortcut); it is shared by all seeds of a size. Fine-tuned checkpoints see the question only. Step 0 thus
differs in conditioning context as well as weights, and the pre-registered contrasts start at step 50.

Per question (the first --n_items of each of gap, comb, base), written to
runs/qwen_reaction/results/<run>_s<step>[_fs]_items.csv:
  * unhinted success over N samples (T = 1, bf16 sampling copy) and its Clopper-Pearson distance S;
  * KL(P_* || P_M | q) by Monte Carlo over n_kl P_* solutions (exact log P_*, teacher-forced log P_M);
  * P_M(first line = DEF line x | q), exact over all 2,304 DEF lines: masses on any, known, new (the 28
    never-used shortcuts), non-shortcut, solving and P_*'s shortcuts, per shortcut (pc_<c>), and in log2
    without underflow (log2_p_def_*); p_first_define / p_first_path: probability of the first token;
  * gap: recognition, the solving share of the new-shortcut mass overall (share_all, chance |sol|/28) and
    among the right-direction new shortcuts (share_dir, chance_dir = |sol|/|right direction|), and the
    right-direction share of the new mass (cons_share);
  * gap: P(D | q) = W x P(D | q, first line solving), W = the solving DEF mass, the conditional estimated
    from N_strat forced samples whose DEF line is drawn from the model's own distribution restricted to
    solving lines (p_strat, S_strat, and a 95% bound if every forced sample fails); also N_canon forced
    samples after each canonical, first-symbol solving line;
  * comb: success after P_*'s own DEF line, N_comb_forced lines drawn as P_* draws them;
  * reachability under top-p 0.9/0.95/0.99 and min-p 0.02/0.05/0.1: some solving (gap) or P_* (comb) DEF
    line keeps every token inside the truncation set.
These columns feed `qwen.analyze` (P1-P4) and the Eq. 1 decomposition (log2_p_def_new, cons_share,
share_dir, chance_all, chance_dir, p_strat, p_def_solving). Resumable item by item.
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

from ..common.paths import run_dir
from ..common.sampling import DEVICE
from ..common.stats import surprisal_ci
from .lm import LN2, SIZES, Sampler, load_checkpoint, load_tokenizer, sampling_copy, scan_trie, seq_log2p
from .textworld import TextWorld, make_world

STATUS_COLUMNS = {"st_over_budget": 4, "st_invalid": 3, "st_malformed": 2, "st_wrong_end": 1}


def forced_rows(sampler, tw, pre, s, t, rows):
    """One continuation after each forced DEF line in `rows` (token lists; one sampling pass per length)."""
    succ, stat = np.zeros(len(rows), bool), np.zeros(len(rows), np.int64)
    groups = {}
    for i, x in enumerate(rows):
        groups.setdefault(len(x), []).append(i)
    for idx in groups.values():
        texts = sampler.sample(pre, len(idx), forced=[rows[i] for i in idx], max_new=150)
        ok, _, _, st = tw.verify_texts(s, t, texts)
        succ[idx], stat[idx] = ok, st
    return succ, stat


def log2_sum(log2p, mask) -> float:
    return float(np.logaddexp.reduce(log2p[mask] * LN2) / LN2) if mask.any() else -math.inf


def measure(m32, sampler, tok, tw, dl, lines, typ, s, t, prefix_text, args, step, run, fewshot) -> dict:
    """Every measurement of one question; see the module docstring. `dl`: the DEF lines, `lines`: their tokens."""
    w = tw.w
    rng = np.random.default_rng([args.seed, *s, *t])
    delta = np.array(t) - np.array(s)
    pre = tok.encode(prefix_text + tw.query(s, t))
    ok, sc, _, status = tw.verify_texts(s, t, sampler.sample(pre, args.N))
    ns = int(ok.sum())
    ld, keep = scan_trie(m32, pre, lines)
    pd_ = 2.0 ** ld
    with torch.no_grad():
        logits = m32(input_ids=torch.tensor([pre], device=DEVICE), logits_to_keep=1).logits[0, -1].float()
    p0 = torch.softmax(logits, -1)
    sol = w.solving_set(s, t) if typ == "gap" else []
    pst = w.pstar_shortcuts(s, t)
    is_new, is_known = np.isin(dl.shortcut, w.new), np.isin(dl.shortcut, w.known)
    is_sol, is_pst = np.isin(dl.shortcut, sol), np.isin(dl.shortcut, pst)
    draws = [w.sample_pstar(s, t, rng, return_logp=True) for _ in range(args.n_kl)]
    lpm = seq_log2p(m32, pre, [tok.encode(tw.render(s, sol_)) for sol_, _ in draws])
    lps = np.array([lp for _, lp in draws])
    kl = lps - lpm
    row = dict(type=typ, s=str(s), t=str(t), L=int(np.abs(delta).sum()), N=args.N, succ=ns, **surprisal_ci(ns, args.N),
               step=step, name=run, fewshot=fewshot,
               KL_star_bits=float(kl.mean()), KL_star_se=float(kl.std() / math.sqrt(len(kl))),
               CE_star_bits=float(-lpm.mean()), H_star_bits=float(-lps.mean()),
               p_first_define=float(p0[tok.encode("Define")[0]]), p_first_path=float(p0[tok.encode("Path")[0]]),
               p_def_any=float(pd_.sum()), p_def_known=float(pd_[is_known].sum()), p_def_new=float(pd_[is_new].sum()),
               p_def_zero=float(pd_[dl.shortcut == -2].sum()), p_def_solving=float(pd_[is_sol].sum()),
               p_def_pstar=float(pd_[is_pst].sum()),
               p_def_noncanon_frac=float(pd_[~dl.canonical].sum() / max(pd_.sum(), 1e-300)),
               frac_def_any_sampled=float((sc != -1).mean()), frac_def_new_sampled=float(np.isin(sc, w.new).mean()),
               frac_def_known_sampled=float(np.isin(sc, w.known).mean()),
               n_solving=len(sol), n_new=len(w.new), n_pstar_shortcuts=len(pst),
               **{k: float(np.mean(status == v)) for k, v in STATUS_COLUMNS.items()})
    for c in range(len(w.shortcuts)):
        row[f"pc_{c}"] = float(pd_[dl.shortcut == c].sum())
    row.update(log2_p_def_any=log2_sum(ld, np.ones(len(ld), bool)), log2_p_def_new=log2_sum(ld, is_new),
               log2_p_def_known=log2_sum(ld, is_known), log2_p_def_solving=log2_sum(ld, is_sol))
    if typ == "gap":
        right = w.right_direction(s, t)
        ln, lc, ls = row["log2_p_def_new"], log2_sum(ld, np.isin(dl.shortcut, right)), row["log2_p_def_solving"]
        row.update(n_dir_consistent=len(right), chance_all=len(sol) / len(w.new),
                   chance_dir=len(sol) / max(len(right), 1), share_all=2.0 ** (ls - ln),
                   share_dir=2.0 ** (ls - lc), cons_share=2.0 ** (lc - ln), log2_p_def_cons=lc,
                   sol_in_cons=set(sol) <= set(right))
        if ns:
            row["frac_succ_using_solving"] = float(np.isin(sc[ok], sol).mean())
    target = is_sol if typ == "gap" else (is_pst if typ == "comb" else None)
    if target is not None and target.any():
        for k, v in keep.items():
            row[f"reach_{k}"] = bool(v[target].any())
        row["n_target_lines"] = int(target.sum())
    if typ == "comb" and pst:
        idx = [i for i in range(len(lines)) if is_pst[i] and dl.canonical[i]]      # P_*'s lines: shortcuts x symbols
        pick = rng.choice(idx, args.N_comb_forced, replace=True)
        sh, sth = forced_rows(sampler, tw, pre, s, t, [lines[i] for i in pick])
        row.update(p_D_given_pstar_def=float(sh.mean()), forced_over_budget=float(np.mean(sth == 4)))
    if typ == "gap" and sol:
        idx = np.array([i for i in range(len(lines)) if is_sol[i]])
        lW = row["log2_p_def_solving"]
        q = 2.0 ** (ld[idx] - lW)
        pick = rng.choice(idx, args.N_strat, replace=True, p=q / q.sum())     # x ~ P(x | q, first line solving)
        canon = [i for i in idx if dl.canonical[i] and dl.symbol[i] == 0]
        sh, sth = forced_rows(sampler, tw, pre, s, t, [lines[i] for i in pick]
                              + [lines[i] for i in canon for _ in range(args.N_canon)])
        m_, ss = float(sh[:args.N_strat].mean()), sth[:args.N_strat]
        W = 2.0 ** lW
        row.update(p_strat=W * m_, p_strat_se=W * math.sqrt(m_ * (1 - m_) / args.N_strat),
                   S_strat=-(lW + math.log2(m_)) if m_ > 0 else None,
                   S_strat_lb_if_zero=float(-(lW + math.log2(1 - 0.05 ** (1 / args.N_strat)))),
                   p_D_given_solving_def_weighted=m_, n_forced_solving=args.N_strat,
                   p_D_given_solving_def=float(sh[args.N_strat:].mean()) if canon else None,
                   n_forced_canon=len(canon) * args.N_canon,
                   **{"forced_" + k[3:]: float(np.mean(ss == v)) for k, v in STATUS_COLUMNS.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--run", required=True, help="run name (step 0: the size's prefix, e.g. Q0.5B)")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--n_items", type=int, default=30)
    ap.add_argument("--types", default="gap,comb,base")
    ap.add_argument("--N", type=int, default=128, help="unhinted samples per question")
    ap.add_argument("--N_strat", type=int, default=64, help="gap: forced samples, lines drawn from P(. | q, solving)")
    ap.add_argument("--N_canon", type=int, default=16, help="gap: forced samples per canonical solving line")
    ap.add_argument("--N_comb_forced", type=int, default=16, help="comb: forced samples after P_*'s lines")
    ap.add_argument("--n_kl", type=int, default=16)
    ap.add_argument("--kv_budget_gb", type=float, default=4.0, help="sampling batch: KV-cache budget per batch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fewshot = args.step == 0
    tag = f"{args.run}_s{args.step}" + ("_fs" if fewshot else "")
    out_dir = run_dir("qwen_reaction", "results")
    torch.manual_seed(args.seed)
    tok = load_tokenizer(args.size)
    tw = TextWorld(make_world())
    t0 = time.time()
    ckpt = None if fewshot else os.path.join(run_dir("qwen_reaction", "ckpt"), f"{tag}.pt")
    m32, _ = load_checkpoint(args.size, ckpt)
    sampler = Sampler(sampling_copy(args.size, m32), tok, args.kv_budget_gb)
    prompt = tw.fewshot_prompt() if fewshot else ""
    print(f"loaded {tag} on {DEVICE} in {time.time() - t0:.0f}s", flush=True)
    dl = tw.def_lines()
    lines = [tok.encode(x) for x in dl.text]
    jl = os.path.join(out_dir, f"{tag}_items.jsonl")
    done = {(r["type"], r["s"], r["t"]) for r in map(json.loads, open(jl))} if os.path.exists(jl) else set()
    with open(jl, "a") as out:
        for typ in args.types.split(","):
            for s, t in tw.w.test[typ][:args.n_items]:
                if (typ, str(s), str(t)) in done:
                    continue
                ti = time.time()
                row = measure(m32, sampler, tok, tw, dl, lines, typ, s, t, prompt, args, args.step, args.run, fewshot)
                row["t_item"] = time.time() - ti
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{typ} {s}->{t} succ={row['succ']}/{args.N} p_def new/solving={row['p_def_new']:.2e}/"
                      f"{row['p_def_solving']:.2e} reach95={row.get('reach_topp0.95')} {row['t_item']:.0f}s",
                      flush=True)
    pd.DataFrame([json.loads(x) for x in open(jl)]).to_csv(os.path.join(out_dir, f"{tag}_items.csv"), index=False)
    if fewshot:
        with open(os.path.join(out_dir, f"{tag}_fewshot_prompt.txt"), "w") as f:
            f.write(prompt)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
