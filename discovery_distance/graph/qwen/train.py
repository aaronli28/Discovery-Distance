"""Full fine-tune of Qwen2.5-0.5B (base) on the graph world rendered as text (Appendix C, pretrained arm).

    python -m discovery_distance.graph.qwen.train --name Q05 --steps 1000

Documents are drawn exactly as `graph.world.GraphSampler` draws them for the from-scratch models (a
share `fact_frac` of edge facts, else a corpus question with a fresh P_* solution) and rendered by
`graph.qwen.text`; the loss is on the solution only. AdamW, constant learning rate after a short
warm-up, bf16 autocast, gradient checkpointing and micro-batches. Snapshots (bf16 weights) go to
runs/graph/ckpt/<name>_s<step>.pt; a full-precision resume state is kept every --resume_every steps.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from ...common.paths import run_dir
from ...common.sampling import DEVICE
from ..world import GraphSampler
from .lm import load_model, load_tok
from .text import MODEL_ID, TextWorld


class TextSampler:
    """Batches of rendered documents with a loss mask on the solution (facts: the target entity)."""

    def __init__(self, tw: TextWorld, fact_frac, seed):
        self.tw = tw
        self.docs = GraphSampler(tw.w, fact_frac=fact_frac, seed=seed)
        self.rng = self.docs.rng
        self.pad = tw.tok.pad_token_id if tw.tok.pad_token_id is not None else tw.tok.eos_token_id

    def batch(self, bs):
        tw, tok = self.tw, self.tw.tok
        seqs, starts = [], []
        for _ in range(bs):
            doc = self.docs.draw()
            if doc[0] == "fact":
                ids, lo = tok.encode(tw.fact(doc[1], doc[2])), 1
            else:
                q = tok.encode(tw.query(doc[1], doc[2]))
                ids, lo = q + tok.encode(tw.render_solution(doc[3])), len(q)
            seqs.append(ids)
            starts.append(lo)
        L = max(map(len, seqs))
        X = np.full((bs, L), self.pad, np.int64)
        M = np.zeros((bs, L), np.float32)
        for j, (s, lo) in enumerate(zip(seqs, starts)):
            X[j, :len(s)] = s
            M[j, lo:len(s)] = 1
        return torch.from_numpy(X), torch.from_numpy(M)


@torch.no_grad()
def edge_accuracy(model, tw):
    """Greedy accuracy of the target entity over all n * b edge facts."""
    tok, w = tw.tok, tw.w
    by_len = {}
    for u in range(w.cfg.n):
        for i in range(w.cfg.b):
            p = tok.encode(tw.fact(u, i, upto_target=True))
            by_len.setdefault(len(p), []).append((p, tok.encode(" " + tw.names[w.succ[u, i]])[0]))
    hit = total = 0
    for grp in by_len.values():
        for s in range(0, len(grp), 300):
            g = grp[s:s + 300]
            pred = model(input_ids=torch.tensor([p for p, _ in g], device=DEVICE)).logits[:, -1].argmax(-1).cpu().numpy()
            hit += int((pred == np.array([t for _, t in g])).sum())
            total += len(g)
    return hit / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Q05")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro", type=int, default=16, help="micro-batch size (memory)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--fact_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_at", default="50,100,200,500,1000")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--resume_every", type=int, default=1000)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    tok = load_tok()
    tw = TextWorld(tok)
    model = load_model(dtype=torch.float32)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    sampler = TextSampler(tw, args.fact_frac, args.seed + 1000)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), foreach=False)
    ckpt_dir, log_dir = run_dir("graph", "ckpt"), run_dir("graph", "logs")
    latest = os.path.join(ckpt_dir, f"{args.name}_latest.pt")
    save_at = {int(s) for s in args.save_at.split(",") if s}
    meta = {"base_model": MODEL_ID, "world_cfg": {"kind": "graph", **asdict(tw.w.cfg)}, "args": vars(args)}
    start = 1
    if os.path.exists(latest):
        st = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sampler.rng.bit_generator.state = st["rng"]
        start = st["step"] + 1
        print("resumed at", start, flush=True)
    log = open(os.path.join(log_dir, f"{args.name}_train.jsonl"), "a" if start > 1 else "w")

    def record(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if start == 1:
        model.eval()
        record(dict(step=0, edge_acc=edge_accuracy(model, tw)))
        model.train()
    t0, ema = time.time(), None
    for step in range(start, args.steps + 1):
        X, M = sampler.batch(args.bs)
        X, M = X.to(DEVICE), M.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        n_target = M[:, 1:].sum()
        loss = 0.0
        for mb in range(0, args.bs, args.micro):
            x, m = X[mb:mb + args.micro], M[mb:mb + args.micro]
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                h = model.model(input_ids=x[:, :-1]).last_hidden_state
                sel = m[:, 1:] > 0
                logits = model.lm_head(h[sel])        # logits only where the loss is taken (memory)
            ce = F.cross_entropy(logits.float(), x[:, 1:][sel], reduction="sum") / n_target
            ce.backward()
            loss += ce.item()
            del h, logits, ce
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / args.warmup)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss if ema is None else 0.95 * ema + 0.05 * loss
        if step % 25 == 0:
            print(f"step {step} loss {ema:.4f} t={time.time() - t0:.0f}s", flush=True)
        if step in save_at:
            path = os.path.join(ckpt_dir, f"{args.name}_s{step}.pt")
            sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
            torch.save({**meta, "model": sd, "step": step}, path + ".tmp")
            os.replace(path + ".tmp", path)
        if step % args.eval_every == 0 or step in save_at:
            model.eval()
            record(dict(step=step, loss=ema, edge_acc=edge_accuracy(model, tw), time=time.time() - t0))
            model.train()
        if step % args.resume_every == 0 and step < args.steps:
            if os.path.exists(latest):
                os.remove(latest)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=sampler.rng.bit_generator.state,
                            step=step), latest)
    if os.path.exists(latest):
        os.remove(latest)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
