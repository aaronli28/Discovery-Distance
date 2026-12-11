"""Fine-tune Qwen2.5 on the reaction-world corpus (paper Sec. 4, Table 1, App. B "Qwen2.5") or on an
inventing-world corpus (Sec. 5, Fig. 2b-e, App. D).

    python -m discovery_distance.qwen.train --size 1.5B --seed 0                       # reaction world
    python -m discovery_distance.qwen.train --size 1.5B --seed 0 --corpus inventing    # inventing corpus

Documents are drawn as the from-scratch models draw them (`reaction.world.CorpusSampler`,
`invention.world.InventingSampler`, data-order seed + 1000), written as text, and trained with the loss on
the solution only (DEF line and Path line), not on the question. Recipe: every transformer block and the
final norm in fp32 with AdamW (betas 0.9, 0.98; weight decay 0.1 on matrices, 0 on vectors), embeddings
frozen, batch 32 documents in micro-batches with gradient accumulation, gradient clipping at 1, 20 warm-up
steps then a constant learning rate (1e-4 at 0.5B and 1.5B; 3e-5 at 3B, chosen by the pre-registered
200-step pilot, and kept at 7B), bf16 autocast on GPUs, activation checkpointing, 2,000 steps.

Checkpoints: runs/<experiment>/ckpt/<run>_s<step>.pt holds the bf16 delta (fine-tuned - base) of the trained
parameters and the run's metadata; step 0 is the base model and has no file. With --resume_every, the fp32
trained parameters, optimizer and sampler state are kept in <run>_latest.pt (12 bytes per trained parameter)
and an interrupted run resumes from it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common.paths import run_dir
from ..common.sampling import DEVICE
from .lm import SIZES, load_base, load_tokenizer, memory_gb, trainable_parameters
from .textworld import TextWorld, corpus_sampler, make_world

LR = {"0.5B": 1e-4, "1.5B": 1e-4, "3B": 3e-5, "7B": 3e-5}
SAVE_AT = (50, 100, 200, 500, 1000, 2000)


def experiment_of(corpus) -> str:
    return "qwen_reaction" if corpus is None else "qwen_invention"


def run_name(size: str, seed: int, corpus=None) -> str:
    return f"Q{size}_seed{seed}" if corpus is None else f"Q{size}_{corpus}_seed{seed}"


def encode_batch(tw: TextWorld, tok, docs):
    """Token ids (bs, L) right-padded, and the loss mask (bs, L) that is 1 on solution tokens."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs, starts = [], []
    for s, t, solution in docs:
        q = tok.encode(tw.query(s, t))
        seqs.append(q + tok.encode(tw.render(s, solution)))
        starts.append(len(q))
    X = np.full((len(seqs), max(map(len, seqs))), pad, np.int64)
    M = np.zeros(X.shape, np.float32)
    for j, (x, lo) in enumerate(zip(seqs, starts)):
        X[j, :len(x)] = x
        M[j, lo:len(x)] = 1
    return torch.from_numpy(X), torch.from_numpy(M)


def heldout_documents(world, n=64, seed=12345):
    """Fixed monitor: P_* solutions of the held-out base and comb questions (never trained on)."""
    rng = np.random.default_rng(seed)
    pairs = world.test["base"] + world.test["comb"]
    docs = []
    for _ in range(n):
        s, t = pairs[rng.integers(len(pairs))]
        docs.append((s, t, world.sample_pstar(s, t, rng)))
    return docs


def loss_on(model, X, M, micro, ntok, backward):
    """Summed cross-entropy over trained positions / ntok, by micro-batches (logits only where the mask is on)."""
    tot = 0.0
    for mb in range(0, len(X), micro):
        x, m = X[mb:mb + micro].to(DEVICE), M[mb:mb + micro].to(DEVICE)
        with torch.autocast(DEVICE if DEVICE != "cpu" else "cpu", dtype=torch.bfloat16,
                            enabled=DEVICE in ("mps", "cuda"), cache_enabled=False):
            h = model.model(input_ids=x[:, :-1]).last_hidden_state
            sel = m[:, 1:] > 0
            logits = model.lm_head(h[sel])
        ce = F.cross_entropy(logits.float(), x[:, 1:][sel], reduction="sum") / ntok
        if backward:
            ce.backward()
        tot += ce.item()
        del h, logits, ce
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0, help="data-order seed")
    ap.add_argument("--corpus", default=None, choices=["fixed", "inventing", "varied"],
                    help="inventing-world corpus; omit for the reaction world")
    ap.add_argument("--split_seed", type=int, default=0, help="inventing world: family split")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro", type=int, default=4, help="micro-batch size (memory only)")
    ap.add_argument("--lr", type=float, default=None, help="default: by model size, see the module docstring")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--save_at", default=",".join(map(str, SAVE_AT)))
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--resume_every", type=int, default=500, help="0: keep no resume state")
    args = ap.parse_args()
    args.lr = args.lr or LR[args.size]
    run = run_name(args.size, args.seed, args.corpus)
    ckpt_dir, log_dir = run_dir(experiment_of(args.corpus), "ckpt"), run_dir(experiment_of(args.corpus), "logs")
    torch.manual_seed(args.seed)
    tok = load_tokenizer(args.size)
    world = make_world(args.corpus, args.split_seed)
    tw = TextWorld(world)
    meta = dict(run=run, size=args.size, model=SIZES[args.size], seed=args.seed,
                world=dict(corpus=args.corpus, split_seed=args.split_seed), args=vars(args))

    model = load_base(args.size, torch.float32)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    named = trainable_parameters(model)
    keep_on = DEVICE if DEVICE == "cuda" else "cpu"       # bf16 base copy for the checkpoint deltas
    base = {n: p.detach().to(keep_on, torch.bfloat16).clone() for n, p in named}   # exact: the weights are bf16
    n_train = sum(p.numel() for _, p in named)
    print(f"{run}: training {n_train / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"parameters on {DEVICE}, lr {args.lr}", flush=True)
    sampler = corpus_sampler(world, args.seed + 1000)
    Xh, Mh = encode_batch(tw, tok, heldout_documents(world))
    opt = torch.optim.AdamW([{"params": [p for _, p in named if p.dim() >= 2], "weight_decay": args.wd},
                             {"params": [p for _, p in named if p.dim() < 2], "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), foreach=False)
    latest = os.path.join(ckpt_dir, f"{run}_latest.pt")
    save_at = {int(s) for s in args.save_at.split(",") if s}
    start = 1
    if os.path.exists(latest):
        st = torch.load(latest, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, p in named:
                p.copy_(st["params"][n].to(DEVICE))
        opt.load_state_dict(st["opt"])
        sampler.rng.bit_generator.state = st["rng"]
        start = st["step"] + 1
        del st
        print("resumed at step", start, flush=True)
    logf = open(os.path.join(log_dir, f"{run}_train.jsonl"), "a" if start > 1 else "w")

    def log(rec):
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    def heldout():
        model.eval()
        with torch.no_grad():
            v = loss_on(model, Xh, Mh, args.micro, Mh[:, 1:].sum().to(DEVICE), False)
        model.train()
        return v

    if start == 1:
        log(dict(step=0, heldout_ce=heldout(), n_trainable=n_train, **meta))
    t0, ema = time.time(), None
    for step in range(start, args.steps + 1):
        X, M = encode_batch(tw, tok, [sampler.document(step) for _ in range(args.bs)])
        opt.zero_grad(set_to_none=True)
        loss = loss_on(model, X, M, args.micro, M[:, 1:].sum().to(DEVICE), True)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / args.warm)
        grad_norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0))
        if not (math.isfinite(loss) and math.isfinite(grad_norm)):
            log(dict(step=step, event="nonfinite", loss=loss, grad_norm=grad_norm))
            raise FloatingPointError(f"non-finite loss or gradient norm at step {step}")
        opt.step()
        ema = loss if ema is None else 0.95 * ema + 0.05 * loss
        if step in save_at:
            if step == args.steps and os.path.exists(latest):
                os.remove(latest)
            delta = {n: (p.detach().to(keep_on, torch.float32) - base[n].float()).to(torch.bfloat16) for n, p in named}
            f = os.path.join(ckpt_dir, f"{run}_s{step}.pt")
            torch.save(dict(step=step, delta=delta, **meta), f + ".tmp")
            os.replace(f + ".tmp", f)
            del delta
        if step % args.eval_every == 0 or step in save_at:
            log(dict(step=step, loss=ema, heldout_ce=heldout(), grad_norm=grad_norm, time=time.time() - t0,
                     **memory_gb()))
        if args.resume_every and step % args.resume_every == 0 and step < args.steps:
            torch.save(dict(params={n: p.detach().cpu() for n, p in named}, opt=opt.state_dict(),
                            rng=sampler.rng.bit_generator.state, step=step), latest + ".tmp")
            os.replace(latest + ".tmp", latest)
    if os.path.exists(latest):
        os.remove(latest)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
