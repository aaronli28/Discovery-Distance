"""Train a transformer from scratch on the graph world (Appendix C).

    python -m discovery_distance.graph.train --name XM3
    python -m discovery_distance.graph.train --name XM3r1 --seed 1 --world_seed 1
    python -m discovery_distance.graph.train --name XM3L --d 384 --layers 6 --lr 6e-4

The defaults are the paper's main model (3.5M parameters: d = 256, 4 layers, 8 heads) and the shared
recipe of `common.training` (12k steps, cosine schedule, weight decay 0.1). Snapshots are saved at
steps 500, 1k, 2k, 4k, 8k and the final model at 12k, under runs/graph/ckpt/.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

from ..common.paths import run_dir
from ..common.sampling import generate
from ..common.training import TrainConfig, train
from ..common.transformer import GPTConfig, GraphGPT
from .world import GraphConfig, GraphSampler, GraphWorld


@torch.no_grad()
def quick_eval(model, world, n=8) -> dict:
    """Unforced success on every test question of each type; share of gap samples declaring a never-used shortcut."""
    out = {}
    for typ, pairs in world.test.items():
        G = generate(model, torch.tensor([world.query(A, B) for A, B in pairs]).repeat(n, 1), world.max_new)
        rows = [world.verify(A, B, G[i:i + 1]) for i, (A, B) in enumerate(pairs * n)]
        out[typ] = float(np.concatenate([r[0] for r in rows]).mean())
        if typ == "gap":
            out["gap_declares_new"] = float(np.isin(np.concatenate([r[1] for r in rows]), world.new).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name (checkpoint prefix)")
    ap.add_argument("--seed", type=int, default=0, help="model seed (initialisation and data order)")
    ap.add_argument("--world_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--save_at", default="500,1000,2000,4000,8000")
    ap.add_argument("--eval_every", type=int, default=2000)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    wcfg = GraphConfig(seed=args.world_seed)
    world = GraphWorld(wcfg)
    mcfg = GPTConfig(vocab_size=world.vocab_size, d=args.d, n_layer=args.layers, n_head=args.heads)
    model = GraphGPT(mcfg)
    print(f"train_pairs={len(world.train_pairs)}", flush=True)
    sampler = GraphSampler(world, seed=args.seed + 1000)
    tcfg = TrainConfig(trim_padding=False, steps=args.steps, lr=args.lr, weight_decay=args.wd, label_smoothing=args.label_smoothing,
                       eval_every=args.eval_every, save_at=tuple(int(s) for s in args.save_at.split(",") if s))
    train(args.name, model, sampler, tcfg, run_dir("graph", "ckpt"), run_dir("graph", "logs"),
          meta={"model_cfg": asdict(mcfg), "world_cfg": {"kind": "graph", **asdict(wcfg)}, "args": vars(args)},
          quick_eval=lambda m: quick_eval(m, world))


if __name__ == "__main__":
    main()
