"""Train a transformer from scratch on the reaction world or on an inventing corpus.

    python -m discovery_distance.reaction.train --name RW2 --world_seed 0 --seed 0
    python -m discovery_distance.reaction.train --name RW2t --held_out triad
    python -m discovery_distance.reaction.train --name inventing_sp0 --corpus inventing --split_seed 0

The defaults are the paper's main model (3.47M parameters: d = 256, 4 layers, 8 heads) and recipe
(12k steps, cosine schedule, weight decay 0.1). Snapshots are saved at steps 500, 1k, 2k, 4k, 8k
and the final model at 12k. Reaction-world runs are written to runs/reaction/, inventing-corpus
runs to runs/invention/.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

from ..common.paths import run_dir
from ..common.sampling import generate
from ..common.training import TrainConfig, train
from ..common.transformer import GPTConfig, ReactionGPT
from .world import CorpusSampler, ReactionConfig, ReactionWorld


@torch.no_grad()
def quick_eval(model, world, n_items=20, n=8) -> dict:
    """Unforced success on the first test questions of each type; share of gap samples declaring a new shortcut."""
    out = {}
    for typ, pairs in world.test.items():
        pairs = pairs[:n_items]
        G = generate(model, torch.tensor([world.query(s, t) for s, t in pairs]).repeat_interleave(n, 0),
                     world.max_new)
        ok, sc = [], []
        for i, (s, t) in enumerate(pairs):
            r = world.verify(s, t, G[i * n:(i + 1) * n])
            ok.append(r[0])
            sc.append(r[1])
        out[typ] = float(np.concatenate(ok).mean())
        if typ == "gap":
            out["gap_declares_new"] = float(np.isin(np.concatenate(sc), world.new).mean())
    return out


def build_world(args):
    """The world and its corpus sampler; returns (world, sampler, world config dict, experiment name)."""
    if args.corpus:
        from ..invention.world import (
            DEBUT_STEPS_TOY,
            InventingConfig,
            InventingSampler,
            InventingWorld,
        )
        cfg = InventingConfig(world_seed=args.world_seed, split_seed=args.split_seed, corpus=args.corpus,
                              debut_steps=DEBUT_STEPS_TOY)
        world = InventingWorld(cfg)
        return world, InventingSampler(world, seed=args.seed + 1000), {"kind": "inventing", **asdict(cfg)}, "invention"
    cfg = ReactionConfig(seed=args.world_seed, held_out=args.held_out)
    world = ReactionWorld(cfg)
    return world, CorpusSampler(world, seed=args.seed + 1000), {"kind": "reaction", **asdict(cfg)}, "reaction"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name (checkpoint prefix)")
    ap.add_argument("--seed", type=int, default=0, help="model seed (initialisation and data order)")
    ap.add_argument("--world_seed", type=int, default=0)
    ap.add_argument("--held_out", default="pair", choices=["pair", "triad"],
                    help="never-used family: A+B shortcuts (pair) or three-species shortcuts (triad)")
    ap.add_argument("--corpus", default=None, choices=["fixed", "inventing", "varied", "inventing2x"],
                    help="train on an inventing-corpus variant instead (Experiment 2)")
    ap.add_argument("--split_seed", type=int, default=0, help="inventing corpus: family split seed")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--save_at", default="500,1000,2000,4000,8000")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    world, sampler, world_cfg, experiment = build_world(args)
    mcfg = GPTConfig(vocab_size=world.vocab_size, d=args.d, n_layer=args.layers, n_head=args.heads)
    model = ReactionGPT(mcfg, n_species=world.cfg.d)
    tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.wd, schedule=args.schedule,
                       label_smoothing=args.label_smoothing, extra_eval_at=(100, 250),
                       save_at=tuple(int(s) for s in args.save_at.split(",") if s))
    train(args.name, model, sampler, tcfg, run_dir(experiment, "ckpt"), run_dir(experiment, "logs"),
          meta={"model_cfg": asdict(mcfg), "world_cfg": world_cfg, "args": vars(args)},
          quick_eval=lambda m: quick_eval(m, world))


if __name__ == "__main__":
    main()
