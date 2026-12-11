"""Measurement primitives for graph-world checkpoints (Appendix C): loading and forced sampling."""
from __future__ import annotations

import numpy as np
import torch

from ..common.sampling import DEVICE, generate
from ..common.transformer import GPTConfig, GraphGPT
from .world import GraphConfig, GraphWorld


def world_from_config(cfg: dict) -> GraphWorld:
    """Rebuild the world stored in a checkpoint's `world_cfg`."""
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    assert kind == "graph", f"not a graph-world checkpoint: {kind!r}"
    return GraphWorld(GraphConfig(**cfg))


def load(path: str, device: str = DEVICE):
    """Load a checkpoint written by `graph.train`; returns (model, world, checkpoint dict).

    The model is built before its weights are loaded, so this consumes torch's CPU random stream
    exactly as training's initialisation does (seed before calling for reproducible sampling).
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    world = world_from_config(ck["world_cfg"])
    model = GraphGPT(GPTConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), world, ck


def sample(model, world, A, B, n, temp=1.0):
    """n unforced solutions of (A, B); returns the verifier's (success, shortcut, steps, status)."""
    G = generate(model, torch.tensor([world.query(A, B)]).repeat(n, 1), world.max_new, temp=temp)
    return world.verify(A, B, G)


def forced(model, world, A, B, defs, n, temp=1.0):
    """Sample n solutions after each forced DEF line in `defs` (equal-length token lists), in one batch.

    Returns success (len(defs), n) and verifier status (len(defs), n).
    """
    q = world.query(A, B)
    pre = torch.tensor([q + d for d in defs]).repeat_interleave(n, 0)
    G = generate(model, pre, world.max_new - len(defs[0]), temp=temp)
    ok, _, _, status = world.verify(A, B, np.concatenate([pre[:, len(q):].numpy(), G], 1))
    return ok.reshape(len(defs), n), status.reshape(len(defs), n)
