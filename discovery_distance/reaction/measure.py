"""Measurement primitives for reaction-world checkpoints: loading, DEF-line tables, forced sampling."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from ..common.sampling import DEVICE, generate
from ..common.transformer import GPTConfig, ReactionGPT
from .world import ReactionConfig, ReactionWorld

FORCED_ROWS = 4096   # sequences per forced-sampling batch (bounds GPU memory; results are unchanged)


def world_from_config(cfg: dict):
    """Rebuild the world stored in a checkpoint."""
    cfg = dict(cfg)
    kind = cfg.pop("kind", "reaction")
    if kind == "inventing":
        from ..invention.world import InventingConfig, InventingWorld
        cfg["debut_steps"] = tuple(cfg["debut_steps"])
        return InventingWorld(InventingConfig(**cfg))
    cfg["held_out_pair"] = tuple(cfg["held_out_pair"])
    return ReactionWorld(ReactionConfig(**cfg))


def load(path: str, device: str = DEVICE):
    """Load a checkpoint written by `reaction.train`; returns (model, world, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    world = world_from_config(ck["world_cfg"])
    model = ReactionGPT(GPTConfig(**ck["model_cfg"]), n_species=world.cfg.d)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), world, ck


@dataclass
class DefTable:
    """Every possible DEF line with its shortcut id (-2 if none) and whether it is canonical."""
    tokens: list
    shortcut: np.ndarray
    canonical: np.ndarray

    @classmethod
    def of(cls, world) -> "DefTable":
        lines = world.def_lines()
        return cls([x for x, _, _ in lines], np.array([c for _, c, _ in lines]),
                   np.array([k for _, _, k in lines]))

    def mask(self, shortcuts) -> np.ndarray:
        return np.isin(self.shortcut, list(shortcuts))

    def per_shortcut(self, probs, n_shortcuts: int) -> np.ndarray:
        """Sum line probabilities by declared shortcut."""
        ok = self.shortcut >= 0
        return np.bincount(self.shortcut[ok], weights=probs[ok], minlength=n_shortcuts)


def forced(model, world, s, t, defs, n, temp=1.0):
    """Sample n solutions after each forced first line in `defs` (token lists, any lengths).

    Returns success (len(defs), n) and verifier status (len(defs), n).
    """
    q = world.query(s, t)
    succ = np.zeros((len(defs), n), bool)
    status = np.zeros((len(defs), n), np.int64)
    by_len = defaultdict(list)
    for i, dt in enumerate(defs):
        by_len[len(dt)].append(i)
    chunk = max(1, FORCED_ROWS // n)
    for L, idx_all in by_len.items():
        for c0 in range(0, len(idx_all), chunk):
            idx = idx_all[c0:c0 + chunk]
            pre = torch.tensor([q + defs[i] for i in idx]).repeat_interleave(n, 0)
            G = generate(model, pre, world.max_new - L, temp=temp)
            ok, _, _, st = world.verify(s, t, np.concatenate([pre[:, len(q):].numpy(), G], 1))
            succ[idx] = ok.reshape(len(idx), n)
            status[idx] = st.reshape(len(idx), n)
    return succ, status


def sample(model, world, s, t, n, temp=1.0):
    """n unforced solutions; returns the verifier's (success, shortcut, steps, status)."""
    G = generate(model, torch.tensor([world.query(s, t)]).repeat(n, 1), world.max_new, temp=temp)
    return world.verify(s, t, G)
