"""The training loop shared by every from-scratch model.

Recipe: AdamW (betas 0.9, 0.98; weight decay on matrices only), 500 warm-up steps, then cosine
decay to 5% of the peak rate (or a constant rate), batch 256, gradient clipping at 1, loss on the
solution tokens only. A run resumes from its `_latest` checkpoint if one exists, including the
optimizer, the data sampler's random state and torch's random state, so an interrupted run
continues exactly where it stopped.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from .sampling import DEVICE


@dataclass
class TrainConfig:
    steps: int = 12000
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.1
    warmup: int = 500
    schedule: str = "cosine"          # cosine | constant
    label_smoothing: float = 0.0
    eval_every: int = 1000
    ckpt_every: int = 500
    save_at: tuple = (500, 1000, 2000, 4000, 8000)
    extra_eval_at: tuple = ()
    trim_padding: bool = True         # cut each batch at its longest document (the reaction-world recipe)

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * step / self.warmup
        if self.schedule == "constant":
            return self.lr
        frac = (step - self.warmup) / (self.steps - self.warmup)
        return self.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))


def train(name: str, model, sampler, cfg: TrainConfig, ckpt_dir: str, log_dir: str,
          meta: dict, quick_eval: Callable | None = None, device: str = DEVICE):
    """Train `model` on batches from `sampler.batch(batch_size, step) -> (tokens, loss_mask)`.

    `meta` is stored in every checkpoint (model and world configs) so that a checkpoint alone
    rebuilds the model and its world. Snapshots `{name}_s{step}.pt` are written at `cfg.save_at`
    and the final model at `{name}.pt`.
    """
    model.to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.98))
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    final_path = os.path.join(ckpt_dir, f"{name}.pt")
    latest_path = os.path.join(ckpt_dir, f"{name}_latest.pt")
    if os.path.exists(final_path):
        print("already finished:", final_path)
        return
    start = 1
    if os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sampler.rng.bit_generator.state = ck["sampler_rng"]
        torch.set_rng_state(ck["torch_rng"])
        start = ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    log = open(os.path.join(log_dir, f"{name}.jsonl"), "a" if start > 1 else "w")
    step = start

    def save(path, full=False):
        payload = {**meta, "model": model.state_dict(), "train_cfg": asdict(cfg), "step": step}
        if full:
            payload.update(opt=opt.state_dict(), sampler_rng=sampler.rng.bit_generator.state,
                           torch_rng=torch.get_rng_state())
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)

    print(f"{name}: {model.n_params():,} parameters on {device}", flush=True)
    t0, ema = time.time(), None
    for step in range(start, cfg.steps + 1):
        X, M = sampler.batch(cfg.batch_size, step)
        L = int((X != 0).sum(1).max()) if cfg.trim_padding else X.shape[1]
        X = torch.from_numpy(X[:, :L]).to(device)
        M = torch.from_numpy(M[:, :L]).to(device)
        logits = model(X[:, :-1])
        token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), X[:, 1:].reshape(-1),
                                     reduction="none", label_smoothing=cfg.label_smoothing)
        loss = (token_loss * M[:, 1:].reshape(-1)).sum() / M[:, 1:].sum()
        for g in opt.param_groups:
            g["lr"] = cfg.lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if quick_eval and (step % cfg.eval_every == 0 or step == cfg.steps or step in cfg.extra_eval_at):
            model.eval()
            rec = {"step": step, "loss": ema, "time": time.time() - t0, **quick_eval(model)}
            model.train()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step in cfg.save_at:
            save(os.path.join(ckpt_dir, f"{name}_s{step}.pt"))
        if step % cfg.ckpt_every == 0:
            save(latest_path, full=True)
    save(final_path)
    if os.path.exists(latest_path):
        os.remove(latest_path)
    print("done", round(time.time() - t0), "s", flush=True)
