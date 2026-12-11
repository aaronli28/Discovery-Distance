"""Where runs are written: `$DD_RUNS` (default `./runs`), one directory per experiment.

    runs/<experiment>/ckpt/      checkpoints
    runs/<experiment>/results/   per-item measurements and analysis outputs
    runs/<experiment>/logs/      training logs
"""
from __future__ import annotations

import os


def runs_root() -> str:
    return os.environ.get("DD_RUNS", "runs")


def run_dir(experiment: str, kind: str) -> str:
    """Directory `runs/<experiment>/<kind>` (kind: ckpt, results or logs), created on first use."""
    path = os.path.join(runs_root(), experiment, kind)
    os.makedirs(path, exist_ok=True)
    return path


def ckpt_path(experiment: str, run: str, step: int | None = None, final_step: int = 12000) -> str:
    """Path of a run's checkpoint at `step` (the final checkpoint has no step suffix)."""
    suffix = "" if step is None or step == final_step else f"_s{step}"
    return os.path.join(run_dir(experiment, "ckpt"), f"{run}{suffix}.pt")


def items_path(experiment: str, run: str, step: int, final_step: int = 12000, kind: str = "items") -> str:
    """Path of a run's per-item measurements at `step`."""
    suffix = "" if step == final_step else f"_s{step}"
    return os.path.join(run_dir(experiment, "results"), f"{run}{suffix}_{kind}.csv")
