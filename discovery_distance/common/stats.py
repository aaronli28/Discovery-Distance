"""Small statistics helpers shared by the analyses."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta

LN2 = math.log(2)


def surprisal_ci(k: int, n: int, alpha: float = 0.05) -> dict:
    """Distance S = -log2 p from k successes in n samples, with a Clopper-Pearson interval.

    When k == 0 the estimate is censored: S is the one-sided (1 - alpha) lower bound.
    """
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    if k == 0:
        p_up = 1 - alpha ** (1 / n)
        return dict(S=-math.log2(p_up), S_lo=-math.log2(p_up), S_hi=math.inf, censored=True)
    return dict(S=-math.log2(k / n), S_lo=-math.log2(hi), S_hi=-math.log2(lo) if lo > 0 else math.inf,
                censored=False)


def log2_budget_half(p: float) -> float:
    """log2 of the best-of-N budget that succeeds with probability 1/2 (Proposition 2)."""
    if p <= 0:
        return math.inf
    if p >= 1:
        return 0.0
    return math.log2(max(1.0, LN2 / -math.log1p(-p)))


def coverage(p, n: int) -> float:
    """Expected share of questions solved by best-of-n search with a perfect verifier."""
    p = np.clip(np.nan_to_num(np.asarray(p, float)), 0, 1)
    return float(np.mean(1 - (1 - p) ** n))


def slope_per_doubling(Y, steps):
    """Per-row least-squares slope of Y (rows x steps) against log2(step): bits per doubling."""
    x = np.log2(np.asarray(steps, float))
    x = x - x.mean()
    Y = np.asarray(Y, float)
    return (Y - Y.mean(1, keepdims=True)) @ x / (x @ x)


def bootstrap_mean(v, B: int, rng):
    """Mean of v with a 95% percentile interval from B item resamples."""
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), (B, len(v)))
    return v.mean(), *np.percentile(v[idx].mean(1), [2.5, 97.5])


def bootstrap_splits(vals_by_split, B: int, rng):
    """Average over splits of per-item means, resampling items within each split independently.

    Returns (estimate, 95% interval, bootstrap draws).
    """
    est = np.mean([v.mean() for v in vals_by_split])
    draws = np.zeros(B)
    for v in vals_by_split:
        draws += v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    draws /= len(vals_by_split)
    return est, np.percentile(draws, [2.5, 97.5]), draws


def holm(ps):
    """Holm-adjusted p-values."""
    ps = np.asarray(ps, float)
    adj, running = np.zeros(len(ps)), 0.0
    for k, i in enumerate(np.argsort(ps)):
        running = max(running, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, running)
    return adj
