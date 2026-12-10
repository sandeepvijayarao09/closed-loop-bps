"""Rank correlation between two per-decoder scores, for a small number of decoders.

Spearman's rho and Kendall's tau-b, with a two-sided permutation p-value that is exact (all n!
orderings) when n is small and Monte Carlo otherwise, plus an optional percentile bootstrap CI
over decoders. With 5-13 decoders the permutation p-value is the primary inference; the
bootstrap CI over decoders is rough (resamples contain ties) and is reported only as a guide.

The permutation null treats decoders as exchangeable. Decoders from one family (e.g. GRU-16 ...
GRU-256) are not independent, so read p-values as descriptive of this decoder set.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import rankdata

EXACT_MAX_N = 9  # 9! = 362,880 orderings; above this use Monte Carlo


def spearman(x, y) -> float:
    """Spearman's rho: Pearson correlation of average ranks (ties get mid-ranks)."""
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rx ** 2).sum() * (ry ** 2).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def _pairs(n: int):
    i, j = np.triu_indices(n, 1)
    return i, j


def kendall_tau_b(x, y) -> float:
    """Kendall's tau-b (tie-corrected), the variant scipy.stats.kendalltau returns."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = _pairs(len(x))
    sx, sy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    den = math.sqrt(float((sx != 0).sum() * (sy != 0).sum()))
    return float((sx * sy).sum() / den) if den > 0 else float("nan")


def _perm_stats(x, y, perms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rho and tau-b for y reordered by each row of perms (x fixed)."""
    rx = rankdata(x)
    rx = rx - rx.mean()
    ry = rankdata(y)[perms]
    ry = ry - ry.mean(1, keepdims=True)
    rho = (ry * rx).sum(1) / np.sqrt((rx ** 2).sum() * (ry ** 2).sum(1))
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = _pairs(len(x))
    sx = np.sign(x[i] - x[j])
    yp = y[perms]
    sy = np.sign(yp[:, i] - yp[:, j])
    tau = (sy * sx).sum(1) / np.sqrt((sx != 0).sum() * (sy != 0).sum(1))
    return rho, tau


def permutation_pvalues(x, y, n_mc: int = 200_000, seed: int = 0, chunk: int = 50_000) -> dict:
    """Two-sided permutation p-values for rho and tau-b. Exact for n <= EXACT_MAX_N."""
    n = len(x)
    rho0, tau0 = spearman(x, y), kendall_tau_b(x, y)
    eps = 1e-12
    if n <= EXACT_MAX_N:
        perms = np.array(list(itertools.permutations(range(n))), dtype=np.int16)
        rho, tau = _perm_stats(x, y, perms)
        return {"method": "exact", "n_permutations": int(len(perms)),
                "p_spearman": float(np.mean(np.abs(rho) >= abs(rho0) - eps)),
                "p_kendall": float(np.mean(np.abs(tau) >= abs(tau0) - eps))}
    rng = np.random.default_rng(seed)
    hit_r = hit_t = 0
    done = 0
    while done < n_mc:
        m = min(chunk, n_mc - done)
        perms = np.argsort(rng.random((m, n)), axis=1)
        rho, tau = _perm_stats(x, y, perms)
        hit_r += int((np.abs(rho) >= abs(rho0) - eps).sum())
        hit_t += int((np.abs(tau) >= abs(tau0) - eps).sum())
        done += m
    return {"method": "monte_carlo", "n_permutations": int(n_mc), "seed": seed,
            "p_spearman": (hit_r + 1) / (n_mc + 1), "p_kendall": (hit_t + 1) / (n_mc + 1)}


def bootstrap_ci_over_decoders(x, y, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI for rho and tau-b, resampling decoders with replacement.

    Resamples in which either score is constant (statistic undefined) are dropped and counted.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    rhos, taus = [], []
    for ix in idx:
        r, t = spearman(x[ix], y[ix]), kendall_tau_b(x[ix], y[ix])
        if np.isfinite(r) and np.isfinite(t):
            rhos.append(r)
            taus.append(t)
    q = [alpha / 2, 1 - alpha / 2]
    return {"n_boot": n_boot, "n_dropped_degenerate": int(n_boot - len(rhos)), "seed": seed,
            "spearman_ci95": [float(v) for v in np.quantile(rhos, q)],
            "kendall_ci95": [float(v) for v in np.quantile(taus, q)]}


def bootstrap_ci_over_sessions(x, per_session_y: np.ndarray, n_boot: int = 10_000, seed: int = 0,
                               alpha: float = 0.05) -> dict:
    """Percentile CI for rho and tau-b when y is a mean over shared evaluation sessions.

    per_session_y is [n_decoders, n_sessions] with the same seeds for every decoder (common random
    numbers). Sessions are resampled jointly across decoders; x is held fixed. This captures the
    closed-loop sampling noise in y only, not uncertainty in x or in the choice of decoders.
    """
    Y = np.asarray(per_session_y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, Y.shape[1], (n_boot, Y.shape[1]))
    rhos = np.array([spearman(x, Y[:, ix].mean(1)) for ix in idx])
    taus = np.array([kendall_tau_b(x, Y[:, ix].mean(1)) for ix in idx])
    q = [alpha / 2, 1 - alpha / 2]
    return {"n_boot": n_boot, "seed": seed, "n_sessions": int(Y.shape[1]),
            "spearman_ci95": [float(v) for v in np.quantile(rhos, q)],
            "kendall_ci95": [float(v) for v in np.quantile(taus, q)]}


def summarize(names, x, y, per_session_y=None, bootstrap_decoders: bool = True, **kw) -> dict:
    """All statistics for one decoder set."""
    out = {"decoders": list(names), "n": len(names), "x": [float(v) for v in x], "y": [float(v) for v in y],
           "spearman_rho": spearman(x, y), "kendall_tau_b": kendall_tau_b(x, y),
           "permutation": permutation_pvalues(x, y, **kw)}
    out["bootstrap_over_decoders"] = bootstrap_ci_over_decoders(x, y) if bootstrap_decoders else None
    out["bootstrap_over_sessions"] = (bootstrap_ci_over_sessions(x, per_session_y)
                                      if per_session_y is not None else None)
    return out
