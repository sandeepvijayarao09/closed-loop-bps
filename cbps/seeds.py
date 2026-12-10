"""Aggregate decoder metrics over independent training seeds (scripts/13_gru_seeds.py)."""
from __future__ import annotations

import numpy as np


def across_seeds(values) -> dict:
    """Mean, sample SD, min, max and a t-based 95% CI of the mean over training seeds.

    The CI is over training runs only; it does not include test-trial or session sampling noise,
    which the per-seed bootstrap CIs already report.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    out = {"n_seeds": n, "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if n > 1 else None,
           "min": float(v.min()), "max": float(v.max()), "values": v.tolist()}
    if n > 1:
        from scipy.stats import t
        half = float(t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
        out["mean_ci95"] = [out["mean"] - half, out["mean"] + half]
    else:
        out["mean_ci95"] = None
    return out


def aggregate(per_seed: dict, keys=("test_r2", "bps_mean", "paired_diff_vs_KF")) -> dict:
    """per_seed: {decoder: {seed: {metric: value or {"mean": ...}}}} -> {decoder: {metric: across_seeds}}."""
    out = {}
    for name, runs in per_seed.items():
        out[name] = {}
        for k in keys:
            vals = []
            for r in runs.values():
                if k not in r:
                    continue
                vals.append(r[k]["mean"] if isinstance(r[k], dict) else r[k])
            if vals:
                out[name][k] = across_seeds(vals)
    return out
