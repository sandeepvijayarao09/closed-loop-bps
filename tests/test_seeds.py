import numpy as np
import pytest
from scipy import stats

from cbps.seeds import aggregate, across_seeds


def test_across_seeds_matches_t_interval():
    v = [0.80, 0.75, 0.70, 0.90, 0.65]
    a = across_seeds(v)
    assert a["mean"] == pytest.approx(np.mean(v))
    assert a["sd"] == pytest.approx(np.std(v, ddof=1))
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=np.mean(v), scale=stats.sem(v))
    assert a["mean_ci95"] == pytest.approx([lo, hi])
    assert (a["min"], a["max"]) == (0.65, 0.90)


def test_single_seed_has_no_spread():
    a = across_seeds([0.5])
    assert a["sd"] is None and a["mean_ci95"] is None


def test_aggregate_reads_scalars_and_paired_means():
    per_seed = {"GRU-16": {"0": {"test_r2": 0.84, "bps_mean": 0.8, "paired_diff_vs_KF": {"mean": -1.6}},
                           "1": {"test_r2": 0.85, "bps_mean": 0.6, "paired_diff_vs_KF": {"mean": -1.8}}},
                "GRU-64": {"0": {"test_r2": 0.85}}}  # offline-only run: no closed-loop keys
    agg = aggregate(per_seed)
    assert agg["GRU-16"]["paired_diff_vs_KF"]["mean"] == pytest.approx(-1.7)
    assert agg["GRU-16"]["bps_mean"]["values"] == [0.8, 0.6]
    assert set(agg["GRU-64"]) == {"test_r2"}
