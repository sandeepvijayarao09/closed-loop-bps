import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from cbps.rankcorr import (bootstrap_ci_over_decoders, bootstrap_ci_over_sessions, kendall_tau_b,
                           permutation_pvalues, spearman)

ROOT = Path(__file__).resolve().parents[1]


def test_point_estimates_match_scipy_with_ties():
    rng = np.random.default_rng(0)
    for n in (5, 8, 13):
        x = rng.integers(0, 4, n).astype(float)  # ties on purpose
        y = rng.standard_normal(n)
        assert spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic)
        assert kendall_tau_b(x, y) == pytest.approx(stats.kendalltau(x, y).statistic)


def test_exact_pvalue_for_perfect_monotone_n5():
    x = np.arange(5.0)
    p = permutation_pvalues(x, -x)
    assert p["method"] == "exact" and p["n_permutations"] == 120
    # only the identity and the full reversal reach |rho| = 1 (and |tau| = 1)
    assert p["p_spearman"] == pytest.approx(2 / 120)
    assert p["p_kendall"] == pytest.approx(2 / 120)


def test_exact_kendall_pvalue_matches_scipy_exact():
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal(8), rng.standard_normal(8)
    p = permutation_pvalues(x, y)
    assert p["p_kendall"] == pytest.approx(stats.kendalltau(x, y, method="exact").pvalue, abs=1e-9)


def test_monte_carlo_pvalue_close_to_exact_reference():
    rng = np.random.default_rng(1)
    x = np.arange(11.0)
    y = x + rng.normal(0, 4, 11)
    p = permutation_pvalues(x, y, n_mc=100_000)
    assert p["method"] == "monte_carlo"
    ref = stats.permutation_test((y,), lambda a: stats.spearmanr(x, a).statistic, permutation_type="pairings",
                                 n_resamples=100_000, random_state=2).pvalue
    assert p["p_spearman"] == pytest.approx(ref, abs=0.01)


def test_bootstrap_cis_bracket_estimate():
    rng = np.random.default_rng(2)
    x = np.arange(10.0)
    per_session = x[:, None] * 0.3 + rng.normal(0, 1, (10, 40))
    y = per_session.mean(1)
    bd = bootstrap_ci_over_decoders(x, y, n_boot=2000)
    bs = bootstrap_ci_over_sessions(x, per_session, n_boot=500)
    for b in (bd, bs):
        lo, hi = b["spearman_ci95"]
        assert -1 <= lo <= spearman(x, y) <= hi <= 1


def test_committed_rank_correlation_matches_committed_inputs():
    """results/rank_correlation.json must agree with the result files it is computed from."""
    f = ROOT / "results" / "rank_correlation.json"
    if not f.exists():
        pytest.skip("rank_correlation.json not generated")
    spec = importlib.util.spec_from_file_location("rc12", ROOT / "scripts" / "12_rank_correlation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads(f.read_text())["sets"]
    for k, (names, x, y, _) in mod.build_sets().items():
        assert saved[k]["decoders"] == list(names)
        assert saved[k]["spearman_rho"] == pytest.approx(spearman(x, y))
        assert saved[k]["kendall_tau_b"] == pytest.approx(kendall_tau_b(x, y))
