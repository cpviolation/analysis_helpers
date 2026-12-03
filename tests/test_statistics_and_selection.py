import numpy as np
import pandas as pd
import pytest

from analysis_helpers.selection_metrics import (
    calculate_significance_and_purity,
    calculate_significance_and_puritySW,
    purity,
    significance,
    significance_and_purity_values,
    significance_and_purity_valuesSW,
    significance_purity,
)
from analysis_helpers.statistics import covariance_from_correlation, unc_ratio


def test_covariance_from_correlation_percent():
    cov = covariance_from_correlation(50.0, np.array([2.0, 3.0]))
    assert cov.shape == (2, 2)
    assert np.isclose(cov[0, 1], 0.5 * 2.0 * 3.0)
    assert np.allclose(cov, cov.T)


def test_unc_ratio_explicit_uncertainties():
    out = unc_ratio(10.0, 5.0, s1=1.0, s2=0.5)
    assert np.isclose(out, 2.0 * np.sqrt((1 / 10) ** 2 + (0.5 / 5) ** 2))


def test_significance_purity_known_values():
    sign, _ = significance(120.0, 20.0, sf=1.0)
    assert np.isclose(sign, 100.0 / np.sqrt(120.0))
    puri, _ = purity(120.0, 20.0, sf=1.0)
    assert np.isclose(puri, 100.0 / 120.0)
    sp, _ = significance_purity(120.0, 20.0, sf=1.0)
    assert np.isclose(sp, sign * puri)


def test_explicit_uncertainties_are_used():
    _, e_default = purity(100.0, 20.0)
    _, e_custom = purity(100.0, 20.0, Nsb_err=0.0, Nb_err=0.0)
    assert e_custom == 0.0 and e_default > 0


def test_calculate_significance_and_purity_single_sideband():
    data = np.concatenate([np.full(120, 5.0), np.full(20, 8.0)])
    out = calculate_significance_and_purity(data, (4.0, 6.0), [(7.0, 9.0)])
    assert np.isclose(out["significance"][0], 100.0 / np.sqrt(120.0))
    assert np.isclose(out["purity"][0], 100.0 / 120.0)


def _frame():
    rng = np.random.default_rng(0)
    n = 4000
    mass = np.concatenate([rng.normal(5.0, 0.1, n // 2), rng.uniform(4.0, 6.0, n // 2)])
    score = np.concatenate([rng.normal(1, 1, n // 2), rng.normal(-1, 1, n // 2)])
    return pd.DataFrame({"mass": mass, "score": score})


def test_significance_and_purity_values_scan_both_directions():
    df = _frame()
    sidebands = [(4.0, 4.4), (5.6, 6.0)]
    cuts = [-1.0, 0.0, 1.0]
    up = significance_and_purity_values(df, "score", "mass", (4.8, 5.2), sidebands, cuts, ">")
    down = significance_and_purity_values(df, "score", "mass", (4.8, 5.2), sidebands, cuts, "<")
    assert len(up) == len(down) == 3
    # a tighter '>' cut on a signal-like score improves purity
    assert up[2]["purity"][0] > up[0]["purity"][0]
    with pytest.raises(ValueError):
        significance_and_purity_values(df, "score", "mass", (4.8, 5.2), sidebands, cuts, "!=")


def test_sw_variants():
    out = calculate_significance_and_puritySW(None, np.array([80.0, 20.0]), np.array([10.0, 10.0]))
    assert np.isclose(out["purity"][0], 1 - 20.0 / 120.0)
    df = pd.DataFrame({"x": np.arange(6.0), "m": np.arange(6.0)})
    sw = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    bw = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    res = significance_and_purity_valuesSW(df, "x", "m", sw, bw, [1.0, 3.0], ">")
    assert len(res) == 2
    with pytest.raises(ValueError):
        significance_and_purity_valuesSW(df, "x", "m", sw, bw, [1.0], "bad")
