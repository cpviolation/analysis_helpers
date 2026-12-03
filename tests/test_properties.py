import numpy as np
import pytest

from analysis_helpers.asymmetry import get_asymmetry_array
from analysis_helpers.efficiency import get_efficiency_array, wilson_interval

SEEDS = range(5)


@pytest.mark.parametrize("seed", SEEDS)
def test_asymmetry_is_antisymmetric_and_bounded(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 1000, 50).astype(float)
    b = rng.integers(1, 1000, 50).astype(float)
    a_ab, e_ab = get_asymmetry_array(a, b)
    a_ba, e_ba = get_asymmetry_array(b, a)
    assert np.allclose(a_ab, -a_ba)
    assert np.allclose(e_ab, e_ba)
    assert np.all(np.abs(a_ab) <= 1)
    assert np.all(e_ab >= 0)


@pytest.mark.parametrize("seed", SEEDS)
def test_asymmetry_error_shrinks_with_statistics(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(10, 100, 20).astype(float)
    b = rng.integers(10, 100, 20).astype(float)
    _, e1 = get_asymmetry_array(a, b)
    _, e2 = get_asymmetry_array(100 * a, 100 * b)
    assert np.all(e2 < e1)


@pytest.mark.parametrize("seed", SEEDS)
def test_efficiency_bounded_with_ordered_interval(seed):
    rng = np.random.default_rng(seed)
    total = rng.integers(5, 2000, 40).astype(float)
    passed = np.floor(total * rng.uniform(0, 1, 40))
    eff, (lo, hi) = get_efficiency_array(passed, total)
    assert np.all((eff >= 0) & (eff <= 1))
    assert np.all(lo <= eff + 1e-12) and np.all(eff <= hi + 1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_wilson_interval_contains_estimate_and_stays_in_unit_range(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(5, 5000, 40).astype(float)
    p = rng.uniform(0.01, 0.99, 40)
    lo, hi = wilson_interval(p, n)
    assert np.all(lo < hi)
    assert np.all(lo >= -1e-9) and np.all(hi <= 1 + 1e-9)
    assert np.all((lo <= p + 0.05) & (p - 0.05 <= hi))
