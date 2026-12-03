import warnings

import numpy as np
import pytest

from analysis_helpers.asymmetry import get_asymmetry_array
from analysis_helpers.efficiency import get_efficiency_array, logq, variance_correction
from analysis_helpers.kinematics import dira, doca, opening_angle
from analysis_helpers.phasespace import DalitzPhaseSpace
from analysis_helpers.statistics import unc_ratio
from analysis_helpers.utils import get_mask


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_asymmetry_empty_bin_is_nan():
    asym, err = get_asymmetry_array(np.array([0.0, 9.0]), np.array([0.0, 1.0]))
    assert np.isnan(asym[0]) and np.isnan(err[0])
    assert np.isclose(asym[1], 0.8)


def test_asymmetry_accepts_lists():
    asym, _ = get_asymmetry_array([3.0, 1.0], [1.0, 3.0])
    assert np.allclose(asym, [0.5, -0.5])


def test_efficiency_empty_bin_is_nan_without_warning():
    eff, cl = get_efficiency_array(np.array([0.0, 5.0]), np.array([0.0, 10.0]))
    assert np.isnan(eff[0])
    assert np.isclose(eff[1], 0.5)
    eff, cl = get_efficiency_array(
        np.array([0.0, 5.0]), np.array([0.0, 10.0]), np.array([0.0, 10.0])
    )
    assert np.isnan(eff[0])


def test_logq_and_variance_correction_edges():
    out = logq(0.82, np.array([-1.0, 0.0, 2.0]))
    assert np.isnan(out[0]) and np.isfinite(out[2])
    assert np.isnan(logq(1, np.array([-1.0]))[0])
    variance_correction(0.0)


def test_unc_ratio():
    assert np.isclose(unc_ratio(100.0, 50.0), 2.0 * np.sqrt(1 / 100 + 1 / 50))
    assert not np.isfinite(unc_ratio(10.0, 0.0))
    assert np.isscalar(unc_ratio(100.0, 50.0)) or np.ndim(unc_ratio(100.0, 50.0)) == 0


def test_dira_zero_momentum_or_flight():
    assert dira(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0) == 0.0
    assert dira(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) == 0.0


def test_opening_angle_parallel_and_perpendicular():
    assert np.isclose(opening_angle(1.0, 2.0, 3.0, 2.0, 4.0, 6.0), 0.0)
    assert np.isclose(opening_angle(1.0, 0.0, 1.0, -1.0, 0.0, 1.0), np.pi / 2)


def test_opening_angle_opposite_hemispheres_and_pz_zero():
    assert np.isclose(opening_angle(1.0, 2.0, 3.0, -1.0, -2.0, -3.0), np.pi)
    assert np.isclose(opening_angle(0.0, 0.0, 1.0, 0.0, 0.0, -1.0), np.pi)
    assert np.isclose(opening_angle(1.0, 0.0, 0.0, 0.0, 1.0, 0.0), np.pi / 2)
    assert np.isclose(opening_angle(1.0, 0.0, 0.0, 1.0, 0.0, 1.0), np.pi / 4)


def test_opening_angle_matches_slope_formula_for_forward_vectors():
    rng = np.random.default_rng(0)
    p1 = rng.normal(size=(3, 200)) * [[1], [1], [0.1]] + [[0], [0], [5]]
    p2 = rng.normal(size=(3, 200)) * [[1], [1], [0.1]] + [[0], [0], [5]]
    t = lambda p: (p[0] / p[2], p[1] / p[2])
    (t1x, t1y), (t2x, t2y) = t(p1), t(p2)
    old = np.arccos(
        np.clip(
            (t1x * t2x + t1y * t2y + 1)
            / np.sqrt((t1x**2 + t1y**2 + 1) * (t2x**2 + t2y**2 + 1)),
            -1,
            1,
        )
    )
    assert np.allclose(opening_angle(*p1, *p2), old)


def test_opening_angle_zero_vector_is_zero():
    assert opening_angle(0.0, 0.0, 0.0, 1.0, 2.0, 3.0) == 0.0


def test_opening_angle_rounding_does_not_give_nan():
    # nearly identical directions whose cosine rounds above 1
    v = 0.1 + 0.2
    out = opening_angle(v, v, 1.0, v, v, 1.0)
    assert out == pytest.approx(0.0, abs=1e-7)


def test_doca_parallel_lines_no_warning():
    out = doca(0.0, 0.0, 0.0, 0.1, 0.1, 1.0, 0.0, 0.0, 0.1, 0.1)
    assert not np.isfinite(out) or out >= 0


def test_get_mask_accepts_lists_and_keeps_range_keyword():
    mask = get_mask([1.0, 2.0, 3.0], range=(1.5, 3.0))
    assert mask.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        get_mask([[1.0], [2.0]])


def test_inside_far_outside_points_rejected_without_warning():
    ps = DalitzPhaseSpace(0.14, 0.14, 0.14, 1.865)
    pts = np.array([[-1.0, -1.0], [0.0, 0.0], [-5.0, 1.0], [100.0, 100.0]])
    assert not ps.inside(pts).any()
