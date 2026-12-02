import numpy as np

from analysis_helpers import dalitz, efficiency, selection_metrics, utils


def test_sw_metrics_do_not_crash():
    out = selection_metrics.calculate_significance_and_puritySW(
        None, np.array([50.0, 50.0]), np.array([10.0, 10.0])
    )
    assert set(out) == {"significance", "purity", "significance_purity"}
    sign, _ = out["significance"]
    assert np.isclose(sign, 100.0 / np.sqrt(120.0))
    assert np.isclose(out["purity"][0], 1 - 20.0 / 120.0)


def test_lorentz_vector_shape():
    space = dalitz.vector(np.ones(3), np.zeros(3), np.zeros(3))
    lv = dalitz.lorentz_vector(space, np.full(3, 2.0))
    assert lv.shape == (3, 4)
    assert np.all(lv[:, 3] == 2.0)


def test_get_sumw2():
    data = np.array([0.1, 0.2, 0.8])
    w = np.array([2.0, 3.0, 4.0])
    out = efficiency.get_sumw2(data, w, np.array([0.0, 0.5, 1.0]))
    assert np.allclose(out, [13.0, 16.0])


def test_to_numpy_awkward_and_list():
    import awkward as ak

    assert np.array_equal(utils.to_numpy(ak.Array([1, 2, 3])), [1, 2, 3])
    assert np.array_equal(utils.to_numpy([1, 2]), [1, 2])


def test_sideband_scale_factor_uses_total_sideband_width():
    from analysis_helpers.selection_metrics import (
        calculate_significance_and_purity,
        significance,
    )

    rng = np.random.default_rng(1)
    data = np.concatenate([rng.uniform(0, 10, 5000), rng.normal(5, 0.1, 500)])
    signal = (4.8, 5.2)
    sidebands = [(3.0, 4.0), (6.0, 8.0)]  # widths 1 and 2
    out = calculate_significance_and_purity(data, signal, sidebands)
    nsb = np.sum((signal[0] < data) & (data < signal[1]))
    nb = sum(np.sum((lo < data) & (data < hi)) for lo, hi in sidebands)
    sf = (signal[1] - signal[0]) / 3.0
    assert np.isclose(out["significance"][0], significance(nsb, nb, sf)[0])
    assert np.isclose(out["purity"][0], 1 - sf * nb / nsb)


def test_uncertainties_match_numerical_propagation():
    from analysis_helpers.selection_metrics import (
        purity,
        significance,
        significance_purity,
    )

    nsb, nb, sf = 400.0, 300.0, 0.4
    s_sb, s_b = np.sqrt(nsb), np.sqrt(nb)
    for func in (significance, purity, significance_purity):
        h = 1e-5
        d_sb = (func(nsb + h, nb, sf)[0] - func(nsb - h, nb, sf)[0]) / (2 * h)
        d_b = (func(nsb, nb + h, sf)[0] - func(nsb, nb - h, sf)[0]) / (2 * h)
        expected = np.sqrt((d_sb * s_sb) ** 2 + (d_b * s_b) ** 2)
        assert np.isclose(func(nsb, nb, sf)[1], expected, rtol=1e-5), func.__name__
