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
