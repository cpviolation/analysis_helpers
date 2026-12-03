import numpy as np
import pytest

from analysis_helpers.binning import (
    adaptive_bin_edges,
)


def test_adaptive_bin_edges_respects_requested_range():
    data = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    edges = adaptive_bin_edges(data, bins=4, bins_range=(1.0, 3.0))

    assert edges[0] == pytest.approx(1.0)
    assert edges[-1] == pytest.approx(3.0)
    assert np.all(np.diff(edges) >= 0)


from analysis_helpers.binning import (  # noqa: E402
    adaptive_bin_edges_2d,
    get_bin_from_edges,
    get_bin_id,
    get_bin_id_2d,
)


def test_adaptive_bin_edges_gives_equal_populations():
    rng = np.random.default_rng(0)
    data = rng.exponential(size=10_000)
    edges = adaptive_bin_edges(data, bins=5)
    assert len(edges) == 6
    counts, _ = np.histogram(data, bins=edges)
    assert np.allclose(counts, counts.mean(), rtol=0.02)


def test_adaptive_bin_edges_weighted_equalises_sum_of_weights():
    rng = np.random.default_rng(1)
    data = rng.uniform(0, 1, 20_000)
    weights = 1 + data  # heavier at large values
    edges = adaptive_bin_edges(data, bins=4, weights=weights)
    sums, _ = np.histogram(data, bins=edges, weights=weights)
    assert np.allclose(sums, sums.mean(), rtol=0.05)


def test_adaptive_bin_edges_accepts_awkward_and_lists():
    import awkward as ak

    edges_list = adaptive_bin_edges([1.0, 2.0, 3.0, 4.0], bins=2)
    edges_ak = adaptive_bin_edges(ak.Array([1.0, 2.0, 3.0, 4.0]), bins=2)
    assert np.allclose(edges_list, edges_ak)


def test_adaptive_bin_edges_2d_validates_shape():
    with pytest.raises(ValueError):
        adaptive_bin_edges_2d(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        adaptive_bin_edges_2d(np.zeros(10))


def test_adaptive_bin_edges_2d_independent_and_nested_structure():
    rng = np.random.default_rng(2)
    data = rng.uniform(0, 1, (5000, 2))
    indep = adaptive_bin_edges_2d(data, bins=(3, 4), independent=True)
    assert len(indep[0]) == 4 and len(indep[1]) == 5
    nested = adaptive_bin_edges_2d(data, bins=(3, 4))
    assert len(nested[0]) == 4
    assert set(nested[1]) == {0, 1, 2}
    assert all(len(v) == 5 for v in nested[1].values())


def test_get_bin_id_assigns_inside_and_flags_outside():
    edges = [0.0, 1.0, 2.0, 3.0]
    ids = get_bin_id(np.array([-0.5, 0.0, 0.99, 1.0, 2.5, 3.0, 4.0]), edges)
    assert ids.tolist() == [-1, 0, 0, 1, 2, -1, -1]


def test_get_bin_from_edges_matches_get_bin_id():
    edges = [0.0, 1.0, 2.0, 3.0]
    x = np.array([-1.0, 0.5, 1.5, 2.5, 3.5])
    assert np.array_equal(get_bin_from_edges(x, edges), get_bin_id(x, edges))


def test_get_bin_id_2d_independent_regular_grid():
    binning = {0: [0.0, 1.0, 2.0], 1: [0.0, 1.0, 2.0, 3.0]}
    pts = np.array([[0.5, 0.5], [0.5, 2.5], [1.5, 0.5], [1.5, 2.5], [5.0, 0.5], [0.5, 9.0]])
    ids = get_bin_id_2d(pts, binning, independent=True)
    assert ids.tolist() == [0, 2, 3, 5, -1, -1]


def test_get_bin_id_2d_nested_binning():
    binning = {
        0: [0.0, 1.0, 2.0],
        1: {0: [0.0, 5.0, 10.0], 1: [0.0, 1.0, 2.0]},
    }
    pts = np.array([[0.5, 1.0], [0.5, 7.0], [1.5, 0.5], [1.5, 1.5], [9.0, 0.5]])
    ids = get_bin_id_2d(pts, binning)
    # ids = i * n_y_bins + j with 2 y bins per x bin; x outside -> -1
    assert ids.tolist() == [0, 1, 2, 3, -1]


def test_get_bin_id_2d_nested_y_outside_range_is_minus_one():
    binning = {
        0: [0.0, 1.0, 2.0],
        1: {0: [0.0, 5.0, 10.0], 1: [0.0, 1.0, 2.0]},
    }
    pts = np.array([[0.5, 99.0], [1.5, 99.0], [1.5, -3.0]])
    assert get_bin_id_2d(pts, binning).tolist() == [-1, -1, -1]


def test_get_bin_id_2d_validates_shape():
    with pytest.raises(ValueError):
        get_bin_id_2d(np.zeros((4, 3)), {0: [0, 1], 1: [0, 1]}, independent=True)


def test_adaptive_bin_edges_3d_zero_std_falls_back_to_equal():
    import numpy as np
    from analysis_helpers.binning import adaptive_bin_edges_3d, get_bin_id_3d
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.normal(size=2000), rng.normal(size=2000), np.ones(2000)])
    res = adaptive_bin_edges_3d(xyz, target_events_per_3d_bin=100, strategy="proportional")
    assert res["info"]["strategy"] == "equal"
    assert set(res) == {"bin_edges", "info"}
    get_bin_id_3d(xyz, res["bin_edges"])
