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
    assert ids.tolist() == [-1, 0, 0, 1, 2, 2, -1]  # upper edge of the last bin is included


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


# --- upper-edge convention: the last bin of every axis / nested level is closed ---
from analysis_helpers.binning import adaptive_bin_edges_3d, get_bin_id_3d


def test_get_bin_id_upper_edge_and_nan():
    edges = [0.0, 1.0, 2.0]
    x = np.array([1.0, 2.0, 2.0000001, -1e-9, np.nan])
    assert get_bin_id(x, edges).tolist() == [1, 1, -1, -1, -1]
    assert get_bin_from_edges(x, edges).tolist() == [1, 1, -1, -1, -1]


def test_get_bin_id_matches_np_histogram_counts():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 6, 5000).astype(float)  # discrete: many events on edges
    edges = np.array([0.0, 2.0, 4.0, 5.0])
    ids = get_bin_id(data, edges)
    counts = np.bincount(ids[ids >= 0], minlength=3)
    assert counts.tolist() == np.histogram(data, bins=edges)[0].tolist()


def test_get_bin_id_2d_independent_upper_edges():
    b = {0: [0.0, 1.0, 2.0], 1: [0.0, 1.0, 2.0, 3.0]}
    pts = np.array([[2.0, 1.0], [1.0, 3.0], [2.0, 3.0], [2.1, 1.0], [1.0, 3.1]])
    assert get_bin_id_2d(pts, b, independent=True).tolist() == [4, 5, 5, -1, -1]


def test_get_bin_id_2d_nested_upper_edges():
    b = {0: [0.0, 1.0, 2.0], 1: {0: [0.0, 1.0, 2.0], 1: [0.0, 5.0, 6.0]}}
    pts = np.array([[2.0, 1.0],   # x last edge (closed) -> slice 1, y=1 in [0, 5) -> id 2
                    [1.0, 5.0],   # interior x edge -> slice 1; interior y edge -> upper bin -> id 3
                    [1.0, 6.0],   # y last edge of slice 1 (closed) -> id 3
                    [0.5, 2.0],   # y last edge of slice 0 (closed) -> id 1
                    [0.5, 2.1], [2.1, 1.0]])  # outside -> -1
    assert get_bin_id_2d(pts, b).tolist() == [2, 3, 3, 1, -1, -1]


def test_get_bin_id_3d_upper_edges_both_modes():
    rng = np.random.default_rng(1)
    xyz = rng.uniform(size=(4000, 3))
    for independent in (False, True):
        res = adaptive_bin_edges_3d(xyz, bins=(3, 3, 3), independent=independent)
        ids = get_bin_id_3d(xyz, res["bin_edges"], independent=independent)
        # adaptive edges end at the data maximum: no event may be dropped
        assert (ids >= 0).all(), independent
        assert ids.max() == 26


def test_adaptive_edges_do_not_drop_events_in_any_dimension():
    rng = np.random.default_rng(2)
    xy = rng.exponential(size=(3000, 2))
    for independent in (False, True):
        b = adaptive_bin_edges_2d(xy, bins=(4, 3), independent=independent)
        assert (get_bin_id_2d(xy, b, independent=independent) >= 0).all()
    e = adaptive_bin_edges(xy[:, 0], bins=5)
    assert (get_bin_id(xy[:, 0], e) >= 0).all()


def test_adaptive_bin_edges_3d_requires_bins_or_target():
    xyz = np.random.default_rng(3).uniform(size=(100, 3))
    with pytest.raises(ValueError):
        adaptive_bin_edges_3d(xyz)


def test_adaptive_bin_edges_3d_zero_std_falls_back_to_equal():
    import numpy as np
    from analysis_helpers.binning import adaptive_bin_edges_3d, get_bin_id_3d
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.normal(size=2000), rng.normal(size=2000), np.ones(2000)])
    res = adaptive_bin_edges_3d(xyz, target_events_per_3d_bin=100, strategy="proportional")
    assert res["info"]["strategy"] == "equal"
    assert set(res) == {"bin_edges", "info"}
    get_bin_id_3d(xyz, res["bin_edges"])
