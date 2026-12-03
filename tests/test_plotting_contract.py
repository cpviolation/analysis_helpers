import warnings

import matplotlib

matplotlib.use("Agg")

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pytest

from analysis_helpers import plotting as p


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _data(n=400, seed=0):
    return np.random.default_rng(seed).normal(size=n)


def _n_artists(ax):
    return len(ax.patches) + len(ax.lines) + len(ax.collections) + len(ax.containers)


def _assert_fig_ax(result, ax=None):
    fig, out_ax = result
    assert isinstance(fig, plt.Figure)
    if ax is not None:
        assert out_ax is ax
        assert fig is ax.get_figure()


def test_plot_hist_returns_figure_and_axes_with_and_without_ax():
    _assert_fig_ax(p.plot_hist(_data()))
    _, ax = plt.subplots()
    _assert_fig_ax(p.plot_hist(_data(), ax=ax), ax)


def test_plot_hists_and_double_hist_return_figure_and_axes():
    x, y = _data(seed=0), _data(seed=1) + 1
    _assert_fig_ax(p.plot_hists([x, y]))
    _assert_fig_ax(p.plot_double_hist(x, y))
    _, ax = plt.subplots()
    _assert_fig_ax(p.plot_double_hist(x, y, ax=ax), ax)


def test_plot_double_hist_draws_on_the_given_axes():
    x, y = _data(seed=0), _data(seed=1) + 1
    _, (a1, a2) = plt.subplots(1, 2)
    p.plot_double_hist(x, y, ax=a1)
    assert _n_artists(a1) > 0
    assert _n_artists(a2) == 0


def test_plot_double_hist_without_labels_does_not_warn():
    x, y = _data(seed=0), _data(seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p.plot_double_hist(x, y)


def test_plot_removed_uses_given_axes_and_same_binning():
    x = _data()
    sel = x > 0
    _, (a1, a2) = plt.subplots(1, 2)
    fig, ax = p.plot_removed(x, sel, ax=a1, bins=20, range=(-3, 3))
    assert ax is a1 and _n_artists(a2) == 0
    # the removed histogram has the requested number of bins (20 bars)
    bar_containers = [c for c in ax.containers if hasattr(c, "patches") and len(c.patches) == 20]
    assert bar_containers


def test_plot_efficiency_has_requested_number_of_bins_and_returns_fig():
    x = _data(2000)
    passed = x[x > -0.5]
    fig, ax = p.plot_efficiency(passed, x, bins=8, range=(-3, 3))
    assert isinstance(fig, plt.Figure)
    points = ax.containers[0].lines[0].get_xdata()
    assert len(points) == 8
    _, ax2 = plt.subplots()
    _assert_fig_ax(p.plot_efficiency(passed, x, bins=8, range=(-3, 3), ax=ax2), ax2)


def test_plot_efficiency2d_and_asymmetry2d_return_figure_with_ax():
    rng = np.random.default_rng(3)
    total = rng.uniform(0, 1, (2000, 2))
    passed = total[total[:, 0] > 0.3]
    _, ax = plt.subplots()
    _assert_fig_ax(p.plot_efficiency2d(passed, total, ax=ax, bins=4, range=((0, 1), (0, 1))), ax)
    a1 = rng.uniform(0, 1, (2, 500))
    a2 = rng.uniform(0, 1, (2, 400))
    _, ax = plt.subplots()
    _assert_fig_ax(p.plot_asymmetry2d(a1, a2, ax=ax, bins=4, range=((0, 1), (0, 1))), ax)


def test_plot_efficiency_with_distribution_works_with_and_without_ax():
    x = _data(2000)
    passed = x[x > -0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, (ax, ax2) = p.plot_efficiency_with_distribution(passed, x, bins=10, range=(-3, 3))
        assert isinstance(fig, plt.Figure)
        _, a = plt.subplots()
        fig, (ax, ax2) = p.plot_efficiency_with_distribution(passed, x, bins=10, range=(-3, 3), ax=a)
        assert ax is a and fig is a.get_figure()
    # combined legend keeps both the histogram and the efficiency entries
    labels = [t.get_text() for t in ax2.get_legend().get_texts()]
    assert "efficiency" in labels


def test_awkward_inputs_are_converted():
    x = _data()
    fig_np, ax_np = p.plot_hist(x, bins=10, range=(-3, 3))
    fig_ak, ax_ak = p.plot_hist(ak.Array(x), bins=10, range=(-3, 3))
    h_np = ax_np.patches[0].get_data()[1]
    h_ak = ax_ak.patches[0].get_data()[1]
    assert np.array_equal(h_np, h_ak)
    p.plot_hists([ak.Array(x), ak.Array(x + 1)])
    p.plot_double_hist(ak.Array(x), ak.Array(x + 1))


def test_default_range_ignores_nan():
    x = np.r_[np.nan, _data()]
    fig, ax = p.plot_hist(x)
    lo, hi = ax.get_xlim()
    assert np.isfinite([lo, hi]).all()
    p.plot_double_hist(x, _data(seed=2))
    p.plot_hists([x, _data(seed=2)])
