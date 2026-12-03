"""plotting was split into plotting_basic / plotting_hep: old names must keep working."""
import inspect

from analysis_helpers import plotting, plotting_basic, plotting_hep


def test_public_functions_are_reexported():
    for mod in (plotting_basic, plotting_hep):
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__ == mod.__name__:
                assert getattr(plotting, name) is obj, name


def test_expected_functions_exist():
    for name in ("plot_hist", "plot_hists", "plot_dalitz", "plot_efficiency", "plot_asymmetry2d",
                 "create_subplots", "configure_plot_layout", "histogram_with_error", "_get_fig_ax"):
        assert callable(getattr(plotting, name))


def test_histogram_with_binomial_error_model_uses_binomial_error():
    import numpy as np
    (counts, _), err = plotting.histogram_with_error(np.linspace(0, 1, 100), bins=4, error_model='binomial')
    assert np.all(err > 0) and len(err) == len(counts)
