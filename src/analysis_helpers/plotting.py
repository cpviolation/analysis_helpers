"""Plotting helpers.

The implementation lives in :mod:`analysis_helpers.plotting_basic` (general
purpose) and :mod:`analysis_helpers.plotting_hep` (HEP-specific); everything is
re-exported here so ``analysis_helpers.plotting.<name>`` keeps working.
"""
from .plotting_basic import (  # noqa: F401
    _format_bin_size, _get_fig_ax, _as_numpy,
    histogram_with_error, plot_hist, plot_hists, plot_double_hist, plot_vertical_lines, plot_hist2d, create_subplots, plot_2darray, plot_graph, configure_plot_layout, create_fit_figure_grid, hide_unused_axes,
)
from .plotting_hep import (  # noqa: F401
    plot_significance_and_purity, plot_dalitz, plot_removed, plot_signal_and_backgrond_distributions, plot_efficiency, plot_efficiency2d, plot_efficiency_with_distribution, plot_asymmetry2d,
)
