# Plotting

`analysis_helpers.plotting` wraps matplotlib and
[mplhep](https://mplhep.readthedocs.io) for the plots an analysis makes
again and again. It is split in two modules, both re-exported from
`analysis_helpers.plotting`:

- [`plotting_basic`](../api/plotting.md#general-purpose): histograms, graphs,
  2D arrays, figure layout.
- [`plotting_hep`](../api/plotting.md#hep-specific): Dalitz plots,
  efficiencies, asymmetries, selection scans.

```python
from analysis_helpers.plotting import plot_hist, plot_dalitz, plot_efficiency
```

## Common behaviour

- **Return value.** Plot functions return `(fig, ax)`. Pass `ax=` to draw into
  an existing figure. You still get `(fig, ax)` back, with `fig` set to that
  axes' figure.
- **Histogram options.** `bins`, `range` and `weights` are forwarded to
  NumPy's histogramming. The remaining keyword arguments go to the matplotlib
  or mplhep call that draws.
- **Labels.** `name` and `unit` build the axis labels. When the binning is
  uniform, the y label shows the bin width, for example `Events / (0.1 ps)`.
- **Inputs.** NumPy, awkward, lists and pandas Series are all accepted. NaN
  entries are dropped.

## Histograms

```python
fig, ax = plot_hist(t, yerr=True, name="t", unit="ps", bins=50, range=(0, 5))
fig, ax = plot_hists([t_sig, t_bkg], name="t", unit="ps", bins=50, label=["sig", "bkg"])
fig, ax = plot_double_hist(t_data, t_mc, yerr1=True, name="t", unit="ps", bins=50, density=True)
plot_vertical_lines(ax, [0.2, 3.0])          # mark cut values
```

`plot_hist` also accepts the output of `np.histogram` (a `(counts, edges)`
tuple) when the histogram already exists.
[`histogram_with_error`][analysis_helpers.plotting_basic.histogram_with_error]
computes `(counts, edges), errors` without drawing (with `density=True`
both are normalised). Its `error_model` is
`"poisson"` (the default; $\sqrt{\sum w^2}$ for weighted data) or
`"binomial"`.

## Dalitz plots

```python
fig, ax = plot_dalitz(
    m2ab, m2bc,
    xlab=r"$m^2(K^-\pi^+)$ [GeV$^2$]", ylab=r"$m^2(\pi^+\pi^0)$ [GeV$^2$]",
    masses=[mD, mK, mpi, mpi0],   # mother, then A, B, C
    boundary=True,                # draw the kinematic boundary
    bins=100, logz=True,
)
```

With `bininfo=True`, the function also returns `xedges, yedges, histogram`,
which you can reuse, for example to compute a residual map.

## Efficiencies and asymmetries

```python
plot_efficiency(passed, total, name="t", unit="ps", bins=20, range=(0, 10))
plot_efficiency_with_distribution(passed, total, name="t", unit="ps", bins=20)  # (fig, (ax, ax2))

# 2D inputs are (N, 2) arrays; bins and range can be given per axis
plot_efficiency2d(passed_xy, total_xy, xname="p_T", xunit="GeV", yname=r"\eta",
                  bins=(10, 5), range=((2, 12), (2, 5)))
plot_asymmetry2d(plus_xy, minus_xy, xname="p_T", xunit="GeV", yname=r"\eta", bins=(10, 5))
```

For weighted samples, pass `weights=(w_passed, w_total)` (or
`(w1, w2)` for asymmetries). The intervals then switch to the weighted
treatment described in
[Efficiencies, asymmetries and ratios](efficiency-asymmetry.md).

## Selections

- [`plot_significance_and_purity(scan, cuts)`][analysis_helpers.plotting_hep.plot_significance_and_purity]
  draws a cut scan (see [Optimising a selection](selection.md)). It returns
  `(fig, axs, ax2)`, or `(axs, ax2)` if you passed `axs`.
- [`plot_removed(data, mask)`][analysis_helpers.plotting_hep.plot_removed]
  overlays the full sample and the part a selection removes.
- [`plot_signal_and_backgrond_distributions`][analysis_helpers.plotting_hep.plot_signal_and_backgrond_distributions]
  shows a variable in the signal window and in the sidebands of another one,
  for a quick check of signal/background separation.

## Layout helpers

| Function | Does |
|---|---|
| `create_subplots(n, scale_fonts=True)` | a near-square grid of `n` axes. For more than 4 plots the fonts of **this figure** are shrunk (ticks, titles, axis labels); the global style is not changed, so pass `fontsize=` to titles and labels you set afterwards. Before 0.2.1 it permanently shrank `font.size` for the whole session ([#32](https://github.com/cpviolation/analysis_helpers/issues/32)) |
| `create_fit_figure_grid(nrows, ncols)` | a grid where each cell is a (fit, pulls) pair of axes; returns `fig, axes_pairs` |
| `hide_unused_axes(ax_grid, used_slots)` | hides the cells of a grid that you did not use |
| `configure_plot_layout(fig, method)` | applies `tight_layout` or `constrained_layout` to avoid overlapping labels |
| `plot_2darray(z, xbins, ybins)` | heat map of a precomputed 2D array (for example an efficiency map) |
| `plot_graph(x, y, xerr, yerr)` | points with error bars |
| `plot_hist2d(x, y)` | 2D histogram with labels and colour bar |

The [plots notebook](../notebooks/plots.ipynb) shows each of these.
