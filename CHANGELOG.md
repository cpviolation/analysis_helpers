# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.0] - 2026-12-03

### Fixed

- **`resultsToDictionary`, `IsGoodFit`, `searchForFitProblems` and `FitAnalyser` now read the
  table written by `SaveFitResults`** (and by `fitToData(..., outname=...)`) as well as the
  `RooArgSet.writeToFile` format; the format is detected automatically (#28). The table has
  no parameter ranges, so range checks are skipped for it. Existing files and writers are
  unchanged.

### Behaviour changes

- **Importing `hepbox.fit` no longer sets the `LHCb2` matplotlib style** (#33).
  `plotFitAndResidualsMPL` applies the style to its own figure only, and the new
  `hepbox.use_lhcb_style()` sets it for the whole session. Code that relied on the style after
  `import hepbox.fit` (other plots, or axes passed to `plotFitAndResidualsMPL`) should call
  `hepbox.use_lhcb_style()`.
- **The package is renamed from `analysis_helpers` to `hepbox`** (distribution, import name
  and compiled libraries). Replace `import analysis_helpers` with `import hepbox` and
  `pip install analysis_helpers` with `pip install hepbox`. The environment variable
  `ANALYSIS_HELPERS_REQUIRE_ROOT` is now `HEPBOX_REQUIRE_ROOT`, and the CMake options
  `ANALYSIS_HELPERS_*` are now `HEPBOX_*`. The GitHub repository is renamed to
  `cpviolation/hepbox` and the documentation moves to `https://cpviolation.github.io/hepbox`;
  the old Pages URL does not redirect.

## [0.2.1] - 2026-12-03

This release fixes the open issues of the 0.2.0 review. Most entries below change numbers or
plots, so read **Behaviour changes** if you rely on previous outputs. No API was removed.

### Behaviour changes

- **`FitUtils.getSignificance` default definition** (#30): it now returns $S/\sigma_S$, the
  signal yield over its fit uncertainty (`ns / error(ns)`, independent of the window; the
  fit error already includes the correlation with the background yield). Before it returned
  the signal yield over the scaled error of the *total* yield, assuming uncorrelated yields.
  `definition='legacy'` reproduces the old number; `definition='poisson'` gives
  $S/\sqrt{S+B}$ in the window.
- **Optional `fit_result`** for `getIntegralsAndEvents`, `getSignificance` and `getPurity`:
  includes the signal-background yield correlation in the total-yield, significance and
  purity uncertainties (default: uncorrelated, as before). `getIntegralsAndEvents`
  returns the correlation used as `['Total']['correlation']`.
- **Upper edge of the last bin is now included everywhere** (#34): `get_bin_id`,
  `get_bin_from_edges`, `get_bin_id_2d` and `get_bin_id_3d` (nested and independent) treat
  the last bin of every axis, and of every nested slice, as closed, like `np.histogram`.
  Before, an event exactly on the last upper edge got `-1` (and in nested mode this
  depended on the axis), so the largest event of data binned with `adaptive_bin_edges*`
  was silently dropped. Only events exactly on a last upper edge change (from `-1` to the
  last bin). NaN still gives `-1` (before it gave the invalid ID `n_bins`).
- **`create_subplots` no longer changes the global font size** (#32): it used to update
  `rcParams['font.size']` and never restore it, so every later figure in the session was
  shrunk. The reduced size (for more than 4 plots) is now applied to the created figure only.
  Titles and labels set afterwards use the global style (pass `fontsize=` to match). New
  `scale_fonts=False` disables the scaling.
- **`ROOT2MPLText` only uses math mode where needed** (#29): `"B^{0} signal"` now gives
  `"$B^{0}$ signal"` (plain words and spaces are kept) instead of putting the whole string in
  math mode; formula-only strings are unchanged. A bare underscore (`my_var`) is no longer a
  subscript (use `_{...}`). ROOT-only commands without a mathtext equivalent (`#splitline`,
  `#font`, `#color`, ...) are removed, keeping their arguments, instead of raising a
  matplotlib parse error at draw time.
- **`FitUtils.PlotResiduals2D` model and options** (#31): the model histogram is now scaled to the
  expected yield (`expectedEvents` of an extended pdf, otherwise the data in the window) instead of
  `numEntries`, so weighted data are no longer offset (the residuals of data with weight 2 were
  shifted by about +0.9). The pdf is integrated over each bin by sampling it `oversample=4` times
  more finely per axis instead of at the bin centre, which removes a bias for coarse binnings
  (`oversample=1` restores the old values). New arguments: `residual='data'|'pearson'` (default
  `'data'`, unchanged), `oversample`, and `range` (plot and normalise to a named range).

### Fixed

- `adaptive_bin_edges_3d` raised `TypeError` when `bins` was given without
  `target_events_per_3d_bin`; it now works, and raises `ValueError` if neither is given.
- `DalitzPhaseSpace.final_state_momenta` crashed (`np.zeros` called with an array as shape) (#35).
- `adaptive_bin_edges_3d`: the fallback to `strategy='equal'` when an axis has zero spread
  passed its arguments in the wrong order and kept the original strategy (#35).
- `adaptive_bin_edges_3d` docstring now states that it returns `{'bin_edges', 'info'}` (#35).

### Added

- Documentation: installation, conventions, a nine-page user guide and a development page;
  the API reference now covers `plotting_basic`/`plotting_hep`, `FitModels`/`FitAnalyser` and
  `selection_metrics` (#36).
- `create_subplots(scale_fonts=...)`; `getSignificance(definition=...)`; `fit_result=` for the
  yield-based fit helpers; `PlotResiduals2D(residual=, oversample=, range=)` (see above).

## [0.2.0] - 2026-12-03

This release is the result of a full review of the package. The API is
backward compatible (nothing was removed or renamed; aliases were added), but a
few results change because they were wrong before. See **Behaviour changes**.

### Behaviour changes

Check these if you rely on previous outputs.

- **Sideband scale factor** (#8): with several sidebands, the scale factor now uses the
  summed sideband widths. Significance/purity values from `calculate_significance_and_purity*`
  change accordingly.
- **`opening_angle`** (#11): computed from the full 3-vectors. Identical for vectors in the
  same z hemisphere; now correct for opposite hemispheres and `Pz == 0`.
- **`get_bin_id_2d`** (#15): an out-of-range y in nested binning returns `-1` instead of
  aliasing the previous x bin.
- **Plotting return values** (#16): plot functions always return `(fig, ax)`, also when `ax`
  is passed (before, some returned `(Axes, Axes)` or `(None, Axes)`).
  `plot_efficiency` now draws `bins` points instead of `bins - 1`.
  `plot_double_hist` and `plot_removed` honour a given `ax`.
- **Fit results parsing** (#18): `decodeResLine` no longer treats any `C` after the first `=`
  (e.g. in a unit like `[Counts]`) as the constant flag, and `testVariable` flags the lower
  asymmetric-error bound. `IsGoodFit` returns `False` instead of raising `KeyError`.
- **Fits** (#22): `fitToDataAlt`/`Fit` no longer pass `Extended(False)` by default (it gave
  nonsense errors on extended pdfs); `Fit` uses `createNLL`/`createChi2` (RooNLLVar/RooChi2Var
  no longer exist in recent ROOT); weighted datasets emit a `RuntimeWarning` about `SumW2Error`.
- **Warnings instead of silence** (#12, #17): unreadable files, unknown branches, missing or
  empty trees in `io` now emit specific `RuntimeWarning`s (an empty frame is still returned).

### Fixed

- Crashes: `UnboundLocalError` in `calculate_significance_and_puritySW`, `np.concat` in
  `dalitz.lorentz_vector`, a stray `range=range`, bare `except:` clauses (#7).
- Zero-division and rounding edge cases in efficiency, asymmetry, `dira`, `doca`,
  `opening_angle`, plotting of NaN bins (#9).
- `io`: `get_concat_df(library='pd')` `NameError`; `branches=` failing on current uproot;
  parallel loading is bounded and ordered; `reduce_data_files` messages and types (#17).
- `root_helpers`: `SaveCansAsPdf` with a single canvas, `DefineTree` `'C'`/`'O'` types,
  `TTree2Array` leaf validation and implicit-MT restore, `load_np_histograms_uproot` without
  ROOT, importing ROOT when it is installed but broken (#21).
- `fit`: `CombineDatasets` rewritten (it raised `TypeError`), null-proxy handling in
  `GetObservable`/`GetWorkspaceFromFile`/`PlotResiduals2D`, `RooMsgService` reset in
  `Sweights` (#22).
- Packaging: the native bindings were silently unavailable because the ROOT classes library and
  dictionary files were not installed; they now are (#20).

### Added

- Optional `rng` argument on the phase-space samplers; `run_command` accepts an argument list;
  `temporary_file_name()` context manager; snake_case aliases for `DalitzKinematics` methods (#12).
- `numpy` and other missing dependencies declared (#1, #2, #6); `test` extra.
- CI job running the suite with ROOT, with a guard against silently skipped tests (#19).
- Extensive tests (binning, statistics, selection metrics, property tests, io, plotting,
  fit parsing, ROOT-dependent code) (#13 and others).

### Changed

- `import analysis_helpers` no longer imports ROOT, pandas, uproot or matplotlib (#23).
- `fit.py` and `plotting.py` split into `fit_models`/`fit_analysis` and
  `plotting_basic`/`plotting_hep`; the old modules re-export every name (#24, #25).
- Docstrings unified on Google style (#26).

## [0.1.0]

Initial version.
