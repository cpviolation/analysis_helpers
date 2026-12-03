# Fitting with RooFit

!!! note "ROOT required"
    Everything on this page needs PyROOT. See [Installation](../installation.md#root-is-optional).

`hepbox.fit` adds a thin layer over RooFit for the parts of a fit
that are repetitive or error-prone:

- **`FitModels`** builds commonly used PDFs in a `RooWorkspace`, with sensible
  starting values and ranges taken from the observable.
- **`FitUtils`** runs fits until they converge, saves results in a parseable
  text format, checks them for problems, computes sWeights, and draws fits with
  residuals or pulls in ROOT or matplotlib.
- **`FitAnalyser`** collects many result files (toys, systematic variations,
  bins) into a DataFrame and flags the bad ones.

```python
import ROOT as r
from hepbox.fit import FitModels, FitUtils, FitAnalyser, WS

fm, fu = FitModels(), FitUtils()
```

!!! note "Plot style"
    Importing `hepbox.fit` does not change matplotlib's style.
    `plotFitAndResidualsMPL` applies the `LHCb2` mplhep style to the figure it
    creates, and leaves the global style alone. Axes that you pass in with
    `axes=` keep the style they were created with. To get the style for every
    plot in the session, call `hepbox.use_lhcb_style()`
    ([issue #33](https://github.com/cpviolation/hepbox/issues/33)).

## Workspaces and the `WS` helper

Every builder adds its objects to a workspace and returns the workspace copy.
`WS(ws, obj)` (also available as `add_to_workspace`) is the helper they use:
it imports `obj` if no object with that name exists, returns the existing
one if it does, and raises `TypeError` if the names clash with different
classes. Use it for your own components so that everything lives in one
workspace and can be saved with `ws.writeToFile(...)`.

```python
ws = fm.SimpleWorkspace("mass", 1800.0, 1930.0, title="m(K#pi)", unit="MeV")
x = fm.GetObservable(ws, "mass")          # raises ValueError if it is missing
```

## Building a model

Builders take `(ws, name, obsname)`. `name` prefixes every parameter, so you
can build several copies (per year, per charge, ...) in the same workspace.
Parameters start at the centre of the observable range, with widths that are
a fraction of it.

| Builder | Shape | Returned PDF name |
|---|---|---|
| `Gaussian` | one Gaussian | `<name>_gau` |
| `TwoGaussians` | two Gaussians (relative mean and width) | `<name>_g12` |
| `ThreeGaussians` | three Gaussians | `<name>_g123` |
| `Johnson` | Johnson $S_U$ | `<name>_jsu` |
| `JohnsonPlusGaussian` | Johnson $S_U$ + Gaussian | `<name>_g1_jsu` |

Combine them with your own background and yields:

```python
sig = fm.TwoGaussians(ws, "sig", "mass")
c    = WS(ws, r.RooRealVar("bkg_c", "slope", -1e-3, -0.1, 0.0))
bkg  = WS(ws, r.RooExponential("bkg", "bkg", x, c))
nsig = WS(ws, r.RooRealVar("nsig", "N_{sig}", 5000, 0, 50000))
nbkg = WS(ws, r.RooRealVar("nbkg", "N_{bkg}", 20000, 0, 50000))
model = WS(ws, r.RooAddPdf("model", "model", r.RooArgList(sig, bkg), r.RooArgList(nsig, nbkg)))
```

### Ready-made $\Delta m$ models

For $D^{*+} \to D^0 \pi^+$ analyses, `DmModel(ws, name, obsname, xth, mtype, nevs)`
builds signal + threshold background in one call. The two digits of `mtype`
select the components:

| `mtype % 10` | Signal | | `mtype // 10` | Background |
|---|---|---|---|---|
| 0 | Johnson + 2 Gaussians | | 0 | `RooThresholdDAcp` |
| 1 | Johnson + 1 Gaussian | | 1 | `RooThreshold` |
| 2 | Johnson | | 2 | `RooDstD0BG` |
| 3 | Johnson + 3 Gaussians | | | |
| 4 | 2 Gaussians | | | |
| 5 | 3 Gaussians | | | |
| 6 | Johnson + 1 Gaussian, reduced correlations | | | |

`xth` is the kinematic threshold (by default, the lower edge of the
observable). With `nevs > 0` the model is extended, with yields
`<name>_nsig` and `<name>_nbkg`. Otherwise it uses a signal fraction
`<name>_fsig`. The model is called `<name>_model`. `DmSignal` and
`DmBackground` build the two halves separately.

Background types 0 and 1 need the [compiled PDFs](#compiled-roofit-pdfs).

## Getting data in

```python
import numpy as np
data = fu.DatasetFromNumpy(mass_array, x)          # unbinned RooDataSet
hist = fu.DataHistFromNumpy(mass_array, [x])       # binned RooDataHist (1D or nD)
```

For simultaneous fits, `CombineDatasets(name, title, variables, category, {key: dataset})`
merges per-category datasets into one, indexed by a `RooCategory`.

## Running the fit

```python
res = fu.fitToData(model, data, kSilent=True)
res.status(), res.covQual()     # 0 and 3 for a good fit
```

[`fitToData`][hepbox.fit.FitUtils.fitToData] is more than
`model.fitTo(data)`:

1. It refits until the status is 0 **and** the covariance matrix is accurate
   (quality 3), up to 20 times.
2. It runs one extra fit to check that the minimum is stable, and keeps
   refitting if it was not.
3. With `kMinos=True`, it runs MINOS, but only after a converged fit.
4. With `kChi=True`, it runs a χ² fit (`chi2FitTo`) instead of a likelihood fit.
5. It warns if the dataset is weighted and you did not pass
   `r.RooFit.SumW2Error(True)` or `r.RooFit.AsymptoticError(True)` in
   `roofit_options`. Without one of them, the uncertainties are wrong.

```python
res = fu.fitToData(model, sw_data, roofit_options=[r.RooFit.AsymptoticError(True)])
```

[`fitToDataAlt`][hepbox.fit.FitUtils.fitToDataAlt] exposes more
switches as keyword arguments: `nthreads`, `range`, `constraints`,
`kExtended`, `poissonError`, `kAsymptotic`.
[`Fit`][hepbox.fit.FitUtils.Fit] drives `RooMinimizer` directly,
for when you need control over the minimisation steps.

## Saving and checking results

Save the parameters in RooFit's text format, then append the fit status:

```python
ws.allVars().writeToFile("fit_mass.txt")   # or res.floatParsFinal().writeToFile(...)
fu.AddFitInfo("fit_mass.txt", res)         # appends Fit Status, CovQuality, EDM
```

The checking tools read this format:

```python
fu.IsGoodFit("fit_mass.txt", verbose=True)        # status 0 and covariance quality 3?
fu.searchForFitProblems("fit_mass.txt")           # ...and no parameter stuck at a limit?
d = fu.resultsToDictionary("fit_mass.txt")
d["variables"]["nsig"]   # {'val': 5052.8, 'err': 119.8, 'range': [0, 50000], ...}
d["status"]              # {'FitStatus': '0', 'CovQuality': '3', 'EDM': '...'}
```

[`check_variable`][hepbox.fit.FitUtils.check_variable] gives each
floating parameter a code: **1** if it is within 1 % of the range width from a
limit, **2** if its value ± `z`·error crosses a limit, **3** if both. A
parameter at a limit usually means the range is too narrow or the component
is not needed.

!!! note "Two results-file formats"
    `fitToData(..., outname="fit")` writes a human-readable table to `fit.res`
    (`SaveFitResults`). `resultsToDictionary`, `IsGoodFit`,
    `searchForFitProblems` and `FitAnalyser` read it, and also the
    `RooArgSet.writeToFile` format followed by `AddFitInfo`; the format is
    detected automatically. The table has no parameter ranges, so the range
    checks (parameters near or beyond their limits) are skipped for it. Use
    `writeToFile` + `AddFitInfo` for files where you want those checks
    ([issue #28](https://github.com/cpviolation/hepbox/issues/28)).

## Many fits: `FitAnalyser`

For toy studies, systematic variations or fits in bins, point `FitAnalyser`
at the result files:

```python
from glob import glob
fa = FitAnalyser(sorted(glob("toys/fit_*.txt")))

fa.df                                       # one row per file: value and error of every parameter
fa.print_bad_fits()                         # files failing IsGoodFit
fa.search_variables_close_to_boundaries()   # {file: [(param, code), ...]} for codes > level
fa.identify_outliers("nsig", threshold=5)   # rows more than 5σ from the mean
fig, axes = fa.plot_variable_distributions(["nsig", "sig_m1"], pull=False)
```

## Plotting fits

```python
frame = x.frame()
data.plotOn(frame)
model.plotOn(frame)
model.plotOn(frame, r.RooFit.Components("bkg"), r.RooFit.LineStyle(r.kDashed))

fig, axes = fu.plotFitAndResidualsMPL(frame)       # matplotlib: fit on top, pulls below
can = fu.plotFitAndResiduals(frame, semilog=True)  # same in ROOT: {"canvas": TCanvas, "extra": [...]}
```

`plotFitAndResidualsMPL` converts every curve on the frame to matplotlib,
keeping ROOT's line colours and styles, so the output fits into a
matplotlib-based workflow. [`pull_array`][hepbox.fit.FitUtils.pull_array]
gives the pulls as NumPy arrays. `PlotResiduals2D` draws the 2D residuals:

```python
can = fu.PlotResiduals2D(model, data, obsNames=["x", "y"], xbins=40, ybins=40,
                         residual="data",   # or "pearson"
                         oversample=4,      # sub-bins per bin used to integrate the model
                         range="fit")       # plot only a named range (e.g. the fit range)
```

- The model is converted to expected counts per bin: `expectedEvents` for an
  extended pdf, otherwise the data in the window. Weighted data are supported.
- `residual="data"` (default) is `(N - μ) / σ_N` with the data error (`√N`, or
  `√Σw²` for weighted data) and an error of 1 in empty bins. This is the same
  convention as the 1D pulls, which use asymmetric Poisson errors instead of `√N`.
  Even for a correct model its width exceeds 1 when the counts are low.
- `residual="pearson"` is `(N - μ) / √(μ w̄)`, with `w̄ = Σw²/Σw` (1 if unweighted).
  It is calibrated for a correct model and needs no special case for empty bins.
- With few bins, evaluating the pdf only at the bin centre biases the map, so the
  pdf is sampled `oversample` times more finely on each axis and summed
  (`oversample=1` restores the bin-centre values).
- `range` selects a named range defined on both observables. The window is
  plotted and the model is normalised to it.

Before 0.2.1 the model was scaled to `data.numEntries()`, which shifted the
residuals of weighted data
([issue #31](https://github.com/cpviolation/hepbox/issues/31)).

## sWeights

```python
sig_name = sig.GetName()   # 'sig_g12': use the real PDF names
t = fu.Sweights(ws, "mass", data, "model",
                pdfs=[sig_name, "bkg"],      # PDFs whose shape parameters are fixed
                nevs=["nsig", "nbkg"])       # yields to compute sWeights for
```

`Sweights` fixes the shape parameters of `pdfs`, refits only the yields, and
runs `RooStats.SPlot`. Afterwards:

- `data` has new columns `nsig_sw` and `nbkg_sw`;
- the returned `t["tree"]` is a `TTree` with branches `w_nsig`, `w_nbkg`, one
  entry per event, in the same order as `data`.

Fit the full model **before** calling `Sweights`, because it starts from the
current parameter values. To use the weights with pandas, see
[`TTree2Array`](root.md#ttrees).

## Compiled RooFit PDFs

The package ships two C++ PDFs for the $\Delta m$ threshold background (the
soft-pion combinatorial background in $D^{*}$ decays):

| Class | Shape for $x > x_\text{th}$ (0 below) |
|---|---|
| `RooThreshold(x, kinEnd, alpha)` | $x\sqrt{u}\,e^{-\alpha u}$, with $u = (x/x_\text{th})^2 - 1$ |
| `RooThresholdDAcp(x, kinEnd, alpha, beta)` | $(x - x_\text{th})^{\alpha}\,e^{-\beta (x - x_\text{th})}$ |

Both have analytical integrals. They are built when ROOT is found at install
time. Their library and dictionary files are installed in
`hepbox/_cpp/` next to a small pybind11 module. Check that they are
available:

```python
import hepbox as ah
ah.evaluate_threshold is not None          # True if the native module loaded
ah.evaluate_threshold(2.0, 1.0, 1.5)       # RooThreshold at x=2, threshold 1, alpha 1.5 (smoke test)
```

To use the classes in a library you built yourself, load it with
[`root_helpers.LoadCompiledLibraries([path])`][hepbox.root_helpers.LoadCompiledLibraries].
After that, `r.RooThreshold` is available. If the classes are not available,
`DmBackground` raises a `ValueError` that says so.

## See also

The [fit notebook](../notebooks/fit.ipynb) runs a complete fit, from toy
generation to plots.
