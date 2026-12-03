# Optimising a selection

`analysis_helpers.selection_metrics` measures how good a selection is,
without a fit. It estimates the signal and background yields in a signal
window, either **from sidebands** or **from sWeights**, and reports three
figures of merit, each with its uncertainty:

| Metric | Definition | Maximise it when |
|---|---|---|
| significance | $S / \sqrt{S + B}$ | you need the best statistical precision on the signal yield |
| purity | $S / (S + B)$ | backgrounds bring systematic uncertainties |
| significance × purity | $S^2 / (S + B)^{3/2}$ | you want a compromise between the two |

## From sidebands

The background under the peak is estimated from sidebands, **assuming it is
flat**. The background count in the sidebands is scaled by
$f = w_\text{signal} / \sum w_\text{sidebands}$, the ratio of the window
widths. Then $S = N_{s+b} - f\,N_b$.

```python
import numpy as np
import pandas as pd
from analysis_helpers.selection_metrics import calculate_significance_and_purity

rng = np.random.default_rng(1)
df = pd.DataFrame({
    "mass": np.concatenate([rng.normal(1865, 8, 5000), rng.uniform(1800, 1930, 20000)]),
    "bdt":  np.concatenate([rng.uniform(0.3, 1, 5000), rng.uniform(0, 0.8, 20000)]),
})

signal_window = [1845, 1885]
sidebands = [[1800, 1830], [1900, 1930]]   # any number of sidebands

m = calculate_significance_and_purity(df.mass.to_numpy(), signal_window, sidebands)
m["significance"]          # (47.8, 0.98)  -> value, uncertainty
m["purity"]                # (0.452, 0.008)
m["significance_purity"]   # (21.6, 0.81)
```

!!! tip
    If the background is not flat (a threshold, a peaking background in a
    sideband), the sideband estimate is biased. Use the sWeights variant
    instead.

## Scanning a cut

[`significance_and_purity_values`][analysis_helpers.selection_metrics.significance_and_purity_values]
repeats the calculation for each value of a cut and returns one dictionary per
cut. Plot the scan with
[`plot_significance_and_purity`][analysis_helpers.plotting_hep.plot_significance_and_purity]:

```python
from analysis_helpers.selection_metrics import significance_and_purity_values
from analysis_helpers.plotting import plot_significance_and_purity

cuts = np.linspace(0, 0.9, 10)
scan = significance_and_purity_values(
    df, variable="bdt", metric_variable="mass",
    signal_range=signal_window, sidebands_ranges=sidebands,
    selections=cuts, selection_type=">",      # keep bdt > cut; use "<" for an upper cut
)
fig, axs, ax2 = plot_significance_and_purity(scan, cuts, sel_name="BDT")

best = cuts[np.argmax([s["significance"][0] for s in scan])]
```

To see what a cut removes, use
[`plot_removed`][analysis_helpers.plotting_hep.plot_removed] and
[`plot_signal_and_backgrond_distributions`][analysis_helpers.plotting_hep.plot_signal_and_backgrond_distributions].

## From sWeights

When signal and background have been separated with a fit (see
[sWeights](fitting.md#sweights)), the yields are the sums of the weights:
$S = \sum w_s$ and $B = \sum w_b$. No sideband or flatness assumption is
needed.

```python
from analysis_helpers.selection_metrics import (
    calculate_significance_and_puritySW, significance_and_purity_valuesSW,
)

m = calculate_significance_and_puritySW(df.mass, df.w_sig, df.w_bkg)
scan = significance_and_purity_valuesSW(
    df, "bdt", "mass", df.w_sig.to_numpy(), df.w_bkg.to_numpy(), selections=cuts,
)
```

The sWeights must come from a fit **before** the cut you scan. Recomputing
them after each cut would be correct but slow.

!!! note "`FitUtils.getSignificance` in the RooFit helpers"
    After a RooFit fit, [`FitUtils.getSignificance`](fitting.md) offers three
    definitions through `definition=`:

    - `'signal_error'` (default): $S/\sigma_S$, the signal yield over its fit
      uncertainty. The fit uncertainty already includes the correlation with the
      background yield. The window scaling cancels, so this is `ns / error(ns)`
      for **any** window.
    - `'poisson'`: $S/\sqrt{S+B}$ in the window, as on this page.
    - `'legacy'`: the pre-0.2.1 definition, kept to reproduce old results.

    Pass `fit_result=` (the `RooFitResult`) to `getSignificance`, `getPurity` and
    `getIntegralsAndEvents` to include the signal-background correlation in the
    uncertainties ([issue #30](https://github.com/cpviolation/analysis_helpers/issues/30)).

## The underlying formulas

[`significance`][analysis_helpers.selection_metrics.significance],
[`purity`][analysis_helpers.selection_metrics.purity] and
[`significance_purity`][analysis_helpers.selection_metrics.significance_purity]
take $N_{s+b}$ (events in the signal window), $N_b$ (background events), the
scale factor `sf`, and optionally the uncertainties of both counts (Poisson by
default). Use them when your yields come from somewhere else, such as a fit.
