# analysis_helpers

**analysis_helpers** is a toolbox for the parts of a high-energy-physics
analysis that every analysis rewrites: loading ntuples, choosing a binning,
computing efficiencies and asymmetries with correct uncertainties, optimising a
selection, working with three-body (Dalitz) kinematics, and running and
checking RooFit fits.

Everything that can be written in plain NumPy is, so most of the package works
without ROOT. The RooFit helpers and a few ROOT conveniences are optional and
only load ROOT when you use them.

## What's in the box

| You want to... | Use | Needs ROOT |
|---|---|:---:|
| Read many ROOT files into a DataFrame, with caching | [`io`](guide/data-io.md) | no |
| Build equal-population bins in 1, 2 or 3 dimensions | [`binning`](guide/binning.md) | no |
| Compute efficiencies, asymmetries and ratios with errors | [`efficiency`, `asymmetry`, `statistics`](guide/efficiency-asymmetry.md) | no |
| Scan a cut and pick it by significance and purity | [`selection_metrics`](guide/selection.md) | no |
| Compute track and vertex quantities (IP, DOCA, DIRA, η, ...) | [`kinematics`](guide/kinematics.md) | no |
| Generate and analyse Dalitz-plot phase space | [`dalitz`, `phasespace`](guide/phase-space.md) | no |
| Make HEP-style plots that always return `(fig, ax)` | [`plotting`](guide/plotting.md) | no |
| Build, run and check RooFit fits; compute sWeights | [`fit`](guide/fitting.md) | **yes** |
| Work with TTrees, canvases and ROOT ↔ matplotlib styles | [`root_helpers`](guide/root.md) | **yes** |

## A first taste

```python
import numpy as np
from analysis_helpers.efficiency import get_efficiency
from analysis_helpers.plotting import plot_efficiency

rng = np.random.default_rng(42)
total = rng.exponential(2.0, 100_000)                    # e.g. a decay time, in ps
keep = rng.uniform(size=total.size) < 0.3 + 0.1 * np.tanh(total - 2)
passed = total[keep]                                     # candidates passing a selection

edges = np.linspace(0, 10, 21)
eff, (low, high) = get_efficiency(passed, total, edges)  # per-bin efficiency and its band

fig, ax = plot_efficiency(passed, total, name="t", unit="ps", bins=20, range=(0, 10))
```

## Where to go next

- **New here?** Start with [Installation](installation.md) and then the
  [conventions](conventions.md) shared by all modules (input types, return
  values, how empty bins are handled).
- **Looking for a recipe?** The [User guide](guide/index.md) walks through each
  task with runnable examples.
- **Want to see it in action?** The [Notebooks](notebooks/index.md) are
  complete worked examples.
- **Need the exact signature?** The [API reference](api/index.md) is generated
  from the docstrings.
