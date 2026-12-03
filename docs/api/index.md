# API reference

Generated from the docstrings in the source code. For task-oriented
explanations and examples, see the [User guide](../guide/index.md).

| Module | Contents | ROOT |
|---|---|:---:|
| [asymmetry](asymmetry.md) | asymmetry between two yields, with uncertainty | |
| [binning](binning.md) | adaptive (equal-population) bin edges in 1D/2D/3D; bin IDs | |
| [dalitz](dalitz.md) | two-body momentum, helicity angle, `DalitzKinematics` limits and contour | |
| [efficiency](efficiency.md) | binned efficiencies, Wilson/binomial intervals, weighted quantiles | |
| [fit](fit.md) | `FitUtils`, `FitModels`, `FitAnalyser`, `WS` | yes |
| [io](io.md) | reading ROOT files with uproot, caching, `RDataFrame`, YAML options | `get_rdf` only |
| [kinematics](kinematics.md) | IP, DOCA, DIRA, opening angle, mass, p, pT, η, φ, cτ | |
| [phasespace](phasespace.md) | `DalitzPhaseSpace`, `DecayTimePhaseSpace`, `CombinedPhaseSpace` | |
| [plotting](plotting.md) | histograms, Dalitz plots, efficiency and asymmetry maps, layouts | |
| [root_helpers](root_helpers.md) | TTrees, canvases, ROOT ↔ matplotlib conversion | yes |
| [selection_metrics](selection_metrics.md) | significance, purity, and cut scans from sidebands or sWeights | |
| [statistics](statistics.md) | ratio uncertainties, covariance from correlation | |
| [utils](utils.md) | file matching, temporary files, shell commands, array conversion | |

The package itself exposes `is_root_available`, `require_root` and, when the
native extension is built, `evaluate_threshold` and `evaluate_threshold_dacp`
(see [Compiled RooFit PDFs](../guide/fitting.md#compiled-roofit-pdfs)).
