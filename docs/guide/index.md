# User guide

Each page covers one task with runnable examples and the details that
docstrings do not cover: which function to choose, what the numbers mean, and
common pitfalls.

The pages follow the order of a typical analysis:

1. [Loading data](data-io.md): read ROOT ntuples into pandas, in parallel and with a cache.
2. [Binning](binning.md): equal-population bins in 1D, 2D and 3D, and assigning events to bins.
3. [Efficiencies, asymmetries and ratios](efficiency-asymmetry.md): per-bin estimates with correct uncertainties, including weighted samples.
4. [Optimising a selection](selection.md): significance and purity from sidebands or sWeights, scanned over a cut.
5. [Track and vertex kinematics](kinematics.md): IP, DOCA, DIRA, opening angle, η, φ, invariant mass.
6. [Dalitz plots and phase space](phase-space.md): kinematic limits, uniform sampling, helicity angles and the square Dalitz plot.
7. [Fitting with RooFit](fitting.md): model builders, robust fitting, checking results, sWeights.
8. [Plotting](plotting.md): histograms, efficiency and asymmetry maps, Dalitz plots.
9. [ROOT utilities](root.md): TTrees, canvases, and converting between ROOT and matplotlib.

Pages 7 and 9 need PyROOT. All the others work without it.
