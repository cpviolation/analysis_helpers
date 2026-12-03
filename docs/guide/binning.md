# Binning

Uniform bins waste statistics where the data are sparse and lose resolution
where they are dense. `analysis_helpers.binning` builds **adaptive** bins with
(close to) the same number of events in each, and assigns events to them.

## 1D

```python
import numpy as np
from analysis_helpers.binning import adaptive_bin_edges, get_bin_id

rng = np.random.default_rng(0)
t = rng.exponential(1.0, 10_000)

edges = adaptive_bin_edges(t, bins=5)              # quantile-based edges
# [0.0, 0.224, 0.525, 0.917, 1.597, 8.478]

ids = get_bin_id(t, edges)                         # 0..4, or -1 outside the edges
np.bincount(ids)                                   # [2000 2000 2000 2000 2000]
```

- `bins_range=(lo, hi)` restricts the binning to a range. Events outside it
  are ignored when the edges are computed.
- `weights=` computes **weighted** quantiles, so each bin holds the same sum of
  weights. With sWeights this gives bins with equal *signal* yield.

!!! note "Bin convention"
    Bins are half-open, `[lo, hi)`, except the **last bin of every axis, which
    includes its upper edge**, as in `np.histogram`. Because
    `adaptive_bin_edges` ends exactly on the data maximum, no event is lost.
    Events outside the edges, and NaN, get ID `-1`. In nested 2D/3D binning the
    same holds for the last bin of every slice. (Before this was fixed in
    [#34](https://github.com/cpviolation/analysis_helpers/issues/34), the largest
    event got `-1`.)

For arbitrary (non-adaptive) edges,
[`get_bin_from_edges`][analysis_helpers.binning.get_bin_from_edges] does the
same job.

## 2D: nested or independent

```python
from analysis_helpers.binning import adaptive_bin_edges_2d, get_bin_id_2d

xy = np.column_stack([t, rng.normal(size=t.size)])
binning = adaptive_bin_edges_2d(xy, bins=(4, 3))
ids = get_bin_id_2d(xy, binning)                   # 0..11, or -1
```

The result is a dictionary, and its layout depends on `independent`:

=== "Nested (default)"

    ```python
    binning[0]        # x edges
    binning[1][i]     # y edges *inside x bin i*
    ```
    Each x slice gets its own y edges, so all 4 × 3 cells hold about the same
    number of events, even when x and y are correlated. The bins do not form a
    regular grid.

=== "Independent"

    ```python
    binning = adaptive_bin_edges_2d(xy, bins=(4, 3), independent=True)
    binning[0]        # x edges
    binning[1]        # y edges, shared by all x bins
    ```
    A regular grid that you can draw with `pcolormesh`. Each axis is equally
    populated on its own, but the cells are not when x and y are correlated.

Pass the **same** `independent` flag to `get_bin_id_2d`. The flat ID is
`i * n_y + j`, where `i` is the x bin and `j` the y bin.

## 3D

[`adaptive_bin_edges_3d`][analysis_helpers.binning.adaptive_bin_edges_3d]
nests one level deeper: z edges are computed inside each (x, y) cell. Instead
of fixing the number of bins per axis, you can ask for a target number of
events per cell:

```python
from analysis_helpers.binning import adaptive_bin_edges_3d, get_bin_id_3d

xyz = np.column_stack([t, rng.normal(size=t.size), rng.uniform(size=t.size)])
result = adaptive_bin_edges_3d(xyz, target_events_per_3d_bin=200, strategy="proportional")
result["info"]["n_bins"]                     # (6, 6, 2): bins chosen per axis
ids = get_bin_id_3d(xyz, result["bin_edges"])  # 0..71, or -1
```

Unlike the 2D function, the 3D one returns a dictionary with two keys:
`"bin_edges"` (the nested edges: `[0]`, `[1][i]`, `[2][i][j]`) and `"info"`
(the strategy, the target, and the number of bins chosen). Pass
`result["bin_edges"]` to `get_bin_id_3d`.

When `bins` is not given, the total number of cells is
`sum(weights) / target_events_per_3d_bin`, divided between the axes by the
`strategy`:

- `"equal"`: the same number of bins on every axis.
- `"proportional"`: bins in proportion to each axis's (weighted) standard
  deviation, so wider distributions get more bins.

You can also pass `bins=(nx, ny, nz)` explicitly.
