# Loading data

`analysis_helpers.io` reads ROOT ntuples with
[uproot](https://uproot.readthedocs.io), so you don't need ROOT for it. The
one exception is [`get_rdf`](#rdataframe), which returns a ROOT `RDataFrame`.

## Finding the files

```python
from analysis_helpers.utils import get_matching_files
from analysis_helpers.io import reduce_data_files

files = sorted(get_matching_files("/data/2024/MagDown", "*.root"))  # recursive, glob pattern
files = reduce_data_files(files, nfiles=10, nstart=0)               # first 10, for a quick test
```

`get_matching_files` walks the directory recursively and matches file names
with shell-style patterns (`fnmatch`). `reduce_data_files` slices a list of
files. Use it to develop on a small subset and then drop the limit.

## Choosing a reader

| Function | Returns | Use it when |
|---|---|---|
| [`load_df_incremental`][analysis_helpers.io.load_df_incremental] | one `pandas.DataFrame` | You need a fixed set of branches from many files and want progress, threads and error tolerance. **The usual choice.** |
| [`iter_file_dfs`][analysis_helpers.io.iter_file_dfs] | a generator of `(path, DataFrame)` | You process files one at a time (to reduce them, or because the total does not fit in memory). |
| [`get_concat_df`][analysis_helpers.io.get_concat_df] | awkward array, NumPy dict or DataFrame | You want uproot's expressions or a glob filter on branch names. |
| [`get_rdf`](#rdataframe) | `ROOT.RDataFrame` | You want to stay in ROOT (requires PyROOT). |

### Many files into one DataFrame

```python
from analysis_helpers.io import load_df_incremental

branches = ["D0_M", "D0_PT", "D0_IPCHI2_OWNPV", "piSoft_PT"]
df = load_df_incremental(
    files,
    branches,
    tree_name="DstToD0pi/DecayTree",
    chunk_size=200_000,  # entries read per step; bounds memory per file
    n_workers=4,         # files read in parallel threads; results keep the input order
    progress=True,       # tqdm bar over files
)
```

Files that cannot be opened, lack the tree, or lack a branch are **skipped
with a `RuntimeWarning`**, not silently. If nothing can be read, you get an
empty DataFrame with `branches` as its columns, so code that follows still
runs.

### One file at a time

```python
from analysis_helpers.io import iter_file_dfs

for path, part in iter_file_dfs(files, branches, "DstToD0pi/DecayTree"):
    selected = part[part.D0_PT > 2000]
    selected.to_pickle(path.replace(".root", "_sel.pkl"))
```

### uproot expressions and filters

```python
from analysis_helpers.io import get_concat_df

# either explicit expressions...
arr = get_concat_df("DecayTree", files, branches=["D0_M", "D0_PT / 1000"], library="pd")
# ...or a glob on branch names (not both)
arr = get_concat_df("DecayTree", files, filter="D0_*", library="np")
```

`library=None` (the default) returns an awkward array, `"np"` returns a
dictionary of NumPy arrays, and `"pd"` returns a DataFrame.

## Caching

Reading thousands of files is slow. Keep a cached copy and rebuild it only
when an input changes:

```python
import pandas as pd
from analysis_helpers.io import cache_is_valid, load_df_incremental

cache = "cache/d0_2024.pkl"
if cache_is_valid(files, cache):
    df = pd.read_pickle(cache)
else:
    df = load_df_incremental(files, branches, "DstToD0pi/DecayTree", n_workers=4)
    df.to_pickle(cache)
```

[`cache_is_valid`][analysis_helpers.io.cache_is_valid] returns `True` when the
cache exists and no input file is newer than it. Missing inputs are ignored.
Any other error while checking modification times forces a rebuild.

## RDataFrame

```python
from analysis_helpers.io import get_rdf

rdf = get_rdf("DecayTree", files, nfiles=5)
h = rdf.Filter("D0_PT > 2000").Histo1D(("m", "", 100, 1800, 1930), "D0_M")
```

Pass a `dask.distributed.Client` as `daskclient` to get a distributed
`RDataFrame`.

## Configuration files

[`load_selection_options`][analysis_helpers.io.load_selection_options] reads a
YAML file and removes stray newlines from every string, which is convenient
for long cut strings written as folded YAML blocks:

```yaml
# selection.yaml
d0_cuts: >
  D0_PT > 2000 &&
  D0_IPCHI2_OWNPV < 9
```

```python
from analysis_helpers.io import load_selection_options
opts = load_selection_options("selection.yaml")
rdf.Filter(opts["d0_cuts"])
```

[`load_data`][analysis_helpers.io.load_data] reads a plain text file into a
list of lines, for example a list of input files.
