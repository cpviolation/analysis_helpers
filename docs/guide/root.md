# ROOT utilities

!!! note "ROOT required"
    Most functions on this page need PyROOT. The exceptions are
    `save_np_histograms_uproot` and `load_np_histograms_uproot`, which use
    uproot.

`analysis_helpers.root_helpers` collects small helpers for code that still
works with ROOT objects directly.

## Checking for ROOT

```python
from analysis_helpers.root_helpers import is_root_available, require_root
```

These are the same functions as `analysis_helpers.is_root_available` and
`analysis_helpers.require_root`. A ROOT installation that is present but
broken (for example, built for a different Python version) counts as **not
available**. It does not crash the import.

## TTrees

Create a tree from a `{name: type}` dictionary and fill it through the
returned buffers:

```python
from analysis_helpers.root_helpers import DefineTree, SaveTree, TTree2Array

t = DefineTree({"mass": "F", "ntracks": "I"}, name="ntp")
for m, n in zip(masses, ntracks):
    t["vars"]["mass"][0] = m
    t["vars"]["ntracks"][0] = n
    t["tree"].Fill()
SaveTree(t["tree"], "out.root")
```

Type codes follow ROOT's leaf types (`F` float, `D` double, `I` int, `C`
string, `O` bool, ...).

| Function | Does |
|---|---|
| `TTree2Array(tree, leaves=None)` | reads a tree into NumPy, including in-memory trees that `RDataFrame` cannot read |
| `GetTreeVariables(tree)` | `{branch: type}` of an existing tree, ready for `DefineTree` |
| `ReduceTree(tree, fname, nentries, cut, firstentry)` | copies a subset of entries (with a cut) to a new file |
| `SaveTrees(trees, fname)` | writes several trees to one file |
| `ConvertTChain2DataFrame(chain, columns)` | `TChain` to `pandas.DataFrame` |

For example, to attach sWeights from [`FitUtils.Sweights`](fitting.md#sweights)
to a DataFrame:

```python
w = TTree2Array(t["tree"])
df["w_sig"] = w["w_nsig"]
```

## Canvases and PDFs

```python
from analysis_helpers.root_helpers import Canvas, SaveCansAsPdf

c = Canvas("cMass", 800, 600)          # {"canvas": TCanvas, "extra": []}
frame.Draw()
c["extra"].append(legend)              # keep objects alive as long as the canvas
SaveCansAsPdf("fits.pdf", [c["canvas"], c2["canvas"]])   # one multi-page PDF
```

Keeping drawn objects in `extra` stops Python from garbage-collecting objects
that the canvas still displays.

## ROOT to matplotlib

`ROOT2MPLColor`, `ROOT2MPLLineStyle` and `ROOT2MPLText` convert ROOT colours,
line styles and TLatex strings into their matplotlib equivalents.

`ROOT2MPLText` supports a **subset** of TLatex: Greek letters and common symbols
(`#Delta`, `#pm`, `#rightarrow`, ...), `^{}`, `_{}`, `#it{}`, `#bf{}`, `#rm{}`,
`#bar{}`, `#hat{}`, `#vec{}`, `#sqrt{}` and `#frac{}{}`. Only the math parts go in
math mode, so plain words and spaces survive:

```python
ROOT2MPLText("#Delta m = m(D^{*+}) - m(D^{0})")  # '$\Delta m = m(D^{*+}) - m(D^{0})$'
ROOT2MPLText("B^{0} signal")                     # '$B^{0}$ signal'
ROOT2MPLText("my_var")                           # 'my_var' (a bare _ is not a subscript)
ROOT2MPLText("#color[2]{x}")                     # '${x}$' (no mathtext equivalent: dropped)
```

Commands with no mathtext equivalent (`#splitline`, `#font`, `#color`, ...) are
removed and their arguments kept. Before 0.2.1 they made matplotlib fail at draw
time, and everything was typeset in math mode
([#29](https://github.com/cpviolation/analysis_helpers/issues/29)). `FitUtils.plotFitAndResidualsMPL` uses them, and you can use them
to reproduce a ROOT plot's styling in matplotlib.

## Histograms without ROOT

```python
from analysis_helpers.root_helpers import save_np_histograms_uproot, load_np_histograms_uproot

save_np_histograms_uproot({"h_mass": np.histogram(m, bins=100)}, "hists.root")
hists = load_np_histograms_uproot("hists.root")   # {"h_mass": (counts, edges)}
```

The file is a normal ROOT file with `TH1` objects, readable by ROOT.

## Loading compiled code

`LoadCompiledLibraries(["libMyPdfs.so"])` calls `gSystem.Load` on each
library and raises `OSError` if a library fails to load.
