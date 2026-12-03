# Installation

analysis_helpers needs **Python 3.11 or later**. It is not on PyPI yet, so you
install it from the GitHub repository.

```bash
pip install "analysis_helpers @ git+https://github.com/cpviolation/analysis_helpers.git"
```

Optional extras:

| Extra | Adds | Install with |
|---|---|---|
| `test` | `pytest`, `pytest-cov` | `pip install "analysis_helpers[test] @ git+https://..."` |
| `docs` | MkDocs, Material theme, mkdocstrings, mkdocs-jupyter | `pip install "analysis_helpers[docs] @ git+https://..."` |
| `standalone` | `cppyy`, for using compiled classes without a full ROOT install | `pip install "analysis_helpers[standalone] @ git+https://..."` |

For development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/cpviolation/analysis_helpers.git
cd analysis_helpers
pip install -e ".[test,docs]"
```

!!! info "The package has a C++ part"
    The build backend is
    [scikit-build-core](https://scikit-build-core.readthedocs.io), so
    installing runs CMake (3.20 or later). If ROOT is found, CMake also builds
    two RooFit PDFs and their Python bindings (see
    [Compiled RooFit PDFs](guide/fitting.md#compiled-roofit-pdfs)). If ROOT is
    not found, CMake prints a warning, skips that part, and you get a
    pure-Python installation.

## ROOT is optional

Only `analysis_helpers.fit` and `analysis_helpers.root_helpers` (and
`io.get_rdf`) need [PyROOT](https://root.cern). Everything else uses NumPy,
pandas, uproot, awkward and matplotlib.

Importing the package is cheap: `import analysis_helpers` does not import ROOT,
pandas, uproot or matplotlib. A submodule's dependencies are only imported when
you first use it (for example `analysis_helpers.fit` or
`from analysis_helpers import fit`).

Check for ROOT before you call ROOT-dependent code:

```python
from analysis_helpers import is_root_available, require_root

if is_root_available():
    from analysis_helpers.fit import FitUtils
else:
    print("PyROOT is not available in this environment")

require_root()  # or fail fast: raises ImportError with a clear message
```

### Using ROOT with a virtual environment

ROOT is usually installed system-wide (Homebrew, conda-forge, LCG views), not
inside your virtual environment. Two conditions must hold:

1. The virtual environment uses **the same Python version ROOT was built
   against**. Check it with `root-config --python-version`.
2. The ROOT Python modules are on the environment's path.

With [conda-forge](https://anaconda.org/conda-forge/root), installing `root`
in the same environment takes care of both.

With [uv](https://docs.astral.sh/uv/), the repository ships a wrapper,
`scripts/uv-root`, that runs `uv`, looks for `root-config` and, if it finds
it, writes a `.pth` file into `.venv` so that `import ROOT` works:

```bash
./scripts/uv-root sync --extra test
./scripts/uv-root run python -c "import ROOT; print(ROOT.__file__)"
```

You can alias it (`alias uv='./scripts/uv-root'`) to use it for every `uv`
command in the repository. If a Jupyter kernel using the environment cannot
find ROOT, run `./scripts/uv-root sync` again and restart the kernel.

## Troubleshooting

`Use cmake.version instead of cmake.minimum-version`
:   You have an old copy of `pyproject.toml`. With scikit-build-core 0.8 or
    later the CMake requirement must be written as
    `[tool.scikit-build.cmake] version = ">=3.20"`.

`analysis_helpers.evaluate_threshold is None`
:   The native extension was not built (ROOT was not found at install time) or
    cannot be loaded. Reinstall with ROOT available, in a fresh environment.

`ImportError` from `require_root()`
:   PyROOT cannot be imported. See
    [Using ROOT with a virtual environment](#using-root-with-a-virtual-environment).
