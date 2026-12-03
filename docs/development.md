# Development

## Setting up

```bash
git clone https://github.com/cpviolation/analysis_helpers.git
cd analysis_helpers
./scripts/uv-root sync --extra test --extra docs   # or: pip install -e ".[test,docs]"
```

## Repository layout

```
src/analysis_helpers/     Python package
  fit.py                  FitUtils; re-exports fit_models and fit_analysis
  fit_models.py           WS helper, FitModels
  fit_analysis.py         FitAnalyser
  plotting.py             re-exports plotting_basic and plotting_hep
  _root_import.py         lazy, failure-tolerant ROOT import
  _cpp/                   compiled extension (built by CMake)
cpp/                      C++ sources: RooThreshold, RooThresholdDAcp, pybind11 bindings, C++ test
tests/                    pytest suite
docs/                     this documentation (MkDocs)
scripts/uv-root           uv wrapper that exposes the system ROOT to .venv
```

## Tests

```bash
pytest                          # ROOT tests are skipped if ROOT is missing
pytest --cov=analysis_helpers   # with coverage
```

Tests that need PyROOT are **skipped** when ROOT cannot be imported. To run
them locally, use a virtual environment with the Python version ROOT was built
for:

```bash
UV_PROJECT_ENVIRONMENT=.venv-root ./scripts/uv-root sync \
    --python "$(root-config --python-version)" --extra test
.venv-root/bin/python -m pytest
```

CI (`.github/workflows/tests.yml`) runs the suite twice: once without ROOT,
and once with ROOT from conda-forge. The ROOT job sets
`ANALYSIS_HELPERS_REQUIRE_ROOT=1`, so a ROOT that fails to import makes the
job fail (`tests/test_root_ci.py`) instead of skipping the ROOT tests
silently.

## Writing docstrings

Docstrings use the **Google style**, and the API reference is generated from
them, so a docstring is user-facing documentation. `tests/test_docstrings.py`
rejects reST fields (`:param`) everywhere. In `dalitz.py`, `phasespace.py`
and `selection_metrics.py` it also requires every public definition to have a
docstring. Add new modules to that list once they are fully documented. Use `$...$` for inline
maths and `$$...$$` for display maths. KaTeX renders both.

```python
def unc_ratio(n1, n2, s1=None, s2=None):
    """Calculate the uncertainty of the ratio of two independent measurements.

    Args:
        n1 (float): The first measurement.
        n2 (float): The second measurement.
        s1 (float, optional): Uncertainty of ``n1``. Defaults to ``sqrt(n1)``.
        s2 (float, optional): Uncertainty of ``n2``. Defaults to ``sqrt(n2)``.

    Returns:
        float: The uncertainty of ``n1 / n2``.
    """
```

## Documentation

```bash
mkdocs serve      # live preview at http://127.0.0.1:8000
mkdocs build      # static site in site/
```

The site is deployed to GitHub Pages by `.github/workflows/docs.yml` on every
push to `main`. Notebooks in `docs/notebooks/` are rendered **without being
executed**, so commit them with their outputs.

When you add a module:

1. Create `docs/api/<module>.md` containing `::: analysis_helpers.<module>`.
2. Add it to the `API Reference` section of `nav` in `mkdocs.yml`.
3. If it introduces a new task, add or extend a page under `docs/guide/`.

## Releasing

1. Bump `version` in `pyproject.toml`.
2. Add a section to `CHANGELOG.md`, and list behaviour changes separately.
3. Open a pull request named `Release X.Y.Z`.
