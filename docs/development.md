# Development

## Setting up

```bash
git clone https://github.com/cpviolation/analysis_helpers.git
cd analysis_helpers
./scripts/uv-root sync --extra test --extra docs   # or: pip install -e ".[test,docs]"
```

## Repository layout

```
src/hepbox/     Python package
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
pytest --cov=hepbox   # with coverage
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
`HEPBOX_REQUIRE_ROOT=1`, so a ROOT that fails to import makes the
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

1. Create `docs/api/<module>.md` containing `::: hepbox.<module>`.
2. Add it to the `API Reference` section of `nav` in `mkdocs.yml`.
3. If it introduces a new task, add or extend a page under `docs/guide/`.

## Releasing

Releases are published to PyPI by the [release workflow](https://github.com/cpviolation/analysis_helpers/blob/main/.github/workflows/release.yml)
when a `vX.Y.Z` tag is pushed. Preparing the release is a pull request; publishing is
the tag.

### Day to day

Add a line to the `## [Unreleased]` section of `CHANGELOG.md` in every pull request that
changes behaviour, fixes a bug or adds a feature. List behaviour changes separately
under **Behaviour changes**, so the release itself needs no digging through the git log.

### Preparing a release

1. Branch from an up-to-date `main`: `git switch -c release/vX.Y.Z`.
2. Choose the version (while on 0.x: patch for fixes, minor for features or breaking
   changes) and run the bump script:

    ```bash
    scripts/bump_version.py minor          # or patch, major, or an explicit 0.3.0
    scripts/bump_version.py minor --dry-run  # preview without writing
    ```

    It updates `pyproject.toml` and `CMakeLists.txt`, renames `[Unreleased]` in
    `CHANGELOG.md` to `[X.Y.Z] - <today>` and adds a new empty `[Unreleased]` above it.
3. Review the diff, polish the changelog entry, and run `./run_tests.sh`
   (`tests/test_version_sync.py` fails if the versions and the changelog disagree).
4. Commit as `Release X.Y.Z` and open a pull request to `main`. Wait for the tests and
   docs checks to pass, then merge it.

### Publishing

Tag the merge commit on `main` and push the tag:

```bash
git switch main && git pull
git tag -a vX.Y.Z -m "Release X.Y.Z"
git push origin vX.Y.Z
```

The workflow then:

1. checks that the tag matches `pyproject.toml`, `CMakeLists.txt` and the changelog;
2. runs the tests, builds the sdist and the wheel, runs `twine check` and imports the
   wheel in a clean environment;
3. publishes both to PyPI (the `pypi` environment can require a manual approval);
4. creates the GitHub Release, using the changelog section as notes and attaching the
   files.

To check the build without publishing, run the workflow manually from the Actions tab
and download the `dist` artifact.

!!! note "What the PyPI wheel contains"
    ROOT is not installable from PyPI, so the published wheel is pure Python
    (`py3-none-any`) and does not include the compiled ROOT/RooFit classes. Users who
    need them install from source in an environment that provides ROOT (for example
    conda-forge), where CMake finds ROOT and builds the extension.

### One-time PyPI setup

1. On PyPI, add a pending *trusted publisher* for the project `hepbox`
   (Account settings, Publishing): owner `cpviolation`, repository `analysis_helpers`,
   workflow `release.yml`, environment `pypi`. No API token is needed.
2. In the GitHub repository settings, create the environment `pypi`, and optionally
   add yourself as a required reviewer.
3. To rehearse, do the same on TestPyPI and temporarily point the publish step at it
   (`repository-url: https://test.pypi.org/legacy/`).
4. Check the metadata in `pyproject.toml` (description, authors, license, URLs) before the
   first upload.
