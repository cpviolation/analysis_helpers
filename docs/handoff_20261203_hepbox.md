# Handoff: rename to hepbox and first PyPI release, 2026-12-03

Written for the maintainer and for a new Claude Code session that continues this
work without the earlier conversation. It follows `docs/handoff_20261203.md`
(release 0.2.1), which is still accurate for the open issues #28 and #33.

## Status

- The package is renamed from `analysis_helpers` to **`hepbox`** (distribution,
  import name, compiled libraries, CMake project and options, env variable).
  Done in commit `1bfbd52` on branch `rename/hepbox`, pushed, pull request
  **#43** open against `main`. At the time of writing nobody had checked whether
  CI passed or whether #43 was merged.
- Release tooling is in the same PR: `scripts/bump_version.py`,
  `.github/workflows/release.yml`, and a rewritten "Releasing" section in
  `docs/development.md`.
- Tests at the time of the commit: 223 passed, 37 skipped (`./run_tests.sh`,
  no ROOT). `uv build` produced `hepbox-0.2.1` (sdist and wheel).
- The maintainer then renamed the **GitHub repository** to `hepbox` and the
  **local folder** to `/Users/maurizio/Documents/GitRepos/hepbox`. The files in
  the repo still point at the old repository name. That is the next task.
- Nothing has been published to PyPI. No tag has been created for the new name.

## Next steps

1. **Update the repository URLs.** Replace `cpviolation/analysis_helpers` with
   `cpviolation/hepbox` everywhere, and `cpviolation.github.io/analysis_helpers`
   with `cpviolation.github.io/hepbox`. Known places: `mkdocs.yml` (`repo_url`,
   `site_url`, `repo_name`), clone URLs and `cd analysis_helpers` in
   `docs/installation.md` and `docs/development.md`, issue links in
   `docs/guide/*.md`, links in `docs/notebooks/fit.ipynb`, and the repository
   field in the PyPI steps in `docs/development.md`. Search with
   `grep -rIn "analysis_helpers"` (skip `CHANGELOG.md` history, `.venv*`,
   `.cache`, `uv.lock`). The local `origin` should be
   `git@github.com:cpviolation/hepbox.git`; check with `git remote -v`.
2. **Add `[project.urls]` to `pyproject.toml`**: Homepage, Documentation
   (`https://cpviolation.github.io/hepbox`), Issues, Changelog
   (the `CHANGELOG.md` on `main`). Also review `authors` and `license`, which
   are missing.
3. **Merge #43** (and the URL update, in that PR or a follow-up) once CI is green:
   `test` and `test (with ROOT)`.
4. **Check the docs deployment.** `docs.yml` should redeploy the site to
   `/hepbox` after the merge. The old Pages URL does not redirect.
5. **Set up PyPI** (once): add a pending trusted publisher for project `hepbox`:
   owner `cpviolation`, repository `hepbox`, workflow `release.yml`,
   environment `pypi`. Create the `pypi` environment in the GitHub repo settings,
   optionally with the maintainer as required reviewer. The name `hepbox` was
   free on PyPI on 2026-12-03; check again before registering.
6. **Rehearse.** Run the Release workflow manually (Actions, "Run workflow") and
   download the `dist` artifact: it only builds and checks, it does not publish.
   Optionally try TestPyPI first (see `docs/development.md`).
7. **Release.** Follow "Releasing" in `docs/development.md`:
   `scripts/bump_version.py <patch|minor|major|X.Y.Z>`, review, PR `Release X.Y.Z`,
   merge, then tag `vX.Y.Z` on `main` and push the tag. The workflow publishes
   to PyPI and creates the GitHub Release. Do not tag or bump without the
   maintainer's say-so. The first release under the new name is probably 0.3.0,
   since the rename breaks imports; the maintainer decides.

## Decisions taken

- **Name:** `hepbox`, for both the distribution and the import. Alternatives
  considered: `heplib` (close to the unrelated `HepLib`), `cpv-analysis-helpers`
  with `analysis_helpers` kept as import name.
- **PyPI wheel is pure Python** (`py3-none-any`), built with
  `-C wheel.platlib=false` and the ROOT classes and bindings switched off,
  because ROOT is not on PyPI and a platform-tagged Linux wheel would be
  rejected. The ROOT/RooFit C++ classes are only available when building from
  source in a ROOT environment (for example conda-forge).
- **No compatibility shim** for the old name `analysis_helpers`; it was never
  published.
- **Publishing:** PyPI trusted publishing (OIDC), no stored token, through a
  `pypi` GitHub environment.
- **Changelog:** an `[Unreleased]` section is kept at the top; the rename is
  recorded there under "Behaviour changes". Older sections keep the old name.

## Files to know

| File | What it does |
|---|---|
| `scripts/bump_version.py` | bumps `pyproject.toml` and `CMakeLists.txt`, rolls the changelog; `--dry-run`, `--current`, `--notes X.Y.Z`, `--check-tag vX.Y.Z` |
| `.github/workflows/release.yml` | on tag `vX.Y.Z`: check tag, test, build, `twine check`, smoke import, publish to PyPI, GitHub Release; manual run builds only |
| `tests/test_version_sync.py` | fails if the two versions or the changelog heading disagree |
| `docs/development.md` | "Releasing" section: preparing, publishing, one-time PyPI setup |

## Gotchas

- The old shell working directory no longer exists after the folder rename.
  Start the session from `/Users/maurizio/Documents/GitRepos/hepbox`.
- Existing virtual environments, `.venv-root` and the Jupyter kernel named
  `analysis-helpers` still have the old package installed. Reinstall
  (`uv pip install -e .` or `pip install .`; `uv-root sync` for ROOT) before
  running notebooks or the ROOT tests. Run `uv lock` to refresh `uv.lock`
  (gitignored).
- `tests.yml` uses the conda environment name `hepbox-root` now; its cache
  rebuilds on the first run.
- macOS `grep -Z` does not mean NUL-separated output. For bulk replacements use
  a small Python script over `git ls-files`, and keep the repository and Pages
  URLs out of any name replacement until step 1 is done on purpose.
- Notebook outputs still show old absolute paths in warning messages; harmless.
- Untracked local files that are not part of any PR: `.cache/`, `.coverage`,
  `coverage.xml`, and the two handoff files in `docs/`.
- Releases need the maintainer's explicit go-ahead. Force-pushes need explicit
  permission.

## Prompt for a new chat

> Repo: `/Users/maurizio/Documents/GitRepos/hepbox` (GitHub `cpviolation/hepbox`,
> renamed from `analysis_helpers`; the package is now `hepbox`). Read
> `docs/handoff_20261203_hepbox.md`. Check `git remote -v`, the state of PR #43
> and its CI. Then do steps 1 and 2: replace the old repository and Pages URLs
> with `cpviolation/hepbox` and `cpviolation.github.io/hepbox`, add
> `[project.urls]` (and review authors and license) in `pyproject.toml`, run
> `./run_tests.sh`, and commit on the open rename branch or a new branch from
> `main` (depending on whether #43 is merged). Open or update the PR. Do not
> merge, tag, bump the version or publish without asking. Afterwards walk me
> through the PyPI trusted-publisher setup and the manual dry run of the
> release workflow.
