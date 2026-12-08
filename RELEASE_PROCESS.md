# Release Process

This guide is intended for maintainers of [`keras-mlx`](https://pypi.org/project/keras-mlx/).
For the full cross-repo release schedule and PEP 440 dependency rules shared
with `keras` and `keras-openvino`, see
[`keras/RELEASE_PROCESS.md`](https://github.com/keras-team/keras/blob/master/RELEASE_PROCESS.md).

## Overview

- **Default branch:** `main`
- **Release branches:** `rX.Y` (one per minor series, e.g. `r3.17`, reused for
  all `X.Y.Z` patches)
- **Coupled version files:**
  - `keras_mlx/src/version.py` (`__version__`)
  - `pyproject.toml` (`dependencies`: `"keras~=..."`)
- **PyPI publishing:** `.github/workflows/publish-to-pypi.yml` triggers on
  `release: [published]`, so you can save a GitHub release as a **draft** first
  and click **Publish release** whenever ready (for both pre-releases and
  stable releases).

| Stage / Release type | `keras_mlx/src/version.py` | `pyproject.toml` (`keras` dep) |
| :--- | :--- | :--- |
| `main` (dev) | `X.(Y+1).0.dev0` | `keras~=X.(Y+1).0.dev0` |
| Minor dev pre-release (`vX.Y.0.devN` on `rX.Y`) | `X.Y.0.devN` | `keras~=X.Y.0.dev0` *(bump to `devN` only if coupled)* |
| Minor stable release (`vX.Y.0` on `rX.Y`) | `X.Y.0` | `keras~=X.Y.0` |
| Standalone patch (`vX.Y.Z` on `rX.Y`) | `X.Y.Z` *(or `X.Y.Z.devN` → `X.Y.Z`)* | **keep `keras~=X.Y.0`** |
| Coordinated patch (`vX.Y.Z` on `rX.Y`) | `X.Y.Z` *(or `X.Y.Z.devN` → `X.Y.Z`)* | `keras~=X.Y.Z` *(or `~=X.Y.Z.devN` for dev)* |

---

## Major or minor release (`X.Y.0`) — coordinated with Keras

### 1. Cut the `rX.Y` branch

```shell
git fetch upstream
git checkout --no-track -b rX.Y upstream/main
git push -u upstream rX.Y
```

Confirm `keras_mlx/src/version.py` is `"X.Y.0.dev0"` and `pyproject.toml` has
`"keras~=X.Y.0.dev0"`.

### 2. Publish and verify the dev pre-release (`vX.Y.0.dev0`)

1. Publish `vX.Y.0.dev0` in `keras` first (or back-to-back with this repo).
2. Create a GitHub release in `keras-team/keras-mlx` targeting **`rX.Y`**:
   - **Tag:** `vX.Y.0.dev0`
   - **Title:** `Keras MLX X.Y.0.dev0`
   - **Set as a pre-release:** checked
   - **Set as the latest release:** unchecked
   - Save as a draft if needed, then click **Publish release**.
3. Wait for `Publish to PyPI` to succeed in both `keras` and `keras-mlx`, then
   verify in a fresh virtual environment:

   ```shell
   pip install "keras[mlx]==X.Y.0.dev0"
   KERAS_BACKEND=mlx python -c "import keras, keras_mlx; print(keras.__version__, keras_mlx.__version__)"
   ```

   On Apple Silicon, also run the Keras test suite and
   `keras-mlx/integration_tests` (using `rX.Y` checkouts of `keras` and
   `keras-mlx`) against the installed `keras-mlx` PyPI wheel on Metal. Install
   the macOS test dependencies first (per `.github/workflows/actions.yml`:
   `keras/requirements-common.txt` and `keras-mlx/requirements.txt`), then
   install `"keras[mlx]==X.Y.0.dev0"` so the published wheels override any
   `keras` pulled in by `requirements.txt` (do not editable-install
   `keras-mlx`). During `pytest keras`, `cd keras` shadows the installed `keras`
   wheel with the `rX.Y` checkout while `keras_mlx` still loads from
   `site-packages`; `pytest ../keras-mlx/integration_tests` exercises both
   installed wheels (note that `keras/conftest.py` does not load
   `excluded_tests.txt` for an installed wheel, so failures matching
   `excluded_tests.txt` are expected unless deselected):

   ```shell
   pip install -r keras/requirements-common.txt -r keras-mlx/requirements.txt
   pip install "keras[mlx]==X.Y.0.dev0"
   cd keras
   KERAS_BACKEND=mlx pytest keras --ignore=keras/src/applications
   KERAS_BACKEND=mlx pytest ../keras-mlx/integration_tests
   ```

4. If fixes are needed, land them on `main` first, cherry-pick into `rX.Y` via
   a PR, bump `version.py` to `X.Y.0.dev1`, and publish `vX.Y.0.dev1`.

### 3. Publish the stable release (`vX.Y.0`)

1. Open and merge a PR targeting **`rX.Y`** that strips `.dev0` from **both**
   files:
   - `keras_mlx/src/version.py`: `__version__ = "X.Y.0"`
   - `pyproject.toml`: `"keras~=X.Y.0"`
2. Wait until `keras`, `keras-openvino`, and `keras-mlx` all have green, merged
   `X.Y.0` PRs on `rX.Y`.
3. Draft and publish the GitHub release targeting **`rX.Y`** right after
   `keras` `vX.Y.0`:
   - **Tag:** `vX.Y.0`
   - **Title:** `Keras MLX X.Y.0`
   - **Set as a pre-release:** unchecked
   - **Set as the latest release:** checked
4. Wait for `Publish to PyPI` to succeed, then verify `pip install "keras[mlx]"`
   in a fresh environment resolves both `keras` and `keras-mlx` to `X.Y.0`.
   Note that `README.md` is rendered as the PyPI project page, so any README
   changes only appear on PyPI once they are included on `rX.Y` and published
   in a release.

### 4. Bump `main` to `X.(Y+1).0.dev0`

Bump `main` at the same time as `keras` `master` so `keras-mlx-nightly`'s
`keras-nightly~=...` dependency resolves against the new `X.(Y+1)`
`keras-nightly` builds instead of staying pinned to the previous `X.Y` series.
Open **one atomic PR** targeting **`main`** updating **both** files:

- `keras_mlx/src/version.py`: `__version__ = "X.(Y+1).0.dev0"`
- `pyproject.toml`: `"keras~=X.(Y+1).0.dev0"`

---

## Patch release (`X.Y.Z`, `Z > 0`)

After `vX.Y.0`, `rX.Y` stays at stable `X.Y.(Z-1)` (no `.dev0` suffix). Do not
bump `main` for a patch release.

1. Land each fix on `main` first, then cherry-pick onto a PR branch off
   `upstream/rX.Y` and open a PR targeting `rX.Y`:

   ```shell
   git fetch upstream
   git checkout --no-track -b release-X.Y.Z upstream/rX.Y
   git cherry-pick <commit-sha>
   ```

   Note that `.github/workflows/actions.yml` checks out `keras` at
   `ref: master` (not `rX.Y`). Once `keras` `master` moves to the next minor
   series, also test the cherry-picked branch locally against the released
   `keras==X.Y.*` package.
2. Update version files in the PR targeting `rX.Y`:
   - **Standalone `keras-mlx` patch** (usual case): bump only
     `keras_mlx/src/version.py` to `"X.Y.Z"` and **keep** `"keras~=X.Y.0"` in
     `pyproject.toml`.
   - **Coordinated patch** (requires a fix introduced in `keras==X.Y.Z`): bump
     `keras_mlx/src/version.py` to `"X.Y.Z"` and `pyproject.toml` to
     `"keras~=X.Y.Z"`, and publish back-to-back with `keras` `vX.Y.Z`.
   - For larger patches, you may optionally cut a `vX.Y.Z.dev0` pre-release
     first before bumping to `X.Y.Z`.
3. Once CI is green and the PR into `rX.Y` is merged, draft and publish GitHub
   release `vX.Y.Z` targeting **`rX.Y`** (check **"Set as the latest
   release"** only if `rX.Y` is the newest minor series).

---

## Nightly releases

`.github/workflows/nightly.yml` runs daily on `main` (and on demand via
`workflow_dispatch`). When tests pass and `main` has commits in the last 25
hours (or on manual dispatch), it runs `python pip_build.py --nightly`, which
builds `keras-mlx-nightly` (`X.Y.0.devYYYYMMDDHHMM`), rewrites `"keras~=..."`
to `"keras-nightly~=..."`, and uploads to PyPI.
