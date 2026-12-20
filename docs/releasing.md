# Releasing ImportTrail to TestPyPI and PyPI

ImportTrail uses **GitHub Actions Trusted Publishing (OIDC)** via
[`.github/workflows/release.yml`](../.github/workflows/release.yml). No long-lived
PyPI API tokens are stored in the repository.

> **Important:** `importtrail` was verified as returning HTTP 404 on PyPI and TestPyPI
> at check time, which does **not** reserve the name. A name is only claimed once a
> package is uploaded or a Trusted Publishing pending publisher is created.

## One-Time Manual Setup

1. **TestPyPI Pending Publisher** (`https://test.pypi.org/manage/account/publishing/`)
   - PyPI Project Name: `importtrail`
   - Owner: `tarungupta6002-ctrl`
   - Repository: `ImportTrail`
   - Workflow name: `release.yml`
   - Environment name: `testpypi`
2. **PyPI Pending Publisher** (`https://pypi.org/manage/account/publishing/`)
   - PyPI Project Name: `importtrail`
   - Owner: `tarungupta6002-ctrl`
   - Repository: `ImportTrail`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. **GitHub Environments** (`Settings -> Environments`)
   - Create **`testpypi`** (optionally add required reviewers; restrict to `main` and `v*` tags).
   - Create **`pypi`** with **Required reviewers** enabled (restrict to `v*` tags or `main`).

## Pre-Release Checklist

1. Ensure `pyproject.toml`, `frontend/package.json`, and `README.pypi.md` image/doc URLs
   match the release version (for example, `0.6.1` and tag `v0.6.1`).
2. Create and push the matching Git tag (for example, `v0.6.1`) **before** publishing to
   PyPI so tag-pinned screenshot and documentation URLs in `README.pypi.md` resolve.
3. Confirm CI passes on the commit being tagged.

## How the Release Workflow Works

The workflow builds **once** and promotes the **exact same verified artifacts** without
rebuilding:

1. **`build` job** (no publish permissions)
   - Fails if triggered by a tag whose version does not match `pyproject.toml`.
   - Builds `frontend/dist` (`npm ci && npm run build`) and stages it into
     `src/importtrail/api/static/` using `scripts/stage_frontend.py` (fails if missing).
   - Builds wheel and sdist into a clean `dist/` via `python -m build --no-isolation`.
   - Validates archives with `scripts/verify_dist.py` (Studio assets present, no secrets).
   - Validates metadata and `README.pypi.md` with `twine check --strict dist/*`.
   - Tests clean installation of both wheel and sdist in fresh venvs with no Node.js.
   - Uploads `dist/*` as the immutable `release-dist` workflow artifact.
2. **`publish-testpypi` job** (`environment: testpypi`, `id-token: write`)
   - Downloads `release-dist` (does **not** rebuild).
   - Publishes to TestPyPI via `pypa/gh-action-pypi-publish@release/v1`.
3. **`verify-testpypi` job**
   - Installs third-party dependencies from PyPI and installs the TestPyPI wheel using
     `--no-deps --only-binary=:all:` (with short retries for index propagation).
   - Verifies import, CLI version, `/api/health`, and `/` Studio HTML.
4. **`publish-pypi` job** (`environment: pypi`, `id-token: write`)
   - Runs only for `v*` tags or `workflow_dispatch` with `target=pypi`, after
     `verify-testpypi` passes and the `pypi` environment approval gate is approved.
   - Downloads the exact same `release-dist` artifact (does **not** rebuild).
   - Publishes to official PyPI via `pypa/gh-action-pypi-publish@release/v1`.

## Verifying the TestPyPI Release

Install third-party dependencies from official PyPI first, then install only the
ImportTrail wheel from TestPyPI so dependency resolution never pulls unexpected TestPyPI
packages:

```bash
python -m venv .testpypi-venv
# Windows: .testpypi-venv\Scripts\activate
# Linux/macOS: source .testpypi-venv/bin/activate

pip install "tree-sitter>=0.25,<0.28" "tree-sitter-javascript>=0.25,<0.26" \
  "tree-sitter-typescript>=0.23,<0.24" "networkx>=3.4,<4" "fastapi>=0.115,<1" \
  "uvicorn>=0.30,<1" "typer>=0.15,<1" "rich>=13,<16"

pip install --index-url https://test.pypi.org/simple/ \
  --no-deps --only-binary=:all: "importtrail==0.6.1"

importtrail-cli serve
```

Verify `http://127.0.0.1:8000` loads the Studio UI, `/api/health` returns HTTP 200, and
`importtrail-cli analyze` works before approving the `pypi` environment gate.
