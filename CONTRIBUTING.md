# Contributing to ImportTrail

Thanks for your interest in contributing! Please keep changes minimal, deterministic, and well-tested.

## Development Setup

### Python Backend (Windows PowerShell)

Use the repository's virtual environment explicitly:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.venv\Scripts\python.exe -m build --no-isolation
```

On macOS / Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

Optional ML extras (only needed for embedding search, similarity, and clustering tests):

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
```

### Frontend (`frontend/`)

```bash
cd frontend
npm ci
npm test
npm run typecheck
npm run build
```

## Guidelines

- Keep scanner behavior deterministic and all paths relative to the requested root.
- Add tests whenever changing scanner behavior, analyzer output, API contracts, CLI output, or UI behavior.
- Never commit `.env`, API keys, caches, SQLite index files, or downloaded model weights.
- Do not fabricate dependency edges for unresolved, ambiguous, or dynamic imports — emit diagnostics instead.
- Do not weaken security controls (hosted-mode local-path blocking, snapshot session isolation, remote AI consent, or CI secret scans).
- Avoid calling external AI providers or downloading models inside automated tests.

## Pull Request Checklist

1. Run the relevant Python and frontend tests, typecheck, and builds.
2. Confirm `git status` contains no secrets or stray build artifacts.
3. Update relevant documentation under `docs/` if behavior or configuration changes.
4. Keep each pull request focused on one clear change.
