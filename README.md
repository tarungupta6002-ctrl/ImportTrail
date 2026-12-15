# ImportTrail

ImportTrail Phase 1 finds JavaScript and TypeScript source files in a repository.
It returns root-relative paths in stable order. It does not read source contents.

## Requirements

- Python 3.12 or newer

## Development

On Windows, use the existing virtual environment explicitly:

```powershell
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.venv\Scripts\python.exe -m build
```

## Usage

```powershell
.venv\Scripts\python.exe -m importtrail .
.venv\Scripts\python.exe -m importtrail . --exclude "*.test.ts" --exclude generated
```

The CLI prints a JSON array of paths. The Python API is `importtrail.scan_repository(root, exclude=())`.
Supported suffixes are `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.mts`, and `.cts`.
The scan skips `.git`, `.venv`, `node_modules`, `dist`, `build`, `coverage`, `.next`, `.nuxt`, `.pytest_cache`, `__pycache__`, `.mypy_cache`, and `.ruff_cache` directories at any depth. It also skips symlinks. Each `--exclude` glob matches a root-relative path or a final file or directory name. Patterns are case-sensitive. An invalid root produces exit code 2 from the CLI.

Phase 1 only discovers files. Dependency analysis and other features require separate approval.
