# CLI reference

Use `.venv\Scripts\importtrail-cli.exe --help` on Windows to see current
options. The commands run locally through the shared Python analyzer.

| Command | Purpose | Example |
| --- | --- | --- |
| `scan` | List source files | `importtrail-cli scan . --json` |
| `analyze` | Report dependencies and diagnostics | `importtrail-cli analyze . --json` |
| `cycles` | Report circular local dependencies | `importtrail-cli cycles . --limit 100 --fail-on-cycles` |
| `impact` | Find potential dependents of a source file | `importtrail-cli impact . frontend/src/main.tsx --json` |
| `export` | Write a JSON or GraphML graph | `importtrail-cli export . --format json -o graph.json` |
| `serve` | Start the loopback website backend | `importtrail-cli serve` |

`scan`, `analyze`, `cycles`, and `impact` show readable tables by default;
`--json` produces machine-readable output. Repeat `--exclude GLOB` to filter
paths. `export` requires `--format json` or `--format graphml` and an output
path. Add `--force` to replace an existing file. `--version` shows the
installed package version.

Exit codes are 0 for success, 1 for filesystem errors, 2 for invalid input or
an existing export destination, and 3 when `cycles --fail-on-cycles` finds a
cycle. The legacy `importtrail`, `importtrail-analyze`, and `importtrail-serve`
entry points remain available.
