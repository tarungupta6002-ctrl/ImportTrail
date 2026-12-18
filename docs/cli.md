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
| `rag index` | Incrementally index a repository | `importtrail-cli rag index .` |
| `rag search` | Search indexed source and graph context | `importtrail-cli rag search . "resolve imports" --graph` |
| `rag ask` | Ask with verified citations | `importtrail-cli rag ask . "Where are imports resolved?" --provider ollama --model LOCAL_MODEL` |

`scan`, `analyze`, `cycles`, and `impact` show readable tables by default;
`--json` produces machine-readable output. Repeat `--exclude GLOB` to filter
paths. `export` requires `--format json` or `--format graphml` and an output
path. Add `--force` to replace an existing file. `--version` shows the
installed package version.

Exit codes are 0 for success, 1 for filesystem errors, 2 for invalid input or
an existing export destination, and 3 when `cycles --fail-on-cycles` finds a
cycle. The legacy `importtrail`, `importtrail-analyze`, and `importtrail-serve`
entry points remain available.

RAG commands print JSON. They use the selected embedding model from the local
cache and never download one. Run `rag index` before `rag search` or `rag ask`.
Use `--embedding-model` and `--embedding-revision` together to select another
cached model identity. For remote chat providers (`gemini`, `openai`, `groq`,
`openrouter`), set the matching API key environment variable and pass
`--share-source` to explicitly consent to sending retrieved source code.
`rag ask` defaults to graph retrieval; use `--no-graph` for hybrid only.
The CLI does not store conversation history between invocations; the Python SDK
and website support follow-up turns. See [RAG guide](rag.md).
