# ImportTrail

**Local-first JavaScript & TypeScript dependency mapping, static change-impact analysis, and evidence-grounded code search.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![ImportTrail Studio dark-mode impact analysis](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-impact-dark.png)

---

## Install & Run

No Node.js, npm, or Docker is required. The prebuilt React Studio is bundled inside the package.

```bash
pip install importtrail
importtrail-cli serve
```

Open `http://127.0.0.1:8000` in your browser. Use `--port` to bind a different loopback port:

```bash
importtrail-cli serve --port 8080
```

### Optional ML & Embeddings Extra

Core dependency analysis, impact tracing, Studio, and SQLite/FTS5 retrieval work with zero ML dependencies. To enable local code-embedding search, similarity comparison, and clustering:

```bash
pip install "importtrail[ml]"
```

Embedding models are **never** downloaded automatically.

---

## Why ImportTrail?

- **Static truth over guesses:** Tree-sitter parses real ES imports, re-exports, direct `require("...")` calls, and exports. Unresolved, ambiguous, and dynamic imports are flagged as diagnostics instead of inventing edges.
- **Instant blast-radius checks:** Trace direct and transitive reverse dependencies from any source file before editing it.
- **Local-first & privacy-respecting:** Analyze local repositories or read-only public GitHub commit snapshots with zero repository code execution. Remote AI providers are strictly opt-in with per-question source-sharing consent.
- **One engine, four interfaces:** Use the same deterministic Python core from the **Web Studio**, **Python SDK**, **CLI**, or **Docker**.

## Architecture

```text
JS / TS Repository (Local or Public GitHub Snapshot)
  -> Scanner & Tree-sitter Core (parse, resolve, assets, cycles)
  -> NetworkX DiGraph & Impact Analyzer  |  SQLite + FTS5 Index (+ optional ML embeddings)
  -> FastAPI Backend (rate limits, security headers, snapshot holds)
  -> Bundled React + React Flow Studio   |  Python SDK & Typer CLI (JSON / GraphML)
```

---

## Python SDK & CLI Examples

```python
from importtrail import analyze_impact, analyze_repository, export_graph, find_cycles

report = analyze_repository("/path/to/your-project")
cycles = find_cycles(report)
impact = analyze_impact("/path/to/your-project", "src/main.ts")
export_graph(report, "graph.graphml", "graphml")
```

```bash
importtrail-cli scan . --json
importtrail-cli analyze .
importtrail-cli cycles . --fail-on-cycles
importtrail-cli impact . src/main.ts --json
importtrail-cli export . --format graphml --output graph.graphml
```

---

## Screenshots

- [Dark-mode Impact Analysis](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-impact-dark.png)
- [Light-mode Dependency Graph](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-graph-light.png)
- [ML Semantic Search](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-ml-search.png)
- [ML Similar Code Comparison](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-ml-similar.png)
- [Evidence Workspace (RAG Retrieval)](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.0/docs/images/studio-chat.png)

---

## Documentation & Links

- [Source Repository](https://github.com/tarungupta6002-ctrl/ImportTrail)
- [Python SDK Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/sdk.md)
- [CLI Reference](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/cli.md)
- [Public GitHub Snapshots](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/github.md)
- [Optional ML Insights](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/ml.md)
- [RAG & Cited Q&A](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/rag.md)
- [LLM Provider Configuration](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/provider-env.md)
- [Docker & Deployment Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/deployment.md)
- [Retrieval Benchmark & Limitations](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/evaluation-milestone7.md)
- [Release Notes (0.6.0)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/docs/releases/0.6.0.md)
- [Security Policy](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/SECURITY.md)
- [Contributing Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/CONTRIBUTING.md)

## License

[MIT](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.0/LICENSE) © 2026 ImportTrail contributors.
