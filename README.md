# ImportTrail

**Local-first JavaScript & TypeScript dependency mapping, static change-impact analysis, and evidence-grounded code search.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![Project Version](https://img.shields.io/badge/version-0.6.0%20(source)-aa6619.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![ImportTrail Studio dark-mode impact analysis](docs/images/studio-impact-dark.png)

> **Current project version:** `0.6.0` (source repository; not yet published to PyPI or hosted at a public deployment URL).

---

## Why ImportTrail?

Understanding a JavaScript or TypeScript codebase gets hard fast — barrel re-exports, circular imports, mixed `import`/`require`, and hidden blast radii slow down reviews and refactors.

- **Static truth over guesses:** Tree-sitter parses real ES imports, re-exports, direct `require("...")` calls, and exports. Unresolved, ambiguous, and dynamic imports are flagged as diagnostics instead of inventing edges.
- **Instant blast-radius checks:** Trace direct and transitive reverse dependencies from any source file before editing it.
- **Local-first & privacy-respecting:** Analyze local repositories or read-only public GitHub commit snapshots with zero repository code execution. Remote AI providers are strictly opt-in with per-question source-sharing consent.
- **One engine, four interfaces:** Use the same deterministic Python core from the **Web Studio**, **Python SDK**, **CLI**, or **Docker**.

---

## Feature Overview

- **Interactive Dependency Graph (Studio):** Pan, zoom, search, filter external packages and cycles, toggle MiniMap, distinct `TS` / `TSX` / `JS` / `JSX` / `PKG` node badges, light & dark themes, and mobile/tablet responsive layouts.
- **Static Change Impact:** Highlight direct and transitive dependents and inspect exact reverse-dependency chains.
- **Public GitHub Snapshots:** Analyze public repositories at a branch or commit via SHA-verified blobs without running repository code or inheriting user proxies/redirects.
- **Optional ML Insights:** Cached code-embedding search, similarity candidates, clustering, and offline syntax-metric review hints (`pip install -e ".[ml]"`).
- **Evidence-Grounded RAG & Chat:** Incremental SQLite + FTS5 indexing with verified `[path:line]` citations, untrusted-input framing, secret redaction, and per-request remote consent.
- **Production & Security Hardening:** Non-root multi-stage Docker image, hosted-mode local-path blocking, security headers, configurable CORS allowlist, request size limits, in-process rate limiting, and SQLite WAL mode.

---

## Architecture

```mermaid
flowchart LR
    A["JS / TS Repository<br/>(Local or Public GitHub Snapshot)"] --> B["Scanner & Tree-sitter Core<br/>(parse · resolve · assets · cycles)"]
    B --> C["NetworkX DiGraph<br/>& Impact Analyzer"]
    B --> D["SQLite + FTS5 Index<br/>(SHA-256 incremental cache)"]
    D --> E["Optional ML Embeddings<br/>(local cache only)"]
    C --> F["FastAPI Backend<br/>(rate limits · headers · snapshot holds)"]
    E --> F
    D --> F
    F --> G["React + React Flow Studio<br/>(Dagre memoized layout)"]
    C --> H["Python SDK & Typer CLI<br/>(JSON / GraphML export)"]
```

---

## Screenshots

| Light Mode — Dependency Graph & File-Type Badges | Landing Hero — Real GitHub Demo |
| --- | --- |
| ![Light mode dependency graph](docs/images/studio-graph-light.png) | ![Landing hero with live GitHub demo](docs/images/landing-github-demo.png) |

| ML Insights — Similar Code Comparison | Evidence Workspace — Real Retrieval Results |
| --- | --- |
| ![ML dashboard similar code comparison](docs/images/studio-ml-similar.png) | ![AI chat evidence workspace with real retrieval results](docs/images/studio-chat.png) |

| ML Insights — Semantic Search | ML Insights — Offline Syntax Anomalies |
| --- | --- |
| ![ML dashboard semantic search results](docs/images/studio-ml-search.png) | ![ML dashboard anomalies tab](docs/images/studio-ml-anomalies.png) |

*ML and chat screenshots use a non-sensitive sample TypeScript repository with the cached local embedding model (`HF_HUB_OFFLINE=1`). The chat screenshot displays real hybrid + graph retrieval results and clickable citations — no external AI provider was called.*

---

## Quick Start

### Prerequisites
- Python **3.12+**
- Node.js **22+** (for Studio development / production build)

### Local Development (Windows PowerShell)

```powershell
# 1. Backend
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m importtrail.api.serve

# 2. Frontend (separate terminal)
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. The backend binds to `127.0.0.1:8000` and Vite proxies `/api` to it.

### Docker (Hosted Mode Default)

```bash
docker compose up --build
```

Runs as non-root UID `10001` with a read-only root filesystem, persistent cache volume (`/data/cache`), health check at `/api/health`, and `IMPORTTRAIL_HOSTED=1` (local filesystem paths disabled). See [docs/deployment.md](docs/deployment.md) for local overrides and all environment variables.

---

## Python SDK & CLI Examples

```python
from importtrail import analyze_impact, analyze_repository, export_graph, find_cycles

report = analyze_repository("D:/my-project")
cycles = find_cycles(report)
impact = analyze_impact("D:/my-project", "src/main.ts")
export_graph(report, "graph.graphml", "graphml")
```

```powershell
.venv\Scripts\importtrail-cli.exe scan . --json
.venv\Scripts\importtrail-cli.exe analyze .
.venv\Scripts\importtrail-cli.exe cycles . --fail-on-cycles
.venv\Scripts\importtrail-cli.exe impact . frontend/src/main.tsx --json
.venv\Scripts\importtrail-cli.exe export . --format graphml --output graph.graphml
```

---

## Local vs. Hosted Mode

| Capability | Local Mode (`IMPORTTRAIL_HOSTED=0` / unset) | Hosted Mode (`IMPORTTRAIL_HOSTED=1`) |
| --- | :---: | :---: |
| Public GitHub snapshot analysis | Yes | Yes |
| Local filesystem path analysis | Yes | Blocked (`HTTP 403`) |
| Analysis file/byte budgets | Unlimited by default (configurable) | Enforced (`1000` files / `32 MB` default) |
| ML & RAG indexing budgets | Enforced on API routes (`300` files / `8 MB` / `1,200` chunks) | Enforced |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |
| Remote AI source sharing | Explicit per-question consent | Explicit per-question consent |

---

## Measured Retrieval Benchmark (With Limitations)

From one local Windows run ([docs/evaluation-milestone7.md](docs/evaluation-milestone7.md)) on **12 JS/TS files and 14 manually labeled queries** using cached `flax-sentence-embeddings/st-codesearch-distilroberta-base`:

| Method | Recall@1 | Recall@3 | MRR | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.4524 | 0.5714 | 0.5238 | 3.229 | 4.647 |
| Semantic | 0.8452 | 1.0000 | 0.9643 | 28.624 | 31.531 |
| Hybrid | 0.9167 | 1.0000 | 1.0000 | 28.954 | 32.412 |
| GraphRAG | 0.9167 | 1.0000 | 1.0000 | 37.769 | 40.045 |

**Limitations:** This is a small, simple fixture whose wording closely matches the queries. It does not predict performance on unfamiliar repositories. GraphRAG did not improve retrieval over Hybrid on this fixture and added ~9 ms median latency. Live LLM answer accuracy was not measured.

To run the reproducible frontend graph-layout benchmark:

```bash
cd frontend && npm run bench
```

---

## Documentation

| Guide | Contents |
| --- | --- |
| [docs/sdk.md](docs/sdk.md) | Typed Python SDK reference & examples |
| [docs/cli.md](docs/cli.md) | CLI commands, formats, and exit codes |
| [docs/github.md](docs/github.md) | Public GitHub snapshot security model & limits |
| [docs/ml.md](docs/ml.md) | Optional ML extra, embeddings, similarity, clustering, anomalies |
| [docs/rag.md](docs/rag.md) | Incremental SQLite indexing, retrieval, and cited Q&A |
| [docs/provider-env.md](docs/provider-env.md) | Configuring optional local/remote LLM provider keys |
| [docs/deployment.md](docs/deployment.md) | Docker setup, environment variables, security notes |
| [docs/evaluation-milestone7.md](docs/evaluation-milestone7.md) | Benchmark methodology, raw metrics, and limitations |

---

## Roadmap

- Shared external store/locking for multi-worker hosted deployments (Redis / distributed rate limits)
- Expanded TypeScript path-alias (`tsconfig.json`) resolution
- Deeper multi-repository evaluation benchmark suite
- PyPI package release after community feedback

---

## Verification

```powershell
.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.venv\Scripts\python.exe -m build --no-isolation
cd frontend
npm test
npm run typecheck
npm run build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for guidelines.

## License

[MIT](LICENSE) © 2026 ImportTrail contributors.
