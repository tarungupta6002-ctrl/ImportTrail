# ImportTrail

**Follow the imports. See what a change could affect.**

ImportTrail is an open-source tool that maps dependencies in JavaScript and TypeScript projects. Open a local project or a public GitHub repository in Studio, select a file, and follow its imports in an interactive graph. You can trace a change back to the components and tests that depend on that file, even through several layers of imports.

ImportTrail analyzes local code on your machine without running it. Check for circular imports from the command line or build reports with the Python SDK. Optional search and chat tools help you find related implementations and check answers against specific files and lines.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/importtrail.svg)](https://pypi.org/project/importtrail/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. At [commit a52d7df](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/a52d7df4e39bd1bfd3a4816254dd2263a55f1f3a/frontend), Studio flags **17 files** for review when you select `src/api/client.ts` in ImportTrail’s frontend. **7** import it directly and **10** depend on it indirectly. Follow the highlighted paths to decide which tests to run.*

## Quick start

Install [ImportTrail from PyPI](https://pypi.org/project/importtrail/) in a Python 3.12+ virtual environment. The package includes Studio, so you can run it without Node.js or Docker.

```bash
pip install importtrail
importtrail-cli serve
```

Open [Studio at http://127.0.0.1:8000](http://127.0.0.1:8000). Choose **Local repository**, enter the full path to a JavaScript or TypeScript project, and select **Analyze repository**. Select a file, then choose **Analyze Impact** to see which files depend on it.

## What to check before a refactor

Suppose you want to change the response returned by `serverHealth` in `src/api/client.ts`. Which files should you open first?

1. **Start with the caller.** `RootApp.tsx` imports `serverHealth` directly. Check how it handles the response.
2. **Follow the next dependency.** `App.tsx` re-exports `RootApp.tsx`. Studio can trace that connection even though `App.tsx` never mentions `serverHealth`.
3. **Choose tests to run.** Review the highlighted test files and check which ones exercise the changed behavior.

ImportTrail traces dependencies at the **file level**. For example, `StudioPage.tsx` imports other functions from the same client. It can appear in the impact report even if it never calls `serverHealth`.

## What can I use it for?

| Task | Where to start |
| --- | --- |
| Onboard to a project | Open a local folder or public GitHub snapshot and follow imports from an entry point. |
| Review a pull request | Select a changed file, trace its dependents and inspect the tests along those paths. |
| Debug a circular import | Toggle **Cycles only** to isolate loops, then inspect the imports in each file. |
| Find related implementations | Compare similar functions side by side or look for groups of related code in **ML insights**. |
| Investigate a code path | Search by intent and follow source citations across connected files in **AI chat**. |

## Run from source or Docker

### Run from a source checkout

Use Python 3.12+ and Node.js 22+ for development. From the repository root in Windows PowerShell, create a virtual environment and start the API.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m importtrail.api.serve
```

In a second PowerShell window, start the frontend from the repository root.

```powershell
cd frontend
npm ci
npm run dev
```

Open [Studio on the development server](http://127.0.0.1:5173). Vite forwards API requests to `127.0.0.1:8000`. Choose **Local repository**, enter the absolute path to `frontend/`, and select **Analyze repository**. Select `client.ts` and choose **Analyze Impact** to try the example above.

For the CLI and ML commands below, activate the same environment in another terminal with `.\.venv\Scripts\Activate.ps1`.

### Docker

```bash
docker compose up --build
```

Docker defaults to hosted mode for public GitHub snapshots. The container runs as a non-root user with a read-only root filesystem and a persistent cache. See the [deployment guide](docs/deployment.md) to mount a trusted local workspace.

## Explore the dependency graph

### Find your way around a new project

Search for a filename, then follow its connections to local files and external packages. The badges distinguish TypeScript, JavaScript, JSX, TSX, and packages. Hide packages to focus on your own code, or filter for cycles when investigating a circular import.

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](docs/images/studio-graph-light.png)

### Review a public GitHub snapshot

Enter a public GitHub URL and choose a branch or commit. ImportTrail pins the snapshot and its source links to a specific commit, so you can return to the exact code you reviewed. The landing page demo uses [sindresorhus/js-types](https://github.com/sindresorhus/js-types).

![The public js-types demo showing test.js importing index.js and the ava package](docs/images/landing-github-demo.png)

## Python SDK and command line

The examples below assume you are in the repository root and the file under review is `src/api/client.ts`. Substitute a path relative to your project, or run these examples from ImportTrail’s `frontend/` directory.

```python
from importtrail import analyze_impact, analyze_repository, export_graph, find_cycles

report = analyze_repository(".")
print(find_cycles(report).to_dict())
print(analyze_impact(".", "src/api/client.ts").to_dict())
export_graph(report, "graph.graphml", "graphml")
```

Use the CLI to inspect the same project or make circular imports fail a CI check.

```bash
importtrail-cli scan . --json
importtrail-cli analyze .
importtrail-cli impact . src/api/client.ts --json
importtrail-cli cycles . --fail-on-cycles
importtrail-cli export . --format graphml --output dependencies.graphml
```

The cycles command exits with code `3` when it finds a cycle with `--fail-on-cycles` enabled. Exports protect existing files by default.

## How it works

1. **Parse the repository.** Tree-sitter reads imports, re-exports, exports, and direct `require("./utils")` calls. Review diagnostics for dynamic, ambiguous, or unresolved imports. Missing connections can make an impact report incomplete.
2. **Build the graph.** Each edge points from an importing file to its dependency. Impact analysis walks local edges in reverse to find direct and indirect dependents. Cycle detection finds paths that lead back to the original file.
3. **Index code when needed.** SQLite stores source chunks and supports full-text search through FTS5. Optional embeddings support semantic search. The index reuses unchanged chunks when refreshed.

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

## Search the codebase and ask questions

Consider a question about a sample TypeScript shop. **Where does checkout validate the token?** The handler passes the request to a checkout service, which imports helpers from `src/auth/token.ts`. Following imports helps you find the authentication code even when the handler contains very little detail.

- **Search** combines keyword matches and code embeddings. It can return source excerpts without calling a language model.
- **GraphRAG** follows resolved local imports from the search results to bring in related files, such as the checkout service and token helpers.
- **Ask** uses retrieval-augmented generation (RAG). A configured language model receives selected excerpts and answers with file and line references. ImportTrail checks the citation IDs against those excerpts. Review the cited code to confirm the answer.

![Search results linking the request handler, token helpers, checkout service and subtotal calculation](docs/images/studio-chat.png)

*This example shows retrieved evidence from five sample TypeScript files. No AI answer was generated.*

### Privacy and model setup

Install the optional ML dependencies described below, choose a cached embedding model, then select **Index repository** in **AI chat** before searching. For generated answers, configure a local provider such as Ollama or opt in to a remote provider. Sending source excerpts to a remote provider requires consent for each question. Review the [retrieval guide](docs/rag.md) and [provider settings](docs/provider-env.md) before sharing code.

## Find related code

Core analysis, impact tracing, cycle detection, and syntax metrics work without a model. For semantic search, similarity comparisons, and clustering, install the optional ML dependencies in the same environment as Studio.

```bash
pip install "importtrail[ml]"
```

If you are developing from a source checkout, use the following command from the repository root instead.

```bash
python -m pip install -e ".[dev,ml]"
```

In **ML insights**, choose a model and revision already in your local cache, then select **Index code**. Studio does not download model weights. See the [ML guide](docs/ml.md) for setup.

### Compare similar implementations

In a sample shop, `calculateInvoiceTotal` and `calculateSubtotal` both multiply item quantities by unit prices. Their similarity score of `0.887` makes them worth comparing. Check edge cases before merging them. Clustering can also group related code for a broader review.

![Side-by-side TypeScript implementations of calculateInvoiceTotal and calculateSubtotal with a cosine score of 0.887](docs/images/studio-ml-similar.png)

### Spot unusually large or complex code

The **Anomalies** tab flags code that crosses thresholds for metrics such as line count and branch count. Use these hints to prioritize a review. A long function can still be correct.

![Offline syntax metrics listing branch and line counts with links to source locations](docs/images/studio-ml-anomalies.png)

### Search by intent

Try `calculate order subtotal with discount` when you do not know the function name. The sample shop returns ranked snippets with paths and line numbers. The first result calculates a total, so inspect the discount helpers too.

![Ranked matches for a subtotal and discount query in a five-file TypeScript shop](docs/images/studio-ml-search.png)

## Local vs. Hosted Mode

Use local mode only on a trusted machine. Hosted mode isolates each session’s public GitHub snapshots and blocks arbitrary filesystem paths. The API also applies request size limits, security headers and in-process rate limits. Keep provider keys in backend environment variables.

| Capability | Local Mode (`IMPORTTRAIL_HOSTED=0` / unset) | Hosted Mode (`IMPORTTRAIL_HOSTED=1`) |
| --- | :---: | :---: |
| Public GitHub snapshot analysis | Yes | Yes |
| Local filesystem path analysis | Yes | Blocked (`HTTP 403`) |
| Analysis file/byte budgets | Unlimited by default (configurable) | Enforced (`1000` files / `32 MB` default) |
| ML & RAG indexing budgets | Enforced on API routes (`300` files / `8 MB` / `1,200` chunks) | Enforced |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |
| Remote AI source sharing | Explicit per-question consent | Explicit per-question consent |

---

## Retrieval benchmark

From one local Windows run ([docs/evaluation-milestone7.md](docs/evaluation-milestone7.md)) on **12 JS/TS files and 14 manually labeled queries** using cached `flax-sentence-embeddings/st-codesearch-distilroberta-base`:

| Method | Recall@1 | Recall@3 | MRR | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.4524 | 0.5714 | 0.5238 | 3.229 | 4.647 |
| Semantic | 0.8452 | 1.0000 | 0.9643 | 28.624 | 31.531 |
| Hybrid | 0.9167 | 1.0000 | 1.0000 | 28.954 | 32.412 |
| GraphRAG | 0.9167 | 1.0000 | 1.0000 | 37.769 | 40.045 |

**Limitations:** This is a small, simple fixture whose wording closely matches the queries. It does not predict performance on unfamiliar repositories. GraphRAG did not improve retrieval over Hybrid on this fixture and added ~9 ms median latency. Live LLM answer accuracy was not measured.

Run the frontend graph layout benchmark from the repository root.

```bash
cd frontend
npm run bench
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

---

## Verification

Run these checks from the repository root in PowerShell. Install the test and build dependencies in the development environment first.

```powershell
.\.venv\Scripts\python.exe -m pip install "setuptools>=77" wheel "scikit-learn>=1.5,<2"
.\.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.\.venv\Scripts\python.exe -m build --no-isolation
cd frontend
npm test
npm run typecheck
npm run build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for guidelines.

## License

[MIT](LICENSE) © 2026 ImportTrail contributors.
