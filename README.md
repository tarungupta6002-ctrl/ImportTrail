# ImportTrail

**Follow the imports. See what a change could affect.**

ImportTrail is an open-source toolkit for JavaScript and TypeScript that combines static analysis with AI-powered code search and chat. Open a local project or a public GitHub repository in Studio to visualize dependencies, spot circular imports, and see which files a change could affect.

Search by keyword or enable **Transformer-based semantic search** in your browser to find code by describing what it does. Compare similar code side by side, explore groups of related code with **K-means clustering**, or use **AI chat** to get answers with citations to the source code.

[Live demo](https://importtrail.onrender.com/) · [Source tag v0.6.2](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2) · [Release notes](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/releases/0.6.2.md) · [Changes since v0.6.1](https://github.com/tarungupta6002-ctrl/ImportTrail/compare/v0.6.1...v0.6.2)

The hosted demo accepts public GitHub repositories. The first request may take longer while the server starts.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/importtrail.svg)](https://pypi.org/project/importtrail/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. In the [v0.6.2 frontend](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2/frontend), changing `src/api/client.ts` could affect **18 files**. **7** import it directly and **11** depend on it indirectly.*

## Quick start

Install [ImportTrail from PyPI](https://pypi.org/project/importtrail/) in a Python 3.12+ virtual environment. The package bundles the built React Studio, so no Node.js, npm, or Docker is required.

```bash
pip install importtrail
importtrail-cli serve
```

To upgrade an existing installation, run `python -m pip install --upgrade importtrail`. To install this exact release, run `python -m pip install importtrail==0.6.2`.

Open [Studio at http://127.0.0.1:8000](http://127.0.0.1:8000) (or pass `--port 8080`). Choose **Local repository**, enter a full path to a JS/TS project, and click **Analyze repository**. Select a file and click **Analyze Impact** to inspect dependents.

For optional local Python ML embeddings (`sentence-transformers`, NumPy, scikit-learn):

```bash
pip install "importtrail[ml]"
```

## What's new in 0.6.2

- **Live hosted demo:** [importtrail.onrender.com](https://importtrail.onrender.com/) (512 MB hosted container, zero heavy server ML dependencies).
- **Lightweight FTS5 / BM25 keyword search:** Index public GitHub snapshots or local projects without embeddings or API keys, returning ranked snippets, line ranges, and commit-pinned GitHub citations.
- **Hosted AI codebase chat:** Grounded answers over lexical evidence using backend-configured Gemini, Groq, OpenAI, or OpenRouter allowlists, strict citation verification, outbound token caps, daily quotas, and explicit per-question consent.
- **Hosted ML insights (independent readiness):** Pure-stdlib sparse TF-IDF **Similar code** (camelCase / `snake_case` tokenization, overlap exclusion) and deterministic **Clusters** (centroid labels, module-only files retained), plus offline **Anomalies**.
- **Opt-in browser-local semantic search:** `@huggingface/transformers` (`4.3.2`, Apache-2.0) running pinned `Xenova/all-MiniLM-L6-v2` (`q8-onnx@751bff37182d`, Apache-2.0) inside a Web Worker — **`~28 MB`** first-time download (`22.6 MB` model/tokenizer + `5.3 MB` ONNX WASM runtime). The browser computes embeddings without sending snippets to an external embedding provider.
- **Live index sync & workspace persistence:** Indexing or refreshing in **ML insights** or **Codebase search and chat** updates both panels immediately with one shared status fetch and no duplicate indexing; selected file and impact state persist across navigation.
- **Hardened GitHub snapshot importer:** Skips unnecessary binary/non-source asset downloads (preserving asset import resolution), caches verified public blobs, and respects rate-limit `Retry-After` headers.

See [docs/releases/0.6.2.md](docs/releases/0.6.2.md) for the full changelog.

## What can I use it for?

| Task | Where to start |
| --- | --- |
| Onboard to a project | Open a local folder or public GitHub snapshot and trace imports from entry points. |
| Review a pull request | Select a changed file, trace direct and indirect dependents, and pick tests to run. |
| Debug circular imports | Toggle **Cycles only** to isolate loops, or fail CI with `importtrail-cli cycles . --fail-on-cycles`. |
| Search without API keys | Build the FTS5/BM25 keyword index for ranked snippets and commit-pinned citations. |
| Find related code | Compare TF-IDF **Similar code** pairs side by side or review sparse **Clusters**. |
| Search by intent privately | Opt in to **Browser-local semantic search** (`~28 MB` download, runs inside your browser). |
| Ask cited questions | Opt in per question to send up to 6 retrieved excerpts to a configured LLM provider. |

## Explore Studio

### Dependency graph & GitHub snapshots

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](docs/images/studio-graph-light.png)

Enter a public GitHub URL and optional branch or commit. Snapshots and source links stay pinned to the exact commit SHA analyzed.

![The public js-types demo showing test.js importing index.js and the ava package](docs/images/landing-github-demo.png)

### Keyword search (FTS5 · BM25) & synced chat

Build the lightweight keyword index from **either** ML insights or Codebase search and chat — both panels stay synchronized live without reloading or navigating away.

![FTS5/BM25 keyword search results with line numbers and clickable GitHub source citations in dark mode](docs/images/studio-keyword-search.png)

### Hosted TF-IDF similarity, clusters & browser semantic search

**Similar code** highlights non-overlapping lexical pairs side by side with an explicit disclaimer that TF-IDF reflects shared tokens rather than semantic equivalence.

![Hosted dark-mode TF-IDF similar code comparison showing lexicalAsk and ragAsk side by side](docs/images/studio-ml-hosted-similar.png)

**Clusters** groups chunks (including module-only files like `App.tsx`, `api/types.ts`, and `main.tsx`) deterministically with readable centroid labels and cosine silhouette scores.

![Hosted sparse TF-IDF clusters showing four balanced labeled groups and representative snippets](docs/images/studio-ml-hosted-clusters.png)

**Semantic search** in hosted mode downloads the pinned quantized model (`~28 MB`) **only when you click Download & load model**. Embeddings stay strictly in browser memory, and **Unload model** (or switching repositories) terminates the Web Worker.

**Semantic search in AI chat** is a separate switch, off by default. When it is on, the server combines your browser's results with keyword search, checks relevance itself, and rates the evidence:

- **Strong:** you can send it to an AI provider after you confirm.
- **Weak:** you see the code and a warning, but it cannot be sent to an AI provider.
- **None:** no answer is attempted, and you get tips for a clearer question.

The rating describes the code that was found, not whether an AI answer will be correct. If the model cannot load, chat keeps using keyword search.

![Browser-local semantic search finding serverHealth for a natural-language query](docs/images/studio-ml-browser-semantic.png)

## Python SDK and CLI

```python
from importtrail import analyze_impact, analyze_repository, export_graph, find_cycles

report = analyze_repository(".")
print(find_cycles(report).to_dict())
print(analyze_impact(".", "src/api/client.ts").to_dict())
export_graph(report, "graph.graphml", "graphml")
```

```bash
importtrail-cli scan . --json
importtrail-cli analyze .
importtrail-cli impact . src/api/client.ts --json
importtrail-cli cycles . --fail-on-cycles
importtrail-cli export . --format graphml --output dependencies.graphml
```

`cycles --fail-on-cycles` exits with code `3` when cycles exist. Exports protect existing files by default.

## Architecture

```mermaid
flowchart LR
    A["JS / TS Repository<br/>(Local or Public GitHub Snapshot)"] --> B["Scanner & Tree-sitter Core<br/>(parse · resolve · assets · cycles)"]
    B --> C["NetworkX DiGraph<br/>& Impact Analyzer"]
    B --> D["SQLite FTS5 Lexical Index<br/>(SHA-256 incremental cache)"]
    B --> E["Optional Local Embeddings<br/>(separate SQLite index)"]
    D --> F["FastAPI Backend<br/>(rate limits · quotas · snapshot holds)"]
    E --> F
    C --> F
    F --> G["React + React Flow Studio<br/>(synced state · lazy Web Worker ONNX)"]
    C --> H["Python SDK & Typer CLI<br/>(JSON / GraphML export)"]
```

## Run from source or Docker

### Source checkout (Python 3.12+ and Node.js 22+)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m importtrail.api.serve
```

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173) (Vite proxies `/api` to `127.0.0.1:8000`).

### Docker (hosted mode by default)

```bash
docker compose up --build
```

Runs as a non-root user with a read-only root filesystem, health checks, and persistent cache volume. Verified under a **512 MiB** limit: `50.7 MiB` idle, `61.9 MiB` under concurrent multi-session indexing and ML lexical load. See [docs/deployment.md](docs/deployment.md).

## Local vs. hosted feature availability

| Feature | Local (`IMPORTTRAIL_HOSTED=0` / unset) | Hosted (`IMPORTTRAIL_HOSTED=1`) |
| --- | :---: | :---: |
| Public GitHub snapshot analysis | Yes | Yes |
| Local filesystem path analysis | Yes | Blocked (`HTTP 403`) |
| Keyword search (FTS5 · BM25) | Yes | Yes |
| TF-IDF similar code & clustering | Yes | Yes |
| Syntax anomaly metrics | Yes | Yes |
| Browser-local semantic search (`~28 MB`) | Yes (opt-in) | Yes (opt-in) |
| Server-side Python ML (`importtrail[ml]`) | Yes (local cache only) | Not installed (512 MB tier) |
| Ollama local AI chat | Yes (when running locally) | Local setup required |
| Hosted AI chat (Gemini/Groq/OpenAI/OpenRouter) | Optional (with consent) | When server allowlist configured (with consent) |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |

## Privacy, resource limits & known limitations

- **No code execution:** Static analysis uses Tree-sitter only; imported repository code is never executed.
- **Browser semantic privacy:** The hosted server processes public repositories and sends indexed snippets to your browser. A Web Worker computes embeddings locally without contacting an external embedding provider.
- **Remote AI consent:** Excerpts (up to 6 chunks, capped by server limits) are sent to a remote LLM **only** when the user explicitly consents for that specific question.
- **Hosted budgets:** Analysis defaults to `1,000` files / `32 MB`; lexical/ML/RAG APIs enforce `300` files, `256 KB`/source file, `8 MB` total source, `1,200` chunks, `300` chunks for similarity/clustering/browser export, and `400,000` chars max browser chunk payload.
- **Known limitations:**
  - Lexical TF-IDF similarity/clustering measures token overlap, not semantic equivalence (silhouette on `frontend/src` is `0.107`).
  - Browser semantic search requires outbound access to Hugging Face and jsDelivr on first load (falls back to keyword search when offline or blocked).
  - Hosted deployments enforce `IMPORTTRAIL_WORKERS=1` for in-memory sessions, snapshot holds, quotas, and rate limiting.
  - Dynamic/computed imports can leave gaps in file-level impact reports; always review diagnostics.
  - Prompt-injection defenses (framing, sanitization, citation verification, secret redaction) are defense-in-depth, not a guarantee.

## Retrieval benchmark

From one local Windows run ([docs/evaluation-milestone7.md](docs/evaluation-milestone7.md)) on **12 JS/TS files and 14 manually labeled queries** using cached `flax-sentence-embeddings/st-codesearch-distilroberta-base`:

| Method | Recall@1 | Recall@3 | MRR | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.4524 | 0.5714 | 0.5238 | 3.229 | 4.647 |
| Semantic | 0.8452 | 1.0000 | 0.9643 | 28.624 | 31.531 |
| Hybrid | 0.9167 | 1.0000 | 1.0000 | 28.954 | 32.412 |
| GraphRAG | 0.9167 | 1.0000 | 1.0000 | 37.769 | 40.045 |

*Small fixture limitation: do not generalize these numbers to unfamiliar repositories; live LLM answer accuracy was not measured.*

## Documentation

| Guide | Contents |
| --- | --- |
| [docs/releases/0.6.2.md](docs/releases/0.6.2.md) | 0.6.2 changelog and known limitations |
| [docs/sdk.md](docs/sdk.md) | Typed Python SDK reference & examples |
| [docs/cli.md](docs/cli.md) | CLI commands, formats, and exit codes |
| [docs/github.md](docs/github.md) | Public GitHub snapshot security model & limits |
| [docs/ml.md](docs/ml.md) | Hosted TF-IDF, browser semantic search, and optional local ML |
| [docs/rag.md](docs/rag.md) | Incremental SQLite indexing, retrieval, and cited Q&A |
| [docs/provider-env.md](docs/provider-env.md) | Configuring optional local/remote LLM provider keys |
| [docs/deployment.md](docs/deployment.md) | Docker setup, environment variables, security notes |
| [docs/evaluation-milestone7.md](docs/evaluation-milestone7.md) | Benchmark methodology, raw metrics, and limitations |

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for guidelines.

## License

[MIT](LICENSE) © 2026 ImportTrail contributors.
