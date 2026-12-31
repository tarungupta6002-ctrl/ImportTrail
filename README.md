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

## What's included (v0.6.2 + Beta features)

- **Live hosted demo:** [importtrail.onrender.com](https://importtrail.onrender.com/) (512 MB hosted container, zero heavy server ML dependencies).
- **Dependency graph & change impact:** Interactive React Flow graph with fullscreen/focus/connected-only controls, circular import diagnostics, and direct/indirect dependent tracing.
- **SQLite FTS5 / BM25 keyword search (schema v3):** Incremental SHA-256 indexing with exact-definition prioritization, `camelCase`/`snake_case` tokenization, declaration/test/barrel links, and commit-pinned GitHub citations.
- **GraphRAG & AI codebase chat:** Grounded answers using SQLite-backed caller/callee relationships, evidence preview before sharing, digest-matched per-question consent, secret redaction, prompt-injection framing, metadata-only live progress streaming, and strict clickable line citations.
- **Hosted ML insights (independent readiness):** Pure-stdlib sparse TF-IDF **Similar code** (overlap exclusion) and deterministic **Clusters** (centroid labels, module-only files retained), plus offline **Anomalies**.
- **Opt-in browser-local semantic search:** `@huggingface/transformers` (`4.3.2`, Apache-2.0) running pinned `Xenova/all-MiniLM-L6-v2` (`q8-onnx@751bff37182d`, Apache-2.0) inside a Web Worker — **`~28 MB`** first-time download (`22.6 MB` model/tokenizer + `5.3 MB` ONNX WASM runtime). Paginated chunk loading keeps embeddings strictly in your browser.
- **Optional Automatic Repository Wiki (Beta, off by default):** Enable with `IMPORTTRAIL_WIKI=1`. Generates topic trees, route maps, and import diagrams purely from code analysis, with optional consent-gated AI explanations cached per commit (shared only for verifiably public GitHub repos) and lexical citation pruning.
- **Optional Experimental Retrieval (off by default):** Enable with `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` for multi-hop call/reference expansion, junk/generated-code filtering, coverage-aware re-ranking, and project-doc context (increases outbound context up to `32,000` chars / `10,000` input tokens).
- **Hardened GitHub snapshot importer:** Skips unnecessary binary/non-source asset downloads (preserving asset import resolution), caches verified public blobs, and respects rate-limit `Retry-After` headers.

See [docs/releases/0.6.2.md](docs/releases/0.6.2.md) for the 0.6.2 changelog and [docs/wiki-plan.md](docs/wiki-plan.md) for Wiki design details.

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
| Automatic Repository Wiki (Beta) | Opt-in (`IMPORTTRAIL_WIKI=1`) | Opt-in (`IMPORTTRAIL_WIKI=1`, Gemini server key) |
| Experimental Retrieval (Beta) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |

### Optional Beta / Experimental flags (all off by default)

| Variable | Default | Purpose |
| --- | :---: | --- |
| `IMPORTTRAIL_WIKI=1` | Off | Enables `/api/wiki/*` and the **Repository wiki (Beta)** panel in Studio. |
| `IMPORTTRAIL_WIKI_GUIDANCE=1` | Off | Reorders chat candidates toward Wiki-linked files (kept off: measured slightly worse on dev questions). |
| `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` | Off | Enables wider multi-hop retrieval, junk filtering, coverage re-ranking, and project-doc context (`32,000` chars / `10,000` input tokens). |
| `IMPORTTRAIL_CHAT_503_RETRIES=1` | Off | Enables one automatic retry on provider HTTP `503` (capped at `5/hour`; off by default to avoid double billing). |

## Privacy, resource limits & known limitations

- **No code execution:** Static analysis uses Tree-sitter only; imported repository code is never executed.
- **Browser semantic privacy:** The hosted server processes public repositories and sends paginated indexed snippets to your browser. A Web Worker computes embeddings locally without contacting an external embedding provider.
- **Remote AI consent & evidence preview:** Code excerpts are previewed (redacted) and sent to a remote LLM **only** when the user explicitly confirms consent for that specific question and evidence digest. Wiki generation shows every excerpt before sending and requires explicit consent (plus share consent for public GitHub commits); on Gemini's free tier, Google may use submitted content to improve its products.
- **Resource & API budgets:**
  - GitHub snapshot import: defaults to `600` source files (hard max `1,000`), `12 MB` total (hard max `24 MB`), `256 KB`/file, `64` config files, and `2,000` asset metadata entries.
  - Hosted analysis: defaults to `1,000` files / `32 MB`.
  - ML / Lexical / RAG: defaults to `600` files (max `1,000`), `12 MB` total (max `24 MB`), `256 KB`/file, `5,000` chunks (max `8,000`), `2,000` chunks for similarity/clustering (max `3,000`), and `2,000` chunks per page for browser export.
  - Hosted AI chat: `20` req/IP/day, `200` req/global/day, `4` concurrent, `45s` timeout, `1,000` char question, `8,000` char context (`32,000` with experimental retrieval).
  - Repository Wiki (Beta): `6` RPM default (`12` hard max), `40` req/visitor/day, `250` req/global/day, `2.5M` tokens/day, server-side Gemini key only (visitor keys rejected).
- **Known limitations:**
  - **Lexical claim checks are not proof of meaning:** Both AI chat and Wiki citation checks verify cited IDs and lexical word overlap only—they cannot guarantee semantic entailment or catch every inaccurate statement. In the saved Stage 2 live Wiki audit (`evaluation/wiki_live/VERIFY2.md`), 3 of 5 false statements were not caught by text checks, and 2 of 12 answerable questions were wrong on the main point (while 3/3 unsupported questions were refused).
  - **Offline fixes pending live re-check:** The release-blocker fixes in commit `86e2aa0` were verified offline against saved replies and tests, not yet re-run against a live LLM.
  - **Wiki cache & unbuilt items:** Public-repo status is re-checked every `10` minutes (`600s`; `3,600s` for chat background summaries). Browser IndexedDB Wiki storage and JSON export are not built yet.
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
