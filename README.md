# ImportTrail

**Follow the imports. See what a change could affect.**

ImportTrail is an open-source toolkit for JavaScript and TypeScript that combines static analysis with AI-powered code search and chat. Open a local project or a public GitHub repository in Studio to visualize dependencies, spot circular imports, and see which files a change could affect.

Search by keyword or enable **Transformer-based semantic search** in your browser to find code by describing what it does. Compare similar code side by side, explore groups of related code with **K-means clustering**, or use **AI chat** to get answers with citations to the source code.

Use **Repository Wiki** to trace a feature across files, inspect diagrams and jump to cited lines. Ask follow-up questions in English or Hinglish and review the selected code before sharing it with a model.

[Live demo](https://importtrail.onrender.com/) · [Source tag v0.6.2](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2) · [Release notes](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/releases/0.6.2.md) · [Changes since v0.6.1](https://github.com/tarungupta6002-ctrl/ImportTrail/compare/v0.6.1...v0.6.2)

[Quick start](#quick-start) · [Run from source](#run-from-source-or-docker) · [Wiki guide](docs/wiki.md) · [Chat guide](docs/rag.md) · [CLI](docs/cli.md) · [Python SDK](docs/sdk.md)

The hosted demo accepts public GitHub repositories. The first request may take longer while the server starts.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/importtrail.svg)](https://pypi.org/project/importtrail/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. In the [v0.6.2 frontend](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2/frontend), changing `src/api/client.ts` could affect **18 files**. **7** import it directly and **11** depend on it indirectly.*

## Quick start

| What you want | Where to start |
| --- | --- |
| Explore a public GitHub repository | [Hosted Studio](https://importtrail.onrender.com/) processes the snapshot on the server. The first load can take longer while it starts. |
| Analyze a private folder on your machine | [Install the published package](#install-from-pypi). The wheel includes Studio. |
| Run Detailed Wiki or the latest chat retrieval locally | [Run this checkout](#run-from-source-or-docker). The instructions below cover `main`, which includes changes after [PyPI v0.6.2](https://pypi.org/project/importtrail/0.6.2/). |

### Try it without an AI key

1. In hosted Studio, paste `https://github.com/ai/nanoid` and choose **Analyze repository**. Check the commit shown under the URL.
2. In **Dependency graph**, select `index.js`. Open **Change impact** and choose **Analyze Impact** to see which files depend on it.
3. Open **Repository wiki**. Use **Build wiki** for a quick map or **Detailed Wiki → Load Detailed Wiki** for feature pages. Open **Reader mode** to follow diagrams and source references.
4. In **AI chat**, try `How does nanoid generate an ID?` or `nanoid ID kaise generate karta hai?`. Preview the evidence and open a cited line. Stop at the preview to avoid a model call.

A public GitHub import contacts GitHub. Remote AI generation is a separate opt-in action. For sensitive projects, run locally and review the [data-sharing rules](#privacy-resource-limits--known-limitations).

### Install from PyPI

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

Keyword search and dependency analysis work without the ML extra. The source checkout also supports Wiki structure without it.

## What's included (v0.6.2 + Beta features)

The list combines published functionality and later additions. For the contents of the published wheel, see the [v0.6.2 release notes](docs/releases/0.6.2.md). The [source setup](#run-from-source-or-docker) below enables both Wiki views and experimental retrieval.

- **Live hosted demo:** [importtrail.onrender.com](https://importtrail.onrender.com/) (512 MB hosted container, zero heavy server ML dependencies).
- **Dependency graph & change impact:** Interactive React Flow graph with fullscreen/focus/connected-only controls, circular import diagnostics, and direct/indirect dependent tracing.
- **SQLite FTS5 / BM25 keyword search (schema v3):** Incremental SHA-256 indexing with exact-definition prioritization, `camelCase`/`snake_case` tokenization, declaration/test/barrel links, and commit-pinned GitHub citations.
- **GraphRAG & AI codebase chat:** Grounded answers using SQLite-backed caller/callee relationships, evidence preview before sharing, digest-matched per-question consent, secret redaction, prompt-injection framing, metadata-only live progress streaming, and strict clickable line citations.
- **Hosted ML insights (independent readiness):** Pure-stdlib sparse TF-IDF **Similar code** (overlap exclusion) and deterministic **Clusters** (centroid labels, module-only files retained), plus offline **Anomalies**.
- **Opt-in browser-local semantic search:** `@huggingface/transformers` (`4.3.2`, Apache-2.0) running pinned `Xenova/all-MiniLM-L6-v2` (`q8-onnx@751bff37182d`, Apache-2.0) inside a Web Worker — **`~28 MB`** first-time download (`22.6 MB` model/tokenizer + `5.3 MB` ONNX WASM runtime). Paginated chunk loading keeps embeddings strictly in your browser.
- **Optional Automatic Repository Wiki (Beta, off by default):** Enable with `IMPORTTRAIL_WIKI=1`. Generates topic trees, route maps, and import diagrams purely from code analysis, with optional consent-gated AI explanations cached per commit (shared only for verifiably public GitHub repos) and lexical citation pruning.
- **Detailed Wiki** adds searchable feature pages, diagrams, API tables and Reader mode. The structure and generated explanations have [separate caches](docs/wiki.md#what-gets-saved).
- **Optional Experimental Retrieval (off by default):** Enable with `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` for multi-hop call/reference expansion, junk/generated-code filtering, coverage-aware re-ranking, and project-doc context (increases outbound context up to `32,000` chars / `10,000` input tokens).
- **English and Hinglish chat** can find code behind questions such as `Cart mein quantity kaise update hoti hai?`. Include a symbol or route to narrow the search. [Learn how the evidence preview works](docs/rag.md#ask-in-english-or-hinglish).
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
| Understand a feature | Search the [Detailed Wiki](docs/wiki.md) by file or symbol, follow a call or route, and inspect the cited source. |
| Revisit an analyzed repository | Load Detailed Wiki for the same revision and check the cache badge and AI section count. |
| Trace a startup sequence | Ask which entrypoint registers the middleware, then check the order in the cited files. |

**Excerpt counts vary by retrieval mode.** The six-excerpt example applies to the standard flow. Experimental retrieval can select more excerpts for multi-file questions. Check the actual preview before approving a request.

## Explore Studio

### Dependency graph & GitHub snapshots

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](docs/images/studio-graph-light.png)

Enter a public GitHub URL and optional branch or commit. Snapshots and source links stay pinned to the exact commit SHA analyzed.

![The public js-types demo showing test.js importing index.js and the ava package](docs/images/landing-github-demo.png)

### Repository wiki

**Quick Wiki** opens by default when the Wiki is enabled. **Detailed Wiki** groups files by feature, with a searchable sidebar, section links, source tables and expandable diagrams. On mobile, use **Features** and **Sections**. Press Escape to close a full-screen diagram before leaving Reader mode.

#### Quick Wiki

ImportTrail's own frontend has five code areas in this snapshot. Open **Api** to find the client and Wiki modules, or **Graph** to explore the layout code. This overview was built locally with AI generation disabled.

![Quick Wiki overview of importtrail-web with navigation and five code areas](docs/images/wiki-quick-overview.png)

#### Detailed Wiki

Searching for `cart` in the commerce example finds both the interface and the Shopify modules. The selected **Cart** page links the generated explanation to specific lines in `actions.ts` and `modal.tsx`.

![Detailed Wiki with five search matches, the Cart explanation, source citations and a module diagram](docs/images/wiki-detailed-cart.webp)

**Cached** means the server reused the structure. An indicator such as `0/17 AI` means none of the 17 optional AI sections are loaded. Use **Refresh structure** to recompute the map. [See what gets saved and when generation costs apply](docs/wiki.md#what-gets-saved).

| Example badge | What happened |
| --- | --- |
| `Fresh · 1.9s` | The server built the structure and attempted to save it. |
| `Cached · 635ms` | The server reused a compatible structure. The time covers the backend read. Indexing, transfer and rendering can add time. |
| `Refreshed · 2.0s` | You requested a rebuild of the current snapshot. Use **Refresh branch** to check for a newer GitHub commit. |

To pick up where you left off, analyze the same revision and choose **Load Detailed Wiki**. Compatible AI explanations can reload even after a structure refresh. Changes to the source evidence, model or prompt can invalidate an explanation. A cache entry can also expire. Loading a Wiki does not automatically generate missing explanations.

#### Reader mode

<details>
<summary>Light theme · Cart actions and session persistence</summary>

![Light Reader mode with a feature tree, the Cart article and an on-page outline](docs/images/wiki-reader-light.webp)

</details>

<details>
<summary>Dark theme · Model pagination and dependencies</summary>

![Dark Reader mode showing the pagination plugin citation and the relationship between data and infrastructure modules](docs/images/wiki-reader-dark.webp)

</details>

On mobile, open **Features** to find a page, then use **Sections** to jump within it.

| Feature drawer | Cart in Reader mode |
| :---: | :---: |
| ![Mobile feature drawer with Cart selected](docs/images/wiki-mobile-features.webp) | ![Mobile Cart explanation with inline file and line references in dark mode](docs/images/wiki-mobile-reader.png) |

#### Interactive diagrams

Open **Full screen** to inspect how the layers connect. In this snapshot of ImportTrail's frontend, the solid lines count calls and the dashed lines show imports. In the Cart example, select a group in Studio to explore the individual modules.

| Frontend architecture | Cart module dependencies |
| :---: | :---: |
| ![Full-screen architecture diagram of ImportTrail showing UI, data, logic and API layers](docs/images/wiki-architecture.png) | ![Interactive Cart diagram grouping nine UI modules, one logic module and three infrastructure modules](docs/images/wiki-cart-dependencies.webp) |

The screenshots show static views. [Open Studio](https://importtrail.onrender.com/) to interact with the diagrams.

### Keyword search (FTS5 · BM25) & synced chat

Build the lightweight keyword index from **either** ML insights or Codebase search and chat — both panels stay synchronized live without reloading or navigating away.

![FTS5/BM25 keyword search results with line numbers and clickable GitHub source citations in dark mode](docs/images/studio-keyword-search.png)

### Ask a question in English or Hinglish

Try `How does nanoid generate an ID?` and `nanoid ID kaise generate karta hai?` on the same snapshot. Choose **Preview evidence** and compare the files and line ranges. If the result is `insufficient_evidence`, check the revision and keyword index, then try a more specific function name. A `ready` preview means there is evidence to review. Check the cited lines before relying on the answer.

In this example, the answer traces error handling from `dispatchRequest` to `formatError`. Use **View excerpt** to check a cited line or **Show in graph** to see how the files connect.

![AI chat answer with source citations in router.ts and errors.ts, line ranges and links to inspect the evidence](docs/images/chat-cited-answer.webp)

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

Run these examples from the `frontend` directory of this checkout, or replace `src/api/client.ts` with a file relative to your own project root.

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

For a model-free search example, follow the [CLI walkthrough](docs/cli.md#lexical-graphrag-no-pytorch-or-ml-extras-required) or the [SDK preview example](docs/sdk.md#lexical-graphrag-sdk-no-ml-extras-required).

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

### How Wiki and chat use the index

```mermaid
flowchart TD
    A["Indexed files and relationships"] --> B["Detailed Wiki structure"]
    A --> C["Chat evidence selection"]
    B <--> D["Wiki cache in SQLite or PostgreSQL"]
    B --> E["Optional explanation preview"]
    C --> F["Chat evidence preview"]
    E --> G["Generation after consent"]
    F --> G
```

You can inspect a feature map or a chat preview without generating an answer. With `IMPORTTRAIL_WIKI_DETAILED_HINTS=1`, chat can consult a cached map for relationships without building one.

## Run from source or Docker

### Source checkout (Python 3.12+ and Node.js 22+)

Start from the repository root. For a fresh checkout, run `git clone https://github.com/tarungupta6002-ctrl/ImportTrail.git` and `cd ImportTrail`. Choose one of the two backend commands below.

The examples enable both Wiki views and experimental retrieval. To use the defaults, omit the three `IMPORTTRAIL_` settings in a fresh terminal. Set flags before indexing. The [local .env loader](docs/provider-env.md) reads provider keys only.

**Terminal 1 · PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:IMPORTTRAIL_WIKI = "1"
$env:IMPORTTRAIL_WIKI_DETAILED = "1"
$env:IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL = "1"
.\.venv\Scripts\python.exe -m importtrail.api.serve
```

**Terminal 1 · macOS or Linux**

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
export IMPORTTRAIL_WIKI=1 IMPORTTRAIL_WIKI_DETAILED=1
export IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1
python -m importtrail.api.serve
```

**Terminal 2 · frontend on either platform**

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173) (Vite proxies `/api` to `127.0.0.1:8000`).

Check [Wiki configuration](http://127.0.0.1:8000/api/wiki/config) for `enabled` and `detailed_enabled`. Both can be true even if no AI model is configured.

### Docker (hosted mode by default)

For Wiki and chat flags in Compose, see the [deployment guide](docs/deployment.md#enable-wiki-in-compose).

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
| Quick Wiki structure | `IMPORTTRAIL_WIKI=1` | Same flag, no AI key required |
| Detailed Wiki structure | Requires both Wiki flags | Requires both Wiki flags |
| Wiki persistence | SQLite by default | SQLite on durable storage or PostgreSQL |
| Wiki AI explanations | Optional server-side Gemini configuration | Optional server-side Gemini configuration |
| Experimental Retrieval (Beta) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |

The Gemini key in the Automatic Repository Wiki row applies to generating explanations. Viewing the structure requires only the relevant feature flags and an index. Ollama requires a local backend.

### Optional Beta / Experimental flags (all off by default)

| Variable | Default | Purpose |
| --- | :---: | --- |
| `IMPORTTRAIL_WIKI=1` | Off | Enables `/api/wiki/*` and the **Repository wiki (Beta)** panel in Studio. |
| `IMPORTTRAIL_WIKI_DETAILED=1` | Off | Add Detailed Wiki when the Wiki is enabled. Quick Wiki remains the default. |
| `IMPORTTRAIL_WIKI_DETAILED_HINTS=1` | Off | Let chat consult existing Detailed Wiki structure without building a Wiki. |
| `IMPORTTRAIL_WIKI_GUIDANCE=1` | Off | Reorders chat candidates toward Wiki-linked files (kept off: measured slightly worse on dev questions). |
| `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` | Off | Enables wider multi-hop retrieval, junk filtering, coverage re-ranking, and project-doc context (`32,000` chars / `10,000` input tokens). |
| `IMPORTTRAIL_CHAT_503_RETRIES=1` | Off | Enables one automatic retry on provider HTTP `503` (capped at `5/hour`; off by default to avoid double billing). |

## Privacy, resource limits & known limitations

**Detailed Wiki preview.** The full excerpt display described below applies to Quick Wiki. Detailed Wiki displays section summaries and excerpt counts. To inspect the redacted code, follow [Review before generation](docs/wiki.md#review-before-generation). Redaction can miss secrets. Check the destination, sharing scope and selected content before you confirm.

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
  - **Detailed Wiki cache lifetime.** The server can evict expired or oversized entries. Keep the underlying source available for [citation lookup](docs/wiki.md#what-gets-saved).
  - Lexical TF-IDF similarity/clustering measures token overlap, not semantic equivalence (silhouette on `frontend/src` is `0.107`).
  - Browser semantic search requires outbound access to Hugging Face and jsDelivr on first load (falls back to keyword search when offline or blocked).
  - Hosted deployments enforce `IMPORTTRAIL_WORKERS=1` for in-memory sessions, snapshot holds, quotas, and rate limiting.
  - Dynamic/computed imports can leave gaps in file-level impact reports; always review diagnostics.
  - Prompt-injection defenses (framing, sanitization, citation verification, secret redaction) are defense-in-depth, not a guarantee.

## Retrieval benchmark

### Code retrieval on four repositories

The [80-question retrieval evaluation](docs/retrieval-evaluation.md) compared two versions on 68 answerable and 12 unsupported questions. The frozen candidate retrieved an expected file in the top five for **65/68** answerable questions, up from **59/68**. Both versions found all required evidence for **12/24** multi-step questions. These scores measure file selection. An answer can still miss a detail in a retrieved file.

### Historical embedding benchmark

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
| [Repository Wiki](docs/wiki.md) | Quick vs. Detailed Wiki, cache behavior, diagrams and consent |
| [Retrieval evaluation](docs/retrieval-evaluation.md) | Evidence coverage, refusals and limitations |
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
