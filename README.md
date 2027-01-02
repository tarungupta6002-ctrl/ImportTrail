# ImportTrail

**Trace JavaScript and TypeScript imports, see what a change could break, and check answers against the code.**

[Open Studio](https://importtrail.onrender.com/) · [Run from source](#run-from-source-or-docker) · [Wiki guide](docs/wiki.md) · [Chat guide](docs/rag.md) · [CLI](docs/cli.md) · [Python SDK](docs/sdk.md)

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/importtrail.svg)](https://pypi.org/project/importtrail/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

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

Use Python 3.12 or newer in a virtual environment.

```bash
python -m pip install importtrail
importtrail-cli serve
```

Open [local Studio](http://127.0.0.1:8000), choose **Local repository**, enter an absolute path and click **Analyze repository**. To use a different port, run `importtrail-cli serve --port 8080`. See the [0.6.2 release notes](docs/releases/0.6.2.md) for the published feature set.

For optional local Python embeddings, install `python -m pip install "importtrail[ml]"`. Keyword search and dependency analysis work without the ML extra. The source checkout also supports Wiki structure without it.

## What can I use it for?

| Task | Where to start |
| --- | --- |
| Review a change | Select a file in the graph. Check direct and indirect dependents, then use those paths to choose tests. |
| Debug circular imports | Toggle **Cycles only** or run `importtrail-cli cycles . --fail-on-cycles` in CI. |
| Understand a feature | Search the [Detailed Wiki](docs/wiki.md) by file or symbol, follow a call or route, and inspect the cited source. |
| Search without sending code to an LLM | Use SQLite FTS5 keyword search or opt into [browser semantic search](docs/ml.md). |
| Find related implementations | Compare **Similar code** pairs or explore TF-IDF **Clusters** in **ML insights**. |
| Ask how code works | Use [AI chat](docs/rag.md) in English or Hinglish. Review the selected excerpts before authorizing a remote request. |

## Explore Studio

### Change impact

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. In the [v0.6.2 frontend](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2/frontend), changing `src/api/client.ts` could affect **18 files**. **7** import it directly and **11** depend on it indirectly.*

### Dependency graph & GitHub snapshots

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](docs/images/studio-graph-light.png)

Enter a public GitHub URL and optional branch or commit. Snapshots and source links stay pinned to the exact commit SHA analyzed.

![The public js-types demo showing test.js importing index.js and the ava package](docs/images/landing-github-demo.png)

### Repository wiki

**Quick Wiki** opens by default when the Wiki is enabled. **Detailed Wiki** groups files by feature, with a searchable sidebar, section links, source tables and expandable diagrams. On mobile, use **Features** and **Sections**. Press Escape to close a full-screen diagram before leaving Reader mode.

**Cached** means the server reused the structure. An indicator such as `0/17 AI` means none of the 17 optional AI sections are loaded. Use **Refresh structure** to recompute the map. [See what gets saved and when generation costs apply](docs/wiki.md#what-gets-saved).

### Keyword search and AI chat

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

For a model-free search example, follow the [CLI walkthrough](docs/cli.md#lexical-graphrag-no-pytorch-or-ml-extras-required). `cycles --fail-on-cycles` exits with code `3` when cycles exist. Exports protect existing files by default.

## Architecture

```mermaid
flowchart TD
    A["Local JS/TS folder or public GitHub snapshot"] --> B["Scanner and Tree-sitter parser"]
    B --> C["Dependency graph"]
    B --> D["SQLite keyword and call index"]
    C --> E["Cycles and change impact"]
    D --> F["Wiki structure and diagrams"]
    D --> G["Chat evidence preview"]
    F <--> H["Wiki cache in SQLite or PostgreSQL"]
    F --> I["Optional generation after consent"]
    G --> I
```

## Run from source or Docker

### Source checkout

Use Python 3.12+ and Node.js 22+. Start from the repository root. If needed, first run `git clone https://github.com/tarungupta6002-ctrl/ImportTrail.git` and `cd ImportTrail`.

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

**Terminal 2 · from the same repository root**

```bash
cd frontend
npm ci
npm run dev
```

Open [Vite Studio](http://127.0.0.1:5173). Vite forwards `/api` to `127.0.0.1:8000`. Check [Wiki configuration](http://127.0.0.1:8000/api/wiki/config) for `enabled` and `detailed_enabled`. Both can be true even if no AI model is configured.

Set feature flags in the backend process environment before indexing. The built-in [local .env loader](docs/provider-env.md) reads provider keys only. To run with the defaults, omit the three flags in a fresh terminal.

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
| Ollama local AI chat | Yes (when running locally) | Unavailable |
| Hosted AI chat (Gemini/Groq/OpenAI/OpenRouter) | Optional (with consent) | When server allowlist configured (with consent) |
| Quick Wiki (Beta) | Optional | Optional |
| Detailed Wiki (Beta) | Requires both Wiki flags | Requires both Wiki flags |
| Wiki persistence | SQLite by default | SQLite on durable storage or PostgreSQL |
| Wiki AI explanations | Optional server-side Gemini configuration | Optional server-side Gemini configuration |
| Experimental Retrieval (Beta) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) | Opt-in (`IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`) |
| Session cookie `Secure` flag | Off (loopback HTTP) | On (HTTPS) |

### Optional Beta / Experimental flags (all off by default)

| Variable | Default | Purpose |
| --- | :---: | --- |
| `IMPORTTRAIL_WIKI=1` | Off | Show Repository wiki with Quick Wiki as the default. |
| `IMPORTTRAIL_WIKI_DETAILED=1` | Off | Add Detailed Wiki when the Wiki is enabled. |
| `IMPORTTRAIL_WIKI_DETAILED_HINTS=1` | Off | Let chat consult existing Detailed Wiki structure without building a Wiki. |
| `IMPORTTRAIL_WIKI_GUIDANCE=1` | Off | Use Quick Wiki matches to reorder chat candidates. |
| `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` | Off | Expand graph retrieval and adapt the evidence budget to the question. |
| `IMPORTTRAIL_CHAT_503_RETRIES=1` | Off | Allow a retry on provider HTTP 503. Retrying may incur charges. |

## Privacy, resource limits & known limitations

- **No code execution:** Static analysis uses Tree-sitter only; imported repository code is never executed.
- **Browser semantic privacy:** The hosted server processes public repositories and sends paginated indexed snippets to your browser. A Web Worker computes embeddings locally without contacting an external embedding provider.
- **Remote AI consent** — Chat previews show redacted evidence. Review the excerpts and the selected provider. A changed request can require a new preview. [Wiki generation](docs/wiki.md#review-before-generation) has a separate consent flow. Generated material for public GitHub commits can be shared with other visitors. Redaction can miss secrets.

- **Resource & API budgets:**
  - GitHub snapshot import: defaults to `600` source files (hard max `1,000`), `12 MB` total (hard max `24 MB`), `256 KB`/file, `64` config files, and `2,000` asset metadata entries.
  - Hosted analysis: defaults to `1,000` files / `32 MB`.
  - ML / Lexical / RAG: defaults to `600` files (max `1,000`), `12 MB` total (max `24 MB`), `256 KB`/file, `5,000` chunks (max `8,000`), `2,000` chunks for similarity/clustering (max `3,000`), and `2,000` chunks per page for browser export.
  - Hosted AI chat: `20` req/IP/day, `200` req/global/day, `4` concurrent, `45s` timeout, `1,000` char question, `8,000` char context (`32,000` with experimental retrieval).
  - Repository Wiki (Beta): `6` RPM default (`12` hard max), `40` req/visitor/day, `250` req/global/day, `2.5M` tokens/day, server-side Gemini key only (visitor keys rejected).
- **Known limitations:**
  - **Check citations.** A valid reference can still omit a branch or misinterpret a function. Check source lines and callers before acting on an answer.
  - **Cache lifetime.** A server can evict expired or oversized entries. Keep the underlying source available for [citation lookup](docs/wiki.md#what-gets-saved).
  - Lexical TF-IDF similarity/clustering measures token overlap, not semantic equivalence (silhouette on `frontend/src` is `0.107`).
  - Browser semantic search requires outbound access to Hugging Face and jsDelivr on first load (falls back to keyword search when offline or blocked).
  - Hosted deployments enforce `IMPORTTRAIL_WORKERS=1` for in-memory sessions, snapshot holds, quotas, and rate limiting.
  - Dynamic/computed imports can leave gaps in file-level impact reports; always review diagnostics.
  - Prompt-injection defenses (framing, sanitization, citation verification, secret redaction) are defense-in-depth, not a guarantee.

## Retrieval benchmark

See the [current retrieval evaluation](docs/retrieval-evaluation.md) for the 80-question comparison on four repositories, including English and Hinglish queries, negative cases and multi-file limitations.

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
| [Retrieval evaluation](docs/retrieval-evaluation.md) | What the retrieval comparisons measured |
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
