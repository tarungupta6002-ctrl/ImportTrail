# ImportTrail

**Follow the imports. See what a change could affect.**

ImportTrail is an open-source toolkit for JavaScript and TypeScript that combines static analysis with AI-powered code search and chat. Open a local project or a public GitHub repository in Studio to visualize dependencies, spot circular imports, and see which files a change could affect.

Search by keyword or enable **Transformer-based semantic search** in your browser to find code by describing what it does. Compare similar code side by side, explore groups of related code with **K-means clustering**, or use **AI chat** to get answers with citations to the source code.

[Live demo](https://importtrail.onrender.com/) · [Source tag v0.6.2](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2) · [Release notes](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/releases/0.6.2.md) · [Changes since v0.6.1](https://github.com/tarungupta6002-ctrl/ImportTrail/compare/v0.6.1...v0.6.2)

The hosted demo accepts public GitHub repositories. The first request may take longer while the server starts.

The hosted demo and the source checkout can include features added after the 0.6.2 package release, including Detailed Wiki and English and Hinglish chat improvements.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/importtrail.svg)](https://pypi.org/project/importtrail/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. In the [v0.6.2 frontend](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/v0.6.2/frontend), changing `src/api/client.ts` could affect **18 files**. **7** import it directly and **11** depend on it indirectly.*

## Install and open Studio

Use Python 3.12 or later in a virtual environment. The package includes the built React Studio, so no Node.js, npm, or Docker is required.

```bash
python -m pip install importtrail
importtrail-cli serve
```

To upgrade an existing installation, run `python -m pip install --upgrade importtrail`. To install this exact release, run `python -m pip install importtrail==0.6.2`.

Open [Studio](http://127.0.0.1:8000) in your browser (or pass `--port 8080`).

1. Choose **Local repository** and enter a project folder, or choose **GitHub repository** and enter a public URL.
2. Select **Analyze repository** (or import a commit-pinned public GitHub snapshot).
3. Select a source file, then choose **Analyze Impact** in the Inspector. Use **Cycles only** to investigate circular imports.

For optional local Python ML embeddings (`sentence-transformers`, NumPy, scikit-learn):

```bash
python -m pip install "importtrail[ml]"
```

## What's new in 0.6.2

- **Live hosted demo:** [importtrail.onrender.com](https://importtrail.onrender.com/) (512 MB hosted container, zero heavy server ML dependencies).
- **FTS5 / BM25 keyword search:** Index repositories without embeddings or API keys for ranked snippets, line ranges, and commit-pinned GitHub citations.
- **Hosted AI codebase chat:** Grounded answers over lexical evidence with backend-configured provider/model allowlists, outbound token caps, daily quotas, strict citation checks, and per-question consent.
- **Hosted ML insights:** Pure-stdlib sparse TF-IDF **Similar code** and deterministic **Clusters** (module-only files retained), plus offline **Anomalies**.
- **Opt-in browser-local semantic search:** `@huggingface/transformers` (`4.3.2`, Apache-2.0) running pinned `Xenova/all-MiniLM-L6-v2` (`q8-onnx@751bff37182d`, Apache-2.0) in a Web Worker — **`~28 MB`** first-time download (`22.6 MB` model/tokenizer + `5.3 MB` ONNX WASM runtime). The browser computes embeddings without sending snippets to an external embedding provider.
- **Live index sync & workspace persistence:** Indexing or refreshing in **ML insights** or **Codebase search and chat** updates both panels immediately with one shared status fetch; selected file and impact state persist across navigation.

## Explore Studio

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-graph-light.png)

![The public js-types demo showing test.js importing index.js and the ava package](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/landing-github-demo.png)

![FTS5/BM25 keyword search results with line numbers and clickable GitHub source citations in dark mode](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-keyword-search.png)

![Hosted dark-mode TF-IDF similar code comparison showing lexicalAsk and ragAsk side by side](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-ml-hosted-similar.png)

![Hosted sparse TF-IDF clusters showing four balanced labeled groups and representative snippets](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-ml-hosted-clusters.png)

![Browser-local semantic search finding serverHealth for a natural-language query](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.2/docs/images/studio-ml-browser-semantic.png)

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

## Privacy, resource limits & known limitations

The limits below describe the 0.6.2 release. Newer hosted configurations can select more excerpts for multi-file questions. Review the evidence and destination before approving. See the [deployment guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/main/docs/deployment.md) for hosted configuration.

- Static analysis uses Tree-sitter only; imported repository code is never executed.
- The hosted server processes public repositories. Browser semantic search computes embeddings locally from indexed snippets. The first model download requires Hugging Face and jsDelivr. If it fails, use keyword search while connected to Studio.
- Remote AI answers require explicit per-question consent before sending up to 6 retrieved excerpts.
- Hosted budgets: `1,000` files / `32 MB` analysis; `300` files / `256 KB` per source file / `8 MB` total / `1,200` chunks for indexing; `300` chunks / `400,000` chars max browser export.
- Lexical TF-IDF measures token overlap, not semantic equivalence. Hosted deployments enforce `IMPORTTRAIL_WORKERS=1`.

## Documentation & Links

For the newer source features, see the [setup guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/main/README.md#run-from-source-or-docker), [Repository Wiki](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/8ce2e8e00b7845ad8134d014989acf3606fb0d0a/docs/wiki.md) and [English and Hinglish chat](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/8ce2e8e00b7845ad8134d014989acf3606fb0d0a/docs/rag.md).

- [Live Demo](https://importtrail.onrender.com/)
- [Source Repository](https://github.com/tarungupta6002-ctrl/ImportTrail)
- [Release Notes (0.6.2)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/releases/0.6.2.md)
- [Python SDK Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/sdk.md)
- [CLI Reference](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/cli.md)
- [Public GitHub Snapshots](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/github.md)
- [ML Insights (Hosted, Browser & Local)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/ml.md)
- [RAG & Cited Q&A](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/rag.md)
- [LLM Provider Configuration](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/provider-env.md)
- [Docker & Deployment Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/deployment.md)
- [Retrieval Benchmark & Limitations](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/docs/evaluation-milestone7.md)
- [Security Policy](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/SECURITY.md)
- [Contributing Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/CONTRIBUTING.md)

## License

[MIT](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.2/LICENSE) © 2026 ImportTrail contributors.
