# ImportTrail

**Follow the imports. See what a change could affect.**

ImportTrail is an open-source tool that maps dependencies in JavaScript and TypeScript projects. Open a local project or a public GitHub repository in Studio, select a file, and follow its imports in an interactive graph. You can trace a change back to the components and tests that depend on that file, even through several layers of imports.

ImportTrail analyzes local code on your machine without running it. Check for circular imports from the command line or build reports with the Python SDK. Optional search and chat tools help you find related implementations and check answers against specific files and lines.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-265fbb.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-087f76.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/LICENSE)
[![CI](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml/badge.svg)](https://github.com/tarungupta6002-ctrl/ImportTrail/actions/workflows/ci.yml)

![Studio highlights the files that depend on src/api/client.ts and shows its imports and exports in the Inspector](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-impact-dark.png)

*The screenshot shows an earlier revision. At [commit a52d7df](https://github.com/tarungupta6002-ctrl/ImportTrail/tree/a52d7df4e39bd1bfd3a4816254dd2263a55f1f3a/frontend), Studio flags **17 files** for review when you select `src/api/client.ts` in ImportTrail’s frontend. **7** import it directly and **10** depend on it indirectly. Follow the highlighted paths to decide which tests to run.*

## What should you review before a change?

Suppose you change `serverHealth` in `src/api/client.ts`. In the example above, `RootApp.tsx` imports the function directly and `App.tsx` re-exports `RootApp.tsx`. ImportTrail shows both paths so you can decide where to start reviewing and testing.

Impact analysis works at the file level. A file can appear because it imports a different function from the same module. Dynamic or unresolved imports can also leave gaps in the graph. Check the diagnostics before relying on the result.

## Install and open Studio

Use Python 3.12 or later in a virtual environment. The package includes the built React interface, so you can run Studio without Node.js, npm, or Docker.

```bash
python -m pip install importtrail
importtrail-cli serve
```

Open [Studio](http://127.0.0.1:8000) in your browser. To try a different port, run `importtrail-cli serve --port 8080`.

1. Choose **Local repository** and enter a project folder, or choose **GitHub repository** and enter a public repository URL.
2. Select **Analyze repository** for a local project. For GitHub, import a snapshot of a branch or commit.
3. Select a source file in the graph, then choose **Analyze Impact** in the Inspector. Use **Cycles only** to investigate circular imports.

## Explore the dependency graph

### Find your way around a new project

Search for a filename, then follow its connections to local files and external packages. The badges distinguish TypeScript, JavaScript, JSX, TSX, and packages. Hide packages to focus on your own code, or filter for cycles when investigating a circular import.

![Light theme with the source tree, file type badges, package nodes and connections between frontend modules](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-graph-light.png)

### Review a public GitHub snapshot

Enter a public GitHub URL and choose a branch or commit. ImportTrail pins the snapshot and its source links to a specific commit, so you can return to the exact code you reviewed. The landing page demo uses [sindresorhus/js-types](https://github.com/sindresorhus/js-types).

![The public js-types demo showing test.js importing index.js and the ava package](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/landing-github-demo.png)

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

Tree-sitter parses imports, re-exports, and direct `require("./utils")` calls. ImportTrail follows the resulting graph backwards to find dependents. For code search, an optional SQLite index stores source excerpts and model embeddings. See the [retrieval benchmarks](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/evaluation-milestone7.md) for measured results and limitations.

## Search the codebase and ask questions

Consider a question about a sample TypeScript shop. **Where does checkout validate the token?** The handler passes the request to a checkout service, which imports helpers from `src/auth/token.ts`. Following imports helps you find the authentication code even when the handler contains very little detail.

- **Search** combines keyword matches and code embeddings. It can return source excerpts without calling a language model.
- **GraphRAG** follows resolved local imports from the search results to bring in related files, such as the checkout service and token helpers.
- **Ask** uses retrieval-augmented generation (RAG). A configured language model receives selected excerpts and answers with file and line references. ImportTrail checks the citation IDs against those excerpts. Review the cited code to confirm the answer.

![Search results linking the request handler, token helpers, checkout service and subtotal calculation](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-chat.png)

*This example shows retrieved evidence from five sample TypeScript files. No AI answer was generated.*

### Privacy and model setup

Install the optional ML dependencies described below, choose a cached embedding model, then select **Index repository** in **AI chat** before searching. For generated answers, configure a local provider such as Ollama or opt in to a remote provider. Sending source excerpts to a remote provider requires consent for each question. Review the [retrieval guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/rag.md) and [provider settings](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/provider-env.md) before sharing code.

## Find related code

Core analysis, impact tracing, cycle detection, and syntax metrics work without a model. For semantic search, similarity comparisons, and clustering, install the optional ML dependencies.

```bash
python -m pip install "importtrail[ml]"
```

In **ML insights**, choose a model and revision already in your local cache, then select **Index code**. Studio does not download model weights. See the [ML guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/ml.md) for setup.

### Compare similar implementations

In a sample shop, `calculateInvoiceTotal` and `calculateSubtotal` both multiply item quantities by unit prices. Their similarity score of `0.887` makes them worth comparing. Check edge cases before merging them. Clustering can also group related code for a broader review.

![Side-by-side TypeScript implementations of calculateInvoiceTotal and calculateSubtotal with a cosine score of 0.887](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-ml-similar.png)

### Spot unusually large or complex code

The **Anomalies** tab flags code that crosses thresholds for metrics such as line count and branch count. Use these hints to prioritize a review. A long function can still be correct.

![Offline syntax metrics listing branch and line counts with links to source locations](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-ml-anomalies.png)

### Search by intent

Try `calculate order subtotal with discount` when you do not know the function name. The sample shop returns ranked snippets with paths and line numbers. The first result calculates a total, so inspect the discount helpers too.

![Ranked matches for a subtotal and discount query in a five-file TypeScript shop](https://raw.githubusercontent.com/tarungupta6002-ctrl/ImportTrail/v0.6.1/docs/images/studio-ml-search.png)

## Documentation & Links

- [Source Repository](https://github.com/tarungupta6002-ctrl/ImportTrail)
- [Python SDK Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/sdk.md)
- [CLI Reference](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/cli.md)
- [Public GitHub Snapshots](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/github.md)
- [Optional ML Insights](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/ml.md)
- [RAG & Cited Q&A](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/rag.md)
- [LLM Provider Configuration](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/provider-env.md)
- [Docker & Deployment Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/deployment.md)
- [Retrieval Benchmark & Limitations](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/evaluation-milestone7.md)
- [Release Notes (0.6.1)](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/docs/releases/0.6.1.md)
- [Security Policy](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/SECURITY.md)
- [Contributing Guide](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/CONTRIBUTING.md)

## License

[MIT](https://github.com/tarungupta6002-ctrl/ImportTrail/blob/v0.6.1/LICENSE) © 2026 ImportTrail contributors.
