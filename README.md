# ImportTrail

Studio can also analyze a **public GitHub repository** at a selected branch or
commit without running repository code. See [GitHub snapshot setup and limits](docs/github.md).
Studio's [ML insights dashboard](docs/ml.md) uses cached embeddings for code
search, similarity candidates, clusters, and measured syntax review hints.

ImportTrail finds JavaScript and TypeScript files, analyzes static dependencies, and reports potential change impact.
The Phase 1 scanner still returns root-relative paths in stable order without reading source contents.

## Requirements

- Python 3.12 or newer

## Development

On Windows, use the existing virtual environment explicitly:

```powershell
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.venv\Scripts\python.exe -m build --no-isolation
```

## Usage

```powershell
.venv\Scripts\python.exe -m importtrail .
.venv\Scripts\python.exe -m importtrail . --exclude "*.test.ts" --exclude generated
```

The CLI prints a JSON array of paths. The Python API is `importtrail.scan_repository(root, exclude=())`.
Supported suffixes are `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.mts`, and `.cts`.
The scan skips `.git`, `.venv`, `node_modules`, `dist`, `build`, `coverage`, `.next`, `.nuxt`, `.pytest_cache`, `__pycache__`, `.mypy_cache`, and `.ruff_cache` directories at any depth. It also skips symlinks. Each `--exclude` glob matches a root-relative path or a final file or directory name. Patterns are case-sensitive. An invalid root produces exit code 2 from the CLI.

## Dependency analysis

```powershell
.venv\Scripts\python.exe -m importtrail.analysis_cli .
.venv\Scripts\importtrail-analyze.exe . --exclude "*.test.ts"
```

`importtrail.analyze_repository(root, exclude=())` returns an `AnalysisResult` with typed `files`, `dependencies`, `diagnostics`, and a NetworkX `DiGraph`. `to_dict()` produces JSON-safe data. The new CLI prints that data as JSON. The original `importtrail` command and `scan_repository` API retain their Phase 1 behavior.

The analyzer uses Tree-sitter to identify static ES imports, re-exports, direct `require("...")` calls, and export declarations. Each occurrence keeps its root-relative source path, one-based line number, and original string specifier. It uses the JavaScript grammar for `.js`, `.jsx`, `.mjs`, and `.cjs`; TypeScript for `.ts`, `.mts`, and `.cts`; and TSX for `.tsx`.

Relative imports with a supported explicit extension require an exact scanned file. Extensionless imports consider every supported suffix at the named path and every `index` file under the named directory. One match resolves locally; zero matches are unresolved; multiple matches are ambiguous. An explicit `.js` import does not silently map to `.ts`. Bare imports are recorded as external packages, including scoped package roots. Non-relative aliases, absolute paths, dynamic targets, and escaped specifiers are not guessed. Syntax and resolution problems appear in `diagnostics`.

Graph edges point from the importing file to the resolved local file or a `package:NAME` external node. Unresolved and ambiguous occurrences have no edge. Repeated imports retain separate dependency records and graph edge occurrences.

Existing local non-code imports with supported suffixes (`.css`, `.scss`, `.sass`, `.less`, `.json`, `.svg`, `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.avif`, `.ico`, `.woff`, `.woff2`, `.ttf`, `.otf`, `.wasm`, and `.txt`) are recorded with `asset` resolution and their verified root-relative target path. Bundler query or fragment suffixes are preserved in the original specifier. Assets do not create source-code graph edges. Missing or unsupported files remain unresolved.

## Interactive graph (Phase 3)

Install the local backend and frontend dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
cd frontend
npm ci
```

Start the backend and frontend in separate terminals from the repository root:

```powershell
.venv\Scripts\python.exe -m importtrail.api.serve
```

```powershell
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Enter an absolute path to a local repository. The development backend binds to `127.0.0.1:8000`; Vite also binds to `127.0.0.1` and proxies `/api` requests to it. The page displays actual source files, external packages, resolved edges, diagnostics, and local-file cycles. Select a node to see its import and export details. The first 100 detected cycles are shown, with a notice if more exist.

The landing page introduces the product and can preview a repository using the live local analyzer. Open **Studio** for the full graph, impact, diagnostics, and cited codebase chat. Graph search, package and cycle filters, zoom, and Fit View operate on the current analysis response. The theme button switches between dark and light and remembers the choice in this browser. Documentation and ML insights describe existing SDK and CLI capabilities; the ML page does not expose an unfinished web analysis workflow. Retrieval figures on the landing page come from [the labeled Phase 7 fixture evaluation](docs/evaluation-milestone7.md) and include its limitations.

The API accepts `POST /api/analyze` with JSON such as `{"path":"D:\\Projects\\sample","exclude":["*.test.ts"]}`. The path must be an absolute local directory. Its response contains the core `files`, `dependencies`, and `diagnostics`, plus graph `nodes`, `edges`, `cycles`, and `cycles_truncated`. Unresolved and ambiguous imports are shown as diagnostics and do not create graph edges.

Run all checks with:

```powershell
.venv\Scripts\python.exe -m pytest --basetemp=.pytest_cache/tmp
.venv\Scripts\python.exe -m build --no-isolation
cd frontend
npm test
npm run typecheck
npm run build
```

## Change impact (Phase 4)

Select a source-file node in the graph and click **Analyze Impact**. ImportTrail lists files that directly import it and files reached through other importers. Each displayed chain starts at the changed file and ends at an affected file. Counts are for unique source files. Circular imports terminate safely and never count the changed file as its own dependent.

The result is **potential static impact**, not a guarantee that runtime behavior changes. External packages, assets, unresolved imports, and ambiguous imports do not create local-file impact relationships.

The Python API is `importtrail.analyze_impact(root, changed_file, exclude=())`, where `changed_file` is a canonical root-relative POSIX source path such as `frontend/src/api/types.ts`. It returns a typed `ImpactReport` with `direct_dependents`, `indirect_dependents`, `affected_files`, counts, and `to_dict()` for JSON serialization. Paths outside the repository or absent from the scan are rejected.

The website calls `POST /api/impact` with JSON such as `{"path":"D:\\ImportTrail","file":"frontend/src/api/types.ts"}`. Invalid paths return a client error; a file missing from the source inventory returns HTTP 404. The backend re-analyzes the repository when impact is requested so the report reflects current files.

## Python SDK and CLI (Phase 5)

The public `importtrail` package exposes `scan_repository`, `analyze_repository`,
`find_cycles`, `analyze_impact`, `graph_to_dict`, and `export_graph`. Reports
provide typed, JSON-safe `to_dict()` methods. Graph exports contain only
relationships found by the core analyzer.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\importtrail-cli.exe --help
.venv\Scripts\importtrail-cli.exe scan . --json
.venv\Scripts\importtrail-cli.exe analyze .
.venv\Scripts\importtrail-cli.exe cycles . --fail-on-cycles
.venv\Scripts\importtrail-cli.exe impact . frontend/src/main.tsx --json
.venv\Scripts\importtrail-cli.exe export . --format graphml --output graph.graphml
.venv\Scripts\importtrail-cli.exe serve
```

Report commands default to readable tables; `--json` prints plain JSON.
`export` supports JSON and GraphML and protects existing files unless `--force`
is given. Invalid input exits with code 2, filesystem errors with code 1, and
`cycles --fail-on-cycles` with code 3 when a cycle is found. The old
`importtrail`, `importtrail-analyze`, and `importtrail-serve` commands retain
their previous behavior. See [SDK examples](docs/sdk.md) and
[CLI reference](docs/cli.md).

## Optional code intelligence (Phase 6)

Install the optional ML extra when you want embedding search, similarity, or
clustering:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
.venv\Scripts\importtrail-cli.exe ml chunks . --json
.venv\Scripts\importtrail-cli.exe ml search . "find dependency resolution" --json
.venv\Scripts\importtrail-cli.exe ml similar . --threshold 0.8 --json
.venv\Scripts\importtrail-cli.exe ml cluster . --count 3 --json
.venv\Scripts\importtrail-cli.exe ml anomalies . --json
```

Model commands use local cache only by default. An explicit `--allow-download`
permits downloading the selected `--model` and `--revision`. The model and
revision are recorded in every model report. Similarity suggests candidates
for review; it does not prove functional equivalence. ML results remain separate
from dependency edges. See [ML usage and evaluation](docs/ml.md).

## Local RAG indexing, retrieval, and answers (Phase 7, Milestones 1–5)

`importtrail.rag` provides a transactional SQLite store and incremental
repository indexing. It uses the existing JavaScript/TypeScript scanner and
Tree-sitter chunker. Files are compared by SHA-256 content hash; unchanged
chunks keep their embeddings. Adding or deleting a file re-resolves cached
imports against the new inventory. Parser, chunking, or model version changes
invalidate derived records. SQLite FTS5 stores chunk text for future retrieval.

Pass an embedding provider explicitly; indexing does not create or download a
model. For example, use `SentenceTransformerProvider(MLConfig(...))` with a
model already in the local cache. `index_repository(root, provider)` stores its
database under the local user cache, isolated by repository and exclusions.
Set `database_path` to choose another local location. The returned `IndexReport`
has file and embedding counts, import resolution counts, and elapsed time.

Milestone 3 adds FTS5 lexical search, cosine search over stored embeddings,
and reciprocal rank fusion. Hits include actual source text, root-relative
paths, line ranges, component scores, and ranks. Missing or changed source
files are reported as stale and excluded from results. See the
[RAG indexing and retrieval guide](docs/rag.md) for API use and evaluation.

Milestone 4 adds bounded graph context around hybrid hits. It traverses
resolved local dependencies and dependents from the existing NetworkX graph,
preserving source import lines and paths. Milestone 5 adds opt-in codebase
question answering with Ollama, Gemini, OpenAI, Groq, or OpenRouter. Remote
source transfer requires `consent_remote_source=True`. Answers include verified
file and line citations or report insufficient evidence. See the
[RAG guide](docs/rag.md) for provider setup and examples.

Milestone 6 exposes the same index, search, and answer flows through the public
Python SDK, `importtrail-cli rag`, the local FastAPI backend, and a codebase
chat panel beside the dependency graph. The panel displays index state,
provider configuration presence, source citations, and graph evidence.
Remote source sharing requires an explicit checkbox for each provider choice.
No API keys are returned to the browser. See [CLI reference](docs/cli.md) and
[RAG guide](docs/rag.md).

Milestone 7 records a reproducible offline retrieval comparison with the
cached real embedding model. See the [measured results and limitations](docs/evaluation-milestone7.md).

For local Gemini and Groq keys, use the ignored `.env` file with
`GEMINI_API_KEY` and `GROQ_API_KEY`. See the [provider setup and live test procedure](docs/provider-env.md).
