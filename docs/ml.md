# Optional ML code intelligence

## Hosted ML Insights (Batch 2C)

When server-side Python ML dependencies are absent (such as on Render's 512 MB hosted tier), **ML insights** keeps every tab independently usable:

- **Similar code (Lexical TF-IDF)** — `POST /api/ml/lexical/similar` runs pure-stdlib sparse TF-IDF cosine similarity with camelCase and `snake_case` tokenization over the separate FTS5 keyword index. Self-matches and overlapping spans in the same file are excluded. Results are clearly labeled as lexical similarity (not semantic equivalence).
- **Clusters (Lexical TF-IDF)** — `POST /api/ml/lexical/clusters` uses deterministic farthest-first spherical K-means over sparse TF-IDF vectors, producing labeled groups (top centroid terms), representative snippets, and cosine silhouette scores when `2 <= k < chunks`.
- **Browser-local semantic search (Transformers.js)** — Uses `@huggingface/transformers` (`4.3.2`, Apache-2.0) inside a lazy ES Web Worker with `Xenova/all-MiniLM-L6-v2` (Apache-2.0, `q8` quantized ONNX). Nothing downloads until the user explicitly clicks **Download & load model**, and source code + embeddings remain strictly in browser memory (never sent to any external embedding provider). The ONNX WebAssembly runtime loads from the pinned jsDelivr CDN URL (not bundled in the Python wheel, keeping the package under ~500 KB). Measured first-time download: **`~27.9 MB`** (`22.6 MB` model/tokenizer from Hugging Face + `5.3 MB` ONNX WASM runtime from jsDelivr). Use **Unload model** to free browser memory; if unsupported or offline, use **Keyword search (FTS5 · BM25)** as an honest fallback.
- **Anomalies** — Syntax-based metrics always run without any model or index.

Hosted limits: `MAX_FILES=300`, `MAX_BYTES=8 MB`, `256 KB`/file, `MAX_CHUNKS=1200`, `MAX_PAIR_CHUNKS=300`, `MAX_CLUSTER_CHUNKS=300`, and bounded browser chunk payload (`<= 300` chunks, `<= 400,000` chars). All `/api/ml/lexical/*` endpoints enforce hosted local-path blocking (`HTTP 403`), session isolation, snapshot expiry (`HTTP 404`), and rate limiting. Verified in Docker under a `512 MiB` memory limit without `torch`, `sentence-transformers`, `numpy`, or `scikit-learn`: `56.4 MiB` idle, `66.4 MiB` after indexing 20 files (106 chunks), `69.4 MiB` after similarity, clustering, and bounded chunk export.

Limitations:
- Lexical TF-IDF similarity and clustering capture shared identifiers and tokens, not true semantic equivalence.
- First-time browser semantic search requires network access to Hugging Face and jsDelivr; offline environments or strict outbound firewalls fall back to keyword search.
- Web Worker WASM memory runs in a separate worker isolate (main-thread JS heap grew from `8.4 MB` to `12.8 MB` when embedding 86 chunks, dropping to `9.8 MB` after **Unload model**). Mobile devices with tight memory may experience slower embedding or browser tab eviction.

## Studio ML dashboard (Phase 8, Milestone 3)

Analyze a local or public GitHub repository in Studio, then open **ML insights**.
Choose a model and revision already present in the local cache and select
**Index code**. This uses the existing incremental SQLite index: unchanged
chunks reuse their stored embeddings. Model downloads are disabled in the web
API. A missing ML extra or uncached model produces a visible error; metric-based
anomalies remain available without a model or index.

The four views are semantic search, side-by-side similar-code candidates,
interactive cluster groups, and experimental AST metric findings. Search
encodes only the question and ranks stored vectors. Similarity and clustering
read stored vectors without re-embedding source code. Results include the
model identity, root-relative source paths, one-based line ranges, and links
back to the dependency graph. GitHub source links use the analyzed commit SHA.
ML results never create dependency graph edges.

Web limits: at most 300 source files, 256 KB per source file, 8 MB total source,
1,200 indexed chunks, 300 chunks for pair comparison or clustering, 30 search
hits, 50 similar pairs, and 20 clusters. A second index request for the same
repository and model receives HTTP 409 while one is running. The website uses
the same local/GitHub path authorization as analysis and RAG; hosted mode
rejects arbitrary local paths. Similarity is a ranking signal, not proof of
equivalent behavior. Clusters are groupings, not dependency relationships.

Phase 6 adds local code search, similarity candidates, clustering, and
experimental metric review hints for the scanner's eight JS/TS extensions.
Normal installation remains lightweight. For ML features, install
`.[ml]` (or `.[dev,ml]` when contributing) using Python 3.12.

The default code-search model is
`flax-sentence-embeddings/st-codesearch-distilroberta-base`, pinned to revision
`23d22ea4191fc9d006833d3b62694949f1ffebd1`. It is loaded with
`trust_remote_code=False` and local cache access only. Pass `--model`,
`--revision`, and optionally `--cache-dir` to select a model. Use
`--allow-download` only when you intend to fetch model weights. For stable
results, select a specific model commit as `--revision`.

```powershell
.venv\Scripts\importtrail-cli.exe ml chunks D:\ImportTrail --json
.venv\Scripts\importtrail-cli.exe ml search D:\ImportTrail "resolve local imports" --json
.venv\Scripts\importtrail-cli.exe ml similar D:\ImportTrail --threshold 0.8 --json
.venv\Scripts\importtrail-cli.exe ml cluster D:\ImportTrail --count 3 --json
.venv\Scripts\importtrail-cli.exe ml anomalies D:\ImportTrail --json
```

The SDK exposes the same operations. Providers are injected, which permits
deterministic tests without model downloads:

```python
from importtrail import chunk_repository, semantic_search, MLConfig, SentenceTransformerProvider

chunks = chunk_repository(r"D:\ImportTrail").chunks
provider = SentenceTransformerProvider(MLConfig())
report = semantic_search("resolve local imports", chunks, provider, limit=5)
print(report.to_dict())
```

Chunks carry root-relative files and one-based line ranges. Module chunks cover
the entire nonempty file; declaration chunks may overlap them. A syntax error
produces a diagnostic and valid spans can still be returned. Search results
include read-only import and dependent context when an `AnalysisResult` is
passed. The existing dependency graph is never modified by ML results.

Embedding similarity is a ranking signal, not evidence that two pieces of code
behave the same way. `ml anomalies` uses explicit line, branch, nesting, and
parameter thresholds. Its findings are experimental review hints, not defect
diagnoses. Large files, long code chunks, and models with short token limits
may lose information through truncation; inspect source before acting.

## Evaluation

`evaluation/fixtures.json` contains small labeled JS/TS snippets, text queries,
and one similar-code pair. Run `evaluation/run.py` with the selected model
cached locally, or add `--allow-download` deliberately. It reports Recall@3,
mean reciprocal rank, similarity precision, and similarity recall for a simple
token-overlap baseline and the selected model at the stated threshold. The
fixture is a smoke evaluation, not a representative benchmark. No custom model
is trained in Phase 6.

On the included four-query fixture, the pinned code model reached Recall@3
`1.00` and MRR `0.875`, compared with token overlap at `0.75` and `0.80`.
At cosine threshold `0.5`, the model found the single labeled similar pair
with precision and recall `1.00`; token overlap missed it. These values describe
only this tiny fixture and should not be generalized to other repositories.
