# Optional ML code intelligence

## Hosted ML Insights (Batch 2C)

When server-side Python ML dependencies are absent (such as on Render's 512 MB hosted tier), **ML insights** keeps every tab independently usable:

- **Similar code (Lexical TF-IDF)** — `POST /api/ml/lexical/similar` runs pure-stdlib sparse TF-IDF cosine similarity with camelCase and `snake_case` tokenization over the separate FTS5 keyword index. Self-matches and overlapping spans in the same file are excluded. Results are clearly labeled as lexical similarity (not semantic equivalence).
- **Clusters (Lexical TF-IDF)** — `POST /api/ml/lexical/clusters` uses deterministic farthest-first spherical K-means over sparse TF-IDF vectors, producing labeled groups (top centroid terms), representative snippets, and cosine silhouette scores when `2 <= k < chunks`.
- **Browser-local semantic search (Transformers.js)** — Uses `@huggingface/transformers` (`4.3.2`, Apache-2.0) inside a lazy ES Web Worker with `Xenova/all-MiniLM-L6-v2` (Apache-2.0, `q8` quantized ONNX). Nothing downloads until the user explicitly clicks **Download & load model**, and source code stays in browser memory; vector persistence is optional, off by default, and clearable (nothing is sent to an external embedding provider). The ONNX WebAssembly runtime loads from the pinned jsDelivr CDN URL (not bundled in the Python wheel, keeping the package under ~500 KB). Measured first-time download: **`~27.9 MB`** (`22.6 MB` model/tokenizer from Hugging Face + `5.3 MB` ONNX WASM runtime from jsDelivr). Use **Unload model** to free browser memory; if unsupported or offline, use **Keyword search (FTS5 · BM25)** as an honest fallback.
- **Anomalies** — Syntax-based metrics always run without any model or index.

Hosted limits: `MAX_FILES=600`, `MAX_BYTES=12 MB`, `256 KB`/file, `MAX_CHUNKS=5,000`, `MAX_PAIR_CHUNKS=2,000`, `MAX_CLUSTER_CHUNKS=2,000`, and bounded browser chunk payload (`<= 2,000` chunks, `<= 3.0 MB` total chars, directory-stratified). All `/api/ml/lexical/*` endpoints enforce hosted local-path blocking (`HTTP 403`), session isolation, snapshot expiry (`HTTP 404`), and rate limiting. Verified in Docker under a `512 MiB` memory limit without `torch`, `sentence-transformers`, `numpy`, or `scikit-learn`.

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


## Phase 2.2 browser indexing

The default backend remains the pinned q8 MiniLM model on WASM. Cross-origin isolation allows four WASM threads where supported, with single-thread fallback on other browsers. WebGPU fp16 is an explicit experimental choice with WASM fallback. The same model input, historical character-length batch ordering, pooling, and normalization preserve the original retrieval ranking; backend numerical differences remain possible.

Unchanged model inputs reuse vectors in memory when refreshing a keyword index or browser embeddings. New/changed inputs are embedded, deleted inputs are removed, and chunk metadata is refreshed even when the model input is unchanged. A source change beyond the existing 900-character input boundary does not require re-embedding. Repository changes and unload release the worker. The server's chunk selection and resource budgets remain unchanged, including the Render 512 MB architecture.

**Save embeddings on this device** is opt-in. IndexedDB stores one bounded snapshot (at most 4,096 vectors, approximately 6 MiB plus hash keys) containing model/root/input digests and vectors, without source text or paths. Storage denial, quota errors, and corrupt vectors fall back to recomputation. Turning the option off stops cache reads/writes but does not erase previously saved vectors. **Clear saved embeddings** clears the vector snapshot and in-memory results. Downloaded model assets remain subject to the browser's site-data controls.

Progress counts completed and reused chunks and shows `Estimating…` until enough batches finish (at least 12 newly embedded chunks and 2.5 seconds of inference), then computes remaining time from measured linear chunk throughput. ETA can shift as batch lengths and device load change. Keyword search remains independent while embeddings run. Cancel terminates the worker immediately, including an in-flight WASM call, and clearing saved embeddings unloads any temporary worker created solely for cleanup. Mobile browsers without WebGPU use WASM.

**Single-thread vs. multi-thread WASM:** Cross-origin isolation (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`) enables up to 4 WASM threads in Chromium/Firefox. Browsers without `COEP: credentialless` support (such as Safari) or deployments that strip those headers fall back cleanly to single-thread WASM (`numThreads = 1`). On the 1,679-chunk Vyntra benchmark, 4-thread WASM indexed in `~104–122 s`, while single-thread WASM took `~420 s`. Most of the Phase 2.2 `~3.4–4.1×` speedup comes from enabling multi-thread WASM via isolation headers; unchanged reindexing drops to under 1 second via in-memory/optional IndexedDB vector reuse.

The reproducible 94-query results and limitations are in `evaluation/phase22/README.md`. On the measured Windows Chromium machine (`isolated=true`, 4 WASM threads), Vyntra's 1,679 chunks took `103.61–122.18 s` for initial indexing, `~1.06–1.19 s` for cached-asset model loading, and `0.26–0.73 s` for an unchanged repeat index. Production `limit=20` accuracy: Top-1 `69/75` (92.0%), Top-3 `74/75` (98.7%), MRR `0.9461`, Best Match precision `55/55` (100.0%), and `0/19` unrelated false Best Matches. WebGPU fp16 was less accurate (`67/75`) and slower on the tested Intel adapter (`182.91 s`); fp32 was too slow to finish a full-corpus run. Physical mobile peak memory and first network download time vary by connection; a fresh Chrome profile loaded and warmed the model in `14.66 s`.
