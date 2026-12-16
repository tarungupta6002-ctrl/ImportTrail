# Optional ML code intelligence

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
