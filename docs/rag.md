# Local indexing and hybrid retrieval

Phase 7 Milestones 1–4 provide a local SQLite index and retrieval API in
`importtrail.rag`. No LLM is involved. Retrieval does not add dependency-graph
edges or claim that a search hit answers a question.

```python
from pathlib import Path

from importtrail.ml import MLConfig, SentenceTransformerProvider
from importtrail.rag import index_repository, open_repository_index, retrieve

root = Path(r"D:\ImportTrail").resolve()
provider = SentenceTransformerProvider(MLConfig(allow_download=False))
report = index_repository(root, provider)
with open_repository_index(root, provider) as index:
    results = retrieve(index, "resolve relative imports", provider=provider,
                       mode="hybrid", limit=5)
    print(results.to_dict())
```

The example requires the selected model to be installed in the local cache.
`index_repository` hashes scanned JS/TS files, parses changed files, and embeds
only their new chunks. `retrieve` embeds the query only. Pass `database_path`
to both indexing and `open_repository_index` to use a specific local database. Callers
can supply any compatible `EmbeddingProvider`, including an offline one.

`retrieve` accepts `mode="lexical"`, `"semantic"`, or `"hybrid"`.
Lexical mode needs no provider. FTS5 terms are derived from literal query
words, so user text is never passed through as FTS query syntax. Semantic mode
compares the query vector with persisted chunk vectors using cosine similarity.
Hybrid mode merges the full lexical and semantic rankings with reciprocal rank
fusion: each component contributes `1 / (rrf_k + rank)`, with `rrf_k=60` by
default. The final order is by descending fused score, then chunk ID.
`limit` and `rrf_k` must be positive. Component scores and ranks remain in each
hit, along with the chunk's path, start/end lines, and text.

Retrieval excludes files whose current SHA-256 hash differs from the stored
hash, plus missing files and paths that no longer resolve to the indexed file.
The report lists them in `stale_files`. A parser, chunking, or model identity
mismatch returns an empty report with `configuration_stale=true`; run
`index_repository` again to rebuild. Missing vectors are counted in
`missing_embeddings` and do not prevent lexical hits. An empty index returns
an empty hit list without model inference. Retrieval copies chunks and vectors
from a short SQLite snapshot, then runs query inference after releasing it.
For semantic and hybrid search, file hashes are checked again after inference;
files changed during inference are also excluded and reported as stale.

The labeled JS/TS fixture in `evaluation/hybrid_fixture.json` has three files
and three query-to-file labels. `tests/test_rag_retrieval.py` indexes the files
with a deterministic offline embedding stub and uses `evaluate_hybrid` to
measure Recall@1 and mean reciprocal rank (MRR) from full rankings. For this
small controlled fixture, lexical Recall@1 and MRR are 1/3; semantic and
hybrid Recall@1 and MRR are 1.0. These numbers validate the retrieval and
evaluation code, not the quality of a real pretrained model. A useful model
evaluation needs a larger, representative labeled dataset.
If another indexing pass commits during `evaluate_hybrid`, evaluation raises an
error instead of mixing rankings from different corpus versions. Retry after
indexing finishes.

## Graph context (Milestone 4)

```python
from importtrail.rag import retrieve_graph

with open_repository_index(root, provider) as index:
    report = retrieve_graph(index, "where is a request validated?", provider,
                            direction="both", max_hops=2, seed_limit=5,
                            context_limit=20, file_limit=50, limit=10)
    print(report.to_dict())
```

Graph retrieval starts with real hybrid hits, analyzes the repository using
the existing NetworkX dependency graph, and walks only resolved local file
edges. An edge points from the importer to its dependency. `dependencies`
follows that direction, `dependents` follows it backward, and `both` allows
either direction at each hop. Cycles are visited once per seed. `max_hops`
bounds path length; `file_limit` bounds related files visited per seed;
`context_limit` bounds graph chunks returned; `seed_limit` bounds starting
hybrid chunks; `limit` bounds the final result list.

Every hit contains source text, path, line range, a ranking score, its seed,
and a retrieval reason. Graph hits also contain the traversed file path and
one actual import occurrence for each hop, including the importer's path,
dependency path, line, and original specifier. Graph chunks use their seed's
hybrid score divided by `hop_count + 1`; ties use stable chunk IDs. The
dependency graph is read, never altered. External packages, unresolved
imports, and files whose indexed hashes no longer match disk are excluded.

`evaluation/graph_fixture.json` contains labeled JS/TS files with a cycle,
local imports, an external package, and an unresolved import. Its two queries
compare plain hybrid retrieval with hybrid plus graph context using
`evaluate_graph_retrieval` with `k=2`, `seed_limit=1`, and `max_hops=2`.
With the deterministic offline fixture provider,
hybrid Recall@2 is 0 and MRR is 4/15; graph-assisted Recall@2 is 1 and MRR is
1/2. These small fixture numbers verify the comparison and path expansion;
they do not establish real-world retrieval quality. An index change during
evaluation raises an error so metrics from different corpus versions are not
combined.
