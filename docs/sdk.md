# Python SDK

ImportTrail runs locally with Python 3.12 or newer. Public APIs are exported
from `importtrail`; report paths are relative to the requested root.

```python
from pathlib import Path
from importtrail import analyze_repository, analyze_impact, find_cycles, graph_to_dict

root = Path(r"D:\ImportTrail")
analysis = analyze_repository(root)
print(analysis.to_dict()["dependencies"])
print(graph_to_dict(analysis)["edges"])
print(find_cycles(analysis, limit=100).to_dict())

impact = analyze_impact(root, "frontend/src/main.tsx")
print(impact.to_dict())
```

`scan_repository(root, exclude=())` returns stable root-relative `Path`
objects. `analyze_repository(root, exclude=())` returns typed file, dependency,
and diagnostic records plus a NetworkX directed graph. Its edges point from
the importer to a resolved local source file or external package. Unresolved
and ambiguous imports create diagnostics, not edges. `find_cycles` reports
local-file cycles and a truncation flag. `analyze_impact` traverses reverse
local dependencies and reports potential static impact and dependency chains.

```python
from importtrail import analyze_repository, export_graph

result = analyze_repository(root)
export_graph(result, "graph.json", "json")
export_graph(result, "graph.graphml", "graphml", overwrite=True)
```

JSON export contains sorted nodes and edges with import occurrences. GraphML
preserves direction and stores occurrences in an `occurrences_json` edge
attribute. Existing outputs are protected unless `overwrite=True`.

## Lexical GraphRAG SDK (no ML extras required)

You can index, search with bounded GraphRAG traversal, preview exact redacted
evidence, and ask cited questions without installing PyTorch or
`sentence-transformers`:

```python
from pathlib import Path
from importtrail import (
    answer_codebase_lexical,
    index_codebase_lexical,
    lexical_index_status,
    preview_codebase_lexical,
    search_codebase_lexical,
)
from importtrail.rag import GeminiProvider

root = Path(r"D:\ImportTrail")
index_codebase_lexical(root)
assert lexical_index_status(root)["indexed"]

# Bounded GraphRAG search over SQLite FTS5 + call/dependency edges
hits = search_codebase_lexical(
    root,
    "finalizeOrder",
    graph=True,
    direction="dependencies",  # "dependencies" | "dependents" | "both"
    max_hops=2,                # 1..4
    limit=8,
)
print(hits.to_dict())

# Read-only preview (zero LLM calls): inspect exact redacted excerpts & digests
preview = preview_codebase_lexical(
    root,
    "How does finalizeOrder work?",
    retrieval="lexical_graph",
    direction="dependencies",
    max_hops=2,
    provider="gemini",
    model="gemini-2.0-flash",
)
print(preview.to_dict())

# Opt-in remote generation locked to the exact previewed digests
llm = GeminiProvider(model="gemini-2.0-flash")
report = answer_codebase_lexical(
    root,
    "How does finalizeOrder work?",
    llm,
    retrieval="lexical_graph",
    direction="dependencies",
    max_hops=2,
    consent_remote_source=True,
    expected_snapshot_id=preview.snapshot_id,
    expected_evidence_digest=preview.evidence_digest,
    expected_consent_digest=preview.consent_digest,
)
print(report.to_dict())
```

Pass `database_path` to isolate an index per test or job. Both
`preview_codebase_lexical` and `answer_codebase_lexical` default to
`retrieval="lexical_graph"` (pass `retrieval="lexical"` explicitly on both for
flat lexical retrieval). Any mismatch between the live index, evidence, history,
provider/model, or supplied `expected_*` digests raises `ConsentMismatchError`
before invoking the provider.
