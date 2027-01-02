# Python SDK

ImportTrail runs locally with Python 3.12 or newer. Public APIs are exported
from `importtrail`; report paths are relative to the requested root. Run the examples from the ImportTrail checkout root.

```python
from pathlib import Path
from importtrail import analyze_repository, analyze_impact, find_cycles, graph_to_dict

root = Path.cwd() / "frontend"
analysis = analyze_repository(root)
print(analysis.to_dict()["dependencies"])
print(graph_to_dict(analysis)["edges"])
print(find_cycles(analysis, limit=100).to_dict())

impact = analyze_impact(root, "src/api/client.ts")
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
    index_codebase_lexical,
    lexical_index_status,
    preview_codebase_lexical,
    search_codebase_lexical,
)

root = Path.cwd() / "frontend"
index_codebase_lexical(root)
assert lexical_index_status(root)["indexed"]

# Bounded GraphRAG search over SQLite FTS5 + call/dependency edges
hits = search_codebase_lexical(
    root,
    "analyzeRepository",
    graph=True,
    direction="dependencies",  # "dependencies" | "dependents" | "both"
    max_hops=2,                # 1..4
    limit=8,
)
print(hits.to_dict())

# Read-only preview (zero LLM calls): inspect exact redacted excerpts & digests
preview = preview_codebase_lexical(
    root,
    "How does analyzeRepository work?",
    retrieval="lexical_graph",
    direction="dependencies",
    max_hops=2,
    provider="gemini",
    model="gemini-3.1-flash-lite",
)
print(preview.to_dict())
```

The example above stops at the preview. Use a model available to your account.
If you want a remote answer, [configure the provider](provider-env.md), review
the preview and run this optional block in the same Python session. Approving
the request sends the selected evidence to Gemini and may incur a charge.

```python
from importtrail import answer_codebase_lexical
from importtrail.rag import GeminiProvider

if preview.status != "ready":
    raise SystemExit(preview.status)
if input("Send the reviewed excerpts to Gemini? [y/N] ").strip().lower() != "y":
    raise SystemExit("Cancelled")
llm = GeminiProvider(model="gemini-3.1-flash-lite")
report = answer_codebase_lexical(
    root,
    "How does analyzeRepository work?",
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
