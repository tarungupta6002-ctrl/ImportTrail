# CLI reference

Use `.venv\Scripts\importtrail-cli.exe --help` on Windows to see current
options. The commands run locally through the shared Python analyzer.

| Command | Purpose | Example |
| --- | --- | --- |
| `scan` | List source files | `importtrail-cli scan . --json` |
| `analyze` | Report dependencies and diagnostics | `importtrail-cli analyze . --json` |
| `cycles` | Report circular local dependencies | `importtrail-cli cycles . --limit 100 --fail-on-cycles` |
| `impact` | Find potential dependents of a source file | `importtrail-cli impact . frontend/src/main.tsx --json` |
| `export` | Write a JSON or GraphML graph | `importtrail-cli export . --format json -o graph.json` |
| `serve` | Start the loopback website backend | `importtrail-cli serve` |
| `rag index` | Incrementally index a repository (ML or `--lexical`) | `importtrail-cli rag index . --lexical` |
| `rag search` | Search indexed source and graph context | `importtrail-cli rag search . "resolve imports" --lexical --graph` |
| `rag preview` | Preview redacted GraphRAG evidence & digests (no LLM call) | `importtrail-cli rag preview . "How are imports resolved?" --graph` |
| `rag ask` | Ask with verified citations & explicit consent | `importtrail-cli rag ask . "Where are imports resolved?" --lexical --graph --provider ollama --model LOCAL_MODEL` |

`scan`, `analyze`, `cycles`, and `impact` show readable tables by default;
`--json` produces machine-readable output. Repeat `--exclude GLOB` to filter
paths. `export` requires `--format json` or `--format graphml` and an output
path. Add `--force` to replace an existing file. `--version` shows the
installed package version.

Exit codes are `0` for success (including honest `insufficient_evidence`
abstentions and `--preview`), `1` for filesystem errors, `2` for invalid input,
missing indexes, missing remote consent, consent-digest mismatch, provider or
retrieval errors, or an existing export destination, and `3` when
`cycles --fail-on-cycles` finds a cycle. The legacy `importtrail`,
`importtrail-analyze`, and `importtrail-serve` entry points remain available.

## Lexical GraphRAG (no PyTorch or ML extras required)

Pass `--lexical` to `rag index`, `rag search`, and `rag ask` to use the
lightweight SQLite FTS5/BM25 + GraphRAG index without installing `importtrail[ml]`
or downloading an embedding model. Run these commands in a project that defines
`finalizeOrder`, or substitute a symbol from your project. Steps 1–3 stay local.
Use the same provider and model for the preview and the optional remote request.

```powershell
# 1. Build the lightweight lexical + graph index
importtrail-cli rag index . --lexical

# 2. Search with verified dependency/call traversal
importtrail-cli rag search . "finalizeOrder" --lexical --graph --direction dependencies --hops 2 --limit 5

# 3. Preview exact redacted excerpts & consent digests (zero LLM calls)
importtrail-cli rag preview . "How does finalizeOrder work?" --graph --provider gemini --model gemini-3.1-flash-lite
```

Only continue if the preview is `ready` and you approve sharing the displayed
excerpts. Configure the [server-side key](provider-env.md) and replace the
three placeholders with values from that preview. The request may incur charges.

```powershell
# 4. Ask a remote provider with explicit consent and digest lock
importtrail-cli rag ask . "How does finalizeOrder work?" --lexical --graph `
  --provider gemini --model gemini-3.1-flash-lite `
  --consent-remote-source `
  --expected-snapshot-id SNAPSHOT_ID `
  --expected-evidence-digest EVIDENCE_DIGEST `
  --expected-consent-digest CONSENT_DIGEST
```

`rag ask` also accepts `--share-source` (equivalent to `--consent-remote-source`)
and `--preview` (prints the preview JSON and exits `0` without calling any LLM).
For remote providers (`gemini`, `openai`, `groq`, `openrouter`), set the
matching API key environment variable and pass explicit consent.

Existing local embedding workflows remain unchanged when `--lexical` is omitted:
use `--embedding-model` and `--embedding-revision` together to select a cached
model. Neither mode downloads an embedding model automatically. The CLI does
not store conversation history between invocations; the Python SDK and Studio
support follow-up turns. See [RAG guide](rag.md).
