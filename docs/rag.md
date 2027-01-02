# Code search and AI chat

## Ask in English or Hinglish

1. Analyze the repository. In **AI chat** or **ML insights**, build or refresh the keyword index. Both panels use the same index.
2. Include a feature or a symbol from the project. For a checkout service, try `Where does finalizeOrder calculate the total?` or `finalizeOrder mein total kaise calculate hota hai?`. Quote a symbol in backticks when you mean its exact name.
3. Select a remote provider and model if available. Choose **Preview evidence**. Check the files, line ranges, conversation context and estimated input tokens. A preview does not generate an answer.
4. If the right evidence is missing, refine the question. Otherwise, approve the specific redacted payload before sending. Open the answer's citations and check that the lines support each important claim.

To try the same workflow entirely offline, use [CLI preview](cli.md#lexical-graphrag-no-pytorch-or-ml-extras-required) or the [Python SDK](sdk.md#lexical-graphrag-sdk-no-ml-extras-required). Indexing and previewing with the lexical commands need neither an embedding model nor a provider key.

### How evidence is selected

SQLite FTS5 finds matching code. Graph retrieval can add supporting files through indexed imports and call relationships. The lexical checks can discount common Hinglish grammar and conversational wording when those terms have no matching evidence. Keep domain names and identifiers in the question. This helps mixed-language search, but does not translate arbitrary languages or guarantee that a term is understood.

Set `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1` **before indexing** to enable additional relationships and adaptive selection. After switching modes, refresh the index. Questions about startup order can use more of the available context than a narrow lookup. The packer can replace a redundant excerpt with a compact module definition. The number of excerpts varies with the query and available budget.

Quick Wiki summaries may supply background context. A separate opt-in flag, `IMPORTTRAIL_WIKI_DETAILED_HINTS=1`, lets chat consult cached Detailed Wiki relationships after the initial evidence checks. It does not generate a Wiki or automatically send Detailed Wiki prose. You can use [Detailed Wiki](wiki.md) with this flag off.

### Interpret the preview

| Result | Next step |
| --- | --- |
| `ready` | Review the source. A matching file alone cannot establish the answer. |
| `insufficient_evidence` | Check the selected revision and index. Try a function, route or filename. A refusal does not establish that the feature is absent. |
| `retrieval_error` | Inspect the error, then check index freshness and configuration before retrying. |
| Consent conflict | Preview again after changing the repository, model, question, history or evidence. Never reuse old consent for a different payload. |

For integrations, use `POST /api/lexical/index`, then `POST /api/lexical/chat/preview` with the same `path`. Supply `question`, `provider` and `model` to bind the preview to the intended model. Read available options from `GET /api/lexical/chat/config`. Use the imported ID and session cookie for a GitHub snapshot, or the absolute folder path on a local backend. Keep API keys on the server. See [provider setup](provider-env.md) and [evaluation limits](retrieval-evaluation.md).

## Local embedding index

The following example uses the optional `importtrail[ml]` extra and a cached embedding model. A search does not call a generative model or change the dependency graph.

```python
from pathlib import Path

from importtrail.ml import MLConfig, SentenceTransformerProvider
from importtrail.rag import index_repository, open_repository_index, retrieve

root = Path.cwd().resolve()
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

## Evidence-grounded answers (Milestone 5)

`ask_codebase` uses the existing hybrid or graph retrieval results. It sends
selected source chunks and graph evidence to the provider you construct and
returns an `AnswerReport` with root-relative file paths and source line spans.
The provider must return JSON with an `answer` string containing evidence
markers such as `[E1]` and a `citations` array containing those IDs. ImportTrail
checks every ID against the selected chunks, replaces markers with actual
`[path:Lstart-Lend]` citations, and rejects unsupported or malformed replies
as `insufficient_evidence`. The report also distinguishes retrieval and provider
errors. These checks validate references, not the truth of every sentence;
review generated answers against the cited source.

```python
from pathlib import Path
from importtrail.ml import MLConfig, SentenceTransformerProvider
from importtrail.rag import (ConversationTurn, OllamaProvider, ask_codebase,
                             open_repository_index)

root = Path(r".")
embeddings = SentenceTransformerProvider(MLConfig(allow_download=False))
llm = OllamaProvider(model="your-already-installed-local-model")
with open_repository_index(root, embeddings) as index:
    report = ask_codebase(index, "Where are relative imports resolved?",
                          embeddings, llm, retrieval="graph",
                          direction="both", max_hops=2,
                          history=(ConversationTurn("user", "Explain import resolution"),))
    print(report.to_dict())
```

Run `index_repository(root, embeddings)` first if the index does not exist.
Neither indexing nor asking automatically downloads an embedding or LLM model.
Ollama is restricted to a loopback server. `retrieval="hybrid"` uses only
hybrid hits; the default `"graph"` adds bounded dependency context. `limit`,
`max_context_chars`, `seed_limit`, `context_limit`, and `file_limit` bound the
evidence sent to the model. `history` accepts at most 20 user or assistant
turns. Source snippets, paths, import strings, and history are treated as
untrusted evidence. The provider system instruction tells the model to ignore
instructions in that evidence, and citations are checked after generation.
Prompt injection cannot be completely ruled out; review answers before acting.

For remote providers, set the relevant environment variable in your shell
and pass explicit consent for each call that may send source code. Keys are
read at request time and are never written to the index or answer report.
Use a model name supported by the configured service:

| Provider | Construction | Environment variable |
| --- | --- | --- |
| Gemini | `GeminiProvider(model="your-model")` | `GEMINI_API_KEY` |
| OpenAI | `OpenAICompatibleProvider("openai", model="your-model")` | `OPENAI_API_KEY` |
| Groq | `OpenAICompatibleProvider("groq", model="your-model")` | `GROQ_API_KEY` |
| OpenRouter | `OpenAICompatibleProvider("openrouter", model="your-model")` | `OPENROUTER_API_KEY` |

```python
from importtrail.rag import GeminiProvider, ask_codebase

llm = GeminiProvider(model="your-selected-model")
with open_repository_index(root, embeddings) as index:
    report = ask_codebase(index, "How does indexing handle deleted files?",
                          embeddings, llm, consent_remote_source=True)
```

The optional custom OpenAI-compatible adapter requires an explicit HTTPS
`base_url` and `api_key_env`. API calls are made only by `generate`; constructing
a provider or importing `importtrail.rag` makes no network request. Redirects
are refused to avoid forwarding source code or credentials to another host.


## Embedding APIs and lexical alternatives

The public SDK offers `index_codebase(root, embeddings)`,
`index_status(root, embeddings)`, `search_codebase(root, query, embeddings,
graph=True)`, and `answer_codebase(root, question, embeddings, llm,
consent_remote_source=False)`. These wrap the same incremental index and
retrieval engine. Pass `database_path` when an isolated index location is
needed. Each index is scoped to the canonical repository root and exclusions.

```powershell
.venv\Scripts\importtrail-cli.exe rag index .
.venv\Scripts\importtrail-cli.exe rag search . "resolve imports" --graph
.venv\Scripts\importtrail-cli.exe rag ask . "Where are imports resolved?" --provider ollama --model YOUR_LOCAL_MODEL
```

The `rag ask` command supports `--provider gemini|openai|groq|openrouter` and
`--share-source` (or `--consent-remote-source`) for explicit remote consent.
All commands produce JSON. Add `--lexical` to `rag index`, `rag search`, and
`rag ask` to run lightweight SQLite FTS5/BM25 GraphRAG without PyTorch or
`sentence-transformers`. Use `rag preview` (or `rag ask --preview`) to inspect
exact redacted excerpts, token estimates, and `snapshot_id` /
`evidence_digest` / `consent_digest` with zero LLM calls, then pass
`--expected-snapshot-id`, `--expected-evidence-digest`, and
`--expected-consent-digest` to lock remote consent to the previewed payload.
In the Python SDK, `index_codebase_lexical`, `lexical_index_status`,
`search_codebase_lexical(..., graph=True, direction=..., max_hops=...)`,
`preview_codebase_lexical`, and `answer_codebase_lexical(..., retrieval="lexical_graph")`
provide full parity. Missing cached embedding models, missing keys, unavailable
providers, stale indexes, and consent mismatches are reported without silently
downloading models or calling remote providers.

For the embedding-backed workflow, the loopback FastAPI backend provides `GET /api/rag/providers` (booleans only),
and `POST /api/rag/status`, `/api/rag/index`, `/api/rag/search`, and
`/api/rag/chat`. All POST requests require an absolute local `path`; chat also
requires `question`, `provider`, and `model`. Set `consent_remote_source: true`
to allow a remote provider to receive retrieved source chunks. Without it,
the endpoint returns HTTP 403 before calling the provider. Indexing uses the
default cached embedding model and does not download it. API keys remain on
the backend in environment variables.

Start the backend and frontend with the commands in the README. After analyzing
a repository, the page's chat panel can refresh its index, search chunks, and
ask follow-up questions. It shows missing or stale index states, loading and
provider errors, clickable file citations, source line ranges, and dependency
evidence. Conversation state resets when the selected repository changes or
when you press **Reset conversation**. The website sends actual retrieved
source to a remote service only after you check its consent box. This browser
panel and the SDK are retrieval clients; no answers are hardcoded.
