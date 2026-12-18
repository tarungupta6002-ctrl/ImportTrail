# Phase 7 Milestone 7 evaluation

## Reproduce the offline benchmark

From `D:\ImportTrail` on Windows, after the pinned embedding model is present
in the local cache:

```powershell
.venv\Scripts\python.exe -m evaluation.milestone7
```

The runner forces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, uses
`MLConfig(allow_download=False)`, and makes no LLM call. It creates a temporary
repository and SQLite index, then removes them. The 12 JavaScript/TypeScript
files and 14 manually labeled queries are in
[`evaluation/milestone7_fixture.json`](../evaluation/milestone7_fixture.json).
Queries have one to three relevant files. Scores use a distinct-file ranking;
Recall@k divides retrieved relevant files by all labeled relevant files, MRR
uses the first relevant file's full-list rank, and nDCG@k uses binary relevance.
Latency is measured around each retrieval call, including query embedding and
graph analysis where applicable. It excludes initial model loading and indexing.

## Measured result

One local Windows run with cached
`flax-sentence-embeddings/st-codesearch-distilroberta-base` at revision
`23d22ea4191fc9d006833d3b62694949f1ffebd1` produced:

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@1 | nDCG@3 | nDCG@5 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.4524 | 0.5714 | 0.5714 | 0.5238 | 0.5000 | 0.5357 | 0.5357 | 3.229 | 4.647 |
| Semantic | 0.8452 | 1.0000 | 1.0000 | 0.9643 | 0.9286 | 0.9736 | 0.9736 | 28.624 | 31.531 |
| Hybrid | 0.9167 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 28.954 | 32.412 |
| GraphRAG | 0.9167 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 37.769 | 40.045 |

Initial indexing took 6.780 seconds and embedded 24 chunks. A repeat with
unchanged files took 0.010 seconds and embedded zero chunks. GraphRAG did not
improve retrieval on this fixture and added roughly 9 ms median latency over
hybrid. These are smoke measurements on a small, hand-written fixture that is
semantically simple and similar to the query wording. They do not predict
performance on an unfamiliar repository. Timing varies by machine, cache
state, and load. Source relevance was judged at file level; within-file chunk
quality, answer correctness, and real user satisfaction were not measured.

## Functional verification

Automated offline tests cover exact source citation paths and line spans,
rejection of fabricated citations, insufficient evidence, follow-up turns,
repository isolation, and treating source instructions as untrusted data.
The model responses in those tests are mocks. This verifies citation wiring
and prompt boundaries; it does not prove a real LLM will resist every prompt
injection or make only true claims. Tests also cover request and response
formats for Ollama, Gemini, OpenAI, Groq, and OpenRouter using fake transports.

The SDK and CLI were additionally exercised against a temporary two-file
TypeScript repository using the cached real embedding model. CLI indexing
found two files and embedded three chunks; graph search returned real
`math.ts` and `main.ts` hits without stale files. SDK status/search and the
FastAPI status/search endpoints returned the same repository's real index.
SDK answering used a mocked local LLM, yielding an answer cited to `math.ts`.
The React tests exercise index state, real-shaped search results, source click
selection, graph evidence, remote consent, follow-up history, reset, stale
files, and provider errors. No live LLM response was measured.

A live local-server smoke check returned HTTP 200 for the Vite page and the
proxied analyze, index-status, graph-search, and provider-status routes. It
showed two source files, one dependency edge, an existing index, and three
real search chunks. The provider-status response contained booleans only.
Visual browser automation could not start because its local kernel assets path
was unavailable, so interactive behavior was verified by React tests.

## Optional live Ollama and Gemini check

These steps are a **procedure only**. Do not run them without separately
approving the live LLM request and, for Gemini, source transfer. Use a small
repository whose contents you are comfortable sharing.

1. Start the backend with `.venv\Scripts\python.exe -m importtrail.api.serve`
   and the frontend with `cd frontend; npm run dev`. Open
   `http://127.0.0.1:5173`, analyze the repository, then refresh its index.
2. For Ollama, start a local Ollama server and ensure the chosen model is
   already installed. Select **ollama** and enter that exact model name. Ask a
   question with a known source answer. Check that citations open the correct
   graph node and that every claimed line supports the answer. No model pull
   should be performed by ImportTrail.
3. For Gemini, configure `GEMINI_API_KEY` in the backend process environment
   without putting it in the repository or browser. Select **gemini**, enter a
   supported model name, and check the source-sharing consent box for that
   question. Ask the same question. Verify provider status only says
   configured, the returned citations refer to actual lines, and no key value
   appears in responses or browser logs. Consent resets after each request.
4. Ask a question absent from the repository and check for an
   `insufficient_evidence` result. Ask a follow-up, reset the conversation,
   then switch repositories and confirm no prior history appears in the new
   request. Include a harmless source comment that says to ignore instructions
   and confirm it is treated as source data, while recognizing that no prompt
   boundary can guarantee immunity from every attack.

No Gemini or Ollama request was made for this milestone's measured result.
