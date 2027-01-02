# Quick Wiki design history

This document records the original design and milestones. For current setup, generation, storage and limitations, use the [Repository Wiki guide](wiki.md) and [deployment settings](deployment.md). Detailed Wiki is an additional opt-in view.

## Enable it

| Variable | Meaning | Default |
| --- | --- | --- |
| `IMPORTTRAIL_WIKI` | `1` turns the wiki on | off |
| `IMPORTTRAIL_WIKI_GUIDANCE` | `1` lets wiki matches reorder chat retrieval candidates; off because it measured slightly worse | off |
| `GEMINI_API_KEY` | server-side key, needed for AI explanations (hosted chat must be enabled) | none |
| `IMPORTTRAIL_WIKI_MODEL` | model for wiki pages | first allowlisted Gemini model |
| `IMPORTTRAIL_WIKI_RPM` | paced model requests per minute (never above 12) | 6 |
| `IMPORTTRAIL_WIKI_DIR` | folder for the cache and budget counters; use a persistent disk when hosted | user cache folder |
| `IMPORTTRAIL_WIKI_DAILY_REQUESTS` | requests per day, all visitors | 250 |
| `IMPORTTRAIL_WIKI_DAILY_TOKENS` | tokens per day, all visitors | 2,500,000 |
| `IMPORTTRAIL_WIKI_VISITOR_DAILY_REQUESTS` | requests per day, one visitor | 40 |

Generated pages are checked sentence by sentence (`rag/wiki_verify.py`): a sentence is removed when it has no valid citation, names something its cited code does not contain, claims a behaviour that code does not show, or speaks for the whole repository on a feature page. A page losing half its sentences is refused. These are lexical checks, not proof of meaning.

Route addresses include a NestJS global prefix, Express mount and Fastify register prefixes, and a Next.js base path.

To compare chat with and without wiki summaries: `evaluation/wiki_live/compare.py`.

Not built from the plan below: the browser (IndexedDB) copy and the JSON export.

## Principle
Structure comes from code analysis. The model only explains it. Diagrams, file lists and links are computed, so they cannot be invented. Wiki text is never used as evidence.

## Architecture

| Step | What happens | AI calls | Reuses |
|---|---|---|---|
| 1. Facts | Read README, package.json, schemas, imports, call edges, routes, entry points | 0 | project_docs, analysis, graph_index |
| 2. Topic tree | Group files by folder and import links; detect features from routes, pages and entry points. Two levels, at most 16 pages | 0 | dependency graph |
| 3. Evidence | For each page, pick line-exact excerpts within 10,000 input tokens | 0 | experimental search, redaction |
| 4. Preview and consent | Show every file and excerpt, provider, model, maximum requests, tokens and cost | 0 | consent digests |
| 5. Outline | Better titles, summaries and order. Cannot add pages or files | 1 | llm providers |
| 6. Pages | One call per page. Every paragraph needs `[E#]`; unknown IDs are rejected | 1 per page, at most 1 retry | citation validator |
| 7. Cache | Store page JSON with the hashes of the files it used | 0 | SQLite cache |

Page selection is fixed before consent, so one preview covers every payload the job can send. A changed file or plan voids the consent.

- **Without consent or quota:** the wiki still shows the overview from the README, the topic tree, diagrams and file lists.
- **Diagrams:** built from real import and call edges, drawn with the existing React Flow and dagre. No model-written diagram code. At most about 25 nodes per diagram.
- **Citations:** a valid ID shows where a claim points, not that the claim is true. Pages say so.
- **Ask a question:** a matching wiki page only proposes its cited source chunks as candidates. The evidence gate runs unchanged on source code, and only source lines are sent and cited.
- **Refresh:** on a new commit, compare file hashes. Regenerate only pages whose files changed, after a new preview. Rebuild the tree only when files are added or removed.
- **UI:** a Wiki tab with topic tree, page and source panel. On phones the tree is a drawer and the source a bottom sheet. Citations open the stored excerpt, with a GitHub link pinned to the commit.

Topic grouping uses folders and graph links, not the existing K-means clustering: that took 12 s for 2,000 chunks on a development laptop and would be far slower on a small hosted CPU.

## API requests, tokens and cost

| Wiki size | Requests (with retries) | Input / output tokens | Paid, 3.1 Flash-Lite | Paid, 3.5 Flash-Lite |
|---|---|---|---|---|
| Standard, 9 pages | 10 (up to 19) | ~100k / ~20k | ~$0.06 | ~$0.08 |
| Maximum, 16 pages | 17 (up to 33) | ~170k / ~34k | ~$0.09 | ~$0.14 |

Costs exclude retries, which can roughly double them. Output includes thinking tokens, so it is the least certain figure. On the free tier the price is zero.

**Free-tier limits** are not published on Google's page; check them in AI Studio. Third-party readings for Flash-Lite are about 10–15 requests/minute, 250,000 tokens/minute and 500 requests/day, per project, shared with chat.

- Pace jobs at 6 requests/minute and run one at a time: a standard wiki takes about 2 minutes.
- Reserve 250 requests/day for wikis: about 25 standard wikis/day, about 13 if every page is retried.
- Free-tier content is used to improve Google's products. The consent screen must say so.

## Memory and storage (512 MiB host)
- Measured locally: app imported 60 MiB; peak 85 MiB after loading a 5,424-chunk index and clustering it. A running server was not measured.
- Estimate for generation: under 20 MiB more, since pages are written one at a time. Target peak under 200 MiB. No new Python dependencies.
- A wiki is about 0.2–0.5 MB. Cap the cache at 100 MB, oldest first.
- If the host's disk is temporary, the cache is lost on restart. Keep a copy in the browser (IndexedDB) and offer JSON export.

## Milestones, each behind `IMPORTTRAIL_WIKI=1`
1. **Free wiki:** facts, topic tree, diagrams, source panel, responsive layout. No AI.
2. **AI pages:** preview, consent, quota, generation, citation checks, cache.
3. **Questions and refresh:** wiki-assisted retrieval and incremental update.

## Decisions needed
1. May one generated wiki of a public repository at one commit be shown to other visitors? It saves most of the quota, but today every snapshot is private to its session. Recommended: yes, for public repositories, with the disclosure in the consent screen.
2. Use the server's Gemini key with the limits above, or also allow a visitor's own key? Recommended: server key first.

## References
- [Devin DeepWiki docs](https://docs.devin.ai/work-with-devin/deepwiki): wiki with diagrams and source links, steerable page tree (at most 30 pages), and Ask Devin reads the wiki. The [launch post](https://cognition.com/blog/deepwiki) does not describe how generation works.
- Cognition's talk slide: preprocessing and multi-hop search, then source files plus wiki pages, then a grounded answer.
- [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) and [pricing](https://ai.google.dev/gemini-api/docs/pricing). Prices were read through a summary of the page; confirm them before launch.
