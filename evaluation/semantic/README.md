# Semantic evidence: prototype and measurements

This folder holds the isolated prototype, its measurements, and the check of the shipped version. Nothing in
`src/` or `frontend/` imports it.
The numbers describe **retrieved evidence**, never the accuracy of generated answers: no LLM was called.

## Shipped version (`src/importtrail/rag/semantic_fusion.py`)

An opt-in mode ports `fusion` (no graph expansion) with the same thresholds. Differences from the prototype:

- **Weak evidence is only previewed.** The server refuses to call a provider for it.
- Without usable scores the ordinary keyword path runs unchanged, and the response says so.
- No room is reserved for a weak-evidence prompt, so a few excerpts are slightly longer. Every confidence level
  matched the prototype on all ten suites. Default mode returned the same results as before the change.

Outcomes of `run.py --variant integrated`, from `results/integrated_outcomes.json`. "Complete" means at least 80%
of the essential lines. These suites were already spent, so this checks the port and is not new evidence.

| `holdout3` | Answerable | Right file | Complete | Unsupported (of 24) | Wrong repository (of 144) |
|---|---|---|---|---|---|
| Default, sendable | 60 | 51 | 15 | 3 | 49 |
| Semantic, strong (sendable) | 49 | 45 | 22 | 2 | 11 |
| Semantic, weak (preview only) | 10 | 10 | 3 | 1 | 10 |
| Semantic, none | 9 | 0 | 0 | 21 | 123 |

### Why four valid keyword matches are withheld

All four pass the lexical check but score 0.35 to 0.44, below 0.45. MiniLM similarity is low (0.20 to 0.33), and
everyday words that rarely occur in code ("such", "right", "happens", "many") get a high IDF, which dilutes support.
Showing such cases as weak would recover 9 valid questions on the seven development suites and 4 on `holdout3`,
but it would also show unrelated code for 50 of 552 and 32 of 144 wrong-repository questions, and for 1 more
unsupported question on `holdout3`. The gate was therefore left alone; the interface offers keyword search instead.

## Default against Semantic on `holdout4`

96 valid, 32 unsupported, 192 wrong-repository and 16 follow-up questions over 16 repositories not used before. Rules
([holdout4_rules.md](holdout4_rules.md)), questions and evaluator were committed with hashes in `bfaee65` first; each mode
ran once. Brackets are 95% Wilson intervals. Strong is sent, Weak is only previewed.

| Outcome | Default | Semantic |
|---|---|---|
| Valid: strong / weak / none | 75 / 0 / 21 | 65 / 8 / 23 |
| Strong, right file | 71.9% [62.2, 79.9] | 63.5% [53.6, 72.5] |
| Strong, complete | 56.2% [46.3, 65.7] | 54.2% [44.2, 63.8] |
| Unsupported accepted (strong) | 6 of 32, 18.8% [8.9, 35.3] | 2 of 32, 6.2% [1.7, 20.1] |
| Wrong repository accepted (strong) | 40 of 192, 20.8% [15.7, 27.1] | 11 of 192, 5.7% [3.2, 10.0] |
| Valid with nothing shown | 21.9% [14.8, 31.1] | 24.0% [16.5, 33.4] |
| Follow-ups, strong and complete | 15 of 16 | 9 of 16 |

- Both offline conditions for changing the default hold, but the two live conditions are untested. Semantic stays optional.
- Beginner wording is the weak spot of both modes: 8 of 48 complete, against 46 and 44 of 48 for symbol questions.
- Semantic is worse on follow-ups. The browser embeds the raw question ("What does it do then?") without the earlier turn,
  which is a likely cause but was not tested.
- Evidence and consent parity had no failures. `holdout4` is now spent.

Full rows are in `results/holdout4.json`; the unrun live sample is in `results/holdout4_live_sample.md`.

## Result on the frozen holdout (`holdout3.json`)

68 answerable questions, 24 unsupported questions and 144 questions asked of the wrong repository, over 12
repositories not used before. Every variant ran once, after the files below were frozen.

| Variant | Right file sent | Essential lines | Complete (≥80% of lines) | Precision | Unsupported accepted (strong + weak) | Wrong repository accepted (strong + weak) |
|---|---|---|---|---|---|---|
| `production` (baseline) | 75.0% | 37.8% | 22.1% | 28.3% | 3 + 0 of 24 | 49 + 0 of 144 |
| `production_hints` | 76.5% | 43.6% | 26.5% | 31.7% | 3 + 0 | 49 + 0 |
| `semantic_only` | 72.1% | 46.7% | 32.4% | 39.1% | 2 + 0 | 7 + 6 |
| `fusion`, no graph | 80.9% | 50.8% | 32.4% | 38.9% | 2 + 1 | 11 + 10 |
| `fusion_graph`, always expand | 76.5% | 47.9% | 33.8% | 37.3% | 2 + 1 | 11 + 10 |
| **`graded`, selective graph (primary)** | **80.9%** | **51.0%** | **33.8%** | **39.9%** | **2 + 1** | **11 + 10** |
| `graded_open`, looser weak level (secondary) | 86.8% | 53.4% | 35.3% | 38.9% | 2 + 3 | 11 + 26 |

`graded` minus `production`, paired bootstrap 95% intervals in percentage points: essential lines +13.3
(+4.8 to +21.8), complete +11.8 (+2.9 to +20.6), right file +5.9 (−2.9 to +16.2, so not established).
Unsupported acceptance is unchanged at 3 of 24; one of the three is now labelled weak.

### What got worse

- The gate withholds evidence that lexical search had right: 4 of 68 questions here. On development suites the
  right-file rate fell from 86.8% to 78.9% (`arch38`) and from 86.7% to 80.0% (`unseen5`).
- Post hoc idea, **not validated**: where lexical search answers but the gate says none, send the lexical
  evidence as weak. On `holdout3` that gives 86.8% right file, but 4 of 24 unsupported and 53 of 144
  wrong-repository questions are accepted again, mostly as weak. It needs a new holdout.

### Graph expansion

On the 17 dependency, architecture and flow questions, always expanding was worse than never expanding (right
file 70.6% against 76.5%, essential lines 41.7% against 50.1%). Selective expansion was level with no graph
(76.5%, 51.0%), but its question pattern recognised only 5 of the 17. There is no case for shipping it yet.

### Forged browser scores (`adversarial.py`)

| Client sends | Unsupported accepted (strong + weak) | Wrong repository accepted (strong + weak) |
|---|---|---|
| Honest scores | 2 + 1 of 24 | 11 + 10 of 144 |
| Random real chunks, score 1.0 | 3 + 3 | 25 + 30 |
| Genuine nearest chunks, score 1.0 | 3 + 6 | 40 + 30 |
| Chunks of another repository, score 1.0 | 3 + 0 | 49 + 0 |

Forged scores never produce more **strong** evidence than the production baseline, because strong also needs the
server's own lexical check. They can add **weak** evidence, which stays labelled. Unknown chunks are rejected, and
the question falls back to lexical behaviour.

## Prototype (`prototype.py`)

1. The browser sends `(chunk ID, cosine)` pairs and the snapshot they were computed on. All of it is untrusted.
2. The server drops everything if the snapshot is stale, and drops IDs outside the repository's fresh chunks,
   malformed or non-finite scores, duplicates and anything past 60 candidates.
3. Remaining candidates are fused with server BM25 results.
4. The server computes *support* itself: the IDF-weighted share of informative question terms found in the
   candidate chunks. A client cosine counts for at most 0.40.
5. `min(0.40, cosine) + 0.40 × support` decides the level:
   - **Strong**: at least 0.50 and the lexical answerability check passes. Normal cited answer.
   - **Weak**: at least 0.45 and support of at least 0.20. The preview, prompt and answer all state the limits.
   - **None**: abstain; the model is not called.
6. Without usable candidates the production lexical path runs unchanged.
7. Consent covers the evidence digest, snapshot, level and notice, so a changed level needs new consent.
   Redaction, repository scope and token limits are the production ones.

`test_prototype.py` covers these rules.

## Protocol

- Questions and expected line spans in `holdout2.json` and `holdout3.json` were written from the source before any
  retrieval ran on those repositories. The prototype's author wrote them, so an outside question set would be
  stronger evidence.
- Thresholds were tuned on `holdout12`, `holdout2` and older development suites. `holdout2` is therefore
  development data for this prototype. Both holdouts are now spent; tuning on either needs a new one.
- SHA-256 at freeze: `holdout3.json` `e8153ea4be7909dca336a06eea5a122f209dcae0c3a32b97363a2cc9a2cb643d`,
  `prototype.py` `c8f1010837495cb618cb88bbd94a286005370521724d0491b4f15f3a5a268836`,
  `run.py` `5e0d1cf802c869919773b97bfcbe1a2e7141bcaea68400e298e3d26171ca8ddf`.
- `production_hints` uses the semantic top 20 as hints, which approximates what the browser sends.
- `results/` has per-question rows for both holdouts and summaries for the development suites. Five of those suites
  have no line annotations, so their `lines` and `complete` values read 0 and mean "not measured".

## Earlier feasibility study and its correction

A first prototype compared MiniLM, bge-small, jina-code and an ms-marco reranker on `holdout2`. Its fusion used the
flat rank score instead of the BM25 score, so its **hybrid** results were understated and are withdrawn. The
numbers here come from the rewritten prototype. Findings that did not depend on that bug: semantic-only search
found the right file for 65% of `holdout2` questions against 29% for production when nothing was gated, but
accepted 8 of 18 unsupported questions. The model and reranker comparisons did run on the affected fusion, so
treat "no gain over MiniLM" as provisional. The reranker's cost, 1.2 to 4.8 seconds per question, stands.

Browser cost of MiniLM q8 on one desktop: 766 chunks indexed in 18 s and 2,392 in 106 s with 4 WASM threads,
about 2 s from cache, 7 to 8 ms per search, about 420 MiB renderer peak, and a first download near 50 MB. Mobile
was not measured.

Server cost on a 1,768-chunk repository: peak process memory 84 MiB for `graded` against 72 MiB for `production`.
Median evidence latency on `holdout3` was 179 ms against 173 ms.

## Reproduce

Clone each repository at the commit in the manifest into `REPOS/<root>` and download
`Xenova/all-MiniLM-L6-v2` into `MODELS` yourself. No script here downloads anything.

```powershell
$py = ".venv\Scripts\python.exe"
$io = "--repos-dir", "REPOS", "--db-dir", "DB", "--work-dir", "WORK"
& $py evaluation\semantic\export_chunks.py evaluation\semantic\holdout3.json @io
node evaluation\semantic\embed.mjs WORK MODELS 4
& $py evaluation\semantic\run.py evaluation\semantic\holdout3.json @io --variant graded --out graded.json
& $py evaluation\semantic\adversarial.py evaluation\semantic\holdout3.json @io --out adversarial.json
& $py -m pytest evaluation\semantic\test_prototype.py --basetemp=.pytest_cache/tmp
node evaluation\semantic\browser_bench.mjs WORK\chunks\holdout3__ink.json MODELS CHROME_EXE WORK 1
```
