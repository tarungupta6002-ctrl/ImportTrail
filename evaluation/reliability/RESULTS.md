# Consolidated reliability fix: before and after

Addresses the six root causes in `evaluation/wiki_live/VERIFY.md`. All measurements are offline:
no AI calls were made. Replay figures reuse the saved replies, so they show what the new code does
with the same model output, not what the model would write now.

## Three verification repositories

These are now tuning data. Gains here are not evidence of general improvement.

| Measure | Before | After |
|---|---|---|
| Expected source files found (15 frozen questions) | 15/21 | 21/21 |
| Unsupported questions refused | 3/3 | 3/3 |
| Sentences removed from 12 saved Wiki pages | 27 | 19 |
| Questions reaching the model whose evidence carries a Wiki summary | 2/11 | 7/12 |
| Saved chat answers changed by claim checks (of 17) | n/a | 1 (the known "atomicity" claim removed) |

## Earlier holdouts (retrieval only)

Complete evidence, before and after are the same in every row:

| Mode | holdout4 | holdout5 | Wrong accepts |
|---|---|---|---|
| Flag off, keyword only | 54/96 | 21/56 | 54/232 |
| Flag off, browser scores | 52/96 | 15/56 | 17/232 |
| Experimental, keyword only | 61/96 | 32/56 | 54/232 |
| Experimental, browser scores | 55/96 | 17/56 | 9/232 |

No regression and no improvement. A new, unseen set of repositories is needed to validate the gains
above.

## What changed

1. **Sentence filtering:** narrower whole-project rule, wider proof patterns, original-case term
   matching (camelCase names were never split).
2. **Intent:** more plain-language forms of "what does this do" and "where does it start".
3. **Competing implementations:** side folders, root tool configs and unrequested variants rank
   lower; a chosen handler brings the route that calls it.
4. **Core first:** overview evidence and Wiki topics start from entry points and public exports,
   documented exports before the rest.
5. **Wiki context:** room is reserved for a summary only when the top excerpts all stay.
6. **Failures:** hosted chat timeout 25 s to 45 s; 503 instead of 502 when the model does not
   respond; the reviewed preview is restored for an explicit retry; one automatic 503 retry is
   opt-in (`IMPORTTRAIL_CHAT_503_RETRIES=1`, at most 5 an hour, consent and quota rechecked).

Claim checks now also remove unsupported guarantees (atomic, thread-safe, idempotent, retry) and
absence claims that the cited code does not back.

## Still open

- One NestJS question (register by email) lost its Wiki summary: the top excerpts fill the budget.
- The `data-source.ts` hallucination is not caught by any check. The evidence now labels files run by
  package scripts; the effect on the model is untested.
- The prompt asking for a citation on every summary sentence is unverified without live calls.
- Claim checks are pattern heuristics, not proof of entailment.
- NestJS page grouping is unchanged (authentication still listed as a code area; "Statu" title).

## Checks

Python: 533 passed, 2 skipped (symlinks unavailable). Python build passed. Frontend: 172 tests,
typecheck and build passed.
