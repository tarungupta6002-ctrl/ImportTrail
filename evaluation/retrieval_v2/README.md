# Experimental retrieval: before and after

Enable with `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`, then re-index (new call edges are built at index time). Off by default.

## What the flag does
- Appends to the established results: callees of the top hits, symbols found through README/docs wording, and a README/package.json overview for broad questions.
- Raises the context limit to 32,000 characters and caps the packed evidence at 10,000 input tokens (largest seen: 8,333 estimated, before the safety factor).
- Adds call edges for module-level calls, injected members, handlers passed as arguments and `exports.x = [...]`.
- The evidence gate, consent, redaction and citation checks are unchanged. Tight context limits use the old path.

## Metrics
Offline, on holdout4 and holdout5. Both are development data now, so these are not unbiased estimates.
"Complete" means at least 80% of the expected lines were sent.

| | keyword h4 | keyword h5 | browser scores h4 | browser scores h5 |
|---|---|---|---|---|
| Complete | 54 → 57 /96 | 21 → 30 /56 | 52 → 56 /96 | 15 → 18 /56 |
| Beginner complete | 8 → 11 /48 | 10 → 15 /33 | 8 → 12 /48 | 6 → 8 /33 |
| Multi-file complete | 0 → 0 /2 | 1 → 5 /14 | 0 → 1 /2 | 1 → 3 /14 |
| Answerable but rejected | 21 → 21 | 13 → 13 | 31 → 31 | 31 → 31 |
| Near-miss accepted | 6 → 6 /32 | 11 → 11 /24 | 2 → 2 /32 | 2 → 2 /24 |
| Wrong-repo accepted | 40 → 40 /192 | 14 → 14 /40 | 11 → 11 /192 | 6 → 6 /40 |
| Mean tokens | 3031 → 8098 | 3120 → 7956 | 2903 → 7955 | not recorded → 7971 |

- Expected-line coverage, both suites: keyword 51.6% → 58.7%, browser scores 45.7% → 49.6%.
- holdout5 expected call edges found: 9 → 14 of 26.
- Latency p50 / p95 (ms): keyword 93/478 → 181/668, browser scores 118/414 → 181/727.
- Source-line check, keyword mode: 3 → 48 unmatched lines. In the flag-on run these are 45 trailing blank lines and 3 long lines cut inside an excerpt. Browser-score mismatches (1 → 6) were not classified.
- Tests: 436 passed, 2 skipped, with the flag off and on.

## Limits
- Answerability is not improved. A learned grade gained 2 of 152 valid questions under leave-one-repo-out, and stricter rules lost beginner recall, so neither was adopted.
- Gains are far below the frozen Hybrid 32K result on holdout5 (48/56), because the established results keep their places and the gate is unchanged.
- README/package.json features need those files on disk. Hosted GitHub imports fetch only source and tsconfig, so they have no effect there.
- Concept discovery and the overview were not measured separately.

## Reproduce
`python evaluation/retrieval_v2/dev_eval.py --data DIR --out FILE [--experimental]`, where DIR holds the cloned suite repositories (`repos4`, `repos5`).
