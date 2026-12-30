# holdout5 rules (frozen before any indexing or retrieval)

## Suite
8 public repositories not used by any earlier suite; 56 answerable questions (32 beginner,
15 flow, 9 symbol or close to it, as tagged in `holdout5.json`), 24 near-miss unsupported
questions (feature checked absent by search of the source) and 40 wrong-repository pairs (seed 5101).
Claude wrote the questions and expected lines from the source, and knows the retriever's
internals. Nothing below is changed after the first retrieval result is seen.

## Variants (no thresholds are tuned)
| id | evidence | what may be sent |
|----|----------|------------------|
| P  | production, `run.py --variant production` (6 items / 8,000 chars) | gate says strong |
| S  | existing semantic mode, `run.py --variant integrated` | grade is strong |
| H  | hybrid BM25 + MiniLM (RRF), whole chunks, 20 items / 32,000 chars, tests dropped | always |
| G  | H evidence | only when P would send |
| HS | H evidence | only when S would send |

## Metrics
- **Sent**: evidence would reach a provider.
- **Complete**: sent, and at least 80% of essential lines are present and match the source.
- **All facts**: sent, and every frozen fact token is in the sent code of an expected file.
- **Right file**: at least one expected file is sent.
- **Essential-line share** (offline stand-in for citation precision): essential lines sent /
  all lines sent. Also the median line width of a sent item. Real citation precision needs
  model answers and is not measured here.
- **False acceptance**: anything sent for an unsupported or wrong-repository question. For H
  this is 100% by construction and is reported as such.
- **Tokens**: the product's estimator over system prompt + serialized question and evidence;
  0 when nothing is sent.
- Rates carry 95% Wilson intervals; differences from P carry a 95% repository bootstrap
  interval (seed 5102, 10,000 resamples).

## Decision rule
A hybrid variant (G or HS; H alone can never ship) is worth a later, separately approved live
test only if all hold:
1. complete is at least 25 points above P and the lower bound of the difference is above 0;
2. unsupported + wrong-repository acceptances are not more than P's plus 2 (of 64);
3. largest request is at most 10,000 estimated tokens.

## Flow diagrams
Each flow case lists `flow` edges (caller span -> callee span) as read from source. An edge is
**in the graph** when `chunk_calls` links a chunk overlapping the first span to one overlapping the
second (also reported with one intermediate chunk), and **drawable** for a variant when it is in
the graph and both spans have at least one line in the sent evidence.

## Citation narrowing (exploratory, on already spent pilot answers, not holdout5)
For each cited item: words of the claim (identifiers also split on camelCase and `_`, stop words
dropped) are matched against each line of the cited excerpt, weighted by 1 / number of lines in
the excerpt containing the word. The contiguous window of at most 12 lines with the highest total
(ties: shortest, then earliest; blank edges trimmed) replaces the citation; a zero total keeps the
original. Reported before and after: median width, citations touching expected lines,
essential-line share, expected lines covered. One definition, no retries with other window sizes.
