# Experimental retrieval: before and after

Enable with `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1`, then re-index and re-import GitHub repositories. Off by default.

## What the flag does
1. **Gate (browser-score mode only).** Strong needs the server's keyword check, a capped browser score among the server's own top keyword hits (lowered by question words found nowhere in the code), and support no forged score could bypass. Keyword-only mode keeps the established gate.
2. **Search.** Fuses keyword, browser and documentation hits, follows calls and unambiguous names for two hops, drops generated, bundled and test code, removes duplicates and re-ranks.
3. **Project documents.** Reads README, package.json and `.prisma`/`.graphql`/`.sql` declarations. SQL rows, old migrations, `.env` and other files are never read, and credentials are redacted. Local checkouts also use Markdown under `docs/`. Hosted imports fetch at most 16 such files.
4. **Budget.** At most 10,000 input tokens including the safety factor. Consent, redaction and citation checks are unchanged.

## Before and after
Offline, on holdout4 (96 questions) and holdout5 (56). Both are development data, and the gate was fitted on them, so these are not unbiased estimates. "Complete" means at least 80% of the expected lines were sent. "Append-only" is the previous version of this flag.

| | Keyword: off → append-only → now | Browser scores: off → append-only → now |
|---|---|---|
| Complete, holdout4 /96 | 54 → 57 → **60** | 52 → 56 → **56** |
| Complete, holdout5 /56 | 21 → 30 → **32** | 15 → 18 → **17** |
| Beginner complete /81 | 18 → 26 → **31** | 14 → 20 → **19** |
| Multi-file complete /16 | 1 → 5 → **6** | 1 → 4 → **3** |
| Expected lines sent | 51.6% → 58.7% → **61.0%** | 45.7% → 49.6% → **48.4%** |
| Valid questions accepted /152 | 118 → 118 → 118 | 90 → 90 → **86** |
| Near-miss accepted /56 (lower is better) | 17 → 17 → 17 | 4 → 4 → 4 |
| Wrong-repository accepted /232 (lower is better) | 54 → 54 → 54 | 17 → 17 → **9** |
| Mean tokens, flag off → now | 3,064 → 8,003 | 2,948 → 8,132 |
| Latency p50/p95 ms, flag off → now | 117/468 → 369/1636 | 129/288 → 411/970 |

Latency was measured on a shared development laptop and varies between runs (keyword p50 214 to 369 ms).

## What each part contributes
Complete out of 152 with one part switched off, measured with the earlier, looser browser-score gate:

| | Keyword | Browser scores |
|---|---|---|
| Everything on | 92 | 83 |
| Without concept discovery | 92 | 83 |
| Without macro context | 93 | 83 |
| Without both | 93 | 83 |
| Without multi-hop | 90 | 82 |
| Without junk filter | 92 | 83 |
| Without re-ranking | 91 | 84 |
| Without all five | 91 | 82 |

- Differences of one or two questions are noise. On these suites none of the five parts has a proven effect. The gain over the append-only version comes from fusing the established and wider results into one order.
- These suites only credit source lines, so they cannot show a benefit of README or schema context for code questions.
- Macro context matters for questions about the project as a whole. Four fixed questions asked of all 24 repositories: 14/96 → 96/96 answered. The README or package.json was included in 0 → 96. This shows that suitable evidence is sent, not that answers are correct.
- Hosted import, simulated offline on 10 repositories: 8/40 → 40/40 project questions answered for 2 to 6 extra GitHub requests per repository.

## Limits
- The gate is the bottleneck. In browser-score mode 66 of 152 valid questions are refused, 4 more than with the flag off. This is the price of the strict rule: fewer wrong-repository acceptances (9 against 17) and no new exposure to forged scores.
- Forged scores: the worst case tried accepts 53 of 232 wrong-repository and 16 of 56 near-miss questions, against 54 and 16 with the flag off, and no question passed only with the flag on.
- Project questions bypass the code gate by design and receive only README, package.json and schema text.
- Parameter sweeps (hop decay, rank scale, coverage weight, item size) moved results by at most a few questions; the first values were kept.

## Reproduce
`python evaluation/retrieval_v2/dev_eval.py --data DIR --out FILE [--experimental] [--without PART ...]`
