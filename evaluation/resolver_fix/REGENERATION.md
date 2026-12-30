# Wiki regeneration estimate after the resolver fix

Nothing has been sent. Prices used: $0.25 per million input tokens, $1.50 per million output tokens
(`gemini-3.1-flash-lite`), output capped at 2,048 tokens per request, no retries. Input tokens are
estimates and output is the worst case.

## A. The three saved AI pages (nestjs Article, User, Profile)

| Page | input tokens |
|---|---:|
| Article | ~5,205 |
| User | ~3,760 |
| Profile | ~3,326 |

3 requests, ~12,291 input, up to 6,144 output, **at most $0.0123**.
Frozen offline in `evaluation/wiki_live/out/regen-resolver-v2/pages/` (not committed),
digest `4d875787f3f6da5f5e0707911ef993c5`.

## B. The whole nestjs wiki

7 pages, ~22,125 input, up to 14,336 output, at most $0.027, plus one small request for page titles.

## C. Every page whose request changed, across 25 repositories

For scale only: most of these were never generated.

42 pages, ~183,211 input, up to 86,016 output, at most $0.175, not counting title requests.

| Repository | pages | input tokens |
|---|---:|---:|
| kutt | 13 | 57,774 |
| concurrently | 6 | 31,751 |
| express-rest-boilerplate | 6 | 26,150 |
| nestjs-realworld-example-app | 7 | 22,125 |
| minimatch | 2 | 7,955 |
| node-fs-extra | 1 | 6,249 |
| body-parser | 1 | 5,864 |
| np | 1 | 5,849 |
| serve-handler | 1 | 4,631 |
| http-server | 1 | 4,355 |
| umami | 1 | 4,311 |
| rest-api-nodejs-mongodb | 1 | 4,020 |
| path-to-regexp | 1 | 2,177 |
