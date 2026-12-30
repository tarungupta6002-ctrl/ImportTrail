# Import resolver fix: before and after

Offline. No model was called. 25 local repositories (the 24 development clones and `frontend/`).

## What was wrong

A dot in a file name was read as its extension, so `./user.service` never resolved.
`..` and `../` could not reach a root `index` file.

## Resolution rules now

1. An existing asset file is an asset.
2. A source file written with its extension wins.
3. In TypeScript files, `.js`, `.jsx`, `.mjs`, `.cjs` may name the `.ts`, `.tsx`, `.mts`, `.cts` or `.d.ts` source.
4. Otherwise try source extensions, then `index`; declaration files only when nothing else matches.
5. Two matches stay ambiguous. A missing file stays unresolved.

Also fixed: a `tsconfig` path target of `"*"` under `baseUrl: "src"` produced `src*` instead of `src/*`.

## Totals

| | before | after |
|---|---:|---:|
| File-to-file import edges | 7,696 | 8,092 |
| Unresolved relative imports | 429 | 34 |
| Change impact (sum of transitive dependents) | 220,922 | 222,313 |
| Wiki diagram edges | 2,352 | 2,772 |

No edge that existed before was lost. Measured with `measure.py`.

## Largest changes

| Repository | edges | unresolved relative | Studio "connections" (includes packages) |
|---|---|---|---|
| concurrently | 0 → 181 | 181 → 0 | 76 → 257 |
| nestjs-realworld-example-app | 6 → 71 | 69 → 4 | 69 → 134 |
| kutt | 99 → 146 | 47 → 0 | 151 → 198 |
| express-rest-boilerplate | 29 → 46 | 17 → 0 | 88 → 105 |
| minimatch | 5 → 34 | 47 → 18 | |

Screenshots are in `screenshots/` (not committed): `before-*.png`, `after-*.png`.

## Still unresolved, on purpose

- Files absent from the clone or excluded from the scan: `config.ts` (only `config.ts.example` exists),
  generated Prisma clients, `dist/` output, `coverage/` folders.
- Non-source targets such as `.jst` templates.
- Plain JavaScript importing `../src/index.js` when only `index.ts` exists (minimatch tests). Those rely
  on a loader; the `.js` to `.ts` rule applies to TypeScript importers only.

## Retrieval (offline evaluation, before → after)

| Flag | Mode | complete h4 /96 | h5 /56 | beginner /81 | multi-hop /16 | lines | wrong accepted /232 |
|---|---|---|---|---|---|---|---|
| off | keyword only | 54 → 54 | 21 → 21 | 18 → 18 | 1 → 1 | 51.6 → 51.9% | 54 → 54 |
| off | with browser scores | 52 → 52 | 15 → 15 | 14 → 14 | 1 → 1 | 45.7 → 45.7% | 17 → 17 |
| on | keyword only | 60 → 61 | 31 → 32 | 31 → 32 | 5 → 6 | 60.9 → 61.7% | 54 → 54 |
| on | with browser scores | 56 → 55 | 17 → 17 | 19 → 18 | 3 → 2 | 48.4 → 47.8% | 9 → 9 |

The evidence gate accepted the same questions. With the flag on and browser scores, one question fewer
is complete in two groups.

## Stale data

- Indexes: `RESOLVER_VERSION` is part of the index configuration hash, so older indexes rebuild on the
  next indexing. 11 lexical and 1 semantic index in the local cache were rebuilt.
- Wiki plans: keyed by resolver and plan version.
- Wiki pages: a cached page is shown only when today's request payload is identical to the one that
  wrote it. Chat guidance ignores pages until that has been confirmed. Nothing is deleted by this.
- The 15 files under `evaluation/wiki_live/out/` have unchanged checksums.

## Side effects to know about

- The Wiki Overview starts from files nothing imports. With imports resolved, some projects have only one
  or two, so their imports are now added.
- Feature diagrams with many real connections render with very small labels. Not changed here.
- Studio dependency graphs are correspondingly denser.

## Checks

498 passed, 2 skipped with Wiki, experimental retrieval and guidance flags off and on. Python build passed.
No frontend code changed.
