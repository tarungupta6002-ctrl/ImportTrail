# Deployment & Docker Guide

ImportTrail ships with a multi-stage `Dockerfile`, a hosted-mode default `docker-compose.yml`, and a loopback override `docker-compose.local.yml`.

## Quick Start (Hosted Mode — Default)

Hosted mode disables local filesystem repository paths (`IMPORTTRAIL_HOSTED=1`) and only permits session-isolated public GitHub snapshots.

```bash
docker compose up --build
```

The container runs as a non-root user (`importtrail`, UID `10001`) with a read-only root filesystem, dropped Linux capabilities (`cap_drop: [ALL]`), `no-new-privileges:true`, a persistent cache volume at `/data/cache`, and a health check against `/api/health`.

By default `docker-compose.yml` binds `127.0.0.1:8000:8000` so you can place a TLS-terminating reverse proxy (Caddy, nginx, or Traefik) in front of it.

## Enable Wiki in Compose

The base Compose file does not forward arbitrary shell variables to the container. Save this optional override as `compose.wiki.yml` beside `docker-compose.yml`. It enables both Wiki views and experimental retrieval without requiring a provider key.

```yaml
services:
  importtrail:
    environment:
      IMPORTTRAIL_WIKI: "1"
      IMPORTTRAIL_WIKI_DETAILED: "1"
      IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL: "1"
```

```bash
docker compose -f docker-compose.yml -f compose.wiki.yml up --build
```

Check `GET /api/wiki/config`. Expect `enabled` and `detailed_enabled` to be true. A missing model disables generation while leaving the structure available. [Compare both Wiki views](wiki.md).

## Local Mode Override

To allow analyzing local repositories inside Docker (bind-mounting your workspace explicitly):

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml up --build
```

Only use `IMPORTTRAIL_HOSTED=0` on a trusted local machine.

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `IMPORTTRAIL_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Bind interface for `importtrail-serve` |
| `IMPORTTRAIL_PORT` | `8000` | Listening port (1–65535) |
| `IMPORTTRAIL_WORKERS` | `1` | Must remain `1` (rate limiter and snapshot locks are in-memory per process) |
| `IMPORTTRAIL_HOSTED` | unset (`1` in Docker) | Set to `1` to disable local paths and mark session cookies `Secure` |
| `IMPORTTRAIL_GITHUB_TOKEN` | unset | Optional backend-only credential for [public GitHub imports](github.md#github-api-limits). Use public repositories (read-only) only. |
| `IMPORTTRAIL_STATIC_DIR` | unset (`/app/static` in Docker) | Optional directory containing built `frontend/dist` assets |
| `IMPORTTRAIL_CORS_ORIGINS` | empty (same-origin only) | Comma-separated explicit `http(s)` origins (wildcards ignored) |
| `IMPORTTRAIL_MAX_REQUEST_BYTES` | `1048576` (1 MiB) | Maximum request body size |
| `IMPORTTRAIL_RATE_LIMIT_ENABLED` | `1` | Set to `0` to disable in-process rate limiting |
| `IMPORTTRAIL_RATE_LIMIT_RPM` | route defaults (`120`/`30`/`20`) | Optional per-minute override |
| `IMPORTTRAIL_MAX_FILES` | `1000` (hosted) / unlimited (local) | Analysis file-count cap |
| `IMPORTTRAIL_MAX_BYTES` | `32000000` (hosted) / unlimited (local) | Analysis byte-size cap |
| `XDG_CACHE_HOME` | system cache (`/data/cache` in Docker) | Temporary/persistent storage for snapshots and SQLite search indexes |
| `IMPORTTRAIL_DATABASE_URL` | unset (uses SQLite) | Optional server-only PostgreSQL URL (e.g. Supabase Free pooler) for persistent Wiki pages, Wiki budgets, RPM pacing, and hashed AI Chat daily quotas |
| `IMPORTTRAIL_DB_POOL_MIN` / `IMPORTTRAIL_DB_POOL_MAX` | `1` / `4` | Conservative connection pool size for 512 MiB containers |
| `IMPORTTRAIL_DB_TIMEOUT_SECONDS` | `5` | Pool borrow and connection timeout |
| `IMPORTTRAIL_WIKI_RETENTION_DAYS` | `90` | Retention window for PostgreSQL Wiki pages and the Detailed Wiki cache |
| `IMPORTTRAIL_WIKI` | unset (`0`) | Set to `1` to enable optional Repository Wiki (**Beta**) |
| `IMPORTTRAIL_WIKI_DETAILED` | `0` | Add Detailed Wiki when `IMPORTTRAIL_WIKI=1` |
| `IMPORTTRAIL_WIKI_DETAILED_HINTS` | `0` | Let chat use cached structure hints independently of the UI switch |
| `IMPORTTRAIL_WIKI_MODEL` | First allowlisted Gemini model | Gemini model for optional Wiki generation. Requires a server-side key and enabled AI features |
| `IMPORTTRAIL_WIKI_DIR` | User cache location | SQLite Wiki directory. Persist this directory for cache reuse across restarts |
| `IMPORTTRAIL_WIKI_GUIDANCE` | unset (`0`) | Keep `0` (measured slightly worse on dev questions) |
| `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL` | unset (`0`) | Set to `1` for wider multi-hop retrieval (`32,000` char context) |
| `IMPORTTRAIL_CHAT_503_RETRIES` | unset (`0`) | Keep `0` to avoid double billing on ambiguous 503 responses |

Optional LLM provider keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) should **only** be injected at runtime via `--env-file` or your orchestrator's secret store. Never copy `.env` into a Docker image or commit it to Git.

## Detailed Wiki cache

The server stores a compressed structure separately from AI sections and diagrams. A structure hit still reads available generated sections. An entry can expire or be evicted before its next use. These defaults are in bytes.

| Variable | Default | Scope |
| --- | ---: | --- |
| `IMPORTTRAIL_WIKI_V2_MAX_ITEM_BYTES` | 512,000 | Individual section or diagram |
| `IMPORTTRAIL_WIKI_V2_MAX_STRUCTURE_BYTES` | 2,000,000 | Stored structure envelope |
| `IMPORTTRAIL_WIKI_V2_MAX_RAW_STRUCTURE_BYTES` | 20,000,000 | Uncompressed structure read limit |
| `IMPORTTRAIL_WIKI_V2_MAX_REPO_BYTES` | 10,000,000 | Per repository |
| `IMPORTTRAIL_WIKI_V2_MAX_BYTES` | 50,000,000 | Total Detailed Wiki cache |

These limits apply to the Wiki cache. Budget disk space separately for snapshots and indexes. If a page loads but the structure is always fresh, check the indexed files, storage volume and size limits before increasing any cap.

## Optional PostgreSQL persistence

On hosts with ephemeral storage, configure PostgreSQL to retain Wiki structures, generated content and usage counters across deployments.

1. Use the supplied Docker image or install `python -m pip install -e ".[postgres]"` from the checkout.
2. Provision a database. On first connection ImportTrail applies the bundled [initial schema](../src/importtrail/rag/migrations/001_initial.sql) and [Detailed Wiki migration](../src/importtrail/rag/migrations/002_wiki_v2.sql). The database role needs permission to apply pending migrations.
3. Obtain the connection URI from your database provider. Keep credentials in your deployment's secret store. The example below uses a PostgreSQL pooler.
4. Set these **server-only** environment variables on Render:
   ```text
   IMPORTTRAIL_HOSTED=1
   IMPORTTRAIL_WORKERS=1
   IMPORTTRAIL_DATABASE_URL=postgresql://postgres.<ref>:<password>@<pooler-host>:6543/postgres?sslmode=require
   IMPORTTRAIL_DB_POOL_MIN=1
   IMPORTTRAIL_DB_POOL_MAX=4
   IMPORTTRAIL_WIKI=1
   IMPORTTRAIL_WIKI_DETAILED=1
   IMPORTTRAIL_WIKI_DETAILED_HINTS=0
   IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1
   IMPORTTRAIL_WIKI_GUIDANCE=0
   IMPORTTRAIL_CHAT_503_RETRIES=0
   IMPORTTRAIL_WIKI_MODEL=gemini-3.1-flash-lite
   ```
5. Do **not** install or expose `IMPORTTRAIL_DATABASE_URL` in frontend code or `VITE_*` variables.

### What Is Stored (and Never Stored)

- **Stored in PostgreSQL:** compressed Detailed Wiki structures, generated sections and diagrams, Quick Wiki pages and metadata (citation `code` is **stripped** before write and re-sliced locally from the temporary repository snapshot when viewed), public-repo verification timestamps, Wiki daily token/request budgets, 60-second RPM call timestamps, and **SHA-256 hashed** AI Chat daily quota counters.
- **Never stored in PostgreSQL:** raw repository source code, API keys, raw prompts, or chat history.
- **Kept in temporary local storage:** GitHub snapshots, source files, and SQLite FTS5/GraphRAG search indexes.
- **Fail-closed guarantee:** When `IMPORTTRAIL_DATABASE_URL` is configured but PostgreSQL is unavailable (or `psycopg` is missing), AI generation and Wiki generation return **`HTTP 503`** — ImportTrail never resets quotas or silently falls back to SQLite.
- **Local / CLI / SDK default:** Leave `IMPORTTRAIL_DATABASE_URL` unset to keep SQLite with zero PostgreSQL dependency.
- **Cleanup policy:** Automatic on write + callable via `importtrail.rag.postgres.cleanup_stale_rows()` — prunes expired `chat_daily_quotas` (`day < today`), `wiki_calls` (`> 60s`), `wiki_usage` (`> 30d`), `wiki_pages` (`> IMPORTTRAIL_WIKI_RETENTION_DAYS`, default `90d`, plus LRU cap at `100M` chars), and `wiki_public_repos` (`> 7d`).

## Health Check

```bash
curl http://127.0.0.1:8000/api/health
```

Returns `{"status":"ok","version":"0.6.2","hosted":true,"storage":"postgres"}` (or `"sqlite"` when `IMPORTTRAIL_DATABASE_URL` is unset) without exposing secrets, database URLs, environment variables, or host filesystem paths.

The health response reports the configured storage mode. It does not query the database or identify a Git commit. To check persistence, load the same indexed snapshot from two sessions and inspect `cache.source` and `cache.status` in `POST /api/wiki/v2`. A matching second load should report `postgres` and `hit` if the entry fits and remains valid.

## Security Notes

- In-memory rate limiting and snapshot active-reader holds are **per-process**, so `importtrail-serve` enforces `IMPORTTRAIL_WORKERS=1`. To scale horizontally across multiple workers or replicas, place a shared store/lock (e.g., Redis) in front of the service.
- Prompt-injection framing in `qa.py` is **defense-in-depth**, not a guarantee against adversarial code comments or model misbehavior. Strict citation verification and per-question remote consent remain the primary guardrails.
- Hosted mode (`IMPORTTRAIL_HOSTED=1`) is verified in Docker to reject local filesystem analysis (`POST /api/analyze` with `{"path":"/tmp"}`) with `HTTP 403`.

## Reproducible Graph Layout Benchmark

```bash
cd frontend
npm run bench
```

Runs a warmup pass followed by 5 trials across 100, 300, and 500 nodes and prints median initial layout time and median selection-update time.
