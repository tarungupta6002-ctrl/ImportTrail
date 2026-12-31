# Deployment & Docker Guide

ImportTrail ships with a multi-stage `Dockerfile`, a hosted-mode default `docker-compose.yml`, and a loopback override `docker-compose.local.yml`.

## Quick Start (Hosted Mode — Default)

Hosted mode disables local filesystem repository paths (`IMPORTTRAIL_HOSTED=1`) and only permits session-isolated public GitHub snapshots.

```bash
docker compose up --build
```

The container runs as a non-root user (`importtrail`, UID `10001`) with a read-only root filesystem, dropped Linux capabilities (`cap_drop: [ALL]`), `no-new-privileges:true`, a persistent cache volume at `/data/cache`, and a health check against `/api/health`.

By default `docker-compose.yml` binds `127.0.0.1:8000:8000` so you can place a TLS-terminating reverse proxy (Caddy, nginx, or Traefik) in front of it.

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
| `IMPORTTRAIL_WIKI_RETENTION_DAYS` | `90` | Days to retain cached Wiki pages in PostgreSQL before cleanup |
| `IMPORTTRAIL_WIKI` | unset (`0`) | Set to `1` to enable optional Repository Wiki (**Beta**) |
| `IMPORTTRAIL_WIKI_GUIDANCE` | unset (`0`) | Keep `0` (measured slightly worse on dev questions) |
| `IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL` | unset (`0`) | Set to `1` for wider multi-hop retrieval (`32,000` char context) |
| `IMPORTTRAIL_CHAT_503_RETRIES` | unset (`0`) | Keep `0` to avoid double billing on ambiguous 503 responses |

Optional LLM provider keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) should **only** be injected at runtime via `--env-file` or your orchestrator's secret store. Never copy `.env` into a Docker image or commit it to Git.

## Optional PostgreSQL Persistence (Supabase Free on Render Free)

On Render Free, the container filesystem is ephemeral — restarts wipe local SQLite files. To keep generated Wiki pages, Wiki budgets, RPM windows, and AI Chat daily quotas across restarts **without** a paid Render disk:

1. Create a **Supabase Free** project.
2. Open **SQL Editor** and run [`src/importtrail/rag/migrations/001_initial.sql`](../src/importtrail/rag/migrations/001_initial.sql) (ImportTrail also runs this idempotently on first DB connection).
3. Copy the **Transaction Pooler** URI (port `6543`, IPv4-compatible for Render) from **Connect → Connection string** and append `?sslmode=require`.
4. Set these **server-only** environment variables on Render:
   ```text
   IMPORTTRAIL_HOSTED=1
   IMPORTTRAIL_WORKERS=1
   IMPORTTRAIL_DATABASE_URL=postgresql://postgres.<ref>:<password>@<pooler-host>:6543/postgres?sslmode=require
   IMPORTTRAIL_DB_POOL_MIN=1
   IMPORTTRAIL_DB_POOL_MAX=4
   IMPORTTRAIL_WIKI=1
   IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1
   IMPORTTRAIL_WIKI_GUIDANCE=0
   IMPORTTRAIL_CHAT_503_RETRIES=0
   IMPORTTRAIL_WIKI_MODEL=gemini-3.1-flash-lite
   ```
5. Do **not** install or expose `IMPORTTRAIL_DATABASE_URL` in frontend code or `VITE_*` variables.

### What Is Stored (and Never Stored)

- **Stored in PostgreSQL:** generated Wiki prose/metadata (citation `code` is **stripped** before write and re-sliced locally from the temporary repository snapshot when viewed), public-repo verification timestamps, Wiki daily token/request budgets, 60-second RPM call timestamps, and **SHA-256 hashed** AI Chat daily quota counters.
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
