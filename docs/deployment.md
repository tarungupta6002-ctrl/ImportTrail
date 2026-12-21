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
| `XDG_CACHE_HOME` | system cache (`/data/cache` in Docker) | Persistent storage for snapshots and SQLite indexes |

Optional LLM provider keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) should **only** be injected at runtime via `--env-file` or your orchestrator's secret store. Never copy `.env` into a Docker image or commit it to Git.

## Health Check

```bash
curl http://127.0.0.1:8000/api/health
```

Returns `{"status":"ok","version":"0.6.2","hosted":true}` without exposing secrets, environment variables, or host filesystem paths.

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
