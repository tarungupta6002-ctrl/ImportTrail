# syntax=docker/dockerfile:1

FROM node:22-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/data/cache \
    IMPORTTRAIL_HOST=0.0.0.0 \
    IMPORTTRAIL_PORT=8000 \
    IMPORTTRAIL_WORKERS=1 \
    IMPORTTRAIL_HOSTED=1 \
    IMPORTTRAIL_STATIC_DIR=/app/static

WORKDIR /app

RUN groupadd --system --gid 10001 importtrail \
    && useradd --system --uid 10001 --gid importtrail --home-dir /nonexistent --shell /usr/sbin/nologin importtrail \
    && mkdir -p /data/cache \
    && chown -R importtrail:importtrail /data/cache

COPY pyproject.toml LICENSE MANIFEST.in README.md README.pypi.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres]"

COPY --from=frontend-build --chown=importtrail:importtrail /build/frontend/dist /app/static

USER importtrail
VOLUME ["/data/cache"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["importtrail-serve"]
