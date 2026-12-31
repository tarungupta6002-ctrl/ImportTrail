-- ImportTrail optional PostgreSQL schema (Supabase Free compatible)
-- Stores ONLY: generated Wiki metadata/prose (never raw source code),
-- public-repo verification timestamps, Wiki budgets/RPM windows, and
-- hashed AI Chat daily quota counters.
-- Never stores raw repository source, API keys, raw prompts, or chat history.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_daily_quotas (
    day TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('global', 'ip', 'session')),
    key_hash TEXT NOT NULL,
    count INTEGER NOT NULL CHECK (count >= 0),
    updated_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (day, scope, key_hash)
);

CREATE INDEX IF NOT EXISTS idx_chat_daily_quotas_cleanup
    ON chat_daily_quotas (day, scope, updated_at DESC);

CREATE TABLE IF NOT EXISTS wiki_pages (
    repo TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    page_id TEXT NOT NULL,
    digest TEXT NOT NULL,
    model TEXT NOT NULL,
    resolver TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (repo, commit_sha, page_id)
);

CREATE INDEX IF NOT EXISTS idx_wiki_pages_lookup
    ON wiki_pages (repo, digest, commit_sha, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_wiki_pages_created
    ON wiki_pages (created_at ASC);

CREATE TABLE IF NOT EXISTS wiki_public_repos (
    repo TEXT PRIMARY KEY,
    checked_at DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS wiki_usage (
    day TEXT NOT NULL,
    scope TEXT NOT NULL,
    requests INTEGER NOT NULL CHECK (requests >= 0),
    tokens INTEGER NOT NULL CHECK (tokens >= 0),
    last_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (day, scope)
);

CREATE TABLE IF NOT EXISTS wiki_calls (
    id BIGSERIAL PRIMARY KEY,
    at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wiki_calls_at
    ON wiki_calls (at);

INSERT INTO schema_migrations (version)
VALUES (1)
ON CONFLICT (version) DO NOTHING;
