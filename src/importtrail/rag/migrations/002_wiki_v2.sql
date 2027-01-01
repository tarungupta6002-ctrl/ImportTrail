-- ImportTrail additive migration v2: Detailed Wiki (Phase DW-2) incremental cache.
-- 100% additive and backward compatible with schema v1 / Quick Wiki tables.
-- Stores ONLY: manifest metadata, section prose/citations (citation code STRIPPED),
-- and validated diagram IRs (citation code STRIPPED).
-- Never stores raw repository source, API keys, raw prompts, or chat history.

CREATE TABLE IF NOT EXISTS wiki_v2_manifests (
    repo TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    discovery_version TEXT NOT NULL,
    resolver TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    body TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    created_at DOUBLE PRECISION NOT NULL,
    last_accessed_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (repo, commit_sha, discovery_version)
);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_manifests_reuse
    ON wiki_v2_manifests (repo, fingerprint, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_manifests_lru
    ON wiki_v2_manifests (repo, last_accessed_at ASC);

CREATE TABLE IF NOT EXISTS wiki_v2_sections (
    repo TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    feature_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    model TEXT NOT NULL,
    resolver TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    body TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    created_at DOUBLE PRECISION NOT NULL,
    last_accessed_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (repo, commit_sha, section_id)
);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_sections_reuse
    ON wiki_v2_sections (repo, cache_key, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_sections_lru
    ON wiki_v2_sections (repo, last_accessed_at ASC);

CREATE TABLE IF NOT EXISTS wiki_v2_diagrams (
    repo TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    section_id TEXT NOT NULL,
    diagram_type TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    model TEXT NOT NULL,
    resolver TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    created_at DOUBLE PRECISION NOT NULL,
    last_accessed_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (repo, commit_sha, section_id, diagram_type)
);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_diagrams_reuse
    ON wiki_v2_diagrams (repo, cache_key, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_wiki_v2_diagrams_lru
    ON wiki_v2_diagrams (repo, last_accessed_at ASC);

INSERT INTO schema_migrations (version)
VALUES (2)
ON CONFLICT (version) DO NOTHING;
