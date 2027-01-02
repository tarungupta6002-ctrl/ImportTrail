"""Regression tests for generic whole-token specificity and stemming collision guards."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from importtrail.rag import qa
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _init_git_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


def test_redis_does_not_match_redirect_or_rendered_editor_via_stemming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "0")
    repo = tmp_path / "notes_app"
    db = _init_git_repo(
        repo,
        {
            "package.json": json.dumps({"name": "notes-app"}),
            "src/auth.ts": (
                "export function redirectAfterLogin(res: any) {\n"
                "  return res.redirect('/dashboard');\n"
                "}\n"
            ),
            "src/editor.tsx": (
                "export function renderedEditor(note: string) {\n"
                "  return note.trim();\n"
                "}\n"
            ),
            "src/sync.ts": (
                "export function syncNoteEvents(events: string[], cache: Map<string, string>) {\n"
                "  return events.map((e) => cache.get(e) || e);\n"
                "}\n"
            ),
        },
    )
    with open_lexical_index(repo, database_path=db) as idx:
        neg = qa.preview_codebase_evidence(
            idx,
            "Where does notes publish note sync events to Kafka and cache them in Redis?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
            max_input_tokens=8000,
        )
        assert neg.status == "insufficient_evidence"
        assert neg.evidence == ()
        assert neg.input_tokens_estimate == 0


@pytest.mark.parametrize(
    "label,source_snippet",
    [
        ("camelCase", "export const redisClient = { get: (k: string) => k };\nexport function cacheSyncEvent(k: string) { return redisClient.get(k); }\n"),
        ("snake_case", "export const use_redis_cache = (k: string) => k;\nexport function cacheSyncEvent(k: string) { return use_redis_cache(k); }\n"),
        ("dotted", "export const cache = { redis: { get: (k: string) => k } };\nexport function cacheSyncEvent(k: string) { return cache.redis.get(k); }\n"),
        ("package_name", "import { Store } from 'rate-limit-redis';\nexport function cacheSyncEvent(k: string) { return new Store(k); }\n"),
    ],
)
def test_legitimate_identifier_and_package_forms_still_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, source_snippet: str,
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "0")
    repo = tmp_path / f"pos_{label}"
    db = _init_git_repo(
        repo,
        {
            "package.json": json.dumps({"name": f"pos-{label}"}),
            "src/cache.ts": source_snippet,
        },
    )
    with open_lexical_index(repo, database_path=db) as idx:
        pos = qa.preview_codebase_evidence(
            idx,
            "How does cacheSyncEvent fetch entries from Redis?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
            max_input_tokens=8000,
        )
        assert pos.status == "ready", f"Expected ready for {label}, got {pos.status}"
        assert any(e["path"] == "src/cache.ts" for e in pos.evidence)
