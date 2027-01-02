"""Regression tests for Phase DW-7.2: sufficiency hardening, memoization, and generic ranking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.rag import experimental, qa, retrieval
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _make_sample_app(root: Path) -> Path:
    (root / "src" / "auth").mkdir(parents=True)
    (root / "src" / "utils").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"name": "sample-widget-app"}), encoding="utf-8")
    (root / "src" / "auth" / "service.ts").write_text(
        "export function authenticateUser(email: string, password: string) {\n"
        "  if (!email || !password) throw new Error('missing credentials');\n"
        "  return { token: 'jwt-signed', email };\n"
        "}\n"
        "export function verifySessionToken(token: string) {\n"
        "  return token.startsWith('jwt-');\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "auth" / "index.ts").write_text(
        "export { authenticateUser, verifySessionToken } from './service';\n",
        encoding="utf-8",
    )
    (root / "tests" / "auth.test.ts").write_text(
        "import { authenticateUser } from '../src/auth/service';\n"
        "test('authenticateUser checks credentials and password token', () => {\n"
        "  expect(authenticateUser('a@b.c', 'secret')).toBeTruthy();\n"
        "});\n",
        encoding="utf-8",
    )
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


def test_hinglish_lowercase_aliases_and_single_absent_term_do_not_falsely_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    db = _make_sample_app(tmp_path)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        for query in (
            "authenticateUser kaise kaam karta hai aur token verify kaise hota hai?",
            "how does lowercase authentication verify session token?",
            "how does verifySessionToken validate JWT credentials in FooBarService?",
            "how does auth authentication handle missing credentials?",
        ):
            prev = qa.preview_codebase_evidence(idx, query, retrieval="lexical_graph", max_context_chars=32000)
            assert prev.status == "ready", f"Unexpected false refusal for: {query!r} ({prev.abstention_reason})"
            assert any(it["path"] == "src/auth/service.ts" for it in prev.evidence)


def test_absent_dotted_and_multi_proper_nouns_abstain_with_honest_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    db = _make_sample_app(tmp_path)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        for query in (
            "How does this app render server-side Next.js API routes?",
            "How does this API process GraphQL mutations with Apollo Server?",
        ):
            prev = qa.preview_codebase_evidence(idx, query, retrieval="lexical_graph", max_context_chars=32000)
            assert prev.status == "insufficient_evidence"
        # Insufficient evidence wording must not claim proven absence.
        assert "does not prove the behavior is absent" in qa._INSUFFICIENT


def test_test_files_excluded_without_test_intent_and_kept_with_test_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    db = _make_sample_app(tmp_path)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        prod_prev = qa.preview_codebase_evidence(
            idx, "How does authenticateUser verify credentials and token?",
            retrieval="lexical_graph", max_context_chars=32000,
        )
        assert prod_prev.status == "ready"
        assert all("tests/" not in it["path"] for it in prod_prev.evidence)
        assert prod_prev.evidence[0]["path"] == "src/auth/service.ts"

        test_prev = qa.preview_codebase_evidence(
            idx, "Which test verifies authenticateUser credentials?",
            retrieval="lexical_graph", max_context_chars=32000,
        )
        assert test_prev.status == "ready"
        assert any("tests/" in it["path"] for it in test_prev.evidence)


def test_fresh_paths_memo_shares_single_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _make_sample_app(tmp_path)
    calls = 0
    orig = retrieval.sha256

    def _spy(data=b""):
        nonlocal calls
        calls += 1
        return orig(data)

    monkeypatch.setattr(retrieval, "sha256", _spy)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        with idx.snapshot():
            files = idx.list_files()
        with retrieval.fresh_paths_memo():
            r1 = retrieval._fresh_paths(tmp_path, files)
            first_calls = calls
            r2 = retrieval._fresh_paths(tmp_path, files)
            r3 = retrieval._fresh_paths(tmp_path, files)
        assert r1 == r2 == r3
        assert first_calls > 0
        assert calls == first_calls
