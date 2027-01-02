"""Unit and integration tests for Phase DW-7.3 opt-in DW-6.1 Wiki-to-Chat hints."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import base64
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest

from importtrail.rag import config as rag_config
from importtrail.rag import qa, wiki, wiki_v2_cache, wiki_v2_hints
from importtrail.rag.graph_retrieval import _QUERY_TERMS_CACHE_MAX_LEN, _query_terms, _query_terms_cached
from importtrail.rag.llm import LLMMessage
from importtrail.rag.service import index_codebase_lexical, open_lexical_index
from importtrail.rag.storage import SQLiteIndex
from importtrail.resolver import RESOLVER_VERSION


class _RecordingLLM:
    name = "mock"
    model = "mock-model"
    is_remote = False

    def __init__(self) -> None:
        self.calls = 0
        self.last_messages: tuple[LLMMessage, ...] = ()

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        self.calls += 1
        self.last_messages = messages
        return '{"answer": "Verified [E1].", "citations": ["E1"]}'


def _make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(
        json.dumps({"name": "billing-demo", "version": "1.0.0", "main": "src/index.js"}),
        encoding="utf-8",
    )
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "routes.js").write_text(
        "import { calculateInvoice } from './invoice.js';\n"
        "export function handleInvoiceRoute(req, res) {\n"
        "  const total = calculateInvoice(req.body.items);\n"
        "  return res.json({ total });\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "invoice.js").write_text(
        "import { applyDiscount } from './discount.js';\n"
        "export function calculateInvoice(items) {\n"
        "  const subtotal = items.reduce((s, item) => s + item.price, 0);\n"
        "  return applyDiscount(subtotal);\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "discount.js").write_text(
        "export function applyDiscount(amount) {\n"
        "  if (amount >= 100) return amount * 0.9;\n"
        "  return amount;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "audit.js").write_text(
        "export function recordAuditEntry(event) {\n"
        "  return { event, recorded: true };\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "other.js").write_text(
        "export function formatCurrencyLabel(value) {\n"
        "  return `$${Number(value).toFixed(2)}`;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return root


def _index_repo(repo: Path, tmp_path: Path) -> SQLiteIndex:
    db_path = tmp_path / f"{repo.name}.sqlite3"
    index_codebase_lexical(repo, database_path=db_path)
    idx = open_lexical_index(repo, database_path=db_path)
    assert len(idx.list_files()) >= 5
    return idx


def _seed_structure(
    index: SQLiteIndex,
    *,
    repo_override: str | None = None,
    fp_override: str | None = None,
    resolver_override: str = RESOLVER_VERSION,
    include_audit_in_invoice: bool = True,
) -> tuple[str, str, str]:
    root = Path(index.metadata.repository_root)
    with index.snapshot():
        indexed = index.list_files()
    hashes = {f.path: f.content_hash for f in indexed}
    snap_id = qa.compute_snapshot_id(index)
    key = wiki.repository_key(root, snap_id)
    fp = fp_override or wiki_v2_cache.manifest_fingerprint(hashes)
    files = ["src/routes.js", "src/invoice.js", "src/discount.js"]
    if include_audit_in_invoice:
        files.append("src/audit.js")
    structure = {
        "mode": "detailed",
        "commit": key.commit,
        "edges": [
            ["src/routes.js", "src/invoice.js", "call", "http", "logic", "calculateInvoice", 3],
            ["src/invoice.js", "src/discount.js", "call", "logic", "logic", "applyDiscount", 4],
            ["src/invoice.js", "src/audit.js", "http_route", "logic", "infra", "audit", 4],
        ],
        "pages": [
            {
                "page_id": "overview",
                "title": "Overview",
                "domain": "Overview",
                "level": 1,
                "files": ["src/other.js"],
                "shared_files": [],
                "routes": [],
                "sections": [],
            },
            {
                "page_id": "feat-billing",
                "title": "Invoice Discount Calculation",
                "domain": "Billing",
                "level": 2,
                "files": files,
                "shared_files": ["src/discount.js"],
                "routes": ["POST /api/invoices"],
                "sections": [
                    {
                        "section_id": "feat-billing:symbols",
                        "table": {
                            "rows": [
                                {"symbol": "calculateInvoice"},
                                {"symbol": "applyDiscount"},
                            ]
                        },
                    }
                ],
            },
        ],
    }
    wiki_v2_cache.store_structure(
        repo=repo_override or key.repo,
        commit_sha=key.commit,
        fingerprint=fp,
        payload=structure,
        resolver=resolver_override,
    )
    return key.repo, key.commit, fp


@pytest.fixture(autouse=True)
def _isolated_wiki_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_cache"))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    monkeypatch.delenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", raising=False)
    monkeypatch.delenv("IMPORTTRAIL_WIKI", raising=False)
    wiki_v2_hints.clear_hint_cache()
    yield
    wiki_v2_hints.clear_hint_cache()


def test_disabled_by_default_matches_exact_parity(tmp_path: Path):
    repo = _make_repo(tmp_path / "repo_default")
    idx = _index_repo(repo, tmp_path)
    _seed_structure(idx)
    assert rag_config.detailed_wiki_hints_enabled() is False

    res = wiki_v2_hints.query_detailed_wiki_hints(
        idx,
        "how does invoice discount work",
        snapshot_id=qa.compute_snapshot_id(idx),
        valid_paths={"src/routes.js", "src/invoice.js", "src/discount.js", "src/audit.js"},
    )
    assert res.status == "disabled"
    assert res.hint_files == ()
    assert wiki_v2_hints.hint_cache_size() == 0

    preview = qa.preview_codebase_evidence(
        idx, "how does invoice discount work", retrieval="lexical_graph",
        provider="mock", model="mock-model",
    )
    assert preview.status == "ready"
    assert all(item["reason"] != "wiki_structure_hint" for item in preview.evidence)


def test_deterministic_hits_hinglish_and_generic_downweight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path / "repo_hints")
    idx = _index_repo(repo, tmp_path)
    _seed_structure(idx)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    valid = {f.path for f in idx.list_files()}

    # Hinglish phrasing must resolve to Invoice Discount Calculation, NOT generic Overview.
    res = wiki_v2_hints.query_detailed_wiki_hints(
        idx,
        "invoice discount kaise kaam karta hai",
        snapshot_id=qa.compute_snapshot_id(idx),
        valid_paths=valid,
        seed_paths=("src/routes.js",),
    )
    assert res.status == "hit"
    assert "Invoice Discount Calculation" in res.matched_features
    assert "Overview" not in res.matched_features
    assert "src/discount.js" in res.hint_files
    assert "POST /api/invoices" in res.route_hints
    assert res.cache_hit is False

    # Second query hits bounded in-memory compact hint LRU.
    res2 = wiki_v2_hints.query_detailed_wiki_hints(
        idx,
        "calculateInvoice discount logic",
        snapshot_id=qa.compute_snapshot_id(idx),
        valid_paths=valid,
    )
    assert res2.status == "hit"
    assert res2.cache_hit is True
    assert wiki_v2_hints.hint_cache_size() == 1


def test_no_cache_stale_corrupt_resolver_and_cross_repo_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_a = _make_repo(tmp_path / "repo_a")
    repo_b = _make_repo(tmp_path / "repo_b")
    idx_a = _index_repo(repo_a, tmp_path)
    idx_b = _index_repo(repo_b, tmp_path)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    valid_a = {f.path for f in idx_a.list_files()}
    valid_b = {f.path for f in idx_b.list_files()}

    # 1. No cache -> clean miss (never auto-builds a Wiki!).
    assert wiki_v2_hints.query_detailed_wiki_hints(
        idx_a, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx_a), valid_paths=valid_a
    ).status == "miss"

    # 2. Stale fingerprint -> rejected.
    _seed_structure(idx_a, fp_override="stale_fp_000000000000000")
    assert wiki_v2_hints.query_detailed_wiki_hints(
        idx_a, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx_a), valid_paths=valid_a
    ).status == "miss"

    # 3. Resolver version mismatch -> rejected.
    _seed_structure(idx_a, resolver_override="old-resolver-v0")
    assert wiki_v2_hints.query_detailed_wiki_hints(
        idx_a, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx_a), valid_paths=valid_a
    ).status == "miss"

    # 4. Cross-repo isolation: repo_a cache must never leak into repo_b.
    _seed_structure(idx_a)
    assert wiki_v2_hints.query_detailed_wiki_hints(
        idx_b, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx_b), valid_paths=valid_b
    ).status == "miss"

    # 5. Corrupted compressed payload in SQLite -> recovered cleanly as miss.
    db_path = Path(os.environ["IMPORTTRAIL_WIKI_DIR"]) / "wiki.sqlite3"
    conn = sqlite3.connect(db_path)
    bad = json.dumps({"encoding": "gzip+b64", "v": wiki_v2_cache.STRUCTURE_CACHE_VERSION, "data": base64.b64encode(gzip.compress(b"{bad json")).decode()})
    conn.execute("UPDATE wiki_v2_manifests SET body = ?", (bad,))
    conn.commit()
    conn.close()
    wiki_v2_hints.clear_hint_cache()
    assert wiki_v2_hints.query_detailed_wiki_hints(
        idx_a, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx_a), valid_paths=valid_a
    ).status == "miss"


def test_consent_digest_and_primary_hit_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path / "repo_consent")
    idx = _index_repo(repo, tmp_path)
    _seed_structure(idx, include_audit_in_invoice=True)

    # Baseline preview without hints.
    prev_off = qa.preview_codebase_evidence(
        idx, "how does calculateInvoice work", retrieval="lexical_graph",
        provider="mock", model="mock-model", limit=4,
    )
    assert prev_off.status == "ready"
    top_off_path = prev_off.evidence[0]["path"]

    # Enable DW-7.3 opt-in hints: selective mode skips redundant hints when evidence is complete.
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    prev_sel = qa.preview_codebase_evidence(
        idx, "how does calculateInvoice work", retrieval="lexical_graph",
        provider="mock", model="mock-model", limit=4,
    )
    assert prev_sel.status == "ready"
    assert prev_sel.evidence[0]["path"] == top_off_path
    assert prev_sel.evidence_digest == prev_off.evidence_digest

    # Unconditional mode adds src/audit.js, changing the digest and invalidating prior consent.
    bundle_uncond = qa._build_evidence_bundle(
        idx, "how does calculateInvoice work", None, retrieval="lexical_graph",
        history=(), limit=4, max_context_chars=12_000, max_input_tokens=None,
        direction=None, max_hops=2, seed_limit=5, context_limit=20, file_limit=50,
        hint_chunk_ids=(), repo_scope=str(repo),
        force_wiki_hints=True, wiki_hint_strategy="unconditional",
    )
    assert bundle_uncond.status == "ready"
    assert bundle_uncond.evidence[0]["path"] == top_off_path
    assert bundle_uncond.evidence_digest != prev_off.evidence_digest
    assert any(it.get("reason") == "wiki_structure_hint" for it in bundle_uncond.evidence)

    # Matching stale prev_off digest against unconditional bundle fails closed.
    llm = _RecordingLLM()
    monkeypatch.setattr(qa, "_build_evidence_bundle", lambda *a, **kw: bundle_uncond)
    with pytest.raises(qa.ConsentMismatchError):
        qa.ask_codebase(
            idx, "how does calculateInvoice work", None, llm,
            retrieval="lexical_graph",
            expected_snapshot_id=prev_off.snapshot_id,
            expected_evidence_digest=prev_off.evidence_digest,
            expected_consent_digest=prev_off.consent_digest,
            require_preview_consent=True,
        )
    assert llm.calls == 0

    # Matching fresh consent digest succeeds with zero drift.
    fresh_consent = qa.compute_consent_digest(
        repo_scope=str(repo),
        snapshot_id=bundle_uncond.snapshot_id or "",
        evidence_digest=bundle_uncond.evidence_digest or "",
        question="how does calculateInvoice work",
        history=(),
        provider="mock",
        model="mock-model",
        semantic=bundle_uncond.semantic,
    )
    ans = qa.ask_codebase(
        idx, "how does calculateInvoice work", None, llm,
        retrieval="lexical_graph",
        expected_snapshot_id=bundle_uncond.snapshot_id,
        expected_evidence_digest=bundle_uncond.evidence_digest,
        expected_consent_digest=fresh_consent,
        require_preview_consent=True,
    )
    assert ans.status == "answered"
    assert llm.calls == 1


def test_optional_ai_summary_is_tertiary_and_marker_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path / "repo_ai_sec")
    idx = _index_repo(repo, tmp_path)
    repo_key, commit_sha, _fp = _seed_structure(idx)
    wiki_v2_cache.store_section(
        repo=repo_key,
        commit_sha=commit_sha,
        feature_id="feat-billing",
        section_id="feat-billing:overview",
        cache_key="ck-test-1",
        body={"summary": "Synthetic cached summary [E9].", "explanation": "Details", "citations": []},
        model="mock-model",
        resolver=RESOLVER_VERSION,
    )
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    valid = {f.path for f in idx.list_files()}

    # Default call does NOT pull AI summaries.
    det_only = wiki_v2_hints.query_detailed_wiki_hints(
        idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx), valid_paths=valid,
        model="mock-model", include_ai_summaries=False,
    )
    assert det_only.status == "hit"
    assert det_only.ai_summaries == ()

    # Explicit tertiary opt-in strips [E#] markers and stays bounded.
    with_ai = wiki_v2_hints.query_detailed_wiki_hints(
        idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx), valid_paths=valid,
        model="mock-model", include_ai_summaries=True,
    )
    assert with_ai.status == "hit"
    assert len(with_ai.ai_summaries) == 1
    assert "[E9]" not in with_ai.ai_summaries[0]
    assert "Synthetic cached summary" in with_ai.ai_summaries[0]


def test_bounded_lru_and_concurrency_and_query_terms_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    repo_specs: list[tuple[Path, Path]] = []
    for i in range(6):
        repo = _make_repo(tmp_path / f"lru_repo_{i}")
        db_path = tmp_path / f"{repo.name}.sqlite3"
        idx = _index_repo(repo, tmp_path)
        _seed_structure(idx)
        repo_specs.append((repo, db_path))

    def _query(spec: tuple[Path, Path]) -> str:
        repo, db_path = spec
        with open_lexical_index(repo, database_path=db_path) as idx:
            valid = {f.path for f in idx.list_files()}
            return wiki_v2_hints.query_detailed_wiki_hints(
                idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx), valid_paths=valid
            ).status

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_query, repo_specs))
    assert all(s == "hit" for s in statuses)
    assert wiki_v2_hints.hint_cache_size() <= wiki_v2_hints._MAX_CACHED_INDEXES

    # Long strings (>512 chars) must NOT enter _query_terms_cached LRU.
    _query_terms_cached.cache_clear()
    before = _query_terms_cached.cache_info().currsize
    long_body = "function alphaBetaGamma() { return 1; }\n" * 30
    assert len(long_body) > _QUERY_TERMS_CACHE_MAX_LEN
    toks = _query_terms(long_body)
    assert "alpha" in toks
    assert _query_terms_cached.cache_info().currsize == before


def test_postgres_structure_hints_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pg_url = os.environ.get("IMPORTTRAIL_TEST_DATABASE_URL", "").strip()
    if not pg_url:
        pytest.skip("IMPORTTRAIL_TEST_DATABASE_URL not configured")
    from importtrail.rag import postgres as pg

    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", pg_url)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    pg.close_pool()
    try:
        repo = _make_repo(tmp_path / "pg_hint_repo")
        idx = _index_repo(repo, tmp_path)
        repo_key, commit_sha, fp = _seed_structure(idx)
        valid = {f.path for f in idx.list_files()}

        # Cold read from PostgreSQL.
        res1 = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx), valid_paths=valid
        )
        assert res1.status == "hit"
        assert res1.cache_hit is False
        assert "src/discount.js" in res1.hint_files

        # Simulate process restart (clear in-memory LRU and reset PG pool).
        wiki_v2_hints.clear_hint_cache()
        pg.close_pool()
        res2 = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx), valid_paths=valid
        )
        assert res2.status == "hit"
        assert res2.cache_hit is False
        assert "src/discount.js" in res2.hint_files

        # Stale commit/fingerprint check still rejects cleanly on PG.
        assert wiki_v2_hints.query_detailed_wiki_hints(
            idx, "invoice discount", snapshot_id=qa.compute_snapshot_id(idx),
            valid_paths=set(),
        ).hint_files == ()

        # Clean up test row.
        wiki_v2_cache.purge_repo(repo_key)
    finally:
        pg.close_pool()
