"""Regression tests for Phase DW-6.1: persistent gzip structure cache, batch AI reads & single-flight."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sqlite3
import threading

import pytest

from importtrail.rag import postgres, wiki_discover, wiki_v2, wiki_v2_cache
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _build_sample_repo(root: Path) -> Path:
    (root / "src" / "orders").mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"name": "dw61-demo"}), encoding="utf-8")
    (root / "src" / "orders" / "service.ts").write_text(
        "export function validateOrder(amount: number): boolean {\n"
        "  if (amount <= 0) {\n"
        "    throw new Error('UNIQUE_SECRET_SOURCE_SENTINEL');\n"
        "  }\n"
        "  return true;\n"
        "}\n"
        "export function createOrder(amount: number) {\n"
        "  validateOrder(amount);\n"
        "  return { ok: true, amount };\n"
        "}\n",
        encoding="utf-8",
    )
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


def test_sqlite_structure_cache_hit_restart_refresh_privacy_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    store = tmp_path / "wiki_store"
    repo.mkdir()
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(store))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    db = _build_sample_repo(repo)
    model = "gemini-3.1-flash-lite"

    # 1. Cold miss -> builds & persists compressed structure WITHOUT raw source code!
    with open_lexical_index(repo, database_path=db) as idx:
        cold = wiki_v2.read_detailed_wiki_cached(idx, model=model)
        assert cold["cache"]["status"] == "miss"
        assert cold["cache"]["source"] == "sqlite"
        assert len(cold["pages"]) >= 2

        # Decompress stored SQLite envelope and assert zero raw source leaked!
        con = sqlite3.connect(store / "wiki.sqlite3")
        row = con.execute(
            "SELECT body FROM wiki_v2_manifests WHERE discovery_version=?",
            (wiki_v2_cache.STRUCTURE_CACHE_VERSION,),
        ).fetchone()
        con.close()
        assert row is not None
        env = json.loads(row[0])
        assert env["encoding"] == "gzip+b64"
        raw_text = gzip.decompress(base64.b64decode(env["data"])).decode("utf-8")
        assert "UNIQUE_SECRET_SOURCE_SENTINEL" not in raw_text
        assert '"code"' not in raw_text

    # 2. Warm hit after restart (reopen index) -> MUST NOT invoke discover_repository()!
    disc_calls = 0
    orig_discover = wiki_discover.discover_repository

    def _spy_discover(*args, **kwargs):
        nonlocal disc_calls
        disc_calls += 1
        return orig_discover(*args, **kwargs)

    monkeypatch.setattr(wiki_discover, "discover_repository", _spy_discover)
    with open_lexical_index(repo, database_path=db) as idx2:
        warm = wiki_v2.read_detailed_wiki_cached(idx2, model=model)
        assert warm["cache"]["status"] == "hit"
        assert disc_calls == 0
        # Deterministic diagram citation code rehydrated safely from local snapshot!
        diags = [d for p in warm["pages"] for s in p["sections"] for d in s["diagrams"]]
        assert diags and diags[0]["citations"][0]["code"]

        # 3. Newly generated AI section & valid diagram appear IMMEDIATELY on warm hit (0 structure rebuilds!)
        page = next(p for p in warm["pages"] if p["level"] == 2)
        sec = next(s for s in page["sections"] if s["requires_ai"])
        plan = wiki_v2.build_detailed_plan(idx2)
        disc_calls = 0
        prev = wiki_v2.preview_detailed(plan, idx2, model=model, feature_ids=[page["page_id"]], include_subfeatures=False)
        diag_ok = {
            "type": "decision",
            "title": "Order Amount Branch",
            "purpose": "Shows valid and error paths.",
            "nodes": [
                {"id": "d1", "label": "amount <= 0?", "kind": "decision", "citation_id": "E1"},
                {"id": "ok", "label": "Return ok", "kind": "fn", "citation_id": "E1"},
                {"id": "er", "label": "Throw error", "kind": "error", "citation_id": "E1"},
            ],
            "edges": [
                {"id": "e1", "from": "d1", "to": "ok", "label": "valid", "relation": "branch", "outcome": "success", "citation_id": "E1"},
                {"id": "e2", "from": "d1", "to": "er", "label": "invalid", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
            ],
        }
        ai_json = json.dumps({
            "sections": [{
                "section_id": sec["section_id"],
                "summary": "Validates amount and returns order status [E1].",
                "paragraphs": ["Throws on invalid amount, otherwise returns ok [E1]."],
                "diagram": diag_ok,
            }]
        })

        class _Fake:
            def generate(self, messages):
                return ai_json

        wiki_v2.generate_detailed_batch(
            plan, idx2, [sec["section_id"]],
            model=model,
            consent_digest=prev["consent_digest"],
            visitor="dw61-v",
            feature_ids=[page["page_id"]],
            include_subfeatures=False,
            provider=lambda: _Fake(),
        )
        warm2 = wiki_v2.read_detailed_wiki_cached(idx2, model=model)
        assert warm2["cache"]["status"] == "hit"
        assert disc_calls == 0
        p_out = next(p for p in warm2["pages"] if p["page_id"] == page["page_id"])
        s_out = next(s for s in p_out["sections"] if s["section_id"] == sec["section_id"])
        assert s_out["content"] is not None
        assert any(d.get("source_mode") == "ai_structured" for d in s_out["diagrams"])

        # 4. Stale invalid AI diagram injected directly into SQLite MUST STILL be blocked on warm hit!
        stale_spec = {
            "id": "diag-decision-badwarm",
            "type": "decision",
            "title": "Bad Warm Diagram",
            "section_id": sec["section_id"],
            "grounding_kind": "inferred_flow",
            "source_mode": "ai_structured",
            "nodes": [
                {"id": "d1", "label": "Validate amount", "kind": "decision", "citation_id": "E1"},
                {"id": "sv", "label": "Save Document", "kind": "store", "citation_id": "E1"},
                {"id": "er", "label": "Throw Error", "kind": "error", "citation_id": "E1"},
            ],
            "edges": [
                {"id": "e1", "from": "d1", "to": "sv", "label": "valid", "relation": "branch", "outcome": "success", "citation_id": "E1"},
                {"id": "e2", "from": "d1", "to": "er", "label": "invalid", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
            ],
            "citations": [{k: v for k, v in c.items() if k != "code"} for c in s_out["content"]["citations"]],
        }
        wiki_v2_cache.store_diagram(
            repo=plan.key.repo, commit_sha=plan.key.commit, section_id=sec["section_id"],
            diagram_type="flowchart", cache_key="bad-key", model=model, spec=stale_spec,
        )
        warm3 = wiki_v2.read_detailed_wiki_cached(idx2, model=model)
        p3 = next(p for p in warm3["pages"] if p["page_id"] == page["page_id"])
        s3 = next(s for s in p3["sections"] if s["section_id"] == sec["section_id"])
        assert all(d["id"] != "diag-decision-badwarm" for d in s3["diagrams"])

        # 5. Force refresh rebuilds fresh structure while keeping valid AI content!
        ref = wiki_v2.read_detailed_wiki_cached(idx2, model=model, refresh=True)
        assert ref["cache"]["status"] == "refreshed"
        assert disc_calls >= 1
        p_ref = next(p for p in ref["pages"] if p["page_id"] == page["page_id"])
        s_ref = next(s for s in p_ref["sections"] if s["section_id"] == sec["section_id"])
        assert s_ref["content"] is not None

    # 6. Source file modification invalidates structure cache (miss -> rebuilt)!
    (repo / "src" / "orders" / "service.ts").write_text(
        "export function validateOrderV2(amount: number): boolean { return amount > 0; }\n",
        encoding="utf-8",
    )
    index_codebase_lexical(repo, database_path=db)
    with open_lexical_index(repo, database_path=db) as idx3:
        changed = wiki_v2.read_detailed_wiki_cached(idx3, model=model)
        assert changed["cache"]["status"] == "miss"


def test_single_flight_coalesces_concurrent_cold_structure_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_sf"
    store = tmp_path / "store_sf"
    repo.mkdir()
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(store))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    db = _build_sample_repo(repo)

    calls = 0
    lock = threading.Lock()
    orig_build = wiki_v2.build_detailed_plan

    def _slow_build(index):
        nonlocal calls
        with lock:
            calls += 1
        return orig_build(index)

    monkeypatch.setattr(wiki_v2, "build_detailed_plan", _slow_build)

    def _worker(_: int):
        with open_lexical_index(repo, database_path=db) as idx:
            return wiki_v2.read_detailed_wiki_cached(idx, model="gemini-3.1-flash-lite")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(6)))
    assert all(len(r["pages"]) >= 2 for r in results)
    assert calls == 1


def test_postgres_dw61_structure_cache_restart_privacy_and_outage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.environ.get("IMPORTTRAIL_TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("IMPORTTRAIL_TEST_DATABASE_URL not set")
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", url)
    postgres.close_pool()

    repo = tmp_path / "pg_dw61"
    repo.mkdir()
    db = _build_sample_repo(repo)
    model = "gemini-3.1-flash-lite"

    try:
        with postgres.connection() as conn:
            postgres.apply_migrations(conn)
            with conn.cursor() as cur:
                for tbl in ("wiki_v2_manifests", "wiki_v2_sections", "wiki_v2_diagrams", "wiki_calls", "wiki_usage"):
                    cur.execute(f"DELETE FROM {tbl}")
            conn.commit()

        with open_lexical_index(repo, database_path=db) as idx:
            cold = wiki_v2.read_detailed_wiki_cached(idx, model=model)
            assert cold["cache"]["status"] == "miss"
            assert cold["cache"]["source"] == "postgres"
            # Confirm zero raw source in PG!
            with postgres.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT body FROM wiki_v2_manifests WHERE discovery_version = %s",
                        (wiki_v2_cache.STRUCTURE_CACHE_VERSION,),
                    )
                    env = json.loads(str(cur.fetchone()[0]))
            raw = gzip.decompress(base64.b64decode(env["data"])).decode("utf-8")
            assert "UNIQUE_SECRET_SOURCE_SENTINEL" not in raw
            assert '"code"' not in raw

        # Full pool restart -> instant hit!
        postgres.close_pool()
        with open_lexical_index(repo, database_path=db) as idx2:
            warm = wiki_v2.read_detailed_wiki_cached(idx2, model=model)
            assert warm["cache"]["status"] == "hit"
            assert warm["cache"]["source"] == "postgres"

        # Fail closed (503) when PG unavailable!
        postgres.close_pool()
        monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", "postgresql://u:secretpw@127.0.0.1:1/nope?connect_timeout=1")
        monkeypatch.setenv("IMPORTTRAIL_DB_TIMEOUT_SECONDS", "1")
        with open_lexical_index(repo, database_path=db) as idx3:
            with pytest.raises(Exception) as exc:
                wiki_v2.read_detailed_wiki_cached(idx3, model=model)
            assert getattr(exc.value, "status_code", None) == 503
            assert "secretpw" not in str(exc.value)
    finally:
        postgres.close_pool()


def test_structure_decode_rejects_gzip_bomb_and_corrupted_envelopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Oversized decompressed payload must be rejected even if declared raw_bytes lies.
    bomb_raw = b" " * 256_000
    bomb_b64 = base64.b64encode(gzip.compress(bomb_raw, compresslevel=9)).decode("ascii")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_RAW_STRUCTURE_BYTES", "65536")
    assert (
        wiki_v2_cache._decode_structure(
            {
                "encoding": "gzip+b64",
                "v": wiki_v2_cache.STRUCTURE_CACHE_VERSION,
                "raw_bytes": 10,
                "data": bomb_b64,
            }
        )
        is None
    )
    # Wrong version, wrong encoding, invalid base64, and non-dict JSON all return None cleanly.
    assert wiki_v2_cache._decode_structure({"encoding": "raw", "v": wiki_v2_cache.STRUCTURE_CACHE_VERSION, "data": "e30="}) is None
    assert wiki_v2_cache._decode_structure({"encoding": "gzip+b64", "v": "dw0.0", "data": "e30="}) is None
    assert wiki_v2_cache._decode_structure({"encoding": "gzip+b64", "v": wiki_v2_cache.STRUCTURE_CACHE_VERSION, "data": "!!!not-b64!!!"}) is None
    list_b64 = base64.b64encode(gzip.compress(b"[1,2,3]")).decode("ascii")
    assert wiki_v2_cache._decode_structure({"encoding": "gzip+b64", "v": wiki_v2_cache.STRUCTURE_CACHE_VERSION, "data": list_b64}) is None
