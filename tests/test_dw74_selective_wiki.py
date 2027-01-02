"""Unit tests for Phase DW-7.4: negative caching, generic evidence-gap detection, and guided rerank."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from importtrail.rag import qa, wiki, wiki_v2_cache, wiki_v2_hints
from importtrail.rag.service import index_codebase_lexical, open_lexical_index
from importtrail.resolver import RESOLVER_VERSION


def _make_app(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(json.dumps({"name": "orders-app"}), encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "controller.js").write_text(
        "import { createOrder } from './service.js';\n"
        "export function handleCreateOrder(req, res) {\n"
        "  return res.json(createOrder(req.body));\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "service.js").write_text(
        "import { saveOrder } from './repo.js';\n"
        "export function createOrder(payload) {\n"
        "  if (!payload.items?.length) throw new Error('empty order');\n"
        "  return saveOrder(payload);\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "repo.js").write_text(
        "export function saveOrder(order) {\n"
        "  return { id: 'ord_1', ...order };\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "billing.js").write_text(
        "export function chargeOrderPayment(orderId, amount) {\n"
        "  return { orderId, amount, paid: true };\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


@pytest.fixture(autouse=True)
def _iso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki"))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    monkeypatch.delenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", raising=False)
    wiki_v2_hints.clear_hint_cache()
    yield
    wiki_v2_hints.clear_hint_cache()


def test_negative_cache_avoids_repeated_db_reads_for_absent_or_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "neg_repo"
    db = _make_app(repo)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    calls = 0
    orig_get = wiki_v2_cache.get_structure

    def _counting_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_get(*args, **kwargs)

    monkeypatch.setattr(wiki_v2_cache, "get_structure", _counting_get)
    with open_lexical_index(repo, database_path=db) as idx:
        valid = {f.path for f in idx.list_files()}
        snap = qa.compute_snapshot_id(idx)
        for _ in range(5):
            res = wiki_v2_hints.query_detailed_wiki_hints(
                idx, "how does createOrder work", snapshot_id=snap, valid_paths=valid
            )
            assert res.status == "miss"
    assert calls == 1
    assert wiki_v2_hints.hint_miss_cache_size() == 1


def test_gap_detector_skips_when_primary_evidence_is_strong_and_complete(tmp_path: Path) -> None:
    repo = tmp_path / "strong_repo"
    db = _make_app(repo)
    with open_lexical_index(repo, database_path=db) as idx:
        chunks = {c.path: c for c in idx.list_chunks() if c.kind == "function"}
        cands = [
            (chunks["src/service.js"], "hybrid_seed", ("step",), ("src/service.js",), (), ()),
            (chunks["src/repo.js"], "graph_context", ("step",), ("src/service.js", "src/repo.js"), (), ()),
        ]
        hint_res = wiki_v2_hints.WikiHintResult(
            status="hit",
            cache_hit=True,
            matched_features=("Order Persistence",),
            hint_files=("src/service.js", "src/repo.js"),
            confidence=0.9,
        )
        gap = wiki_v2_hints.detect_evidence_gap(
            "how does createOrder saveOrder work", cands, hint_res, limit=6
        )
        assert gap.should_consult is False
        assert gap.has_impl_def is True
        assert gap.has_verified_link is True
        assert gap.concept_coverage == 1.0


def test_gap_detector_fires_on_incomplete_chain_and_preserves_top2_in_guided_rerank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "gap_repo"
    db = _make_app(repo)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    with open_lexical_index(repo, database_path=db) as idx:
        snap = qa.compute_snapshot_id(idx)
        key = wiki.repository_key(repo, snap)
        fp = wiki_v2_cache.manifest_fingerprint({f.path: f.content_hash for f in idx.list_files()})
        wiki_v2_cache.store_structure(
            repo=key.repo,
            commit_sha=key.commit,
            fingerprint=fp,
            payload={
                "mode": "detailed",
                "commit": key.commit,
                "edges": [["src/service.js", "src/billing.js", "call", "logic", "logic", "chargeOrderPayment", 3]],
                "pages": [
                    {
                        "page_id": "feat-order-pay",
                        "title": "Order Payment Processing",
                        "domain": "Orders",
                        "level": 2,
                        "files": ["src/service.js", "src/billing.js"],
                        "shared_files": [],
                        "routes": [],
                        "sections": [],
                    }
                ],
            },
            resolver=RESOLVER_VERSION,
        )
        b_off = qa._build_evidence_bundle(
            idx, "how does order payment work", None, retrieval="lexical_graph",
            history=(), limit=2, max_context_chars=12000, max_input_tokens=None,
            direction=None, max_hops=2, seed_limit=5, context_limit=20, file_limit=50,
            hint_chunk_ids=(), repo_scope="orders", force_wiki_hints=False,
        )
        b_sel = qa._build_evidence_bundle(
            idx, "how does order payment work", None, retrieval="lexical_graph",
            history=(), limit=2, max_context_chars=12000, max_input_tokens=None,
            direction=None, max_hops=2, seed_limit=5, context_limit=20, file_limit=50,
            hint_chunk_ids=(), repo_scope="orders",
            force_wiki_hints=True, wiki_hint_strategy="selective",
        )
        b_gui = qa._build_evidence_bundle(
            idx, "how does order payment work", None, retrieval="lexical_graph",
            history=(), limit=2, max_context_chars=12000, max_input_tokens=None,
            direction=None, max_hops=2, seed_limit=5, context_limit=20, file_limit=50,
            hint_chunk_ids=(), repo_scope="orders",
            force_wiki_hints=True, wiki_hint_strategy="guided_rerank",
        )
        assert b_off.status == "ready"
        assert b_sel.status == "ready"
        assert b_gui.status == "ready"
        # Top primary hit is NEVER displaced across strategies.
        assert b_sel.evidence[0]["path"] == b_off.evidence[0]["path"]
        assert b_gui.evidence[0]["path"] == b_off.evidence[0]["path"]


def test_negative_cache_recovers_immediately_on_store_and_after_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "recover_repo"
    db = _make_app(repo)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "1")
    with open_lexical_index(repo, database_path=db) as idx:
        valid = {f.path for f in idx.list_files()}
        snap = qa.compute_snapshot_id(idx)
        key = wiki.repository_key(repo, snap)
        fp = wiki_v2_cache.manifest_fingerprint({f.path: f.content_hash for f in idx.list_files()})

        # 1. Missing cache populates negative cache entry.
        miss = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "order payment", snapshot_id=snap, valid_paths=valid
        )
        assert miss.status == "miss"
        assert wiki_v2_hints.hint_miss_cache_size() == 1

        # 2. Storing a valid structure invalidates negative cache immediately (no TTL wait).
        wiki_v2_cache.store_structure(
            repo=key.repo,
            commit_sha=key.commit,
            fingerprint=fp,
            payload={
                "mode": "detailed",
                "commit": key.commit,
                "edges": [],
                "pages": [
                    {
                        "page_id": "feat-pay",
                        "title": "Order Payment Processing",
                        "domain": "Orders",
                        "level": 2,
                        "files": ["src/billing.js"],
                        "shared_files": [],
                        "routes": [],
                        "sections": [],
                    }
                ],
            },
            resolver=RESOLVER_VERSION,
        )
        assert wiki_v2_hints.hint_miss_cache_size() == 0
        recovered = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "order payment", snapshot_id=snap, valid_paths=valid
        )
        assert recovered.status == "hit"
        assert "src/billing.js" in recovered.hint_files

        # 3. Purging repo invalidates positive cache cleanly.
        wiki_v2_cache.purge_repo(key.repo)
        assert wiki_v2_hints.hint_cache_size() == 0

        # 4. TTL expiry allows recovery even when another process wrote the cache.
        monkeypatch.setattr(wiki_v2_hints, "_MISS_TTL_SECONDS", 0.0)
        miss2 = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "order payment", snapshot_id=snap, valid_paths=valid
        )
        assert miss2.status == "miss"
        wiki_v2_cache.store_structure(
            repo=key.repo, commit_sha=key.commit, fingerprint=fp,
            payload={"mode": "detailed", "commit": key.commit, "edges": [], "pages": [{"page_id": "feat-pay", "title": "Order Payment", "domain": "Orders", "level": 2, "files": ["src/billing.js"], "shared_files": [], "routes": [], "sections": []}]},
            resolver=RESOLVER_VERSION,
        )
        recovered_ttl = wiki_v2_hints.query_detailed_wiki_hints(
            idx, "order payment", snapshot_id=snap, valid_paths=valid
        )
        assert recovered_ttl.status == "hit"
