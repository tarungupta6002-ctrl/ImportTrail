"""Tests for Phase DW-7.5.1 contextual NL framing filtering and adversarial negative queries."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from importtrail.rag import experimental, qa, retrieval
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(json.dumps({"name": "shop-demo"}), encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "cart.js").write_text(
        "export function addCartItem(cart, item) {\n"
        "  return { ...cart, items: [...cart.items, item] };\n"
        "}\n"
        "export function calculateCartTotal(cart) {\n"
        "  return cart.items.reduce((sum, x) => sum + x.price, 0);\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "api.js").write_text(
        "import { addCartItem } from './cart.js';\n"
        "export function postCartItem(req, res) {\n"
        "  return res.json(addCartItem(req.cart, req.item));\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "real_framing_ids.js").write_text(
        "export function triggerWorkflow(name) { return { name, started: true }; }\n"
        "export function tracePipeline(shopper) { return { shopper, ui: 'compact' }; }\n",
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


def test_dw751_flags_match_approved_defaults() -> None:
    assert retrieval._ENABLE_DW75_MULTILINGUAL is True
    assert retrieval._ENABLE_DW751_NL_FRAMING is True
    assert retrieval._ENABLE_DW75_DISCOURSE is False
    assert retrieval._ENABLE_DW751_PRE_COV_GRAPH is False
    assert experimental._ENABLE_DW75_MODULE_DEFS is False
    assert experimental._ENABLE_DW75_ENTRYPOINT_HOPS is False
    assert experimental._ENABLE_DW751_SPARE_MOD_DEFS is False


def test_real_identifiers_named_like_framing_words_are_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    db = _make_repo(tmp_path / "r_ids")
    with open_lexical_index(tmp_path / "r_ids", database_path=db) as idx:
        for sym in ("triggerWorkflow", "tracePipeline", "shopper", "ui", "workflow", "trace", "pipeline"):
            rep = retrieval.retrieve(idx, sym, mode="lexical", provider=None, filter_stop_words=True, require_coverage=True)
            assert rep.hits, f"Lost real identifier {sym!r}"
            assert rep.hits[0].chunk.path == "src/real_framing_ids.js"


def test_lowercase_absent_tech_and_framing_never_overlap() -> None:
    absent_tech = {
        "stripe", "prisma", "mongoose", "mongodb", "postgresql", "postgres",
        "redis", "kafka", "grpc", "graphql", "kubernetes", "elasticsearch", "terraform", "oauth",
    }
    assert absent_tech.isdisjoint(retrieval._NL_FRAMING_WORDS)
    assert absent_tech.isdisjoint(retrieval._MULTILINGUAL_FILLER)


def test_adversarial_unsupported_and_mixed_multihop_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "0")
    db = _make_repo(tmp_path / "r_adv")
    # Clean repo without triggerWorkflow/tracePipeline so framing words truly have df == 0.
    clean_root = tmp_path / "r_adv_clean"
    clean_root.mkdir()
    (clean_root / "package.json").write_text(json.dumps({"name": "cart-only"}), encoding="utf-8")
    (clean_root / "src").mkdir()
    (clean_root / "src" / "cart.js").write_text(
        "export function addCartItem(cart, item) { return { ...cart, items: [...cart.items, item] }; }\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=clean_root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=clean_root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=clean_root, check=True)
    subprocess.run(["git", "add", "."], cwd=clean_root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=clean_root, check=True)
    clean_db = clean_root / "idx.sqlite3"
    index_codebase_lexical(clean_root, database_path=clean_db)
    with open_lexical_index(clean_root, database_path=clean_db) as cidx:
        lc = qa.preview_codebase_evidence(
            cidx,
            "trace the workflow when prisma saves shopper cart items to postgresql",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
        )
        assert lc.status == "insufficient_evidence"
        # Quoted absent symbol must NOT be silently discarded
        quoted_neg = qa.preview_codebase_evidence(
            cidx,
            "How does 'nonExistentWidgetXyz' update the cart total?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
        )
        assert quoted_neg.status == "insufficient_evidence"
        # Exact symbol paired with a single capitalized format/value token (e.g. NaN, JSON)
        # remains answerable, whereas 2+ absent proper nouns stay rejected.
        exact_single_tok = qa.preview_codebase_evidence(
            cidx,
            "How does addCartItem guard against NaN?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
        )
        assert exact_single_tok.status == "ready"
        assert exact_single_tok.evidence[0]["symbol_name"] == "addCartItem"

    with open_lexical_index(tmp_path / "r_adv", database_path=db) as idx:
        # 1. Mixed-language multi-hop positive query succeeds and finds cart + api!
        pos = qa.preview_codebase_evidence(
            idx,
            "addCartItem aur postCartItem request se cart me item kaise add hota hai?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
        )
        assert pos.status == "ready"
        paths = {it["path"] for it in pos.evidence}
        assert "src/cart.js" in paths and "src/api.js" in paths

        # 2. Adversarial negative queries MUST abstain cleanly:
        for neg_q in (
            # Nonexistent functionality using existing symbols + absent technology
            "How does addCartItem publish Kafka events to Stripe billing webhooks?",
            # Unsupported architectural assumption (Kubernetes + gRPC)
            "How do Kubernetes CronJobs rebalance gRPC shards for calculateCartTotal?",
            # Misleading question mixing valid repo words with absent tech
            "Where does postCartItem validate OAuth SAML assertions against Elasticsearch?",
            # Hinglish unsupported question
            "addCartItem Redis cache aur Prisma MongoDB me kaise save hota hai?",
            # Quoted absent symbol must NOT be silently discarded
            "How does 'nonExistentWidgetXyz' update the cart total?",
        ):
            neg = qa.preview_codebase_evidence(
                idx, neg_q, retrieval="lexical_graph", limit=6, max_context_chars=32000
            )
            assert neg.status == "insufficient_evidence", f"False answer leak on: {neg_q!r}"
