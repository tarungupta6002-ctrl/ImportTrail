"""Regression tests for Batch 2D Phase 2 scalability, chunking, clustering, and retrieval."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

from importtrail.ml.chunking import chunk_repository
from importtrail.ml.dashboard import (
    MAX_BROWSER_CHUNKS,
    MAX_BYTES,
    MAX_CHUNKS,
    MAX_CLUSTER_CHUNKS,
    MAX_FILES,
    MAX_PAIR_CHUNKS,
    _stratify_chunks,
    lexical_dashboard_chunks,
    lexical_dashboard_clusters,
    lexical_dashboard_index,
    lexical_dashboard_similar,
)
from importtrail.ml.lexical import cluster_lexical, find_similar_lexical
from importtrail.ml.models import Chunk
from importtrail.rag.indexing import index_repository_lexical, open_lexical_index
from importtrail.rag.retrieval import retrieve


def test_phase2_limits_support_large_repos() -> None:
    assert MAX_FILES >= 600
    assert MAX_BYTES >= 12_000_000
    assert MAX_CHUNKS >= 5_000
    assert MAX_PAIR_CHUNKS >= 2_000
    assert MAX_CLUSTER_CHUNKS >= 2_000
    assert MAX_BROWSER_CHUNKS >= 2_000


def test_oversized_function_splits_into_bounded_overlapping_chunks(tmp_path: Path) -> None:
    body_lines = [f"  const v{i} = {i};" for i in range(180)]
    source = "export function hugeProcessor() {\n" + "\n".join(body_lines) + "\n  return v0;\n}\n"
    (tmp_path / "huge.ts").write_text(source, encoding="utf-8")
    report = chunk_repository(tmp_path)
    fn_chunks = [c for c in report.chunks if c.kind == "function" and c.name == "hugeProcessor"]
    assert len(fn_chunks) >= 2
    assert fn_chunks[0].start_line == 1
    assert fn_chunks[-1].end_line >= 180
    assert len({c.id for c in fn_chunks}) == len(fn_chunks)


def test_arrow_declarations_and_hook_wrappers_are_extracted(tmp_path: Path) -> None:
    (tmp_path / "comp.tsx").write_text(
        "import { useCallback } from 'react';\n"
        "export const renderItem = (name: string) => {\n"
        "  const formatted = name.trim();\n"
        "  return formatted.toUpperCase();\n"
        "};\n"
        "export const syncIndex = useCallback(async () => {\n"
        "  return await Promise.resolve(true);\n"
        "}, []);\n",
        encoding="utf-8",
    )
    report = chunk_repository(tmp_path)
    names = {c.name for c in report.chunks if c.name}
    assert {"renderItem", "syncIndex"} <= names


def test_stratified_chunk_selection_avoids_alphabetical_bias() -> None:
    chunks = [
        Chunk(f"aaa/f{i}.ts:0-10:function", f"aaa/f{i}.ts", "function", f"fnA{i}", 1, 5, "export function a() {}")
        for i in range(20)
    ] + [
        Chunk(f"zzz/f{i}.ts:0-10:function", f"zzz/f{i}.ts", "function", f"fnZ{i}", 1, 5, "export function z() {}")
        for i in range(5)
    ]
    selected, truncated = _stratify_chunks(chunks, 10)
    assert truncated is True
    assert len(selected) == 10
    assert any(c.path.startswith("zzz/") for c in selected)
    assert any(c.path.startswith("aaa/") for c in selected)


def test_lexical_index_supports_350_files_and_cancellation_preserves_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    repo = tmp_path / "large"
    repo.mkdir()
    for i in range(350):
        group = f"mod_{i % 7}"
        sub = repo / "src" / group
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"file_{i}.ts").write_text(
            f"export function handle_{group}_{i}(value: number) {{\n  return value + {i};\n}}\n",
            encoding="utf-8",
        )
    res = lexical_dashboard_index(repo)
    assert res["indexed"] is True
    assert res["file_count"] == 350

    sim = lexical_dashboard_similar(repo, threshold=0.25, limit=10)
    assert sim["coverage"]["analyzed_chunks"] == 350
    assert sim["coverage"]["truncated"] is False

    cl = lexical_dashboard_clusters(repo, count=4)
    assert len(cl["clusters"]) == 4
    assert cl["silhouette_sampled"] is True
    assert cl["silhouette_sample_size"] > 0

    chunk_payload = lexical_dashboard_chunks(repo, limit=2000)
    assert chunk_payload["selected_count"] == 350
    assert chunk_payload["coverage_ratio"] == 1.0

    # Cancellation during refresh rolls back cleanly and preserves the existing index.
    (repo / "src" / "extra.ts").write_text("export function extra() { return 1; }\n", encoding="utf-8")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        index_repository_lexical(repo, cancel_event=cancel)
    with open_lexical_index(repo) as index, index.snapshot():
        assert len(index.list_files()) == 350


def test_retrieval_intent_aware_test_and_no_answer_confidence(tmp_path: Path) -> None:
    (tmp_path / "src" / "lib").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "src" / "lib" / "razorpay.ts").write_text(
        "export function verifyRazorpayWebhookSignature(body: string, sig: string) {\n"
        "  const expected = body + sig;\n"
        "  return expected.length > 0;\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts" / "test-razorpay.cjs").write_text(
        "function verifyRazorpayWebhookSignatureTest() {\n"
        "  return 'verifyRazorpayWebhookSignature';\n"
        "}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite3"
    index_repository_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as index:
        prod = retrieve(
            index, "Where are Razorpay webhook signatures verified?",
            mode="lexical", filter_stop_words=True,
        )
        assert prod.hits[0].chunk.path == "src/lib/razorpay.ts"
        assert prod.hits[0].confidence == "strong"
        assert prod.hits[0].matched_lines

        tests = retrieve(
            index, "Where is the razorpay test script?",
            mode="lexical", filter_stop_words=True,
        )
        assert tests.hits[0].chunk.path == "scripts/test-razorpay.cjs"

        unrelated = retrieve(
            index, "How are 4K video streams transcoded with FFmpeg?",
            mode="lexical", filter_stop_words=True,
        )
        assert not unrelated.hits or unrelated.hits[0].confidence == "weak"


def test_cluster_filters_hex_literals_and_bounds_similarity() -> None:
    chunks = tuple(
        Chunk(
            f"src/c{i}.ts:0-40:function",
            f"src/c{i}.ts",
            "function",
            f"cartHelper{i}" if i < 4 else f"themeColor{i}",
            1,
            4,
            (
                "const cartTotal = itemPrice * quantity; return cartTotal;"
                if i < 4
                else "const bg = '#0f1111'; const fg = '#f1111'; return bg + fg;"
            ),
        )
        for i in range(8)
    )
    cl = cluster_lexical(chunks, count=2)
    assert all("0f1111" not in label and "f1111" not in label for label in (c["label"] for c in cl["clusters"]))
    sim = find_similar_lexical(chunks, threshold=0.25, limit=10)
    assert sim["coverage"]["candidate_pairs_checked"] > 0
