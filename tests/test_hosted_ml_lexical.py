"""Regression tests for hosted sparse TF-IDF similarity, clustering, and browser chunks."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as api_app
from importtrail.ml.lexical import cluster_lexical, find_similar_lexical, tokenize_code
from importtrail.ml.models import Chunk
from importtrail.rag.indexing import index_repository_lexical


def test_tokenize_code_splits_camel_and_snake_case() -> None:
    tokens = tokenize_code("export function fetchServerHealth(user_id: string) { return user_id; }")
    assert "fetch" in tokens
    assert "server" in tokens
    assert "health" in tokens
    assert "user" in tokens
    assert "id" in tokens
    assert "export" not in tokens
    assert "function" not in tokens


def test_lexical_similarity_excludes_self_and_overlapping_spans() -> None:
    chunks = (
        Chunk("m:1", "src/a.ts", "module", None, 1, 20, "function fetchUserProfile(userId) { return loadUserProfile(userId); }"),
        Chunk("f:1", "src/a.ts", "function", "fetchUserProfile", 1, 10, "function fetchUserProfile(userId) { return loadUserProfile(userId); }"),
        Chunk("f:2", "src/b.ts", "function", "getUserProfile", 1, 10, "function getUserProfile(userId) { return loadUserProfile(userId); }"),
        Chunk("f:3", "src/c.ts", "function", "parseCsvRow", 1, 10, "function parseCsvRow(line) { return line.split(','); }"),
    )
    report = find_similar_lexical(chunks, threshold=0.3, limit=20)
    assert report["mode"] == "lexical_tfidf"
    assert "not semantic" in report["warning"].lower()
    pairs = report["pairs"]
    assert pairs
    for pair in pairs:
        assert pair["left"]["id"] != pair["right"]["id"]
        same_file = pair["left"]["path"] == pair["right"]["path"]
        if same_file:
            assert (
                pair["left"]["end_line"] < pair["right"]["start_line"]
                or pair["left"]["start_line"] > pair["right"]["end_line"]
            )
    top = pairs[0]
    assert {top["left"]["path"], top["right"]["path"]} == {"src/a.ts", "src/b.ts"}
    assert 0.3 <= top["score"] <= 1.0


def test_lexical_clustering_is_deterministic_labeled_and_handles_small_inputs() -> None:
    empty = cluster_lexical((), count=3)
    assert empty["insufficient_data"] is True and empty["clusters"] == []

    single = cluster_lexical((Chunk("a:1", "a.ts", "function", "only", 1, 2, "function only() { return 1; }"),), count=3)
    assert single["insufficient_data"] is True and single["clusters"] == []

    chunks = (
        Chunk("a:1", "auth.ts", "function", "validateAuthToken", 1, 5, "function validateAuthToken(token) { return verifyJwtToken(token); }"),
        Chunk("a:2", "jwt.ts", "function", "decodeJwtToken", 1, 5, "function decodeJwtToken(token) { return verifyJwtToken(token); }"),
        Chunk("b:1", "graph.ts", "function", "layoutGraphNodes", 1, 5, "function layoutGraphNodes(nodes, edges) { return computeGraphLayout(nodes, edges); }"),
        Chunk("b:2", "edges.ts", "function", "filterGraphEdges", 1, 5, "function filterGraphEdges(nodes, edges) { return edges.filter(Boolean); }"),
    )
    first = cluster_lexical(chunks, count=2)
    second = cluster_lexical(chunks, count=2)
    assert first == second
    assert first["insufficient_data"] is False
    assert len(first["clusters"]) == 2
    assert all(c["label"] and c["top_terms"] for c in first["clusters"])
    assert first["silhouette"] is not None and -1.0 <= first["silhouette"] <= 1.0
    grouped_sets = [set(c["chunk_ids"]) for c in first["clusters"]]
    assert {"a:1", "a:2"} in grouped_sets
    assert {"b:1", "b:2"} in grouped_sets


def test_hosted_ml_lexical_endpoints_on_real_frontend_and_security_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    client = TestClient(api_app.app)

    # Local filesystem paths remain blocked in hosted mode.
    assert client.post("/api/ml/lexical/similar", json={"path": str(frontend)}).status_code == 403
    assert client.post("/api/ml/lexical/clusters", json={"path": str(frontend)}).status_code == 403
    assert client.post("/api/ml/lexical/chunks", json={"path": str(frontend)}).status_code == 403

    # Expired snapshot rejected with 404.
    assert client.post("/api/ml/lexical/similar", json={"path": "gh:" + "f" * 48}).status_code == 404

    # Simulate authorized snapshot root pointing at real frontend source.
    monkeypatch.setattr(api_app, "_validate_root", lambda _p, _r: frontend.resolve())

    # Before indexing -> 409.
    assert client.post("/api/ml/lexical/similar", json={"path": str(frontend)}).status_code == 409
    assert client.post("/api/ml/lexical/clusters", json={"path": str(frontend)}).status_code == 409
    assert client.post("/api/ml/lexical/chunks", json={"path": str(frontend)}).status_code == 409

    # Index without ML deps, then query all three hosted ML endpoints.
    index_repository_lexical(frontend)

    sim = client.post("/api/ml/lexical/similar", json={"path": str(frontend), "threshold": 0.25, "limit": 20})
    assert sim.status_code == 200
    sim_json = sim.json()
    assert sim_json["mode"] == "lexical_tfidf"
    assert sim_json["pairs"]
    assert all(p["left"]["id"] != p["right"]["id"] for p in sim_json["pairs"])

    clu = client.post("/api/ml/lexical/clusters", json={"path": str(frontend), "count": 4})
    assert clu.status_code == 200
    clu_json = clu.json()
    assert clu_json["mode"] == "lexical_tfidf"
    assert len(clu_json["clusters"]) == 4
    assert all(group["label"] for group in clu_json["clusters"])

    ch = client.post("/api/ml/lexical/chunks", json={"path": str(frontend), "limit": 50})
    assert ch.status_code == 200
    ch_json = ch.json()
    assert 0 < len(ch_json["chunks"]) <= 50
    assert ch_json["total_available"] >= len(ch_json["chunks"])


def test_lexical_chunks_include_module_only_files_without_overlapping_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "types.ts").write_text("export interface UserProfile { id: string; email: string; }\n", encoding="utf-8")
    (repo / "service.ts").write_text(
        "export function loadUserProfile(id: string) { return { id }; }\n",
        encoding="utf-8",
    )
    index_repository_lexical(repo)
    from importtrail.ml.dashboard import lexical_dashboard_chunks
    payload = lexical_dashboard_chunks(repo, limit=50)
    chunks = payload["chunks"]
    paths_and_kinds = {(c["path"], c["kind"]) for c in chunks}
    assert ("types.ts", "module") in paths_and_kinds
    assert ("service.ts", "function") in paths_and_kinds
    assert ("service.ts", "module") not in paths_and_kinds


def test_fresh_paths_resolves_unnormalized_root(tmp_path: Path) -> None:
    from hashlib import sha256
    from importtrail.rag.models import FileMetadata
    from importtrail.rag.retrieval import _fresh_paths

    repo = tmp_path / "repo"
    sibling = tmp_path / "other"
    repo.mkdir()
    sibling.mkdir()
    source = repo / "index.ts"
    content = b"export const answer = 42;\n"
    source.write_bytes(content)

    # Pass an unnormalized root containing a '..' segment (mirrors Windows 8.3 short paths).
    unnormalized = sibling / ".." / "repo"
    meta = FileMetadata(
        path="index.ts",
        content_hash=sha256(content).hexdigest(),
        modified_ns=source.stat().st_mtime_ns,
        size_bytes=len(content),
    )
    valid, stale = _fresh_paths(unnormalized, (meta,))
    assert valid == {"index.ts"}
    assert stale == set()


def test_lexical_dashboard_chunks_attaches_verified_embed_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importtrail.ml.dashboard import lexical_dashboard_chunks

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math.js").write_text(
        "export function sumValues(a, b) {\n  return a + b;\n}\n",
        encoding="utf-8",
    )
    (repo / "math.d.ts").write_text(
        "/** Adds two numeric values together. */\n"
        "export declare function sumValues(a: number, b: number): number;\n",
        encoding="utf-8",
    )
    (repo / "app.js").write_text(
        "import { sumValues } from './math';\n"
        "export function total(x, y) {\n  return sumValues(x, y);\n}\n",
        encoding="utf-8",
    )

    index_repository_lexical(repo)
    from importtrail.rag.indexing import open_lexical_index
    with open_lexical_index(repo) as idx:
        orig_total = next(c for c in idx.list_chunks() if c.name == "total")
    payload = lexical_dashboard_chunks(repo, limit=50)
    by_name = {c["name"]: c for c in payload["chunks"] if c["name"]}
    assert by_name["sumValues"]["embed_meta"]["doc"] == "Adds two numeric values together."
    assert "sumValues" in by_name["total"]["embed_meta"]["calls"]
    assert "sumValues" in by_name["total"]["embed_meta"]["imports"]
    # Original runtime source text and line range remain untouched.
    assert by_name["total"]["text"] == orig_total.text
    assert by_name["total"]["start_line"] == orig_total.start_line
    assert by_name["total"]["end_line"] == orig_total.end_line
    # Phase 3.2d: graph_summary exposes verified v3 links & call graph for hybrid ranking.
    gs = payload["graph_summary"]
    assert gs["dtsByImpl"]["math.js"] == ["math.d.ts"]
    total_id = by_name["total"]["id"]
    sum_id = by_name["sumValues"]["id"]
    assert sum_id in gs["calleesByChunk"][total_id]
    assert total_id in gs["callersByChunk"][sum_id]

    from importtrail.ml.dashboard import lexical_dashboard_search
    sr = lexical_dashboard_search(repo, "total sumValues", limit=5)
    assert "graph_context" in sr
    assert sum_id in sr["graph_context"]["calleesByChunk"][total_id]

