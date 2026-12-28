"""Bounded GraphRAG traversal and labeled comparison using offline JS/TS fixtures."""

import json
from pathlib import Path

import networkx as nx
import pytest

from importtrail.analysis import analyze_repository
from importtrail.ml.models import ModelIdentity
from importtrail.rag import (RetrievalExample, evaluate_graph_retrieval,
                             index_repository, open_repository_index,
                             retrieve_graph)
from importtrail.rag.graph_retrieval import _neighbors, _step


FIXTURE = Path(__file__).resolve().parents[1] / "evaluation" / "graph_fixture.json"


class GraphProvider:
    identity = ModelIdentity("graph-fixture-model", "r1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            if "authonly" in lowered or "export const verifykey" in lowered:
                vectors.append([0.0, 1.0])
            elif "export const deeppermission" in lowered:
                vectors.append([0.1, 0.9])
            elif "export const consumer" in lowered:
                vectors.append([0.2, 0.8])
            elif "requestcache" in lowered:
                vectors.append([0.8, 0.2])
            elif "handlerequest" in lowered:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.5, 0.5])
        return vectors


def fixture_index(tmp_path: Path) -> tuple[Path, Path, GraphProvider, dict[str, object]]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    root = tmp_path / "repo"
    root.mkdir()
    for relative, source in data["files"].items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    database = tmp_path / "index.sqlite3"
    provider = GraphProvider()
    index_repository(root, provider, database_path=database)
    return root, database, provider, data


def test_dependency_paths_and_bounded_cycle_traversal(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    with open_repository_index(root, provider, database_path=database) as index:
        report = retrieve_graph(index, "handleRequest", provider,
                                direction="dependencies", seed_limit=1,
                                max_hops=2, limit=10)
        paths = [hit.chunk.path for hit in report.hits]
        assert paths == ["src/entry.ts", "src/auth.ts", "src/deep.ts"]
        assert len({hit.chunk.id for hit in report.hits}) == len(report.hits)
        assert report.hits[1].reason == "graph_context"
        assert report.hits[1].dependency_path == ("src/entry.ts", "src/auth.ts")
        evidence = report.hits[1].evidence[0]
        assert (evidence.dependency_source, evidence.dependency_target,
                evidence.line, evidence.specifier) == ("src/entry.ts", "src/auth.ts", 1, "./auth")
        assert report.hits[2].dependency_path == ("src/entry.ts", "src/auth.ts", "src/deep.ts")
        assert len(report.hits[2].evidence) == 2
        assert json.loads(json.dumps(report.to_dict()))["hits"][1]["chunk"]["start_line"] == 1
        assert all("package:" not in path for hit in report.hits for path in hit.dependency_path)
        assert all("missing" not in path for hit in report.hits for path in hit.dependency_path)
        one_hop = retrieve_graph(index, "handleRequest", provider, direction="dependencies",
                                 seed_limit=1, max_hops=1, limit=10)
        assert [hit.chunk.path for hit in one_hop.hits] == ["src/entry.ts", "src/auth.ts"]
        limited = retrieve_graph(index, "handleRequest", provider, direction="dependencies",
                                 seed_limit=1, context_limit=1, file_limit=1, limit=10)
        assert limited.context_count == 1 and len(limited.hits) == 2
        no_expansion = retrieve_graph(index, "handleRequest", provider,
                                      max_hops=0, seed_limit=1)
        assert len(no_expansion.hits) == 1 and no_expansion.context_count == 0
        overlapping = retrieve_graph(index, "handleRequest", provider,
                                     seed_limit=3, direction="both", limit=10)
        assert len({hit.chunk.id for hit in overlapping.hits}) == len(overlapping.hits)


def test_dependents_direction_and_graph_is_unchanged(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    analysis = analyze_repository(root)
    before = json.dumps(nx.node_link_data(analysis.graph), sort_keys=True)
    with open_repository_index(root, provider, database_path=database) as index:
        report = retrieve_graph(index, "authOnly", provider, direction="dependents",
                                seed_limit=1, max_hops=1, limit=10)
        assert report.hits[0].chunk.path == "src/auth.ts"
        assert {hit.chunk.path for hit in report.hits[1:]} == {"src/entry.ts", "src/consumer.js"}
        for hit in report.hits[1:]:
            step = hit.evidence[0]
            assert step.direction == "dependent" and step.dependency_target == "src/auth.ts"
    assert json.dumps(nx.node_link_data(analysis.graph), sort_keys=True) == before


def test_stale_and_invalid_limits(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    (root / "src" / "auth.ts").write_text("export const changed = true;")
    with open_repository_index(root, provider, database_path=database) as index:
        report = retrieve_graph(index, "handleRequest", provider, direction="dependencies",
                                seed_limit=1, limit=10)
        assert "src/auth.ts" in report.stale_files
        assert all(hit.chunk.path not in ("src/auth.ts", "src/deep.ts") for hit in report.hits)
        with pytest.raises(ValueError):
            retrieve_graph(index, "x", provider, max_hops=-1)
        with pytest.raises(ValueError):
            retrieve_graph(index, "x", provider, direction="invalid")  # type: ignore[arg-type]


def test_labeled_hybrid_vs_graph_comparison(tmp_path: Path) -> None:
    root, database, provider, data = fixture_index(tmp_path)
    with open_repository_index(root, provider, database_path=database) as index:
        ids = {chunk.path: chunk.id for chunk in index.list_chunks()}
        examples = tuple(RetrievalExample(item["query"], ids[item["target_path"]])
                         for item in data["queries"])
        comparison = evaluate_graph_retrieval(index, examples, provider, k=2,
                                               seed_limit=1, max_hops=2)
        assert comparison.count == 2
        assert comparison.hybrid.recall_at_k == 0.0
        assert comparison.hybrid_plus_graph.recall_at_k == 1.0
        assert comparison.hybrid_plus_graph.mrr > comparison.hybrid.mrr
        assert comparison.hybrid.mrr == pytest.approx(4 / 15)
        assert comparison.hybrid_plus_graph.mrr == 0.5
        assert json.loads(json.dumps(comparison.to_dict()))["k"] == 2
        with pytest.raises(ValueError):
            evaluate_graph_retrieval(index, (), provider)


def test_internal_traversal_never_invents_an_edge(tmp_path: Path) -> None:
    root, _database, _provider, _data = fixture_index(tmp_path)
    graph = analyze_repository(root).graph
    valid = {node for node, data in graph.nodes(data=True) if data["kind"] == "file"}
    neighbors = _neighbors(graph, "src/entry.ts", "dependencies", valid)
    assert ("src/auth.ts", "dependency") in neighbors
    assert all(not neighbor.startswith("package:") for neighbor, _ in neighbors)
    assert _step(graph, "src/entry.ts", "src/auth.ts", "dependency") is not None


def test_empty_and_configuration_stale_indexes(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    provider = GraphProvider()
    database = tmp_path / "index.sqlite3"
    with open_repository_index(root, provider, database_path=database) as index:
        assert retrieve_graph(index, "anything", provider).hits == ()
    (root / "entry.ts").write_text("export const handleRequest = true;")
    index_repository(root, provider, database_path=database)

    class NewProvider(GraphProvider):
        identity = ModelIdentity("graph-fixture-model", "r2")

    changed = NewProvider()
    with open_repository_index(root, changed, database_path=database) as stale:
        report = retrieve_graph(stale, "handleRequest", changed)
        assert report.configuration_stale and report.hits == ()


def test_graph_retrieval_rejects_index_change_during_inference(tmp_path: Path) -> None:
    root, database, _provider, _data = fixture_index(tmp_path)

    class UpdatingProvider(GraphProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            if texts == ["handleRequest"]:
                (root / "src" / "new.ts").write_text("export const newValue = true;")
                index_repository(root, GraphProvider(), database_path=database)
            return super().encode(texts)

    provider = UpdatingProvider()
    with open_repository_index(root, provider, database_path=database) as index:
        with pytest.raises(RuntimeError, match="Index changed during graph retrieval"):
            retrieve_graph(index, "handleRequest", provider, seed_limit=1)


def test_graph_evaluation_rejects_mid_run_index_change(tmp_path: Path) -> None:
    root, database, _provider, _data = fixture_index(tmp_path)

    class UpdatingProvider(GraphProvider):
        updated = False

        def encode(self, texts: list[str]) -> list[list[float]]:
            if texts == ["handleRequest"] and not self.updated:
                self.updated = True
                (root / "src" / "new.ts").write_text("export const newValue = true;")
                index_repository(root, GraphProvider(), database_path=database)
            return super().encode(texts)

    provider = UpdatingProvider()
    with open_repository_index(root, provider, database_path=database) as index:
        target = next(chunk.id for chunk in index.list_chunks() if chunk.path == "src/auth.ts")
        with pytest.raises(RuntimeError, match="Index changed during evaluation"):
            evaluate_graph_retrieval(index, (RetrievalExample("handleRequest", target),),
                                     provider, seed_limit=1)


def test_retrieve_graph_preserves_seeds_caps_neighbor_chunks_and_avoids_alpha_bias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for mf-12 seed eviction: large neighbor files must never drop seeds,
    and verified called targets beat alphabetically earlier unrelated dependencies.
    """
    from importtrail.rag.indexing import index_repository_lexical, open_lexical_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()

    # Alphabetically first noisy dependency with 8 unrelated functions.
    noisy_body = "\n".join(
        f"export function aaaFiller{i}(n: number) {{ return n + {i}; }}" for i in range(8)
    )
    (root / "aaa_noisy.ts").write_text(noisy_body + "\n", encoding="utf-8")

    # Alphabetically later dependency whose symbol IS actually called by entry.ts.
    (root / "zzz_worker.ts").write_text(
        "export function helperOne(n: number) { return n + 1; }\n"
        "export function helperTwo(n: number) { return n + 2; }\n"
        "export function helperThree(n: number) { return n + 3; }\n"
        "export function zzzCompute(n: number) { return n * 42; }\n",
        encoding="utf-8",
    )
    # Seed #1 imports both aaa_noisy (uncalled filler) and zzz_worker (actually called).
    (root / "entry.ts").write_text(
        "import type { Missing } from './aaa_noisy';\n"
        "import { aaaFiller0 } from './aaa_noisy';\n"
        "import { zzzCompute } from './zzz_worker';\n"
        "export const _unusedRef = aaaFiller0;\n"
        "export function hybridDashboardPipeline(x: number) {\n"
        "  return zzzCompute(x);\n"
        "}\n",
        encoding="utf-8",
    )
    # Additional lexical seed matching "hybrid" that previously got evicted by aaa_noisy chunks.
    (root / "ranker.ts").write_text(
        "export function hybridScoreEngine(a: number) { return a + 10; }\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    with open_lexical_index(root) as idx:
        rep = retrieve_graph(
            idx, "hybrid dashboard pipeline", provider=None,
            direction="dependencies", max_hops=1, seed_limit=3,
            context_limit=10, limit=5, max_chunks_per_neighbor=2,
        )
        paths = [h.chunk.path for h in rep.hits]
        # Both relevant original seeds must be retained (never evicted by neighbor chunk dumps).
        assert "entry.ts" in paths
        assert "ranker.ts" in paths
        # Verified called chunk zzzCompute must outrank alphabetical aaa_noisy filler chunks.
        ctx_hits = [h for h in rep.hits if h.reason == "graph_context"]
        assert ctx_hits
        assert ctx_hits[0].chunk.path == "zzz_worker.ts"
        assert ctx_hits[0].chunk.name == "zzzCompute"
        # Per-file diversity cap holds strictly.
        from collections import Counter
        ctx_counts = Counter(h.chunk.path for h in ctx_hits)
        assert all(count <= 2 for count in ctx_counts.values())
        assert rep.seed_count == sum(h.reason == "hybrid_seed" for h in rep.hits)


def test_fast_tokenizers_preserve_identifier_splitting_and_stemming() -> None:
    from importtrail.rag.graph_retrieval import _query_terms
    from importtrail.rag.retrieval import _split_identifier, _text_token_set

    assert _split_identifier("simple") == ["simple"]
    assert _split_identifier("CONST") == ["const"]
    assert _split_identifier("parseURL") == ["parse", "url"]
    assert _split_identifier("HTMLParser") == ["html", "parser"]
    assert _split_identifier("snake_case_name") == ["snake", "case", "name"]
    assert _split_identifier("getHTTPResponseCode") == ["get", "http", "response", "code"]

    qterms = _query_terms("parseURL snake_case simple CONST HTMLParser")
    for expected in ("parseurl", "parse", "url", "snake", "case", "simple", "const", "html", "parser"):
        assert expected in qterms

    tokens = _text_token_set("parsing parseURL snake_case simple CONST")
    for expected in ("parsing", "pars", "parseurl", "parse", "url", "snake", "case", "simple", "simpl", "const"):
        assert expected in tokens


def test_retrieve_graph_memoizes_chunk_overlap_across_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each chunk must be scored via _chunk_overlap at most once per retrieve_graph call."""
    from importtrail.rag import graph_retrieval
    from importtrail.rag.indexing import index_repository_lexical, open_lexical_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "dense_repo"
    repo.mkdir()
    # Shared hub imported by multiple seeds so BFS visits the same neighbor repeatedly.
    (repo / "shared.ts").write_text(
        "export function sharedHelperOne(v: number) { return v + 1; }\n"
        "export function sharedHelperTwo(v: number) { return v + 2; }\n"
        "export function sharedHelperThree(v: number) { return v + 3; }\n",
        encoding="utf-8",
    )
    for i in range(4):
        (repo / f"caller_{i}.ts").write_text(
            "import { sharedHelperOne } from './shared';\n"
            f"export function pipelineCaller{i}(x: number) {{ return sharedHelperOne(x + {i}); }}\n",
            encoding="utf-8",
        )
    index_repository_lexical(repo)
    seen_ids: list[str] = []
    orig = graph_retrieval._chunk_overlap

    def _spy(chunk, qterms):
        seen_ids.append(chunk.id)
        return orig(chunk, qterms)

    monkeypatch.setattr(graph_retrieval, "_chunk_overlap", _spy)
    with open_lexical_index(repo) as idx:
        rep = graph_retrieval.retrieve_graph(
            idx, "pipeline caller shared helper", provider=None,
            direction="dependencies", max_hops=2, seed_limit=4,
            context_limit=10, limit=6,
        )
    assert rep.hits
    # No chunk ID should be tokenized/scored more than once in the same call.
    assert len(seen_ids) == len(set(seen_ids)), f"duplicate _chunk_overlap calls: {seen_ids}"

