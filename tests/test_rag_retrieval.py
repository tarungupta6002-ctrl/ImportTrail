"""Offline lexical, semantic, hybrid, and labeled retrieval evaluation tests."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from importtrail.ml.models import ModelIdentity
from importtrail.rag import (RetrievalExample, SQLiteIndex, evaluate_hybrid,
                             index_repository, open_repository_index, retrieve)
from importtrail.rag.indexing import _metadata


FIXTURE = Path(__file__).resolve().parents[1] / "evaluation" / "hybrid_fixture.json"


class MeaningProvider:
    identity = ModelIdentity("fixture-model", "r1")

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            if any(word in lowered for word in ("token", "authenticat", "credential")):
                vectors.append([1.0, 0.0, 0.0])
            elif any(word in lowered for word in ("sumnumbers", "add numbers")):
                vectors.append([0.0, 1.0, 0.0])
            elif any(word in lowered for word in ("json", "configuration")):
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([0.5, 0.5, 0.5])
        return vectors


def fixture_index(tmp_path: Path) -> tuple[Path, Path, MeaningProvider, dict[str, object]]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    root = tmp_path / "repo"
    root.mkdir()
    for relative, source in data["files"].items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    database = tmp_path / "index.sqlite3"
    provider = MeaningProvider()
    index_repository(root, provider, database_path=database)
    return root, database, provider, data


def test_hybrid_hits_are_real_deterministic_and_json_safe(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    with open_repository_index(root, provider, database_path=database) as index:
        first = retrieve(index, "tokenValid", provider=provider)
        second = retrieve(index, "tokenValid", provider=provider)
        assert first == second
        assert first.hits[0].chunk.path == "src/auth.ts"
        assert (first.hits[0].chunk.start_line, first.hits[0].chunk.end_line) == (1, 1)
        assert first.hits[0].lexical_rank == 1
        assert first.hits[0].semantic_rank == 1
        assert first.hits[0].score > 0
        assert json.loads(json.dumps(first.to_dict()))["hits"][0]["chunk"]["text"].startswith("export")
        assert len(retrieve(index, "tokenValid", provider=provider, limit=1).hits) == 1
        tied = retrieve(index, "unrelated phrase", mode="semantic", provider=provider)
        assert [hit.chunk.id for hit in tied.hits] == sorted(hit.chunk.id for hit in tied.hits)


def test_safe_query_modes_and_empty_index(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        lexical = retrieve(index, '" OR * : tokenValid', mode="lexical")
        assert lexical.hits[0].chunk.path == "src/auth.ts"
        assert lexical.hits[0].semantic_score is None
        semantic = retrieve(index, "authenticate credentials", mode="semantic", provider=provider)
        assert semantic.hits[0].chunk.path == "src/auth.ts"
        assert semantic.hits[0].lexical_score is None
        assert retrieve(index, "***", mode="lexical").hits == ()
        with pytest.raises(ValueError):
            retrieve(index, "", mode="lexical")
        with pytest.raises(ValueError):
            retrieve(index, "x", mode="semantic")
        with pytest.raises(ValueError):
            retrieve(index, "x", mode="lexical", limit=0)
        with pytest.raises(ValueError):
            retrieve(index, "x", mode="hybrid", provider=provider, rrf_k=0)
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with SQLiteIndex(_metadata(empty_root.resolve(), (), provider), tmp_path / "empty.sqlite3") as empty:
        call_count = len(provider.calls)
        assert retrieve(empty, "anything", provider=provider).hits == ()
        assert len(provider.calls) == call_count


def test_stale_files_and_configuration_are_not_returned(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    (root / "src" / "auth.ts").write_text("export const changed = true;", encoding="utf-8")
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        report = retrieve(index, "tokenValid", provider=provider)
        assert "src/auth.ts" in report.stale_files
        assert all(hit.chunk.path != "src/auth.ts" for hit in report.hits)
    changed_provider = MeaningProvider()
    changed_provider.identity = ModelIdentity("fixture-model", "r2")
    with SQLiteIndex(_metadata(root.resolve(), (), changed_provider), database) as stale:
        report = retrieve(stale, "tokenValid", provider=changed_provider)
        assert report.configuration_stale and report.hits == ()


def test_labeled_fixture_evaluates_all_three_methods(tmp_path: Path) -> None:
    root, database, provider, data = fixture_index(tmp_path)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        ids_by_path = {chunk.path: chunk.id for chunk in index.list_chunks()}
        examples = tuple(RetrievalExample(item["query"], ids_by_path[item["target_path"]])
                         for item in data["queries"])
        evaluation = evaluate_hybrid(index, examples, provider, k=1)
        assert evaluation.count == 3
        # Phase 3.1 split camelCase FTS5 indexing lifted lexical recall@1 to 2/3, and
        # P1 general-purpose morphology (e.g. parsing/parse/parser) lifts it to 1.0.
        assert evaluation.lexical.recall_at_k == pytest.approx(1.0)
        assert evaluation.semantic.recall_at_k == 1.0
        assert evaluation.hybrid.recall_at_k == 1.0
        assert evaluation.hybrid.mrr == 1.0
        assert evaluation.lexical.mrr == pytest.approx(1.0)
        assert json.loads(json.dumps(evaluation.to_dict()))["k"] == 1
        with pytest.raises(ValueError):
            evaluate_hybrid(index, (), provider)
        with pytest.raises(ValueError):
            evaluate_hybrid(index, (RetrievalExample("x", "absent"),), provider)
        later = evaluate_hybrid(index, (RetrievalExample("tokenValid JSON", ids_by_path["src/parser.ts"]),),
                                provider, k=1)
        assert later.lexical.recall_at_k == 0.0
        assert later.lexical.mrr == 0.5


def test_missing_embedding_is_reported_without_losing_lexical_hit(tmp_path: Path) -> None:
    root, database, provider, _data = fixture_index(tmp_path)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        auth = next(chunk for chunk in index.list_chunks() if chunk.path == "src/auth.ts")
        with index.transaction():
            index._connection.execute("DELETE FROM embeddings WHERE chunk_id = ?", (auth.id,))
        report = retrieve(index, "tokenValid", provider=provider)
        assert report.missing_embeddings == 1
        assert report.hits[0].chunk.id == auth.id
        assert report.hits[0].semantic_rank is None


def test_writer_can_commit_while_query_inference_waits(tmp_path: Path) -> None:
    root, database, _provider, _data = fixture_index(tmp_path)
    started = Event()
    release = Event()

    class BlockingProvider(MeaningProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            started.set()
            if not release.wait(10):
                raise TimeoutError("Query inference timed out")
            return super().encode(texts)

    def search() -> object:
        provider = BlockingProvider()
        with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
            return retrieve(index, "tokenValid", provider=provider)

    def write() -> None:
        with SQLiteIndex(_metadata(root.resolve(), (), MeaningProvider()), database) as index:
            with index.transaction():
                file = index.get_file("src/math.js")
                assert file is not None
                index.put_file(replace(file.file, modified_ns=file.file.modified_ns + 1))

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = pool.submit(search)
        assert started.wait(10)
        writer = pool.submit(write)
        try:
            writer.result(timeout=3)
        finally:
            release.set()
        assert result.result(timeout=10).hits[0].chunk.path == "src/auth.ts"


def test_source_deleted_during_query_inference_is_stale(tmp_path: Path) -> None:
    root, database, _provider, _data = fixture_index(tmp_path)

    class DeletingProvider(MeaningProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            (root / "src" / "auth.ts").unlink()
            return super().encode(texts)

    provider = DeletingProvider()
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        report = retrieve(index, "tokenValid", provider=provider)
    assert "src/auth.ts" in report.stale_files
    assert all(hit.chunk.path != "src/auth.ts" for hit in report.hits)


def test_evaluation_rejects_concurrent_index_change(tmp_path: Path) -> None:
    root, database, _provider, _data = fixture_index(tmp_path)

    class UpdatingProvider(MeaningProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            if texts == ["tokenValid"]:
                (root / "src" / "extra.ts").write_text("export const tokenValidExtra = true;")
                index_repository(root, MeaningProvider(), database_path=database)
            return super().encode(texts)

    provider = UpdatingProvider()
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        auth = next(chunk for chunk in index.list_chunks() if chunk.path == "src/auth.ts")
        with pytest.raises(RuntimeError, match="Index changed during evaluation"):
            evaluate_hybrid(index, (RetrievalExample("tokenValid", auth.id),), provider, k=1)


def test_lexical_retrieval_prefers_method_over_parent_class_and_damps_dts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.rag.indexing import index_repository_lexical, open_lexical_index

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "Renderer.ts").write_text(
        "\n".join([
            "export class _Renderer<ParserOutput = string, RendererOutput = string> {",
            "  space(): RendererOutput { return '' as RendererOutput; }",
            "  code(text: string, lang: string): RendererOutput {",
            "    return ('<pre><code>' + lang + text + '</code></pre>') as RendererOutput;",
            "  }",
            "  heading(text: string): RendererOutput { return ('<h1>' + text + '</h1>') as RendererOutput; }",
            "}",
        ]),
        encoding="utf-8",
    )
    (tmp_path / "helper.d.ts").write_text(
        "/** Generate unique random token using Math.random */\nexport declare function makeToken(size?: number): string;\n",
        encoding="utf-8",
    )
    (tmp_path / "helper.js").write_text(
        "export function makeToken(size = 8) {\n  return Math.random().toString(36).slice(2, 2 + size);\n}\n",
        encoding="utf-8",
    )
    index_repository_lexical(tmp_path)
    with open_lexical_index(tmp_path) as index:
        code_rep = retrieve(
            index,
            "How does the default renderer output fenced code blocks as HTML?",
            mode="lexical",
            limit=5,
            filter_stop_words=True,
        )
        assert code_rep.hits[0].chunk.kind == "method"
        assert code_rep.hits[0].chunk.name == "code"

        tok_rep = retrieve(
            index,
            "How does makeToken generate a random token using Math.random?",
            mode="lexical",
            limit=5,
            filter_stop_words=True,
        )
        assert tok_rep.hits[0].chunk.path == "helper.js"
