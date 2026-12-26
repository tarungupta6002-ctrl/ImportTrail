"""Incremental indexing contracts with deterministic, offline embeddings."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from importtrail.ml.models import ModelIdentity
from importtrail.rag import SQLiteIndex, default_index_path, index_repository
from importtrail.rag.indexing import _metadata


class StubProvider:
    def __init__(self, revision: str = "r1", fail: bool = False) -> None:
        self.identity = ModelIdentity("stub", revision)
        self.calls: list[list[str]] = []
        self.fail = fail

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if self.fail:
            raise RuntimeError("provider failed")
        return [[float(len(text)), 1.0] for text in texts]


def test_add_reuse_modify_delete_and_resolution(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    database = tmp_path / "index.sqlite3"
    (root / "main.ts").write_text('import { value } from "./value";\nexport { value };')
    provider = StubProvider()
    first = index_repository(root, provider, database_path=database)
    assert (first.added, first.modified, first.deleted, first.unchanged) == (1, 0, 0, 0)
    assert first.chunks_embedded > 0
    assert first.elapsed_seconds >= 0
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert index.get_file("main.ts").imports[0].resolution == "unresolved"
        original = index.get_embedding(index.get_file("main.ts").chunks[0].id)
    calls = len(provider.calls)
    second = index_repository(root, provider, database_path=database)
    assert (second.added, second.modified, second.deleted, second.unchanged) == (0, 0, 0, 1)
    assert second.chunks_embedded == 0 and second.embeddings_reused > 0
    assert len(provider.calls) == calls
    (root / "value.ts").write_text("export const value = 1;")
    third = index_repository(root, provider, database_path=database)
    assert third.added == 1 and third.unchanged == 1 and third.imports_reresolved == 1
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert index.get_file("main.ts").imports[0].target == "value.ts"
        assert index.get_embedding(index.get_file("main.ts").chunks[0].id) == original
    (root / "value.ts").write_text("export const value = 2;")
    fourth = index_repository(root, provider, database_path=database)
    assert fourth.modified == 1 and fourth.unchanged == 1
    (root / "value.ts").unlink()
    fifth = index_repository(root, provider, database_path=database)
    assert fifth.deleted == 1 and fifth.imports_reresolved == 1
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert index.get_file("value.ts") is None
        assert index.get_file("main.ts").imports[0].resolution == "unresolved"


def test_failed_inference_preserves_previous_index(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    database = tmp_path / "index.sqlite3"
    source = root / "main.js"
    source.write_text("export const x = 1;")
    provider = StubProvider()
    index_repository(root, provider, database_path=database)
    source.write_text("export const x = 2;")
    with pytest.raises(RuntimeError, match="provider failed"):
        index_repository(root, StubProvider(fail=True), database_path=database)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert "x = 1" in index.get_file("main.js").chunks[0].text


def test_asset_create_and_delete_rechecks_without_embedding(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    database = tmp_path / "index.sqlite3"
    (root / "main.tsx").write_text('import "./styles.css";\nexport const x = 1;')
    provider = StubProvider()
    index_repository(root, provider, database_path=database)
    calls = len(provider.calls)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert index.get_file("main.tsx").imports[0].resolution == "unresolved"
    asset = root / "styles.css"
    asset.write_text("body { color: red; }")
    added = index_repository(root, provider, database_path=database)
    assert (added.added, added.modified, added.deleted, added.unchanged) == (0, 0, 0, 1)
    assert added.chunks_embedded == 0 and added.imports_reresolved == 1
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        imported = index.get_file("main.tsx").imports[0]
        assert (imported.resolution, imported.target) == ("asset", "styles.css")
    asset.unlink()
    removed = index_repository(root, provider, database_path=database)
    assert removed.chunks_embedded == 0 and removed.imports_reresolved == 1
    assert len(provider.calls) == calls
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        imported = index.get_file("main.tsx").imports[0]
        assert (imported.resolution, imported.target) == ("unresolved", None)


def test_concurrent_passes_plan_after_prior_commit(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.ts").write_text('import "./other";')
    (root / "other.ts").write_text("export const value = 1;")
    database = tmp_path / "index.sqlite3"
    started = Event()
    release = Event()

    class BlockingProvider(StubProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            started.set()
            if not release.wait(10):
                raise TimeoutError("Timed out waiting for second pass")
            return super().encode(texts)

    first_provider = BlockingProvider()
    second_provider = StubProvider()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(index_repository, root, first_provider, database_path=database)
        assert started.wait(10)
        second = pool.submit(index_repository, root, second_provider, database_path=database)
        release.set()
        assert first.result(timeout=15).added == 2
        result = second.result(timeout=15)
    assert result.unchanged == 2 and result.added == 0
    assert not second_provider.calls
    with SQLiteIndex(_metadata(root.resolve(), (), second_provider), database) as index:
        assert index.get_file("main.ts").imports[0].target == "other.ts"


def test_source_change_during_inference_rolls_back(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "main.ts"
    source.write_text("export const value = 1;")
    database = tmp_path / "index.sqlite3"
    provider = StubProvider()
    index_repository(root, provider, database_path=database)
    source.write_text("export const value = 2;")

    class MutatingProvider(StubProvider):
        def encode(self, texts: list[str]) -> list[list[float]]:
            source.write_text("export const value = 3;")
            return super().encode(texts)

    with pytest.raises(RuntimeError, match="Source changed during indexing"):
        index_repository(root, MutatingProvider(), database_path=database)
    with SQLiteIndex(_metadata(root.resolve(), (), provider), database) as index:
        assert "value = 1" in index.get_file("main.ts").chunks[0].text


def test_model_change_invalidates_and_rollback_preserves_old_config(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    database = tmp_path / "index.sqlite3"
    (root / "main.ts").write_text("export const x = 1;")
    old = StubProvider("r1")
    assert default_index_path(_metadata(root.resolve(), (), old)) == default_index_path(
        _metadata(root.resolve(), (), StubProvider("r2")))
    index_repository(root, old, database_path=database)
    with pytest.raises(RuntimeError, match="provider failed"):
        index_repository(root, StubProvider("r2", fail=True), database_path=database)
    with SQLiteIndex(_metadata(root.resolve(), (), old), database) as index:
        assert len(index.list_files()) == 1
    new = StubProvider("r2")
    report = index_repository(root, new, database_path=database)
    assert report.added == 1 and report.chunks_embedded > 0
    with SQLiteIndex(_metadata(root.resolve(), (), new), database) as index:
        chunk = index.get_file("main.ts").chunks[0]
        assert index.get_embedding(chunk.id).revision == "r2"


def test_repository_isolation_and_exclusions(tmp_path: Path) -> None:
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    (one / "a.ts").write_text("export const a = 1;")
    (one / "ignored.ts").write_text("export const ignored = 1;")
    (two / "b.ts").write_text("export const b = 1;")
    database = tmp_path / "index.sqlite3"
    provider = StubProvider()
    report = index_repository(one, provider, exclude=("ignored.ts",), database_path=database)
    assert report.added == 1
    with pytest.raises(ValueError, match="another repository"):
        index_repository(two, provider, database_path=database)
    with SQLiteIndex(_metadata(one.resolve(), ("ignored.ts",), provider), database) as index:
        assert [item.path for item in index.list_files()] == ["a.ts"]


@pytest.mark.parametrize("configuration", ["parser", "chunking"])
def test_producer_version_change_rebuilds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          configuration: str) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.js").write_text("export const value = 1;")
    database = tmp_path / "index.sqlite3"
    provider = StubProvider()
    index_repository(root, provider, database_path=database)
    if configuration == "chunking":
        monkeypatch.setattr("importtrail.rag.indexing.CHUNKING_VERSION", "ast-chunks-2")
    else:
        monkeypatch.setattr("importtrail.rag.indexing.version", lambda name: "new-parser")
    report = index_repository(root, provider, database_path=database)
    assert report.added == 1 and report.embeddings_reused == 0
    assert report.chunks_embedded > 0


def test_dashboard_lexical_budget_runs_single_parse_pass_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importtrail.ml.dashboard import MLLimitError, lexical_dashboard_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.ts").write_text("export function alpha() { return 1; }\n", encoding="utf-8")
    parse_calls = 0
    import importtrail.rag.indexing as indexing_mod

    orig_chunk = indexing_mod._chunk_bytes

    def counting_chunk(path: str, source: bytes):
        nonlocal parse_calls
        parse_calls += 1
        return orig_chunk(path, source)

    monkeypatch.setattr(indexing_mod, "_chunk_bytes", counting_chunk)
    res = lexical_dashboard_index(root)
    assert res["indexed"] is True
    assert parse_calls == 1  # Zero duplicate pre-scan chunk_repository() pass!

    # Overflowing max_chunks must roll back and preserve prior valid index!
    (root / "b.ts").write_text("export function beta() { return 2; }\n", encoding="utf-8")
    monkeypatch.setenv("IMPORTTRAIL_ML_MAX_CHUNKS", "1")
    with pytest.raises(MLLimitError, match="chunks"):
        lexical_dashboard_index(root)
    monkeypatch.delenv("IMPORTTRAIL_ML_MAX_CHUNKS", raising=False)
    from importtrail.rag.service import lexical_index_status
    st = lexical_index_status(root)
    assert st["indexed"] is True and st["file_count"] == 1
