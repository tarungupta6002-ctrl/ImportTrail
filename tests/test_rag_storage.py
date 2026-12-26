"""Milestone 1 storage contracts; no model inference or network access."""

import json
from dataclasses import replace
from pathlib import Path
import sqlite3

import pytest

from importtrail.ml.models import Chunk
from importtrail.models import ImportRecord
from importtrail.rag import (EmbeddingRecord, FileMetadata, IndexMetadata,
                             SQLiteIndex, default_index_path)


def metadata(root: Path) -> IndexMetadata:
    return IndexMetadata(str(root), ("node_modules",), "tree-sitter-0.25",
                         "ast-chunks-1", "mock-code-model", "revision-1")


def records() -> tuple[FileMetadata, Chunk, ImportRecord, EmbeddingRecord]:
    file = FileMetadata("src/main.ts", "a" * 64, 42, 1234)
    chunk = Chunk("src/main.ts:0-42:module", file.path, "module", None, 1, 2,
                  'import { x } from "./x";\nexport { x };')
    imported = ImportRecord(file.path, 1, "./x", "import", "local", "src/x.ts")
    embedding = EmbeddingRecord(chunk.id, (0.25, -0.5, 1.0), "mock-code-model", "revision-1")
    return file, chunk, imported, embedding


def test_models_are_json_serializable(tmp_path: Path) -> None:
    file, chunk, imported, embedding = records()
    for model in (metadata(tmp_path), file, chunk, imported, embedding):
        assert isinstance(json.loads(json.dumps(model.to_dict())), dict)
    assert embedding.to_dict()["vector"] == [0.25, -0.5, 1.0]


def test_create_persist_fts_and_cascade(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "index.sqlite3"
    file, chunk, imported, embedding = records()
    with SQLiteIndex(metadata(tmp_path), path) as index:
        with index.transaction():
            index.put_file(file)
            index.put_chunk(chunk)
            index.put_embedding(embedding)
            index.put_imports(file.path, (imported, imported))
        assert index.get_file(file.path) is not None
    with SQLiteIndex(metadata(tmp_path), path) as index:
        stored = index.get_file(file.path)
        assert stored is not None
        assert stored.file == file
        assert stored.chunks == (chunk,)
        assert stored.imports == (imported, imported)
        assert json.loads(json.dumps(stored.to_dict()))["chunks"][0]["path"] == file.path
        assert index.get_embedding(chunk.id) == embedding
        assert index._connection.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'export'").fetchone()[0] == chunk.id
        assert index._connection.execute("PRAGMA user_version").fetchone()[0] == 2
        with index.transaction():
            index.delete_file(file.path)
        assert index.get_file(file.path) is None
        assert index.get_embedding(chunk.id) is None
        assert index._connection.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 0


def test_rollback_including_fts_and_foreign_keys(tmp_path: Path) -> None:
    file, chunk, imported, embedding = records()
    with SQLiteIndex(metadata(tmp_path), tmp_path / "index.sqlite3") as index:
        with pytest.raises(RuntimeError, match="abort"):
            with index.transaction():
                index.put_file(file)
                index.put_chunk(chunk)
                index.put_imports(file.path, (imported,))
                index.put_embedding(embedding)
                raise RuntimeError("abort")
        assert index.get_file(file.path) is None
        assert index._connection.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 0
        with pytest.raises(sqlite3.IntegrityError):
            with index.transaction():
                index.put_chunk(chunk)
        assert index._connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def test_identity_version_and_transaction_guards(tmp_path: Path) -> None:
    path = tmp_path / "index.sqlite3"
    first = metadata(tmp_path)
    assert default_index_path(first) != default_index_path(metadata(tmp_path / "other"))
    with SQLiteIndex(first, path) as index:
        with pytest.raises(RuntimeError, match="transaction"):
            index.put_file(records()[0])
        with pytest.raises(RuntimeError, match="Nested"):
            with index.transaction():
                with index.transaction():
                    pass
        with pytest.raises(ValueError, match="root-relative"):
            with index.transaction():
                index.put_file(FileMetadata("../escape.ts", "hash", 1, 1))
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="another repository"):
        SQLiteIndex(metadata(other), path)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 99")
    with pytest.raises(ValueError, match="schema version"):
        SQLiteIndex(first, path)


def test_stale_connection_cannot_write_old_model_embedding(tmp_path: Path) -> None:
    path = tmp_path / "index.sqlite3"
    old_metadata = metadata(tmp_path)
    new_metadata = replace(old_metadata, embedding_revision="revision-2")
    file, chunk, _imported, embedding = records()
    with SQLiteIndex(old_metadata, path) as stale:
        with stale.transaction():
            stale.put_file(file)
            stale.put_chunk(chunk)
            stale.put_embedding(embedding)
        with SQLiteIndex(new_metadata, path) as current:
            with current.transaction():
                current.reset_for_configuration()
                current.put_file(file)
                current.put_chunk(chunk)
                current.put_embedding(replace(embedding, revision="revision-2"))
        with pytest.raises(RuntimeError, match="Reset index configuration"):
            with stale.transaction():
                stale.put_embedding(embedding)
    with SQLiteIndex(new_metadata, path) as current:
        assert current.get_embedding(chunk.id).revision == "revision-2"


def test_delete_uses_database_key_when_target_resolves_outside(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    file, chunk, _imported, _embedding = records()
    with SQLiteIndex(metadata(root), tmp_path / "index.sqlite3") as index:
        with index.transaction():
            index.put_file(file)
            index.put_chunk(chunk)
        original_resolve = Path.resolve

        def external_target(path: Path, *args: object, **kwargs: object) -> Path:
            if path == root / file.path:
                return tmp_path / "outside.ts"
            return original_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", external_target)
        with pytest.raises(ValueError, match="escapes"):
            with index.transaction():
                index.put_file(file)
        with index.transaction():
            index.delete_file(file.path)
        assert index.list_files() == ()
        assert index.get_embedding(chunk.id) is None
        with pytest.raises(ValueError, match="root-relative"):
            with index.transaction():
                index.delete_file("../outside.ts")


def test_change_token_detects_wal_commit_before_checkpoint(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    database = tmp_path / "index.sqlite3"
    identity = metadata(root)
    with SQLiteIndex(identity, database) as reader:
        assert reader._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        with SQLiteIndex(identity, database) as writer:
            before = reader.change_token()
            with writer.transaction():
                writer.put_file(FileMetadata("source.ts", "a" * 64, 1, 1))
            assert Path(str(database) + "-wal").exists()
            assert reader.change_token() != before


def test_counts_bulk_imports_and_bulk_embeddings_match_rows(tmp_path: Path) -> None:
    path = tmp_path / "index.sqlite3"
    file, chunk, imported, embedding = records()
    with SQLiteIndex(metadata(tmp_path), path) as index:
        with index.transaction():
            index.put_file(file)
            index.put_chunk(chunk)
            index.put_imports(file.path, (imported,))
            index.put_embedding(embedding)
        assert index.count_files() == 1
        assert index.count_chunks() == 1
        assert index.list_all_imports() == {file.path: (imported,)}
        assert index.get_embeddings_map("mock-code-model", "revision-1") == {
            chunk.id: embedding.vector
        }
        assert index.get_embeddings_for_ids([chunk.id, "missing"], "mock-code-model", "revision-1") == {
            chunk.id: embedding.vector
        }
        assert index.get_embeddings_map("other", "revision-1") == {}
