"""JSON-safe records for the local RAG index storage layer."""

from dataclasses import asdict, dataclass
from typing import Any

from importtrail.ml.models import Chunk
from importtrail.models import ImportRecord


@dataclass(frozen=True, slots=True)
class IndexMetadata:
    """Identity of one repository index and its producer versions."""

    repository_root: str
    exclusions: tuple[str, ...]
    parser_version: str
    chunking_version: str
    embedding_model: str
    embedding_revision: str
    schema_version: int = 2
    alias_config_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return only JSON-native values."""
        return {**asdict(self), "exclusions": list(self.exclusions)}


@dataclass(frozen=True, slots=True)
class FileMetadata:
    """Content identity and filesystem metadata for a root-relative file."""

    path: str
    content_hash: str
    size_bytes: int
    modified_ns: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-native record."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    """One chunk vector with the exact model identity that produced it."""

    chunk_id: str
    vector: tuple[float, ...]
    model: str
    revision: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the vector to a JSON array."""
        return {**asdict(self), "vector": list(self.vector)}


@dataclass(frozen=True, slots=True)
class IndexedFile:
    """A file and its persisted AST and import records."""

    file: FileMetadata
    chunks: tuple[Chunk, ...]
    imports: tuple[ImportRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-native nested record."""
        return {"file": self.file.to_dict(),
                "chunks": [chunk.to_dict() for chunk in self.chunks],
                "imports": [record.to_dict() for record in self.imports]}
