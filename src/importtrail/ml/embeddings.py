"""Optional Sentence Transformers adapter with explicit model selection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from importtrail.ml.models import ModelIdentity

DEFAULT_MODEL = "flax-sentence-embeddings/st-codesearch-distilroberta-base"
DEFAULT_REVISION = "23d22ea4191fc9d006833d3b62694949f1ffebd1"


@dataclass(frozen=True, slots=True)
class MLConfig:
    """Model identity, local cache location, and explicit download policy."""

    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    cache_dir: Path | None = None
    allow_download: bool = False
    batch_size: int = 16

    def __post_init__(self) -> None:
        if not self.model or not self.revision:
            raise ValueError("Model and revision must be specified")
        if self.batch_size < 1:
            raise ValueError("Batch size must be positive")


class EmbeddingProvider(Protocol):
    """Injectable embedding interface for model inference and deterministic tests."""

    @property
    def identity(self) -> ModelIdentity: ...

    def encode(self, texts: list[str]) -> list[list[float]]: ...


def encode_vectors(provider: EmbeddingProvider, texts: list[str]) -> list[list[float]]:
    """Encode texts and reject a provider output with the wrong vector count."""
    vectors = provider.encode(texts)
    if len(vectors) != len(texts):
        raise ValueError("Embedding provider returned the wrong number of vectors")
    return vectors


class SentenceTransformerProvider:
    """Load a pre-trained code model only when inference is requested."""

    def __init__(self, config: MLConfig = MLConfig()) -> None:
        self.config = config
        self._model = None

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity(self.config.model, self.config.revision)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return normalized embeddings; never download without opt-in."""
        if not texts:
            return []
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install the optional ML extra: pip install importtrail[ml]") from error
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.config.model, revision=self.config.revision,
                    cache_folder=str(self.config.cache_dir) if self.config.cache_dir else None,
                    local_files_only=not self.config.allow_download,
                    trust_remote_code=False,
                )
            except Exception as error:
                raise RuntimeError(
                    f"Unable to load model {self.config.model}@{self.config.revision} "
                    "from the local cache; download requires explicit opt-in"
                ) from error
        try:
            vectors = self._model.encode(
                texts, batch_size=self.config.batch_size, normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [[float(value) for value in row] for row in vectors]
        except Exception as error:
            raise RuntimeError(f"Model inference failed: {error}") from error
