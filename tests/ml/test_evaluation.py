"""Labeled quality measures remain deterministic with mocked inference."""

from importtrail.ml.evaluation import evaluate_retrieval, evaluate_similarity
from importtrail.ml.models import Chunk, ModelIdentity


class FakeEmbeddings:
    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity("fake-code", "r1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = {"find add": [1.0, 0.0], "add": [1.0, 0.0],
                   "plus": [0.9, 0.1], "fetch": [0.0, 1.0]}
        return [vectors[text] for text in texts]


def test_retrieval_and_pair_quality() -> None:
    chunks = tuple(Chunk(name, f"{name}.ts", "function", name, 1, 1, name)
                   for name in ("add", "plus", "fetch"))
    retrieval = evaluate_retrieval(chunks, (("find add", "add"),), FakeEmbeddings(), k=1)
    similarity = evaluate_similarity(chunks, frozenset((frozenset(("add", "plus")),)),
                                     FakeEmbeddings(), threshold=0.8)
    assert retrieval.recall_at_k == retrieval.mrr == 1.0
    assert similarity.precision == similarity.recall == 1.0
    assert retrieval.to_dict()["revision"] == "r1"
