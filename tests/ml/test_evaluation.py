"""Labeled quality measures remain deterministic with mocked inference."""

import pytest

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


def test_retrieval_outside_top_k_and_invalid_labels() -> None:
    chunks = tuple(Chunk(name, f"{name}.ts", "function", name, 1, 1, name)
                   for name in ("add", "plus", "fetch"))
    report = evaluate_retrieval(chunks, (("find add", "plus"),), FakeEmbeddings(), k=1)
    assert report.recall_at_k == 0.0
    assert report.mrr == 0.5
    with pytest.raises(ValueError, match="examples"):
        evaluate_retrieval(chunks, (), FakeEmbeddings())
    with pytest.raises(ValueError, match="positive k"):
        evaluate_retrieval(chunks, (("find add", "add"),), FakeEmbeddings(), k=0)
    with pytest.raises(ValueError, match="absent"):
        evaluate_retrieval(chunks, (("find add", "missing"),), FakeEmbeddings())


def test_similarity_no_predictions_and_invalid_pairs() -> None:
    chunks = tuple(Chunk(name, f"{name}.ts", "function", name, 1, 1, name)
                   for name in ("add", "plus", "fetch"))
    positives = frozenset((frozenset(("add", "plus")),))
    report = evaluate_similarity(chunks, positives, FakeEmbeddings(), threshold=1.0)
    assert (report.precision, report.recall, report.true_positive,
            report.false_positive, report.false_negative) == (0.0, 0.0, 0, 0, 1)
    with pytest.raises(ValueError, match="Positive pairs"):
        evaluate_similarity(chunks, frozenset((frozenset(("add", "missing")),)), FakeEmbeddings())
    with pytest.raises(ValueError, match="threshold"):
        evaluate_similarity(chunks, positives, FakeEmbeddings(), threshold=1.1)
