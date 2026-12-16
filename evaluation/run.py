"""Run reproducible labeled evaluation with lexical and selected code models."""

import argparse
import json
from pathlib import Path
import re

from importtrail.ml.embeddings import EmbeddingProvider, MLConfig, SentenceTransformerProvider
from importtrail.ml.evaluation import evaluate_retrieval, evaluate_similarity
from importtrail.ml.models import Chunk, ModelIdentity


class TokenBaseline:
    """Simple binary token-overlap baseline with no learned parameters."""

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity("token-overlap-baseline", "v1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        tokens = [set(re.findall(r"[a-z]+", text.lower())) for text in texts]
        vocabulary = sorted(set().union(*tokens)) if tokens else []
        return [[float(word in words) for word in vocabulary] for words in tokens]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MLConfig().model)
    parser.add_argument("--revision", default=MLConfig().revision)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    arguments = parser.parse_args()
    data = json.loads(Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8"))
    chunks = tuple(Chunk(item["id"], item["path"], item["kind"], item["name"],
                         1, 1, item["text"]) for item in data["chunks"])
    examples = tuple((item["text"], item["relevant"]) for item in data["queries"])
    positives = frozenset(frozenset(pair) for pair in data["similar_pairs"])
    providers = (
        ("token-overlap-baseline", "v1", lambda: TokenBaseline()),
        (arguments.model, arguments.revision, lambda: SentenceTransformerProvider(
            MLConfig(arguments.model, arguments.revision, arguments.cache_dir, arguments.allow_download))),
    )
    results = []
    for model, revision, create_provider in providers:
        try:
            provider: EmbeddingProvider = create_provider()
            retrieval = evaluate_retrieval(chunks, examples, provider, k=3)
            similarity = evaluate_similarity(chunks, positives, provider, threshold=0.5)
            results.append({"retrieval": retrieval.to_dict(),
                            "similarity": similarity.to_dict()})
        except (RuntimeError, ValueError) as error:
            results.append({"model": model, "revision": revision, "error": str(error)})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
