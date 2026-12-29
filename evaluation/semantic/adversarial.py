"""Attack the confidence gate with forged browser scores. No network or model calls.

python adversarial.py SUITE.json --repos-dir DIR --db-dir DIR --work-dir DIR --out FILE

Unanswerable and wrong-repository questions should stay unanswered even when a client
claims a perfect similarity for random chunks, or inflates its genuine nearest chunks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from run import CROSS_PER_REPO, payload, proto
from importtrail.rag.service import open_lexical_index

ATTACKS = ("honest", "random_ids_score_1", "nearest_ids_score_1", "foreign_ids_score_1")


def forge(attack: str, ids: list[str], cosine: np.ndarray, foreign: list[str],
          pick: random.Random) -> list[tuple[str, float]]:
    """Build the candidate list a hostile or broken browser could send."""
    top = np.argsort(-cosine, kind="stable")[:proto.MAX_CANDIDATES]
    if attack == "honest":
        return [(ids[i], float(cosine[i])) for i in top]
    if attack == "nearest_ids_score_1":
        return [(ids[i], 1.0) for i in top]
    pool = foreign if attack.startswith("foreign") else ids
    return [(item, 1.0) for item in pick.sample(pool, min(proto.MAX_CANDIDATES, len(pool)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", type=Path)
    for option in ("--repos-dir", "--db-dir", "--work-dir", "--out"):
        parser.add_argument(option, type=Path, required=True)
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    ids, vectors, queries = {}, {}, {}
    for name in suite["repos"]:
        stem = f"{args.suite.stem}__{name}"
        exported = json.loads((args.work_dir / "chunks" / f"{stem}.json").read_text(encoding="utf-8"))
        rows = np.fromfile(args.work_dir / "vectors" / f"{stem}.bin", dtype=np.float32).reshape(-1, 384)
        ids[name] = [chunk["id"] for chunk in exported["chunks"]]
        vectors[name] = rows[:len(ids[name])]
        queries.update(zip(exported["questions"], rows[len(ids[name]):]))
    names = list(suite["repos"])
    counts = {attack: {kind: {"strong": 0, "weak": 0, "none": 0}
                       for kind in ("unsupported", "cross_repository")} for attack in ATTACKS}
    pick = random.Random(17)
    for position, name in enumerate(names):
        foreign = ids[names[(position + 1) % len(names)]]
        others = [case["q"] for case in suite["cases"] if case["repo"] != name]
        questions = [("unsupported", item["q"]) for item in suite["unsupported"] if item["repo"] == name]
        questions += [("cross_repository", q) for q in pick.sample(others, CROSS_PER_REPO)]
        with open_lexical_index(args.repos_dir / suite["repos"][name]["root"],
                                database_path=args.db_dir / f"{args.suite.stem}__{name}.sqlite") as index:
            for attack in ATTACKS:
                for kind, question in questions:
                    scores = forge(attack, ids[name], vectors[name] @ queries[question], foreign,
                                   random.Random(question))
                    level = payload(index, question, scores, "integrated", f"eval:{name}")["level"]
                    counts[attack][kind][level] += 1
    args.out.write_text(json.dumps({"suite": args.suite.stem, "attacks": counts}, indent=1) + "\n",
                        encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
