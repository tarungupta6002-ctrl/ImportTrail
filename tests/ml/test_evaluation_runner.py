"""A failed model constructor must not hide the lexical baseline result."""

import json
import sys

from evaluation import run


def test_baseline_prints_before_model_constructor_failure(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluation/run.py"])

    def fail(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(run, "SentenceTransformerProvider", fail)
    run.main()
    baseline, failure = json.loads(capsys.readouterr().out)
    assert baseline["retrieval"]["model"] == "token-overlap-baseline"
    assert failure["error"] == "model unavailable"
