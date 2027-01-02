"""Unit tests for Phase DW-7.5: contextual multilingual/discourse filtering, module defs, and negatives."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from importtrail.rag import experimental, qa, retrieval
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(json.dumps({"name": "queue-demo"}), encoding="utf-8")
    (root / "lib").mkdir(exist_ok=True)
    (root / "lib" / "backoffs.js").write_text(
        "const builtinStrategies = {\n"
        "  fixed(delay) { return () => delay; },\n"
        "  exponential(delay) { return (n) => Math.round((Math.pow(2, n) - 1) * delay); }\n"
        "};\n"
        "module.exports = {\n"
        "  normalize(backoff) { return typeof backoff === 'number' ? { type: 'fixed', delay: backoff } : backoff; },\n"
        "  calculate(backoff, attemptsMade) { return builtinStrategies[backoff.type](backoff.delay)(attemptsMade); }\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "lib" / "job.js").write_text(
        "const backoffs = require('./backoffs');\n"
        "function retryJob(job, attemptsMade) {\n"
        "  return backoffs.calculate(job.opts.backoff, attemptsMade);\n"
        "}\n"
        "module.exports = { retryJob };\n",
        encoding="utf-8",
    )
    (root / "lib" / "route.js").write_text(
        "const { retryJob } = require('./job');\n"
        "function handleRetryRoute(req, res) {\n"
        "  return res.json(retryJob(req.job, req.attempts));\n"
        "}\n"
        "module.exports = { handleRetryRoute };\n",
        encoding="utf-8",
    )
    (root / "lib" / "custom_id.js").write_text(
        "function trace(event) { return { traced: event }; }\n"
        "function kaise(flag) { return Boolean(flag); }\n"
        "module.exports = { trace, kaise };\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


def test_hinglish_query_succeeds_while_hinglish_absent_tech_abstains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "0")
    db = _make_repo(tmp_path / "r1")
    with open_lexical_index(tmp_path / "r1", database_path=db) as idx:
        ok = qa.preview_codebase_evidence(
            idx,
            "job retry backoff delay kaise calculate hota hai aur execute karta hai?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
        )
        assert ok.status == "ready"
        assert any(it["path"] in ("lib/backoffs.js", "lib/job.js") for it in ok.evidence)

        # Hard Hinglish negatives with absent technologies MUST abstain!
        for neg_q in (
            "Stripe webhook signature kaise verify hota hai aur subscription kaise update hoti hai?",
            "Prisma MongoDB schema me user records kaise save aur query hote hain?",
            "Elasticsearch index aur GraphQL resolvers search queries kaise execute karte hain?",
        ):
            neg = qa.preview_codebase_evidence(
                idx, neg_q, retrieval="lexical_graph", limit=6, max_context_chars=32000
            )
            assert neg.status == "insufficient_evidence", f"False answer leak on: {neg_q}"


def test_real_identifiers_matching_discourse_or_hinglish_words_are_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    db = _make_repo(tmp_path / "r2")
    with open_lexical_index(tmp_path / "r2", database_path=db) as idx:
        res_trace = retrieval.retrieve(
            idx, "trace", mode="lexical", provider=None, filter_stop_words=True, require_coverage=True
        )
        assert res_trace.hits and res_trace.hits[0].chunk.path == "lib/custom_id.js"
        res_kaise = retrieval.retrieve(
            idx, "kaise", mode="lexical", provider=None, filter_stop_words=True, require_coverage=True
        )
        assert res_kaise.hits and res_kaise.hits[0].chunk.path == "lib/custom_id.js"


def test_compact_module_level_definition_preserved_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED_HINTS", "0")
    assert experimental._ENABLE_DW75_MODULE_DEFS is False
    assert experimental._ENABLE_DW75_ENTRYPOINT_HOPS is False
    assert retrieval._ENABLE_DW75_DISCOURSE is False
    assert retrieval._ENABLE_DW75_MULTILINGUAL is True
    monkeypatch.setattr(experimental, "_ENABLE_DW75_MODULE_DEFS", True)
    db = _make_repo(tmp_path / "r3")
    with open_lexical_index(tmp_path / "r3", database_path=db) as idx:
        prev = qa.preview_codebase_evidence(
            idx,
            "How are retry backoff delays calculated for failed jobs?",
            retrieval="lexical_graph",
            limit=6,
            max_context_chars=32000,
            max_input_tokens=8000,
        )
        assert prev.status == "ready"
        assert any(
            it["path"] == "lib/backoffs.js" and "builtinStrategies" in it.get("code", "")
            for it in prev.evidence
        )
