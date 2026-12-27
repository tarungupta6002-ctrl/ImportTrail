"""Milestone 3.3d regression tests: lexical GraphRAG CLI & SDK parity without ML deps."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
from typer.testing import CliRunner

import importtrail
import importtrail.rag as rag_pkg
from importtrail.rag.llm import LLMMessage, LLMProviderError
from importtrail.rag.qa import ConsentMismatchError
from importtrail.sdk_cli.app import app

runner = CliRunner()


class _MockLLM:
    def __init__(self, *, name: str = "gemini", model: str = "gemini-2.0-flash",
                 is_remote: bool = True, reply: str | None = None,
                 error: Exception | None = None) -> None:
        self.name = name
        self.model = model
        self.is_remote = is_remote
        self._reply = reply
        self._error = error
        self.calls: list[tuple[LLMMessage, ...]] = []

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        self.calls.append(messages)
        if self._error is not None:
            raise self._error
        if self._reply is not None:
            return self._reply
        payload = json.loads(messages[-1].content)
        first = payload["evidence"][0]
        return json.dumps({
            "answer": f"{first.get('symbol_name') or first['path']} implements this [E1].",
            "citations": ["E1"],
        })


def _make_ts_esm_repo(root: Path) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "order.ts").write_text(
        "import { computeTax } from './tax';\n"
        "export function finalizeOrder(subtotal: number, region: string) {\n"
        "  const tax = computeTax(subtotal, region);\n"
        "  return subtotal + tax;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "tax.ts").write_text(
        "export function computeTax(subtotal: number, region: string) {\n"
        "  return region === 'EU' ? subtotal * 0.2 : subtotal * 0.08;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "tax.d.ts").write_text(
        "/** Calculates regional sales tax. */\n"
        "export declare function computeTax(subtotal: number, region: string): number;\n",
        encoding="utf-8",
    )


def _make_cjs_repo(root: Path) -> None:
    (root / "lib").mkdir(parents=True, exist_ok=True)
    (root / "lib" / "format.js").write_text(
        "function formatSlug(title) {\n"
        "  return title.toLowerCase().replace(/\\s+/g, '-');\n"
        "}\n"
        "module.exports = { formatSlug };\n",
        encoding="utf-8",
    )
    (root / "lib" / "publish.js").write_text(
        "const { formatSlug } = require('./format');\n"
        "function publishArticle(title) {\n"
        "  return `/posts/${formatSlug(title)}`;\n"
        "}\n"
        "module.exports = { publishArticle };\n",
        encoding="utf-8",
    )


def _make_monorepo(root: Path) -> None:
    (root / "packages" / "core" / "src").mkdir(parents=True, exist_ok=True)
    (root / "packages" / "web" / "src").mkdir(parents=True, exist_ok=True)
    (root / "packages" / "core" / "src" / "pricing.ts").write_text(
        "export function calculateTierPrice(seats: number) {\n"
        "  return seats > 10 ? seats * 15 : seats * 20;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "packages" / "core" / "src" / "index.ts").write_text(
        "export { calculateTierPrice } from './pricing';\n",
        encoding="utf-8",
    )
    (root / "packages" / "web" / "src" / "checkout.ts").write_text(
        "import { calculateTierPrice } from '../../core/src/index';\n"
        "export function quoteWorkspace(seats: number) {\n"
        "  return calculateTierPrice(seats);\n"
        "}\n",
        encoding="utf-8",
    )


def test_public_exports_present_without_ml_dependencies() -> None:
    for symbol in (
        "index_codebase_lexical", "lexical_index_status",
        "search_codebase_lexical", "preview_codebase_lexical",
        "answer_codebase_lexical", "EvidencePreview", "ConsentMismatchError",
    ):
        assert hasattr(importtrail, symbol), f"importtrail missing {symbol}"
        assert hasattr(rag_pkg, symbol), f"importtrail.rag missing {symbol}"
    # Importing lexical GraphRAG APIs must never force torch or sentence_transformers.
    assert "sentence_transformers" not in sys.modules


def test_cli_lexical_graphrag_index_search_preview_and_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "ts_repo"
    _make_ts_esm_repo(repo)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # Missing lexical index gives predictable exit code 2 and clean stderr.
    missing = runner.invoke(app, ["rag", "search", str(repo), "finalizeOrder", "--lexical", "--graph"])
    assert missing.exit_code == 2
    assert "rag index --lexical" in missing.stderr
    assert not missing.stdout

    # Index without ML deps.
    idx = runner.invoke(app, ["rag", "index", str(repo), "--lexical"])
    assert idx.exit_code == 0, idx.stderr
    assert json.loads(idx.stdout)["added"] == 3

    # Search with --lexical --graph and explicit direction/hops.
    res = runner.invoke(app, [
        "rag", "search", str(repo), "finalizeOrder",
        "--lexical", "--graph", "--direction", "dependencies", "--hops", "2", "--limit", "5",
    ])
    assert res.exit_code == 0, res.stderr
    hits = json.loads(res.stdout)["hits"]
    paths = {h["chunk"]["path"] for h in hits}
    assert "src/order.ts" in paths and "src/tax.ts" in paths

    # Invalid direction & hops fail cleanly with exit code 2.
    bad_dir = runner.invoke(app, [
        "rag", "search", str(repo), "finalizeOrder", "--lexical", "--graph", "--direction", "sideways",
    ])
    assert bad_dir.exit_code == 2
    bad_hops = runner.invoke(app, [
        "rag", "search", str(repo), "finalizeOrder", "--lexical", "--graph", "--hops", "9",
    ])
    assert bad_hops.exit_code != 0

    # Preview works without LLM or consent.
    def _no_llm(*_a, **_kw):
        raise AssertionError("Preview must never construct an LLM provider!")

    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", _no_llm)
    prev = runner.invoke(app, [
        "rag", "preview", str(repo), "How does finalizeOrder work?",
        "--graph", "--direction", "dependencies", "--hops", "2",
        "--provider", "gemini", "--model", "gemini-2.0-flash",
    ])
    assert prev.exit_code == 0, prev.stderr
    prev_body = json.loads(prev.stdout)
    assert prev_body["status"] == "ready"
    assert prev_body["retrieval"] == "lexical_graph"
    assert prev_body["snapshot_id"] and prev_body["evidence_digest"] and prev_body["consent_digest"]

    # ask --preview also makes zero LLM calls.
    prev2 = runner.invoke(app, [
        "rag", "ask", str(repo), "How does finalizeOrder work?",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash", "--preview",
    ])
    assert prev2.exit_code == 0, prev2.stderr
    assert json.loads(prev2.stdout)["evidence_digest"] == prev_body["evidence_digest"]

    # Remote ask without consent fails safely with exit code 2 and zero LLM calls.
    llm = _MockLLM()
    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", lambda *_a, **_kw: llm)
    no_consent = runner.invoke(app, [
        "rag", "ask", str(repo), "How does finalizeOrder work?",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash",
    ])
    assert no_consent.exit_code == 2
    assert "consent" in no_consent.stderr.lower()
    assert len(llm.calls) == 0

    # Remote ask with mismatched digest fails safely with exit code 2 and zero LLM calls.
    bad_dig = runner.invoke(app, [
        "rag", "ask", str(repo), "How does finalizeOrder work?",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash",
        "--consent-remote-source",
        "--expected-snapshot-id", prev_body["snapshot_id"],
        "--expected-evidence-digest", "deadbeefdeadbeef",
        "--expected-consent-digest", prev_body["consent_digest"],
    ])
    assert bad_dig.exit_code == 2
    assert len(llm.calls) == 0

    # Remote ask with --consent-remote-source + matching digests succeeds.
    ok = runner.invoke(app, [
        "rag", "ask", str(repo), "How does finalizeOrder work?",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash",
        "--consent-remote-source",
        "--expected-snapshot-id", prev_body["snapshot_id"],
        "--expected-evidence-digest", prev_body["evidence_digest"],
        "--expected-consent-digest", prev_body["consent_digest"],
    ])
    assert ok.exit_code == 0, ok.stderr
    ans = json.loads(ok.stdout)
    assert ans["status"] == "answered"
    assert ans["retrieval"] == "lexical_graph"
    assert ans["evidence_digest"] == prev_body["evidence_digest"]
    assert ans["citations"]

    # Insufficient evidence exits 0 with honest abstention and zero LLM calls.
    llm_unrel = _MockLLM()
    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", lambda *_a, **_kw: llm_unrel)
    unrel = runner.invoke(app, [
        "rag", "ask", str(repo), "quantum satellite orbital propulsion",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash",
        "--share-source",
    ])
    assert unrel.exit_code == 0, unrel.stderr
    assert json.loads(unrel.stdout)["status"] == "insufficient_evidence"
    assert len(llm_unrel.calls) == 0

    # Provider error exits 2 with structured JSON report.
    llm_err = _MockLLM(error=LLMProviderError("Gateway timeout", code="provider_unavailable", retryable=False))
    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", lambda *_a, **_kw: llm_err)
    failed = runner.invoke(app, [
        "rag", "ask", str(repo), "How does finalizeOrder work?",
        "--lexical", "--graph", "--provider", "gemini", "--model", "gemini-2.0-flash",
        "--share-source",
    ])
    assert failed.exit_code == 2
    assert json.loads(failed.stdout)["status"] == "provider_error"


@pytest.mark.parametrize("kind", ["ts_esm", "cjs", "monorepo"])
def test_sdk_lexical_graphrag_across_diverse_repo_styles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / kind
    if kind == "ts_esm":
        _make_ts_esm_repo(repo)
        query, expect_paths = "How does finalizeOrder work?", {"src/order.ts", "src/tax.ts"}
    elif kind == "cjs":
        _make_cjs_repo(repo)
        query, expect_paths = "How does publishArticle work?", {"lib/publish.js", "lib/format.js"}
    else:
        _make_monorepo(repo)
        query, expect_paths = "How does quoteWorkspace work?", {"packages/web/src/checkout.ts", "packages/core/src/pricing.ts"}

    report = importtrail.index_codebase_lexical(repo)
    assert report.added >= 2
    assert importtrail.lexical_index_status(repo)["indexed"] is True

    # Graph search follows cross-file dependencies without embeddings.
    graph_hits = importtrail.search_codebase_lexical(
        repo, query, graph=True, direction="dependencies", max_hops=2, limit=8,
    )
    hit_paths = {h.chunk.path for h in graph_hits.hits}
    assert expect_paths.issubset(hit_paths), (kind, hit_paths)

    # Preview -> consent-bound ask matches byte-for-byte.
    preview = importtrail.preview_codebase_lexical(
        repo, query, retrieval="lexical_graph", direction="dependencies", max_hops=2,
        provider="gemini", model="gemini-2.0-flash",
    )
    assert preview.status == "ready"
    llm = _MockLLM()
    ans = importtrail.answer_codebase_lexical(
        repo, query, llm,
        retrieval="lexical_graph", direction="dependencies", max_hops=2,
        consent_remote_source=True,
        expected_snapshot_id=preview.snapshot_id,
        expected_evidence_digest=preview.evidence_digest,
        expected_consent_digest=preview.consent_digest,
    )
    assert ans.status == "answered"
    assert ans.evidence_digest == preview.evidence_digest
    assert json.loads(llm.calls[0][-1].content)["evidence"] == [dict(e) for e in preview.evidence]

    # Missing remote consent is refused cleanly.
    with pytest.raises(PermissionError):
        importtrail.answer_codebase_lexical(
            repo, query, _MockLLM(), retrieval="lexical_graph", consent_remote_source=False,
        )

    # Tampered digest raises ConsentMismatchError without calling provider.
    llm_blocked = _MockLLM()
    with pytest.raises(ConsentMismatchError):
        importtrail.answer_codebase_lexical(
            repo, query, llm_blocked, retrieval="lexical_graph",
            consent_remote_source=True,
            expected_snapshot_id=preview.snapshot_id,
            expected_evidence_digest="0000000000000000",
            expected_consent_digest=preview.consent_digest,
        )
    assert len(llm_blocked.calls) == 0


def test_sdk_lexical_search_validates_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "r"
    _make_ts_esm_repo(repo)
    importtrail.index_codebase_lexical(repo)
    with pytest.raises(ValueError, match="direction"):
        importtrail.search_codebase_lexical(repo, "tax", graph=True, direction="up")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_hops"):
        importtrail.search_codebase_lexical(repo, "tax", graph=True, max_hops=5)
    with pytest.raises(ValueError, match="limit"):
        importtrail.search_codebase_lexical(repo, "tax", graph=False, limit=0)


def test_sdk_preview_and_answer_default_retrieval_parity_and_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting retrieval= on both preview and answer uses lexical_graph identically."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "parity_repo"
    _make_ts_esm_repo(repo)
    importtrail.index_codebase_lexical(repo)
    query = "How does finalizeOrder call computeTax?"

    # 1. Default omitted retrieval= matches across preview and answer (both lexical_graph).
    preview = importtrail.preview_codebase_lexical(
        repo, query, provider="gemini", model="gemini-2.0-flash",
    )
    assert preview.status == "ready"
    assert preview.retrieval == "lexical_graph"

    llm_default = _MockLLM()
    ans_default = importtrail.answer_codebase_lexical(
        repo, query, llm_default,
        consent_remote_source=True,
        require_preview_consent=True,
        expected_snapshot_id=preview.snapshot_id,
        expected_evidence_digest=preview.evidence_digest,
        expected_consent_digest=preview.consent_digest,
    )
    assert ans_default.status == "answered"
    assert ans_default.retrieval == preview.retrieval == "lexical_graph"
    assert ans_default.evidence_digest == preview.evidence_digest
    assert json.loads(llm_default.calls[0][-1].content)["evidence"] == [
        dict(e) for e in preview.evidence
    ]

    # 2. Explicit flat retrieval="lexical" still matches symmetrically for backward compatibility.
    flat_preview = importtrail.preview_codebase_lexical(
        repo, query, retrieval="lexical", provider="gemini", model="gemini-2.0-flash",
    )
    assert flat_preview.status == "ready"
    assert flat_preview.retrieval == "lexical"
    llm_flat = _MockLLM()
    ans_flat = importtrail.answer_codebase_lexical(
        repo, query, llm_flat,
        retrieval="lexical",
        consent_remote_source=True,
        require_preview_consent=True,
        expected_snapshot_id=flat_preview.snapshot_id,
        expected_evidence_digest=flat_preview.evidence_digest,
        expected_consent_digest=flat_preview.consent_digest,
    )
    assert ans_flat.status == "answered"
    assert ans_flat.retrieval == "lexical"
    assert ans_flat.evidence_digest == flat_preview.evidence_digest

    # 3. Cross-mode mismatch (flat preview vs default GraphRAG answer) raises before LLM call.
    if flat_preview.evidence_digest != preview.evidence_digest:
        llm_blocked = _MockLLM()
        with pytest.raises(ConsentMismatchError):
            importtrail.answer_codebase_lexical(
                repo, query, llm_blocked,
                consent_remote_source=True,
                expected_snapshot_id=flat_preview.snapshot_id,
                expected_evidence_digest=flat_preview.evidence_digest,
                expected_consent_digest=flat_preview.consent_digest,
            )
        assert len(llm_blocked.calls) == 0

    # 4. Missing remote consent is still refused on default lexical_graph path.
    with pytest.raises(PermissionError):
        importtrail.answer_codebase_lexical(repo, query, _MockLLM(), consent_remote_source=False)
