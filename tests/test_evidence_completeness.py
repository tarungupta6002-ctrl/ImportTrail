"""Permanent repository-independent regression tests for implementation evidence completeness."""

from __future__ import annotations

import json
from pathlib import Path

from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.llm import LLMMessage
from importtrail.rag.qa import ask_codebase, preview_codebase_evidence
from importtrail.rag.retrieval import _concept_groups, _file_role_multiplier, _is_non_prod_path, _stem_token, retrieve
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _RecordingLLM:
    name = "mock"
    model = "mock-1"
    is_remote = False

    def __init__(self) -> None:
        self.evidence_sent: list[dict] = []

    def generate(self, messages: list[LLMMessage]) -> str:
        payload = json.loads(messages[-1].content)
        self.evidence_sent = payload["evidence"]
        if not self.evidence_sent:
            return json.dumps({"answer": "Insufficient evidence.", "citations": []})
        return json.dumps({"answer": f"Grounded [{self.evidence_sent[0]['id']}].", "citations": [self.evidence_sent[0]["id"]]})


def test_same_file_direct_callee_promoted_when_name_matches_query(tmp_path: Path) -> None:
    """Generic test: when top seed calls a same-file helper whose name matches query concept,
    promote that helper into final evidence without promoting unrelated generic helpers."""
    repo = tmp_path / "repo"
    (repo / "src" / "core").mkdir(parents=True)
    (repo / "src" / "core" / "pipeline.ts").write_text(
        "function logDebug(msg: string) { return msg; }\n"
        "function assertValid(x: any) { if (!x) throw new Error('bad'); }\n"
        "export function runPipeline(input: any, output: any) {\n"
        "  assertValid(input);\n"
        "  logDebug('start');\n"
        "  const stepA = normalizeRecord(input);\n"
        "  const stepB = normalizeRecord(output);\n"
        "  return { stepA, stepB };\n"
        "}\n"
        "function normalizeRecord(item: any) {\n"
        "  // Pure inner implementation body\n"
        "  return { ...item, clean: true };\n"
        "}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    llm = _RecordingLLM()
    with open_lexical_index(repo, database_path=db) as idx:
        prev = preview_codebase_evidence(
            idx,
            "how does normalizing a record in the pipeline produce clean output",
            None,
            retrieval="lexical_graph",
            provider="mock",
            model="mock-1",
            limit=4,
            max_context_chars=8000,
            max_input_tokens=4000,
            repo_scope="local:same-file-callee",
        )
        assert prev.status == "ready"
        rep = ask_codebase(
            idx,
            "how does normalizing a record in the pipeline produce clean output",
            None,
            llm,
            retrieval="lexical_graph",
            limit=4,
            max_context_chars=8000,
            max_input_tokens=4000,
            repo_scope="local:same-file-callee",
            expected_snapshot_id=prev.snapshot_id,
            expected_evidence_digest=prev.evidence_digest,
            expected_consent_digest=prev.consent_digest,
        )
        assert rep.evidence_digest == prev.evidence_digest
        syms = [e["symbol_name"] for e in llm.evidence_sent]
        assert "runPipeline" in syms
        assert "normalizeRecord" in syms
        assert "logDebug" not in syms
        assert "assertValid" not in syms


def test_production_file_beats_docs_benchmark_and_example_copies(tmp_path: Path) -> None:
    """Identical or similar code inside docs/, benchmark/, or examples/ must be damped
    below real production code unless explicitly requested."""
    repo = tmp_path / "repo"
    for sub in ("lib", "docs/resources/js", "benchmark/code", "examples"):
        (repo / sub).mkdir(parents=True)
    code = (
        "export function formatLedgerRow(row: { id: string; amount: number }) {\n"
        "  return `${row.id}:${row.amount.toFixed(2)}`;\n"
        "}\n"
    )
    (repo / "lib" / "ledger.ts").write_text(code, encoding="utf-8")
    (repo / "docs" / "resources" / "js" / "ledger.ts").write_text(code, encoding="utf-8")
    (repo / "benchmark" / "code" / "ledger.ts").write_text(code, encoding="utf-8")
    (repo / "examples" / "ledger.ts").write_text(code, encoding="utf-8")

    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        r = retrieve(idx, "how does formatLedgerRow format ledger rows", mode="lexical", limit=4,
                     filter_stop_words=True, require_coverage=True)
        assert r.hits[0].chunk.path == "lib/ledger.ts"
        assert not _is_non_prod_path(r.hits[0].chunk.path)

        # Explicit benchmark intent lifts damping on benchmark/ files.
        assert _file_role_multiplier("benchmark/code/ledger.ts", {"benchmark", "ledger"}) == 1.0
        assert _file_role_multiplier("docs/resources/js/ledger.ts", {"ledger"}) == 0.45
        assert _file_role_multiplier("examples/ledger.ts", {"ledger"}) == 0.45


def test_general_morphology_and_universal_cs_equivalents() -> None:
    assert _stem_token("eviction") == "evict"
    assert _stem_token("encryption") == "encrypt"
    assert _stem_token("action") == "action"  # short noun not over-stemmed

    for query, expected_token in (
        ("how does cache eviction work", "evict"),
        ("how does object stringification work", "stringify"),
        ("how does token generation work", "generate"),
        ("how does cron description work", "describe"),
    ):
        groups, _ = _concept_groups(query)
        assert any(expected_token in g for g in groups), f"{expected_token!r} missing for {query!r}"


def test_unsupported_query_still_abstains_with_new_callee_promotion(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "math.ts").write_text(
        "function helperAdd(a: number, b: number) { return a + b; }\n"
        "export function sumPair(a: number, b: number) { return helperAdd(a, b); }\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        rep = retrieve_graph(
            idx, "Kubernetes pod autoscaling", None,
            direction="dependencies", limit=6, seed_limit=5,
            filter_stop_words=True, require_coverage=True,
        )
        assert rep.hits == ()
