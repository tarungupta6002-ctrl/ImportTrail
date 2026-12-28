"""Regression tests for conservative token budgeting and core-first evidence packing."""

from __future__ import annotations

import json
import math
from pathlib import Path

from importtrail.rag.llm import LLMMessage
from importtrail.rag.qa import (
    _TOKEN_BUDGET_SAFETY_FACTOR,
    _budgeted_tokens,
    _order_multifile_candidates,
    ask_codebase,
    preview_codebase_evidence,
)
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _FakeLLM:
    name = "fake"
    model = "fake-1"
    is_remote = False

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []

    def generate(self, messages: list[LLMMessage]) -> str:
        self.calls.append(messages)
        return json.dumps({"answer": "Verified [E1].", "citations": ["E1"]})


def test_dense_typescript_enforces_conservative_token_safety_margin(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    # Dense TS generics, mapped types, operators, and escapes tokenize far more densely than prose.
    lines = [
        f"  const v_{i}: Record<string, ReadonlyArray<[number, string | null]>> = "
        f"{{ ['k\\n{i}']: [[{i}.25, items[{i}]?.code ?? '\\x20']] }};"
        for i in range(90)
    ]
    (repo / "src" / "transform.ts").write_text(
        "export function transformPayload<T extends Record<string, unknown>>(items: T[]) {\n"
        + "\n".join(lines)
        + "\n  return { count: items.length };\n}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        for cap in (700, 1200, 2000):
            prev = preview_codebase_evidence(
                idx,
                "how does transformPayload transform dense typed items",
                None,
                retrieval="lexical_graph",
                max_context_chars=12_000,
                max_input_tokens=cap,
                repo_scope="local:dense-ts",
            )
            assert prev.status == "ready"
            assert prev.token_limit_mode == "estimated_conservative"
            assert prev.to_dict()["token_limit_mode"] == "estimated_conservative"
            assert _budgeted_tokens(prev.input_tokens_estimate) <= cap
            assert prev.input_tokens_estimate <= math.floor(cap / _TOKEN_BUDGET_SAFETY_FACTOR)


def test_json_heavy_payload_respects_conservative_budget_and_preview_parity(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    entries = [
        f'  {{"id":{i},"status":"ok","meta":{{"ratio":{i}.75,"tag":"item-{i}","nested":[1,2,{i}]}}}},'
        for i in range(110)
    ]
    (repo / "src" / "schema.ts").write_text(
        "export function buildSchemaConfig() {\n"
        "  const table = [\n"
        + "\n".join(entries)
        + "\n  ];\n  return table;\n}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    llm = _FakeLLM()
    with open_lexical_index(repo, database_path=db) as idx:
        prev = preview_codebase_evidence(
            idx,
            "how does buildSchemaConfig build table config",
            None,
            retrieval="lexical_graph",
            provider="fake",
            model="fake-1",
            max_context_chars=10_000,
            max_input_tokens=1000,
            repo_scope="local:json-heavy",
        )
        assert prev.status == "ready"
        assert math.ceil(prev.input_tokens_estimate * _TOKEN_BUDGET_SAFETY_FACTOR) <= 1000

        rep = ask_codebase(
            idx,
            "how does buildSchemaConfig build table config",
            None,
            llm,
            retrieval="lexical_graph",
            max_context_chars=10_000,
            max_input_tokens=1000,
            repo_scope="local:json-heavy",
            expected_snapshot_id=prev.snapshot_id,
            expected_evidence_digest=prev.evidence_digest,
            expected_consent_digest=prev.consent_digest,
        )
        assert rep.status == "answered"
        assert rep.evidence_digest == prev.evidence_digest
        assert rep.token_limit_mode == "estimated_conservative"
        assert rep.to_dict()["token_limit_mode"] == "estimated_conservative"
        assert rep.input_tokens_estimate == prev.input_tokens_estimate


def test_core_implementations_packed_before_verbose_module_wrapper(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "core").mkdir(parents=True)
    # Verbose module barrel/wrapper (no core logic, lots of JSDoc and re-exports).
    wrapper_lines = [
        "import { finalizeState, walkNodes } from './core/engine';",
        "export { finalizeState, walkNodes } from './core/engine';",
        "/** " + ("Finalize immutable state wrapper documentation. " * 25) + " */",
        "export const apiFinalize = finalizeState;",
        "export const apiWalk = walkNodes;",
        "/** " + ("Additional re-export description for public entry module. " * 25) + " */",
        "export const apiHelper = () => finalizeState({});",
    ]
    (repo / "src" / "index.ts").write_text("\n".join(wrapper_lines) + "\n", encoding="utf-8")

    # Core implementation functions in another file.
    (repo / "src" / "core" / "engine.ts").write_text(
        "export function finalizeState(state: any) {\n"
        + "\n".join(f"  const f_{i} = state?.v_{i} ?? {i};" for i in range(18))
        + "\n  return Object.freeze(walkNodes(state));\n}\n\n"
        "export function walkNodes(node: any) {\n"
        + "\n".join(f"  const n_{i} = node?.c_{i} ?? {i};" for i in range(18))
        + "\n  return { ...node, finalized: true };\n}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        prev = preview_codebase_evidence(
            idx,
            "how does finalizeState finalize immutable state",
            None,
            retrieval="lexical_graph",
            limit=4,
            max_context_chars=2400,
            max_input_tokens=1500,
            repo_scope="local:core-first",
        )
        assert prev.status == "ready"
        assert _budgeted_tokens(prev.input_tokens_estimate) <= 1500
        kinds = [e["symbol_kind"] for e in prev.evidence]
        syms = [e["symbol_name"] for e in prev.evidence]
        # Core functions must appear before any verbose module wrapper chunk.
        assert "finalizeState" in syms
        assert "walkNodes" in syms
        if "module" in kinds:
            assert kinds.index("module") > syms.index("walkNodes")


def test_order_multifile_candidates_prefers_declaration_over_module() -> None:
    class _Chunk:
        def __init__(self, path: str, kind: str) -> None:
            self.path = path
            self.kind = kind

    cands = [
        (_Chunk("src/core/a.ts", "function"), "hybrid_seed", (), ("src/core/a.ts",), (), ()),
        (_Chunk("src/core/a.ts", "function"), "hybrid_seed", (), ("src/core/a.ts",), (), ()),
        (_Chunk("src/index.ts", "module"), "hybrid_seed", (), ("src/index.ts",), (), ()),
        (_Chunk("src/core/b.ts", "function"), "hybrid_seed", (), ("src/core/b.ts",), (), ()),
    ]
    ordered = _order_multifile_candidates(cands)
    assert [c[0].path for c in ordered] == [
        "src/core/a.ts",
        "src/core/b.ts",
        "src/core/a.ts",
        "src/index.ts",
    ]
