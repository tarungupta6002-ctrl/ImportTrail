"""Parity and safeguard tests for shared ranking rules, intents, hints, and token caps."""

from __future__ import annotations

import json
from pathlib import Path

from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.qa import preview_codebase_evidence
from importtrail.rag.retrieval import (
    _CLASS_INTENT_WORDS,
    _CONCEPT_EQUIVALENTS,
    _CORE_LIB_DIRS,
    _HTTP_ROUTE_BASENAMES,
    _HTTP_ROUTE_DIRS,
    _ROLE_MULTS,
    _ROUTE_INTENT_WORDS,
    _SCRIPT_INTENT_WORDS,
    _STOP_WORDS,
    _TEST_INTENT_WORDS,
    _TYPE_INTENT_WORDS,
    _concept_groups,
    _file_role_multiplier,
    _is_core_lib_path,
    _is_http_route_path,
    _is_test_path,
    _is_type_only_path,
    _is_type_path,
    _stem_token,
)
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

RULES_PATH = Path(__file__).resolve().parents[1] / "src" / "importtrail" / "rag" / "ranking_rules.json"
FRONTEND_RULES_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "ml" / "ranking_rules.json"


def test_python_matches_shared_ranking_rules_json() -> None:
    rules_text = RULES_PATH.read_text(encoding="utf-8")
    assert FRONTEND_RULES_PATH.read_text(encoding="utf-8") == rules_text, (
        "frontend/src/ml/ranking_rules.json must stay byte-identical to src/importtrail/rag/ranking_rules.json"
    )
    rules = json.loads(rules_text)
    assert _STOP_WORDS == frozenset(rules["stop_words"])
    assert _CONCEPT_EQUIVALENTS == {k: tuple(v) for k, v in rules["concept_equivalents"].items()}
    assert _TEST_INTENT_WORDS == frozenset(rules["test_intent_words"])
    assert _SCRIPT_INTENT_WORDS == frozenset(rules["script_intent_words"])
    assert _CLASS_INTENT_WORDS == frozenset(rules["class_intent_words"])
    assert _TYPE_INTENT_WORDS == frozenset(rules["type_intent_words"])
    assert _ROUTE_INTENT_WORDS == frozenset(rules["route_intent_words"])
    assert _HTTP_ROUTE_BASENAMES == frozenset(rules["http_route_basenames"])
    assert _HTTP_ROUTE_DIRS == tuple(rules["http_route_dirs"])
    assert _CORE_LIB_DIRS == tuple(rules["core_lib_dirs"])
    assert _ROLE_MULTS == {k: float(v) for k, v in rules["role_multipliers"].items()}
    for raw, expected in rules["stemmer_parity_cases"]:
        assert _stem_token(raw) == expected, f"stem({raw!r}) expected {expected!r}"


def test_path_classifiers_and_intent_multipliers() -> None:
    assert _is_test_path("src/foo.test.ts")
    assert _is_test_path("test-d/index.test-d.ts")
    assert _is_test_path("__tests__/patch.js")
    assert not _is_test_path("src/testing_helper.ts")

    assert _is_type_only_path("src/index.d.ts")
    assert _is_type_path("src/types/external.ts")
    assert _is_type_path("src/typings/foo.ts")
    assert not _is_type_path("src/core/runtime.ts")

    assert _is_http_route_path("src/app/api/orders/[id]/route.ts")
    assert _is_http_route_path("src/routes/users.ts")
    assert _is_core_lib_path("src/core/proxy.ts")
    assert _is_core_lib_path("src/utils/common.ts")

    # Explicit test intent boosts tests and damps non-tests.
    assert _file_role_multiplier("__tests__/patch.js", {"tests", "patches"}, wants_test=True) == 1.30
    assert _file_role_multiplier("src/plugins/patches.ts", {"tests", "patches"}, wants_test=True) == 0.82
    assert _file_role_multiplier("__tests__/patch.js", {"patches"}, wants_test=False) == 0.60

    # Explicit type intent boosts type dirs/files and damps runtime files.
    assert _file_role_multiplier("src/types/external.ts", {"type", "external"}, wants_test=False) == 1.30
    assert _file_role_multiplier("src/core/runtime.ts", {"type", "external"}, wants_test=False) == 0.85

    # Broad vs explicit HTTP route intent.
    assert _file_role_multiplier("src/app/api/auth/route.ts", {"authentication"}, wants_test=False) == 0.80
    assert _file_role_multiplier("src/app/api/auth/route.ts", {"api", "route", "auth"}, wants_test=False) == 1.08


def test_universal_persistence_and_registration_equivalents() -> None:
    groups_p, _ = _concept_groups("how does persistence middleware work")
    assert any("persist" in g for g in groups_p)
    groups_r, _ = _concept_groups("how does plugin registration work")
    assert any("register" in g for g in groups_r)
    groups_pr, _ = _concept_groups("how does data processing work")
    assert any("process" in g for g in groups_pr)


def test_unrelated_hint_chunk_ids_cannot_bypass_relevance_safeguards(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "math.ts").write_text(
        "export function addNumbers(a: number, b: number) { return a + b; }\n",
        encoding="utf-8",
    )
    (repo / "src" / "billing.ts").write_text(
        "export function calculateDiscount(price: number) { return price * 0.9; }\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        math_id = next(c.id for c in idx.list_chunks() if c.name == "addNumbers")
        disc_id = next(c.id for c in idx.list_chunks() if c.name == "calculateDiscount")

        # Unrelated valid hint on an unsupported question must NOT bypass abstention.
        prev_bad = preview_codebase_evidence(
            idx,
            "how does Kubernetes pod autoscaling work",
            None,
            retrieval="lexical_graph",
            hint_chunk_ids=(math_id,),
            repo_scope="local:test",
        )
        assert prev_bad.status == "insufficient_evidence"
        assert prev_bad.hints_accepted == 0
        assert prev_bad.hints_rejected == 1
        assert prev_bad.evidence_count == 0

        # Relevant valid hint alongside an unrelated hint keeps only the relevant one.
        prev_mix = preview_codebase_evidence(
            idx,
            "how does discount calculation work",
            None,
            retrieval="lexical_graph",
            hint_chunk_ids=(disc_id, math_id),
            repo_scope="local:test",
        )
        assert prev_mix.status == "ready"
        assert prev_mix.retrieval == "browser_hybrid_graph"
        assert prev_mix.hints_accepted == 1
        assert prev_mix.hints_rejected == 1
        assert [e["symbol_name"] for e in prev_mix.evidence] == ["calculateDiscount"]


def test_max_input_tokens_strictly_enforced_with_dense_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    body_lines = [
        f"  const step_{i} = computeValue({i}, items[{i}]?.amount ?? 0.0, 'token_{i}:{{a:1,b:2}}');"
        for i in range(120)
    ]
    (repo / "src" / "calc.ts").write_text(
        "export function computeTotal(items: any[]) {\n" + "\n".join(body_lines) + "\n  return 0;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "helper.ts").write_text(
        "import { computeTotal } from './calc';\n"
        "export function finalizeTotal(items: any[]) { return computeTotal(items); }\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        for cap in (600, 1000, 2000):
            prev = preview_codebase_evidence(
                idx,
                "how does computeTotal calculate final total amount",
                None,
                retrieval="lexical_graph",
                max_context_chars=12_000,
                max_input_tokens=cap,
                repo_scope="local:test",
            )
            assert prev.status == "ready"
            assert prev.input_tokens_estimate <= cap, (
                f"Expected <= {cap} tokens, got {prev.input_tokens_estimate}"
            )


def test_caller_intent_promotes_verified_caller_ahead_of_definition(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "error.ts").write_text(
        "export function createWidgetError(msg: string) {\n"
        "  return new Error('Widget: ' + msg);\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "client.ts").write_text(
        "import { createWidgetError } from './error';\n"
        "export function fetchWidget(id: string) {\n"
        "  if (!id) throw createWidgetError('missing');\n"
        "  return { id };\n"
        "}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)

    with open_lexical_index(repo, database_path=db) as idx:
        rep = retrieve_graph(
            idx,
            "createWidgetError",
            None,
            direction="dependents",
            limit=4,
            seed_limit=4,
            filter_stop_words=True,
            require_coverage=True,
        )
        paths = [h.chunk.path for h in rep.hits]
        assert paths[0] == "src/client.ts"
        assert "src/error.ts" in paths
