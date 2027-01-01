"""Regression tests for final DW-5.2 release-blocking fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.rag import postgres, wiki_diagrams, wiki_v2, wiki_v2_cache, wiki_verify
from importtrail.rag.llm import LLMMessage
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def test_clean_punctuation_preserves_commas_ellipses_quotes_and_code() -> None:
    # Normal prose commas MUST stay intact
    prose = "Server-side cart mutations, including adding items, removing items, and updating quantities, are wrapped in try-catch [E1][E3]."
    assert wiki_verify.clean_punctuation(prose) == prose

    # Ellipses MUST stay intact, while double-dot typos collapse to '.' and 4+ dots to '...'
    assert wiki_verify.clean_punctuation("Shows 'Loading...' while fetching, then updates state [E1].") == (
        "Shows 'Loading...' while fetching, then updates state [E1]."
    )
    assert wiki_verify.clean_punctuation("Wait... it retries [E1].") == "Wait... it retries [E1]."
    assert wiki_verify.clean_punctuation("Ends cleanly.. [E1].") == "Ends cleanly. [E1]."
    assert wiki_verify.clean_punctuation("Continues.... later [E1].") == "Continues... later [E1]."

    # Backtick code literals & double-quoted strings untouched
    code_sent = 'Calls `format(a, b, ...)` and prints "error, retrying..." when `items[0..2]` fails [E1].'
    assert wiki_verify.clean_punctuation(code_sent) == code_sent

    # Contractions do not create broken single-quote pairs across commas
    contraction = "It doesn't stop execution, and the user's cart stays intact [E1]."
    assert wiki_verify.clean_punctuation(contraction) == contraction

    # Dangling punctuation from pruned clauses is still cleaned
    assert wiki_verify.clean_punctuation("Handles errors cleanly , [E1], .") == "Handles errors cleanly [E1]."
    assert wiki_verify.clean_punctuation("First sentence. , Second sentence [E1].") == "First sentence. Second sentence [E1]."
    assert wiki_verify.clean_punctuation("Trailing comma,") == "Trailing comma"


def test_ground_summary_fallback_prefers_broader_verified_sentence_and_handles_empty() -> None:
    # Completely empty or citation-only summary + empty paragraphs -> stays empty (no fabrication)
    assert wiki_v2._ground_summary_fallback("", []) == ("", [])
    assert wiki_v2._ground_summary_fallback("[E1].", []) == ("", [])

    # Skips narrow pronoun-led 1-clause sentence in favor of broader multi-citation sentence
    paragraphs = [
        "It returns null [E1]. The billing module coordinates invoice creation, payment validation, and retry tracking across services [E1][E2][E3].",
        "Errors are returned as typed results [E2].",
    ]
    summary, rest = wiki_v2._ground_summary_fallback("", paragraphs)
    assert summary == "The billing module coordinates invoice creation, payment validation, and retry tracking across services [E1][E2][E3]."
    assert rest == ["It returns null [E1].", "Errors are returned as typed results [E2]."]

    # Non-substantive summary with only citation markers triggers fallback
    summary2, _rest2 = wiki_v2._ground_summary_fallback("[E1]", ["Order processing validates inventory and records ledger entries [E1][E2]."])
    assert summary2 == "Order processing validates inventory and records ledger entries [E1][E2]."


def _build_tiny_repo(root: Path) -> Path:
    (root / "src" / "orders").mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"name": "demo-orders"}), encoding="utf-8")
    (root / "src" / "orders" / "service.ts").write_text(
        "export function validateOrder(amount: number): boolean {\n"
        "  if (amount <= 0) {\n"
        "    throw new Error('invalid amount');\n"
        "  }\n"
        "  return true;\n"
        "}\n"
        "export function createOrder(amount: number) {\n"
        "  validateOrder(amount);\n"
        "  return { ok: true, amount };\n"
        "}\n",
        encoding="utf-8",
    )
    db = root / "idx.sqlite3"
    index_codebase_lexical(root, database_path=db)
    return db


def test_read_detailed_wiki_reloads_and_deduplicates_cached_ai_diagrams_sqlite_and_pg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    wiki_dir = tmp_path / "wiki_store"
    repo_dir.mkdir()
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(wiki_dir))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)

    db = _build_tiny_repo(repo_dir)
    model = "gemini-3.1-flash-lite"

    # Generate and cache a section + validated AI conceptual diagram
    with open_lexical_index(repo_dir, database_path=db) as idx:
        plan = wiki_v2.build_detailed_plan(idx)
        page = next(p for p in plan.pages if p.level == 2)
        sec = next(s for s in page.sections if s.requires_ai)
        prev = wiki_v2.preview_detailed(plan, idx, model=model, feature_ids=[page.page_id], include_subfeatures=False)
        diag_payload = {
            "type": "flowchart",
            "title": "Order Validation Flow",
            "purpose": "Shows validation before order creation.",
            "nodes": [
                {"id": "n1", "label": "createOrder()", "kind": "fn", "citation_id": "E1"},
                {"id": "n2", "label": "validateOrder()", "kind": "fn", "citation_id": "E1"},
            ],
            "edges": [
                {
                    "id": "e1",
                    "from": "n1",
                    "to": "n2",
                    "label": "calls validateOrder",
                    "relation": "call",
                    "outcome": "normal",
                    "citation_id": "E1",
                }
            ],
        }
        ai_json = json.dumps({
            "sections": [{
                "section_id": sec.section_id,
                "summary": "Validates amounts, then creates order records [E1].",
                "paragraphs": ["Calls `validateOrder` before returning the order payload [E1]."],
                "diagram": diag_payload,
            }]
        })

        class _FakeProvider:
            def generate(self, messages: tuple[LLMMessage, ...]) -> str:
                return ai_json

        res = wiki_v2.generate_detailed_batch(
            plan, idx, [sec.section_id],
            model=model,
            consent_digest=prev["consent_digest"],
            visitor="test-visitor",
            feature_ids=[page.page_id],
            include_subfeatures=False,
            provider=lambda: _FakeProvider(),
        )
        assert res["sections"][0]["diagram"] is not None
        expected_diag_id = res["sections"][0]["diagram"]["id"]

    # Simulate restart by reopening index and rebuilding plan from scratch
    with open_lexical_index(repo_dir, database_path=db) as idx2:
        plan2 = wiki_v2.build_detailed_plan(idx2)
        loaded = wiki_v2.read_detailed_wiki(plan2, idx2, model=model)
        page_out = next(p for p in loaded["pages"] if p["page_id"] == page.page_id)
        sec_out = next(s for s in page_out["sections"] if s["section_id"] == sec.section_id)
        matches = [d for d in sec_out["diagrams"] if d["id"] == expected_diag_id]
        assert len(matches) == 1
        assert matches[0]["title"] == "Order Validation Flow"
        # Local citation snippet rehydrated strictly from disk
        assert matches[0]["citations"][0]["code"]

        # Changing model MUST invalidate cached diagram (never leak mismatched cache identity!)
        other_model = wiki_v2.read_detailed_wiki(plan2, idx2, model="different-model")
        other_page = next(p for p in other_model["pages"] if p["page_id"] == page.page_id)
        other_sec = next(s for s in other_page["sections"] if s["section_id"] == sec.section_id)
        assert all(d["id"] != expected_diag_id for d in other_sec["diagrams"])

        # Verify PostgreSQL path parity via mocked PG lookup
        monkeypatch.setattr(postgres, "is_postgres_configured", lambda: True)
        seen_expected_keys: dict[str, str] = {}

        def _fake_pg_list(*, repo, commit_sha, section_id, expected_keys):
            seen_expected_keys.update(expected_keys)
            return [(
                {**matches[0], "citations": [{k: v for k, v in c.items() if k != "code"} for c in matches[0]["citations"]]},
                model,
                "2",
                commit_sha,
            )]

        monkeypatch.setattr(postgres, "get_wiki_v2_section_diagrams", _fake_pg_list)
        monkeypatch.setattr(
            postgres,
            "get_wiki_v2_section",
            lambda **kw: (sec_out["content"], model, "2", kw["commit_sha"]),
        )
        pg_loaded = wiki_v2.read_detailed_wiki(plan2, idx2, model=model)
        pg_page = next(p for p in pg_loaded["pages"] if p["page_id"] == page.page_id)
        pg_sec = next(s for s in pg_page["sections"] if s["section_id"] == sec.section_id)
        pg_matches = [d for d in pg_sec["diagrams"] if d["id"] == expected_diag_id]
        assert len(pg_matches) == 1
        assert pg_matches[0]["citations"][0]["code"]
        assert "flowchart" in seen_expected_keys
