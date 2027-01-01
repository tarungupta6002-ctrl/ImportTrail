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


def test_stale_cached_ai_diagram_blocked_on_read_sqlite_and_pg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diagrams rejected by the latest validator must NEVER reappear from older SQLite or PG caches."""
    repo_dir = tmp_path / "stale_repo"
    wiki_dir = tmp_path / "stale_store"
    repo_dir.mkdir()
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(wiki_dir))
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    db = _build_tiny_repo(repo_dir)
    model = "gemini-3.1-flash-lite"

    with open_lexical_index(repo_dir, database_path=db) as idx:
        plan = wiki_v2.build_detailed_plan(idx)
        page = next(p for p in plan.pages if p.level == 2)
        sec = next(s for s in page.sections if s.requires_ai)
        cached, ck, payload = wiki_v2._cached_section_body(plan, page, sec, idx, model, None)
        assert cached is None
        dep_h = wiki_v2._node_deps_hash(plan.report, sec.files or page.files)
        # Simulate an OLD cached AI diagram persisted before the stricter validator existed:
        # claims `Save Document` (`store`) on success even though `validateOrder` only checks amount!
        stale_spec = {
            "id": "diag-decision-stale001",
            "type": "decision",
            "title": "Stale Overstated Flow",
            "purpose": "Old cached spec claiming unverified DB mutation.",
            "section_id": sec.section_id,
            "grounding_kind": "inferred_flow",
            "source_mode": "ai_structured",
            "nodes": [
                {"id": "d1", "label": "Validate amount", "kind": "decision", "citation_id": "E1"},
                {"id": "sv", "label": "Save Document", "kind": "store", "citation_id": "E1"},
                {"id": "er", "label": "Throw Error", "kind": "error", "citation_id": "E1"},
            ],
            "edges": [
                {"id": "e1", "from": "d1", "to": "sv", "label": "valid", "relation": "branch", "outcome": "success", "citation_id": "E1"},
                {"id": "e2", "from": "d1", "to": "er", "label": "invalid", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
            ],
            "citations": list(payload.evidence),
        }
        sec_body = {
            "summary": "Validates amount before creating order [E1].",
            "paragraphs": [],
            "removed": 0,
            "citations": list(payload.evidence),
        }
        wiki_v2_cache.store_section(
            repo=plan.key.repo, commit_sha=plan.key.commit, feature_id=page.page_id,
            section_id=sec.section_id, cache_key=ck, model=model, body=sec_body,
        )
        dk = wiki_v2_cache.diagram_cache_key(
            diagram_type="decision", evidence_digest=payload.digest, dep_hash=dep_h, model=model,
        )
        wiki_v2_cache.store_diagram(
            repo=plan.key.repo, commit_sha=plan.key.commit, section_id=sec.section_id,
            diagram_type="decision", cache_key=dk, model=model, spec=stale_spec,
        )

        # SQLite path MUST suppress the stale invalid diagram!
        loaded = wiki_v2.read_detailed_wiki(plan, idx, model=model)
        pg_out = next(p for p in loaded["pages"] if p["page_id"] == page.page_id)
        sec_out = next(s for s in pg_out["sections"] if s["section_id"] == sec.section_id)
        assert all(d["id"] != "diag-decision-stale001" for d in sec_out["diagrams"])

        # PostgreSQL path MUST equally suppress the stale invalid diagram!
        monkeypatch.setattr(postgres, "is_postgres_configured", lambda: True)
        monkeypatch.setattr(
            postgres,
            "get_wiki_v2_section",
            lambda **kw: (sec_body, model, "2", kw["commit_sha"]),
        )
        monkeypatch.setattr(
            postgres,
            "get_wiki_v2_section_diagrams",
            lambda **kw: [(stale_spec, model, "2", kw["commit_sha"])],
        )
        pg_loaded = wiki_v2.read_detailed_wiki(plan, idx, model=model)
        pg_page = next(p for p in pg_loaded["pages"] if p["page_id"] == page.page_id)
        pg_sec = next(s for s in pg_page["sections"] if s["section_id"] == sec.section_id)
        assert all(d["id"] != "diag-decision-stale001" for d in pg_sec["diagrams"])


def test_generic_conditional_event_handler_branch_validation() -> None:
    """Generic fn node with conditional 'on success' edge and 400/error code must keep failure branch."""
    ev = [{
        "id": "E1",
        "path": "src/events/handler.ts",
        "symbol_name": "handleEvent",
        "start_line": 1,
        "end_line": 12,
        "code": (
            "export async function handleEvent(req: Request) {\n"
            "  let event;\n"
            "  try { event = verifySignature(req); } catch (e) {\n"
            "    return new Response('bad signature', { status: 400 });\n"
            "  }\n"
            "  await db.event.update({ where: { id: event.id }, data: { ok: true } });\n"
            "  return new Response(null, { status: 200 });\n"
            "}\n"
        ),
    }]
    # Node labeled kind="fn" (NOT "decision") with only happy-path "on success" edge -> REJECTED!
    happy_only = json.dumps({
        "type": "flowchart",
        "title": "Event Handler Flow",
        "nodes": [
            {"id": "req", "label": "Incoming Event", "kind": "fn", "citation_id": "E1"},
            {"id": "ver", "label": "Verify Signature", "kind": "fn", "citation_id": "E1"},
            {"id": "upd", "label": "Update Event Record", "kind": "store", "citation_id": "E1"},
        ],
        "edges": [
            {"id": "e1", "from": "req", "to": "ver", "label": "extract payload", "relation": "call", "outcome": "normal", "citation_id": "E1"},
            {"id": "e2", "from": "ver", "to": "upd", "label": "on success", "relation": "call", "outcome": "success", "citation_id": "E1"},
        ],
    })
    spec_bad, errs_bad = wiki_diagrams.parse_and_validate_ai_diagram(happy_only, ev, section_id="s1")
    assert spec_bad is None and "missing_decision_branch:ver" in errs_bad

    # Adding the explicit 400 failure branch -> ACCEPTED!
    with_failure = json.dumps({
        "type": "flowchart",
        "title": "Event Handler Flow",
        "nodes": [
            {"id": "req", "label": "Incoming Event", "kind": "fn", "citation_id": "E1"},
            {"id": "ver", "label": "Verify Signature", "kind": "fn", "citation_id": "E1"},
            {"id": "upd", "label": "Update Event Record", "kind": "store", "citation_id": "E1"},
            {"id": "err", "label": "Return 400", "kind": "error", "citation_id": "E1"},
        ],
        "edges": [
            {"id": "e1", "from": "req", "to": "ver", "label": "extract payload", "relation": "call", "outcome": "normal", "citation_id": "E1"},
            {"id": "e2", "from": "ver", "to": "upd", "label": "on success", "relation": "branch", "outcome": "success", "citation_id": "E1"},
            {"id": "e3", "from": "ver", "to": "err", "label": "invalid signature", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
        ],
    })
    spec_ok, errs_ok = wiki_diagrams.parse_and_validate_ai_diagram(with_failure, ev, section_id="s1")
    assert spec_ok is not None and errs_ok == []


def test_generic_ai_conceptual_diagram_validation_rules() -> None:
    # 1. Decision node with throw/early-return evidence MUST preserve >= 2 outgoing branches
    ev_branch = [
        {"id": "E1", "path": "src/auth.ts", "symbol_name": "verify", "start_line": 1, "end_line": 6,
         "code": "export function verify(tok) { if (!tok) { throw new Error('missing'); } return { ok: true }; }"},
    ]
    bad_branch = json.dumps({
        "type": "decision",
        "title": "Verify Flow",
        "nodes": [
            {"id": "d1", "label": "Check token", "kind": "decision", "citation_id": "E1"},
            {"id": "ok", "label": "Return ok", "kind": "fn", "citation_id": "E1"},
        ],
        "edges": [
            {"id": "e1", "from": "d1", "to": "ok", "label": "valid", "relation": "branch", "outcome": "success", "citation_id": "E1"},
        ],
    })
    spec, errs = wiki_diagrams.parse_and_validate_ai_diagram(bad_branch, ev_branch, section_id="s1")
    assert spec is None and any(e.startswith("missing_decision_branch:") for e in errs)

    # 2. Validation success MUST NOT imply a DB mutation when cited code performs NO mutation
    bad_mutation = json.dumps({
        "type": "decision",
        "title": "Validation Flow",
        "nodes": [
            {"id": "d1", "label": "Validate input", "kind": "decision", "citation_id": "E1"},
            {"id": "sv", "label": "Save Document", "kind": "store", "citation_id": "E1"},
            {"id": "er", "label": "Throw Error", "kind": "error", "citation_id": "E1"},
        ],
        "edges": [
            {"id": "e1", "from": "d1", "to": "sv", "label": "passed", "relation": "branch", "outcome": "success", "citation_id": "E1"},
            {"id": "e2", "from": "d1", "to": "er", "label": "failed", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
        ],
    })
    spec2, errs2 = wiki_diagrams.parse_and_validate_ai_diagram(bad_mutation, ev_branch, section_id="s1")
    assert spec2 is None and any(e.startswith("unverified_mutation_claim:") for e in errs2)

    # 3. Distinct explicit fnA() -> fnB() call edges must not conflate unrelated functions
    ev_two = [
        {"id": "E1", "path": "src/a.ts", "symbol_name": "alpha", "start_line": 1, "end_line": 3,
         "code": "export function alpha() { return 1; }"},
        {"id": "E2", "path": "src/a.ts", "symbol_name": "beta", "start_line": 5, "end_line": 7,
         "code": "export function beta() { return 2; }"},
    ]
    bad_conflate = json.dumps({
        "type": "flowchart",
        "title": "Conflated Calls",
        "nodes": [
            {"id": "n1", "label": "alpha()", "kind": "fn", "citation_id": "E1"},
            {"id": "n2", "label": "beta()", "kind": "fn", "citation_id": "E2"},
        ],
        "edges": [
            {"id": "e1", "from": "n1", "to": "n2", "label": "calls", "relation": "call", "outcome": "normal", "citation_id": "E1"},
        ],
    })
    spec3, errs3 = wiki_diagrams.parse_and_validate_ai_diagram(bad_conflate, ev_two, section_id="s1")
    assert spec3 is None and any(e.startswith("unverified_conflated_operation:") for e in errs3)

    # 4. Honest branching diagram without fabricated DB mutation PASSES cleanly!
    good_branch = json.dumps({
        "type": "decision",
        "title": "Token Check",
        "nodes": [
            {"id": "d1", "label": "Check token", "kind": "decision", "citation_id": "E1"},
            {"id": "ok", "label": "Return ok", "kind": "fn", "citation_id": "E1"},
            {"id": "er", "label": "Throw missing error", "kind": "error", "citation_id": "E1"},
        ],
        "edges": [
            {"id": "e1", "from": "d1", "to": "ok", "label": "present", "relation": "branch", "outcome": "success", "citation_id": "E1"},
            {"id": "e2", "from": "d1", "to": "er", "label": "missing", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
        ],
    })
    spec_ok, errs_ok = wiki_diagrams.parse_and_validate_ai_diagram(good_branch, ev_branch, section_id="s1")
    assert spec_ok is not None and errs_ok == []


def test_real_postgres_ai_diagram_persistence_restart_invalidation_and_outage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    url = os.environ.get("IMPORTTRAIL_TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("IMPORTTRAIL_TEST_DATABASE_URL not set")
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", url)
    postgres.close_pool()

    repo_dir = tmp_path / "pg_repo"
    repo_dir.mkdir()
    db = _build_tiny_repo(repo_dir)
    model = "gemini-3.1-flash-lite"

    try:
        with postgres.connection() as conn:
            postgres.apply_migrations(conn)
            with conn.cursor() as cur:
                for tbl in ("wiki_v2_manifests", "wiki_v2_sections", "wiki_v2_diagrams", "wiki_calls", "wiki_usage"):
                    cur.execute(f"DELETE FROM {tbl}")
            conn.commit()

        with open_lexical_index(repo_dir, database_path=db) as idx:
            plan = wiki_v2.build_detailed_plan(idx)
            page = next(p for p in plan.pages if p.level == 2)
            sec = next(s for s in page.sections if s.requires_ai)
            prev = wiki_v2.preview_detailed(plan, idx, model=model, feature_ids=[page.page_id], include_subfeatures=False)
            diag = {
                "type": "decision",
                "title": "Validate Amount Branches",
                "purpose": "Shows pass and error return paths.",
                "nodes": [
                    {"id": "d1", "label": "amount <= 0?", "kind": "decision", "citation_id": "E1"},
                    {"id": "ok", "label": "Return order", "kind": "fn", "citation_id": "E1"},
                    {"id": "er", "label": "Throw invalid amount", "kind": "error", "citation_id": "E1"},
                ],
                "edges": [
                    {"id": "e1", "from": "d1", "to": "ok", "label": "valid", "relation": "branch", "outcome": "success", "citation_id": "E1"},
                    {"id": "e2", "from": "d1", "to": "er", "label": "invalid", "relation": "branch", "outcome": "failure", "citation_id": "E1"},
                ],
            }
            ai_json = json.dumps({
                "sections": [{
                    "section_id": sec.section_id,
                    "summary": "Validates amount and returns order payload [E1].",
                    "paragraphs": ["Throws when amount is non-positive, otherwise returns ok [E1]."],
                    "diagram": diag,
                }]
            })

            class _Fake:
                def generate(self, messages):
                    return ai_json

            res = wiki_v2.generate_detailed_batch(
                plan, idx, [sec.section_id],
                model=model,
                consent_digest=prev["consent_digest"],
                visitor="pg-visitor",
                feature_ids=[page.page_id],
                include_subfeatures=False,
                provider=lambda: _Fake(),
            )
            assert res["sections"][0]["diagram"] is not None
            expected_id = res["sections"][0]["diagram"]["id"]

            # Confirm raw source code was NOT stored in PostgreSQL
            with postgres.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT spec_json FROM wiki_v2_diagrams WHERE section_id = %s", (sec.section_id,))
                    raw_spec = str(cur.fetchone()[0])
            assert "throw new Error('invalid amount')" not in raw_spec
            assert '"code"' not in raw_spec

        # Simulate full process restart (close pool + reopen index)
        postgres.close_pool()
        with open_lexical_index(repo_dir, database_path=db) as idx2:
            plan2 = wiki_v2.build_detailed_plan(idx2)
            loaded = wiki_v2.read_detailed_wiki(plan2, idx2, model=model)
            pg_out = next(p for p in loaded["pages"] if p["page_id"] == page.page_id)
            sec_out = next(s for s in pg_out["sections"] if s["section_id"] == sec.section_id)
            hits = [d for d in sec_out["diagrams"] if d["id"] == expected_id]
            assert len(hits) == 1
            assert hits[0]["citations"][0]["code"]

            # Cache invalidation on different model
            inv = wiki_v2.read_detailed_wiki(plan2, idx2, model="other-model")
            inv_pg = next(p for p in inv["pages"] if p["page_id"] == page.page_id)
            inv_sec = next(s for s in inv_pg["sections"] if s["section_id"] == sec.section_id)
            assert all(d["id"] != expected_id for d in inv_sec["diagrams"])

            # Fail closed (503) when database is unavailable
            postgres.close_pool()
            monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", "postgresql://u:hidden@127.0.0.1:1/nope?connect_timeout=1")
            monkeypatch.setenv("IMPORTTRAIL_DB_TIMEOUT_SECONDS", "1")
            with pytest.raises(Exception) as exc:
                wiki_v2.read_detailed_wiki(plan2, idx2, model=model)
            assert getattr(exc.value, "status_code", None) == 503
            assert "hidden" not in str(exc.value)
    finally:
        postgres.close_pool()
