"""Tests for Phase DW-3: all 8 diagram types, strict grounding validation, and multi-archetype selection."""

from __future__ import annotations

import json
from pathlib import Path

from importtrail.rag import wiki_diagrams, wiki_discover, wiki_sections
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _build_fullstack_fixture(root: Path) -> None:
    """Generic multi-layer workspace fixture (zero domain/repo-specific assumptions)."""
    (root / "package.json").write_text(
        json.dumps({"name": "workspace-demo", "dependencies": {"express": "4.0.0"}}),
        encoding="utf-8",
    )
    (root / "prisma").mkdir()
    (root / "prisma" / "schema.prisma").write_text(
        "model Workspace {\n"
        "  id Int @id\n"
        "  name String\n"
        "  items Record[]\n"
        "}\n"
        "model Record {\n"
        "  id Int @id\n"
        "  title String\n"
        "  status String\n"
        "  workspaceId Int\n"
        "  workspace Workspace @relation(fields: [workspaceId], references: [id])\n"
        "}\n",
        encoding="utf-8",
    )
    for d in ("src/components", "src/records"):
        (root / d).mkdir(parents=True)
    (root / "src/records/workflow.ts").write_text(
        "export type RecordStatus = 'draft' | 'active' | 'archived' | 'error';\n"
        "export function validateTitle(title: string) {\n"
        "  if (!title) { throw new Error('missing_title'); }\n"
        "  if (title.length < 3) { throw new Error('title_too_short'); }\n"
        "  return title.trim();\n"
        "}\n"
        "export function persistRecord(db: any, title: string) {\n"
        "  let status: RecordStatus = 'draft';\n"
        "  const clean = validateTitle(title);\n"
        "  if (!clean) {\n"
        "    status = 'error';\n"
        "    throw new Error('invalid');\n"
        "  }\n"
        "  status = 'active';\n"
        "  const saved = db.create({ model: 'Record', title: clean, status });\n"
        "  return saved;\n"
        "}\n"
        "export function advanceState(current: RecordStatus) {\n"
        "  switch (current) {\n"
        "    case 'draft':\n"
        "      status = 'active';\n"
        "      return status;\n"
        "    case 'active':\n"
        "      status = 'archived';\n"
        "      return status;\n"
        "    default:\n"
        "      status = 'error';\n"
        "      return status;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src/records/routes.ts").write_text(
        "import { persistRecord } from './workflow';\n"
        "export function register(app: any) {\n"
        "  app.post('/api/records', (req: any, res: any) => {\n"
        "    try {\n"
        "      const raw = req.body.title;\n"
        "      if (!raw) return res.status(400).json({ error: 'missing' });\n"
        "      const result = persistRecord(req.db, raw);\n"
        "      return res.json(result);\n"
        "    } catch (err) {\n"
        "      return res.status(500).json({ error: 'failed' });\n"
        "    }\n"
        "  });\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src/components/RecordEditor.tsx").write_text(
        "import React from 'react';\n"
        "export function RecordEditor() {\n"
        "  return fetch('/api/records', { method: 'POST' });\n"
        "}\n",
        encoding="utf-8",
    )


def test_all_eight_diagram_types_generated_and_validated(tmp_path: Path) -> None:
    _build_fullstack_fixture(tmp_path)
    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)

    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)
        with idx.snapshot():
            chunks = idx.list_chunks()
        record_feat = next(f for f in rep.features if f.title == "Record")
        sections = wiki_sections.plan_feature_sections(rep, record_feat, chunks)
        diagrams = wiki_diagrams.build_feature_diagrams(rep, record_feat, idx, sections)

    produced_types = {d["type"] for d in diagrams}
    # 7 feature-scoped diagrams automatically generated; full repository ER sits on Data Layer page!
    expected_feature = {"dependency", "architecture", "flowchart", "sequence", "decision", "dataflow", "state"}
    assert expected_feature.issubset(produced_types), f"Missing diagram types: {expected_feature - produced_types}"

    # Verify full repository ER diagram (on Data Layer page) contains Workspace + Record + real FK!
    er = wiki_diagrams.build_er_diagram(rep, None, tmp_path, section_id="data-layer:database", feature_only=False)
    assert er is not None
    ok_er, errs_er = wiki_diagrams.validate_diagram_ir(er, verified_edges=rep.cross_layer_edges)
    assert ok_er, f"er failed validation: {errs_er}"
    diagrams.append(er)

    # Verify every diagram has section_id, honest grounding badge, purpose, and citations.
    for diag in diagrams:
        assert diag["section_id"]
        assert diag["grounding_kind"] in ("static_verified", "partial_verified")
        assert diag.get("purpose")
        assert diag["citations"]
        ok, errs = wiki_diagrams.validate_diagram_ir(diag, verified_edges=rep.cross_layer_edges)
        assert ok, f"{diag['type']} failed validation: {errs}"

    # Flowchart must distinguish failure/success paths.
    flowchart = next(d for d in diagrams if d["type"] == "flowchart")
    assert any(e["outcome"] == "failure" for e in flowchart["edges"])
    assert any(e["outcome"] == "success" for e in flowchart["edges"])

    # ER diagram must contain actual FK relation Record -> Workspace.
    assert len(er["nodes"]) >= 2
    assert any(e["relation"] == "fk" for e in er["edges"])

    # Sequence diagram must have >= 3 participants with monotonic order numbers.
    seq = next(d for d in diagrams if d["type"] == "sequence")
    assert len(seq["nodes"]) >= 3
    orders = [e["order"] for e in seq["edges"]]
    assert orders == sorted(orders) and len(set(orders)) == len(orders)


def test_strict_validator_rejects_hallucinated_conditions_reference_as_call_and_self_loops() -> None:
    evidence = [
        {"id": "E1", "path": "src/a.ts", "symbol_name": "runA", "code": "import { helperB } from './b';\nexport function runA(x: number) { if (x > 0) return 1; return 0; }"},
        {"id": "E2", "path": "src/b.ts", "symbol_name": "helperB", "code": "export function helperB() { return 2; }"},
    ]
    import_only_edge = wiki_discover.CrossLayerEdge("import", "src/a.ts", "src/b.ts", "logic", "logic")

    # 1. Import edge falsely claimed as execution "call" MUST fail!
    fake_call_spec = {
        "type": "sequence",
        "grounding_kind": "inferred_flow",
        "nodes": [
            {"id": "n1", "label": "runA", "symbol": "runA", "path": "src/a.ts", "citation_id": "E1"},
            {"id": "n2", "label": "helperB", "symbol": "helperB", "path": "src/b.ts", "citation_id": "E2"},
        ],
        "edges": [{"id": "e1", "from": "n1", "to": "n2", "label": "calls", "relation": "call", "outcome": "normal", "order": 1, "citation_id": "E1"}],
        "citations": evidence,
    }
    ok, errs = wiki_diagrams.validate_diagram_ir(fake_call_spec, verified_edges=[import_only_edge])
    assert not ok
    assert any("reference_claimed_as_call" in e for e in errs)

    # 2. Invented condition not grounded in cited code MUST fail!
    fake_cond_spec = {
        "type": "decision",
        "grounding_kind": "inferred_flow",
        "nodes": [
            {"id": "n1", "label": "runA", "symbol": "runA", "path": "src/a.ts", "citation_id": "E1"},
            {"id": "n2", "label": "Reject", "kind": "error", "path": "src/a.ts", "citation_id": "E1"},
        ],
        "edges": [{"id": "e1", "from": "n1", "to": "n2", "label": "true", "relation": "branch", "outcome": "failure", "condition": "user.isBanned && quotaExceeded", "citation_id": "E1"}],
        "citations": evidence,
    }
    ok2, errs2 = wiki_diagrams.validate_diagram_ir(fake_cond_spec)
    assert not ok2
    assert any("ungrounded_condition" in e for e in errs2)

    # 3. Unsupported self-loop (no retry/while/for/recursion in code) MUST fail!
    fake_loop = {
        "type": "state",
        "grounding_kind": "inferred_flow",
        "nodes": [{"id": "n1", "label": "runA", "symbol": "runA", "path": "src/a.ts", "citation_id": "E1"}],
        "edges": [{"id": "e1", "from": "n1", "to": "n1", "label": "loops", "relation": "transition", "outcome": "normal", "citation_id": "E1"}],
        "citations": evidence,
    }
    ok3, errs3 = wiki_diagrams.validate_diagram_ir(fake_loop)
    assert not ok3
    assert any("unsupported_self_loop" in e for e in errs3)

    # 4. Duplicate sequence order numbers MUST fail!
    dup_order = {
        "type": "sequence",
        "grounding_kind": "inferred_flow",
        "nodes": [
            {"id": "n1", "label": "runA", "symbol": "runA", "path": "src/a.ts", "citation_id": "E1"},
            {"id": "n2", "label": "helperB", "symbol": "helperB", "path": "src/b.ts", "citation_id": "E2"},
        ],
        "edges": [
            {"id": "e1", "from": "n1", "to": "n2", "label": "ref 1", "relation": "import", "outcome": "normal", "order": 1, "citation_id": "E1"},
            {"id": "e2", "from": "n1", "to": "n2", "label": "ref 2", "relation": "import", "outcome": "normal", "order": 1, "citation_id": "E1"},
        ],
        "citations": evidence,
    }
    ok4, errs4 = wiki_diagrams.validate_diagram_ir(dup_order, verified_edges=[import_only_edge])
    assert not ok4
    assert any("invalid_sequence_order" in e for e in errs4)


def test_mocked_ai_diagram_stamped_inferred_and_validated() -> None:
    evidence = [
        {"id": "E1", "path": "src/runner.ts", "symbol_name": "execute", "code": "export function execute(ok: boolean) { if (!ok) throw new Error('bad'); return 'done'; }"},
    ]
    mock_ai_json = json.dumps(
        {
            "type": "flowchart",
            "title": "Execute flow (mocked)",
            "nodes": [
                {"id": "n1", "label": "execute()", "kind": "fn", "symbol": "execute", "path": "src/runner.ts", "citation_id": "E1"},
                {"id": "n2", "label": "Invalid input", "kind": "error", "path": "src/runner.ts", "citation_id": "E1"},
            ],
            "edges": [
                {"id": "e1", "from": "n1", "to": "n2", "label": "throws", "relation": "branch", "outcome": "failure", "condition": "!ok", "citation_id": "E1"},
            ],
        }
    )
    spec, errs = wiki_diagrams.parse_and_validate_ai_diagram(mock_ai_json, evidence, section_id="s1")
    assert spec is not None and errs == []
    assert spec["grounding_kind"] == "inferred_flow"
    assert spec["source_mode"] == "ai_structured"


def test_multi_archetype_diagram_selection_never_invents_er_or_sequence(tmp_path: Path) -> None:
    # Pure CLI + library repo: MUST NOT invent ER diagram or HTTP sequence diagram!
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "tiny-cli", "bin": {"tiny": "./bin/cli.js"}, "exports": "./index.js"}),
        encoding="utf-8",
    )
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "cli.js").write_text(
        "#!/usr/bin/env node\nimport { formatValue } from '../index.js';\nconsole.log(formatValue(process.argv[2]));\n",
        encoding="utf-8",
    )
    (tmp_path / "index.js").write_text(
        "export function formatValue(v) {\n"
        "  if (!v) return '';\n"
        "  return v.trim().toUpperCase();\n"
        "}\n",
        encoding="utf-8",
    )
    db = tmp_path / "cli.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)
        with idx.snapshot():
            chunks = idx.list_chunks()
        all_types: set[str] = set()
        for feat in rep.features:
            sections = wiki_sections.plan_feature_sections(rep, feat, chunks)
            for diag in wiki_diagrams.build_feature_diagrams(rep, feat, idx, sections):
                all_types.add(diag["type"])
    assert "er" not in all_types
    assert "sequence" not in all_types
    assert rep.archetypes.has_cli_entries
    assert rep.archetypes.has_library_exports
