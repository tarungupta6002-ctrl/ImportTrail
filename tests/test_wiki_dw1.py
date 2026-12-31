"""Unit tests for Phase DW-0/DW-1 generic discovery, adaptive sections, and diagram validation."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from importtrail.rag import config, wiki_discover, wiki_sections
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def test_dw0_holdout_freeze_integrity() -> None:
    root = Path(__file__).resolve().parents[1] / "evaluation" / "wiki_v2"
    manifest = root / "holdout_dw0.json"
    checksum = root / "holdout_dw0.sha256"
    assert manifest.is_file() and checksum.is_file()
    expected = checksum.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256(manifest.read_bytes()).hexdigest()
    assert actual == expected


def test_detailed_wiki_flag_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("IMPORTTRAIL_WIKI_DETAILED", raising=False)
    assert not config.detailed_wiki_enabled()
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED", "1")
    assert config.detailed_wiki_enabled()


def test_no_silent_feature_drop_with_25_features(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(json.dumps({"name": "many-features"}), encoding="utf-8")
    for idx in range(25):
        folder = tmp_path / "src" / f"mod{idx:02d}"
        folder.mkdir(parents=True)
        (folder / "service.ts").write_text(
            f"export function runMod{idx:02d}(x: number) {{ return x + {idx}; }}\n",
            encoding="utf-8",
        )
    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as index:
        report = wiki_discover.discover_repository(index)

    # All 25 features are preserved (zero silent truncation at 16-24).
    assert len(report.features) == 25
    assert report.missing_core_files == ()
    assert any(f.tier == "primary" for f in report.features)
    assert any(f.tier == "secondary" for f in report.features)
    assert max(f.page_group for f in report.features) >= 1


def test_shared_files_cross_layer_edges_and_adaptive_sections(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "fullstack-sample", "dependencies": {"express": "4.0.0"}}),
        encoding="utf-8",
    )
    (tmp_path / "prisma").mkdir()
    (tmp_path / "prisma" / "schema.prisma").write_text(
        "model Item {\n  id Int @id\n  name String\n}\nmodel Owner {\n  id Int @id\n}\n",
        encoding="utf-8",
    )
    for folder in ("src/shared", "src/alpha", "src/beta", "src/components"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "src/shared/store.ts").write_text(
        "export function saveItem(name: string) {\n  if (!name) throw new Error('bad');\n  return { name };\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "src/alpha/routes.ts").write_text(
        "import { saveItem } from '../shared/store';\n"
        "export function register(app: any) {\n"
        "  app.post('/alpha/items', (req: any) => {\n"
        "    try { return saveItem(req.body.name); } catch (e) { throw e; }\n"
        "  });\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src/beta/routes.ts").write_text(
        "import { saveItem } from '../shared/store';\n"
        "export function register(app: any) {\n"
        "  app.get('/beta/items', () => saveItem('ok'));\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src/components/ItemForm.tsx").write_text(
        "export function ItemForm() {\n  return fetch('/alpha/items', { method: 'POST' });\n}\n",
        encoding="utf-8",
    )
    # Also add a pure library file to confirm adaptive sections omit API/DB when unsupported.
    (tmp_path / "src/math").mkdir(parents=True)
    (tmp_path / "src/math/add.ts").write_text("export function add(a: number, b: number) { return a + b; }\n", encoding="utf-8")

    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as index:
        report = wiki_discover.discover_repository(index)
        with index.snapshot():
            chunks = index.list_chunks()

        # Shared store is linked across BOTH alpha and beta features.
        assert len(report.shared_by["src/shared/store.ts"]) >= 2
        assert report.archetypes.has_http_routes
        assert report.archetypes.has_ui_components
        assert report.archetypes.has_data_schemas

        # Cross-layer HTTP route edge connects UI component -> API route handler.
        assert any(e.kind == "http_route" and e.source == "src/components/ItemForm.tsx" for e in report.cross_layer_edges)

        alpha_node = next(f for f in report.features if f.title == "Alpha")
        math_node = next(f for f in report.features if f.title == "Math")
        alpha_kinds = {s.kind for s in wiki_sections.plan_feature_sections(report, alpha_node, chunks)}
        math_kinds = {s.kind for s in wiki_sections.plan_feature_sections(report, math_node, chunks)}
        assert "api_reference" in alpha_kinds
        assert "error_handling" in alpha_kinds
        assert "api_reference" not in math_kinds
        assert "database" not in math_kinds

        # Exact pre-consent payload digest is deterministic.
        alpha_resp = next(s for s in wiki_sections.plan_feature_sections(report, alpha_node, chunks) if s.kind == "responsibilities")
        p1 = wiki_sections.build_section_payload(alpha_resp, index)
        p2 = wiki_sections.build_section_payload(alpha_resp, index)
        assert p1.digest == p2.digest
        assert p1.evidence


def test_diagram_validation_checks_actual_relationships() -> None:
    evidence = [
        {"id": "E1", "path": "src/a.ts", "symbol_name": "fnA", "code": "export function fnA() { return 1; }"},
        {"id": "E2", "path": "src/b.ts", "symbol_name": "fnB", "code": "export function fnB() { return 2; }"},
    ]
    # Symbols exist in valid citations, BUT no verified edge links src/a.ts -> src/b.ts!
    fake_spec = {
        "type": "sequence",
        "nodes": [
            {"id": "n1", "label": "fnA", "symbol": "fnA", "citation_id": "E1"},
            {"id": "n2", "label": "fnB", "symbol": "fnB", "citation_id": "E2"},
        ],
        "edges": [{"from": "n1", "to": "n2", "label": "calls", "citation_id": "E1"}],
    }
    ok, errs = wiki_sections.validate_diagram_spec(fake_spec, evidence, verified_edges=[])
    assert not ok
    assert any("unverified_cross_file_edge" in e for e in errs)

    # Now supply the verified edge -> validation passes!
    real_edge = wiki_discover.CrossLayerEdge("call", "src/a.ts", "src/b.ts", "logic", "logic", "fnB", 1)
    ok2, errs2 = wiki_sections.validate_diagram_spec(fake_spec, evidence, verified_edges=[real_edge])
    assert ok2 and errs2 == []
