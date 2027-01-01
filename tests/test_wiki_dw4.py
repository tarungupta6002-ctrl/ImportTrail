"""End-to-end tests for Phase DW-4: Detailed Wiki orchestration, API gating, ER accuracy (Prisma/Drizzle/Knex), and honest diagrams."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as app_module
from importtrail.rag import wiki, wiki_diagrams, wiki_discover, wiki_v2
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _MockProvider:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def generate(self, messages) -> str:
        self.calls += 1
        return json.dumps(self.payload)


def test_prisma_enum_vs_fk_vs_relation_classification(tmp_path: Path) -> None:
    schema = tmp_path / "schema.prisma"
    schema.write_text(
        "enum ItemStatus {\n  DRAFT\n  ACTIVE\n}\n"
        "model Owner {\n"
        "  id String @id\n"
        "  items Item[]\n"
        "}\n"
        "model Item {\n"
        "  id String @id\n"
        "  ownerId String\n"
        "  status ItemStatus\n"
        "  owner Owner @relation(fields: [ownerId], references: [id])\n"
        "}\n",
        encoding="utf-8",
    )
    entities, relations = wiki_diagrams.parse_schema_entities_and_fks(["schema.prisma"], tmp_path)
    item = next(e for e in entities if e["name"] == "Item")
    by_name = {a["name"]: a for a in item["attributes"]}
    assert by_name["id"]["field_kind"] == "pk"
    assert by_name["ownerId"]["field_kind"] == "fk"
    assert by_name["owner"]["field_kind"] == "relation"
    assert by_name["status"]["field_kind"] == "enum"
    assert by_name["status"]["fk"] is False
    assert any(r["from"] == "Item" and r["to"] == "Owner" for r in relations)


def test_drizzle_and_knex_schema_extraction(tmp_path: Path) -> None:
    drizzle = tmp_path / "schema.ts"
    drizzle.write_text(
        "export const roleEnum = pgEnum('role', ['user', 'admin']);\n"
        "export const users = pgTable('users', {\n"
        "  id: text('id').primaryKey(),\n"
        "  role: roleEnum('role').notNull(),\n"
        "});\n"
        "export const posts = pgTable('posts', {\n"
        "  id: text('id').primaryKey(),\n"
        "  authorId: text('author_id').references(() => users.id),\n"
        "});\n",
        encoding="utf-8",
    )
    knex = tmp_path / "migration.js"
    knex.write_text(
        "exports.up = async (knex) => {\n"
        "  await knex.schema.createTable('accounts', (t) => {\n"
        "    t.increments('id');\n"
        "    t.string('name');\n"
        "  });\n"
        "  await knex.schema.createTable('tokens', (t) => {\n"
        "    t.increments('id');\n"
        "    t.integer('account_id').references('id').inTable('accounts');\n"
        "  });\n"
        "};\n",
        encoding="utf-8",
    )
    entities, relations = wiki_diagrams.parse_schema_entities_and_fks(["schema.ts", "migration.js"], tmp_path)
    names = {e["name"] for e in entities}
    assert {"users", "posts", "accounts", "tokens"}.issubset(names)
    assert any(r["from"] == "posts" and r["to"] == "users" for r in relations)
    assert any(r["from"] == "tokens" and r["to"] == "accounts" for r in relations)

    posts = next(e for e in entities if e["name"] == "posts")
    assert next(a for a in posts["attributes"] if a["name"] == "authorId")["field_kind"] == "fk"
    users = next(e for e in entities if e["name"] == "users")
    assert next(a for a in users["attributes"] if a["name"] == "role")["field_kind"] == "enum"


def test_sequence_diagram_never_mixes_unrelated_components(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(json.dumps({"name": "seq-check"}), encoding="utf-8")
    (tmp_path / "src").mkdir()
    # Component 1 (only 1 edge: a -> b)
    (tmp_path / "src" / "a.ts").write_text("import { fnB } from './b';\nexport function fnA() { return fnB(); }\n", encoding="utf-8")
    (tmp_path / "src" / "b.ts").write_text("export function fnB() { return 1; }\n", encoding="utf-8")
    # Component 2 (completely unrelated 1 edge: c -> d)
    (tmp_path / "src" / "c.ts").write_text("import { fnD } from './d';\nexport function fnC() { return fnD(); }\n", encoding="utf-8")
    (tmp_path / "src" / "d.ts").write_text("export function fnD() { return 2; }\n", encoding="utf-8")

    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)
        combined = wiki_discover.FeatureNode(
            id="f-all",
            title="All",
            domain="Core Modules",
            level=2,
            tier="primary",
            page_group=0,
            files=("src/a.ts", "src/b.ts", "src/c.ts", "src/d.ts"),
        )
        # MUST return None instead of mashing unrelated a->b and c->d into a fake sequence!
        assert wiki_diagrams.build_sequence_diagram(rep, combined, tmp_path) is None


def test_detailed_wiki_preview_consent_generate_cache_and_api_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_store"))
    monkeypatch.setenv("IMPORTTRAIL_WIKI", "1")
    monkeypatch.delenv("IMPORTTRAIL_WIKI_DETAILED", raising=False)
    monkeypatch.setenv("IMPORTTRAIL_HOSTED_CHAT", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-never-called")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_MODEL", "gemini-3.1-flash-lite")

    # Build a small generic repository
    repo = tmp_path / "sample_repo"
    (repo / "src" / "jobs").mkdir(parents=True)
    (repo / "package.json").write_text(json.dumps({"name": "job-runner"}), encoding="utf-8")
    (repo / "src" / "jobs" / "runner.ts").write_text(
        "export function validateJob(name: string) {\n"
        "  if (!name) { throw new Error('missing_name'); }\n"
        "  return name.trim();\n"
        "}\n"
        "export function runJob(name: string) {\n"
        "  const clean = validateJob(name);\n"
        "  if (!clean) { throw new Error('empty'); }\n"
        "  return { ok: true, name: clean };\n"
        "}\n",
        encoding="utf-8",
    )
    index_codebase_lexical(repo)

    # 1. API returns 404 when IMPORTTRAIL_WIKI_DETAILED is OFF (Quick Wiki unaffected!)
    client = TestClient(app_module.app)
    cfg_off = client.get("/api/wiki/config").json()
    assert cfg_off["enabled"] is True
    assert cfg_off["detailed_enabled"] is False
    assert client.post("/api/wiki/v2", json={"path": str(repo)}).status_code == 404

    # 2. Turn flag ON -> /api/wiki/v2 works deterministically with zero AI calls!
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED", "1")
    assert client.get("/api/wiki/config").json()["detailed_enabled"] is True
    res = client.post("/api/wiki/v2", json={"path": str(repo)})
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "detailed"
    assert body["missing_core_files"] == []
    assert any(p["page_id"] == "overview" for p in body["pages"])

    # 3. Orchestrator preview -> digest mismatch rejected -> valid digest generates & caches!
    with open_lexical_index(repo) as idx:
        plan = wiki_v2.build_detailed_plan(idx)
        target_page = next(p for p in plan.pages if p.page_id != "overview")
        preview = wiki_v2.preview_detailed(plan, idx, model="gemini-3.1-flash-lite", feature_ids=[target_page.page_id])
        assert preview["requests"] >= 1
        assert preview["estimated_cost_usd"] >= 0
        assert preview["max_cost_usd"] >= preview["estimated_cost_usd"]
        first_sec = preview["sections"][0]["section_id"]

        provider = _MockProvider({
            "summary": "Runs and validates jobs [E1].",
            "paragraphs": ["Throws when job name is missing [E1]."],
        })
        with pytest.raises(wiki.WikiError) as mismatch:
            wiki_v2.generate_detailed_section(
                plan, idx, first_sec, model="gemini-3.1-flash-lite", consent_digest="wrong-digest",
                visitor="v1", feature_ids=[target_page.page_id], provider=lambda: provider,
            )
        assert mismatch.value.status_code == 409
        assert provider.calls == 0

        out = wiki_v2.generate_detailed_section(
            plan, idx, first_sec, model="gemini-3.1-flash-lite", consent_digest=preview["consent_digest"],
            visitor="v1", feature_ids=[target_page.page_id], provider=lambda: provider,
        )
        assert out["cached"] is False
        assert provider.calls == 1

        # Re-running with same preview returns cached hit (0 extra AI calls!)
        out2 = wiki_v2.generate_detailed_section(
            plan, idx, first_sec, model="gemini-3.1-flash-lite", consent_digest=preview["consent_digest"],
            visitor="v1", feature_ids=[target_page.page_id], provider=lambda: provider,
        )
        assert out2["cached"] is True
        assert provider.calls == 1


def test_flat_fanout_becomes_interaction_map_not_sequence(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(json.dumps({"name": "fanout"}), encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "routes_a.ts").write_text("export function register(app: any) { app.get('/api/one', () => 1); }\n", encoding="utf-8")
    (tmp_path / "src" / "routes_b.ts").write_text("export function register(app: any) { app.get('/api/two', () => 2); }\n", encoding="utf-8")
    (tmp_path / "src" / "routes_c.ts").write_text("export function register(app: any) { app.get('/api/three', () => 3); }\n", encoding="utf-8")
    (tmp_path / "src" / "ui.tsx").write_text(
        "export function Panel() {\n"
        "  fetch('/api/one');\n"
        "  fetch('/api/two');\n"
        "  fetch('/api/three');\n"
        "}\n",
        encoding="utf-8",
    )
    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)
        combined = wiki_discover.FeatureNode(
            id="f-ui", title="UI", domain="User Interface", level=2, tier="primary", page_group=0,
            files=("src/ui.tsx", "src/routes_a.ts", "src/routes_b.ts", "src/routes_c.ts"),
        )
        diag = wiki_diagrams.build_sequence_diagram(rep, combined, tmp_path)
    assert diag is not None
    # Independent flat fan-out MUST be an unnumbered Interaction Map ("dependency"), NOT a sequence!
    assert diag["type"] == "dependency"
    assert "Interaction Map" in diag["title"]
    assert all("order" not in e for e in diag["edges"])


def test_composite_primary_keys_and_drizzle_table_level_fk(tmp_path: Path) -> None:
    (tmp_path / "schema.ts").write_text(
        "export const docs = pgTable('Document', {\n"
        "  id: uuid('id').notNull(),\n"
        "  createdAt: timestamp('createdAt').notNull(),\n"
        "}, (table) => ({ pk: primaryKey({ columns: [table.id, table.createdAt] }) }));\n"
        "export const notes = pgTable('Note', {\n"
        "  docId: uuid('docId').notNull(),\n"
        "  docCreatedAt: timestamp('docCreatedAt').notNull(),\n"
        "}, (table) => ({ fk: foreignKey({ columns: [table.docId, table.docCreatedAt], foreignColumns: [docs.id, docs.createdAt] }) }));\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.prisma").write_text(
        "model Pair {\n  a String\n  b String\n  @@id([a, b])\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.sql").write_text(
        "CREATE TABLE links (\n  src_id INT NOT NULL,\n  dst_id INT NOT NULL,\n  PRIMARY KEY (src_id, dst_id)\n);\n",
        encoding="utf-8",
    )
    entities, relations = wiki_diagrams.parse_schema_entities_and_fks(
        ["schema.ts", "schema.prisma", "schema.sql"], tmp_path
    )
    doc = next(e for e in entities if e["name"] == "Document")
    assert all(a["field_kind"] == "pk" for a in doc["attributes"])
    note = next(e for e in entities if e["name"] == "Note")
    assert all(a["field_kind"] == "fk" for a in note["attributes"])
    assert any(r["from"] == "Note" and r["to"] == "Document" for r in relations)
    pair = next(e for e in entities if e["name"] == "Pair")
    assert all(a["field_kind"] == "pk" for a in pair["attributes"])
    links = next(e for e in entities if e["name"] == "links")
    assert all(a["field_kind"] == "pk" for a in links["attributes"])


def test_duplicate_parent_child_subfeature_titles_disambiguated() -> None:
    paths = [f"src/chat/chat/file{i}.tsx" for i in range(6)] + [f"src/chat/helpers/h{i}.ts" for i in range(6)]
    subs = wiki_discover._split_subfeatures(
        "feat-chat", "Features & APIs", paths,
        {p: ("ui" if p.endswith(".tsx") else "logic") for p in paths},
        {}, {}, "primary", 0, parent_title="Chat",
    )
    titles = [s.title for s in subs]
    assert "Chat" not in titles
    assert len(set(t.lower() for t in titles)) == len(titles)
