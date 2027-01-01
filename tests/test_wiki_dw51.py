"""Regression tests for Phase DW-5.1: reliability, JSON salvage, verifier hardening, Mongoose ER, headings & coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.ml.models import Chunk
from importtrail.rag import wiki, wiki_diagrams, wiki_discover, wiki_sections, wiki_v2, wiki_verify
from importtrail.rag.llm import GeminiProvider, LLMMessage
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _CaptureTransport:
    def __init__(self) -> None:
        self.last_payload: dict = {}

    def post_json(self, url, headers, payload, timeout):
        self.last_payload = payload
        return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}


def test_gemini_provider_json_mode_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-unused")
    tr = _CaptureTransport()
    p_default = GeminiProvider("gemini-3.1-flash-lite", max_output_tokens=512, transport=tr)
    p_default.generate((LLMMessage(role="user", content="hi"),))
    assert "responseMimeType" not in tr.last_payload.get("generationConfig", {})

    p_json = GeminiProvider(
        "gemini-3.1-flash-lite",
        max_output_tokens=512,
        response_mime_type="application/json",
        transport=tr,
    )
    p_json.generate((LLMMessage(role="user", content="hi"),))
    assert tr.last_payload["generationConfig"]["responseMimeType"] == "application/json"


def test_parse_batch_output_handles_malformed_and_salvages_truncated() -> None:
    # Completely broken JSON -> controlled WikiError(502), never raw JSONDecodeError
    with pytest.raises(wiki.WikiError) as err:
        wiki_v2._parse_batch_output("{not valid json at all")
    assert err.value.status_code == 502

    # Truncated batch where section 1 is complete and section 2 is cut off mid-string!
    truncated = (
        '{"sections": ['
        '{"section_id": "f:responsibilities", "summary": "Valid summary [E1].", "paragraphs": ["Valid detail [E1]."], "diagram": null},'
        '{"section_id": "f:workflows", "summary": "Cut off mid-sent'
    )
    parsed, was_truncated = wiki_v2._parse_batch_output(truncated)
    assert was_truncated is True
    assert list(parsed.keys()) == ["f:responsibilities"]
    assert parsed["f:responsibilities"][0] == "Valid summary [E1]."


def test_clean_punctuation_summary_fallback_and_conditional_override_check() -> None:
    # Dangling punctuation from pruned clause
    assert wiki_verify.clean_punctuation("Handles errors cleanly , [E1], .") == "Handles errors cleanly [E1]."

    # Source-grounded summary fallback promotes first verified sentence verbatim
    s, paras = wiki_v2._ground_summary_fallback("", ["First verified sentence [E1]. Second sentence [E1]."])
    assert s == "First verified sentence [E1]."
    assert paras == ["Second sentence [E1]."]

    # Conditional fallback overreach catch (`flag || config.symlinks`)
    evidence = {
        "E1": {
            "id": "E1",
            "path": "source/utilities/config.ts",
            "symbol_name": "loadConfiguration",
            "code": "config.etag = !args['--no-etag'];\nconfig.symlinks = args['--symlinks'] || config.symlinks;\n",
        }
    }
    bad = "Defaults for `etag` and `symlinks` are enforced regardless of the values defined in the configuration files [E1]."
    reason = wiki_verify.problem(bad, evidence)
    assert reason is not None and "conditional fallback" in reason

    good = "`config.symlinks` uses `args['--symlinks']` or falls back to `config.symlinks` [E1]."
    assert wiki_verify.problem(good, evidence) is None


def test_nested_tool_config_excluded_and_mongoose_er_extracted(tmp_path: Path) -> None:
    assert wiki_discover.classify_file_role("config/vitest.ts") == "test"
    assert wiki_discover.classify_file_role("config/eslint.config.js") == "test"
    # Genuine runtime config stays infra (NOT test)
    assert wiki_discover.classify_file_role("src/config/database.ts") == "infra"

    model_file = tmp_path / "models.js"
    model_file.write_text(
        "const mongoose = require('mongoose');\n"
        "const userSchema = new mongoose.Schema({\n"
        "  name: { type: String, required: true },\n"
        "  role: { type: String, enum: ['user', 'admin'] },\n"
        "  address: { city: String, zip: String },\n"
        "});\n"
        "const User = mongoose.model('User', userSchema);\n"
        "const tokenSchema = new mongoose.Schema({\n"
        "  token: { type: String, required: true },\n"
        "  user: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },\n"
        "});\n"
        "const Token = mongoose.model('Token', tokenSchema);\n",
        encoding="utf-8",
    )
    entities, relations = wiki_diagrams.parse_schema_entities_and_fks(["models.js"], tmp_path)
    by_name = {e["name"]: e for e in entities}
    assert {"User", "Token"}.issubset(by_name)
    user_attrs = {a["name"]: a for a in by_name["User"]["attributes"]}
    assert user_attrs["_id"]["field_kind"] == "pk"
    assert user_attrs["role"]["field_kind"] == "enum"
    assert user_attrs["address"]["field_kind"] == "relation"
    token_attrs = {a["name"]: a for a in by_name["Token"]["attributes"]}
    assert token_attrs["user"]["field_kind"] == "ref"
    assert token_attrs["user"]["fk"] is True
    assert any(r["from"] == "Token" and r["to"] == "User" for r in relations)


def test_semantic_headings_and_round_robin_file_coverage(tmp_path: Path) -> None:
    (tmp_path / "src" / "orders").mkdir(parents=True)
    (tmp_path / "package.json").write_text(json.dumps({"name": "shop"}), encoding="utf-8")
    for idx in range(6):
        (tmp_path / "src" / "orders" / f"part{idx}.ts").write_text(
            f"export function handleOrder{idx}A(x: number) {{ return x + {idx}; }}\n"
            f"export function handleOrder{idx}B(x: number) {{ return x * {idx}; }}\n"
            f"export function handleOrder{idx}C(x: number) {{ return x - {idx}; }}\n",
            encoding="utf-8",
        )
    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)
        chunks = idx.list_chunks()
        node = next(f for f in rep.features if "order" in f.title.lower())
        plans = wiki_sections.plan_feature_sections(rep, node, chunks)
        resp_plan = next(s for s in plans if s.kind == "responsibilities")
        # Natural, human-readable heading with NO raw camelCase function names!
        assert resp_plan.title.startswith("How ")
        assert "handleOrder" not in resp_plan.title
        payload = wiki_sections.build_section_payload(resp_plan, idx)
        unique_paths = {e["path"] for e in payload.evidence}
        # Round-robin covers ALL 6 unique files within _MAX_SECTION_ITEMS=14!
        assert len(unique_paths) == 6
