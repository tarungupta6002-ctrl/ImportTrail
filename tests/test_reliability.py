"""Regression tests for general failure patterns seen in live wiki and chat runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.rag import experimental, qa, wiki, wiki_verify
from importtrail.rag.llm import LLMProviderError
from importtrail.rag.priority import Priority, core_chunks, entry_points, is_tool_config, package_scripts, public_exports
from importtrail.rag.service import answer_codebase_lexical, index_codebase_lexical, open_lexical_index


def _why(sentence: str, code: str, *, whole: bool = False) -> str | None:
    return wiki_verify.problem(sentence, {"E1": {"path": "src/store.ts", "code": code}}, whole_project=whole)


# --- claims and sources -------------------------------------------------------------------------


@pytest.mark.parametrize("sentence, code", [
    ("It works with plain JavaScript objects [E1].", "export function wrap(object) { return object; }"),
    ("The project uses a store to keep objects [E1].", "export const store = createStore({ objects: [] });"),
    ("The codebase keeps store helpers together [E1].", "export { store } from './store';"),
    ("It verifies that the object has the key [E1].", "Object.prototype.hasOwnProperty.call(object, key)"),
    ("The callback runs once, which a flag ensures [E1].", "if (!scheduled) { scheduled = true; callback(); }"),
    ("A secure link to the file is created [E1].", "const fileLink = getSignedUrl(client, command, { expiresIn: 60 });"),
    ("The value is never null when saved [E1].", "if (value !== null) { save(value); }"),
    ("The request fails if the key is not set [E1].", "if (!key) { throw new Error('key'); }"),
    ("Rate limiting is not included in the store [E1].", "// Rate limiting is not included; add it at the proxy."),
])
def test_supported_sentences_survive(sentence: str, code: str) -> None:
    assert _why(sentence, code) is None


@pytest.mark.parametrize("sentence, code", [
    ("This repository is a tool for storing objects [E1].", "export const store = createStore();"),
    ("The project only stores objects [E1].", "export function store(objects) { return objects; }"),
    ("Updates in a batch are atomic [E1].", "/** Writes are visible at once. */ export function batch(fn) {}"),
    ("The store is thread-safe [E1].", "export const store = new Map();"),
    ("A failed save is retried [E1].", "export async function save(value) { await store.put(value); }"),
    ("The store never writes to disk [E1].", "export function save(value) { store.put(value); }"),
    ("Saving works without a password [E1].", "export function save(value, password) { store.put(value); }"),
])
def test_unsupported_guarantees_absences_and_project_claims_are_removed(sentence: str, code: str) -> None:
    assert _why(sentence, code) is not None


def test_a_chat_answer_loses_only_the_contradicted_statement() -> None:
    code = {"E1": "src/store.ts\n/** Writes are visible to reads at once. */\nexport function batch(fn) {}"}
    raw = json.dumps({"answer": "1. `batch` groups writes [E1].\n2. This makes them atomic [E1].\n"
                                "```js\n// never [E1]\n```", "citations": ["E1"]})
    new, removed = qa._drop_overreach(raw, code)
    answer = json.loads(new)["answer"]
    assert removed == 1 and "atomic" not in answer and "groups writes" in answer and "// never" in answer
    assert qa._drop_overreach("not json", code) == ("not json", 0)


# --- questions and priorities -------------------------------------------------------------------


@pytest.mark.parametrize("question", [
    "What does this app do and which page does a visitor see first?",
    "What is this library for and what are its main functions?",
    "What does this project do and where does the application start?",
])
def test_beginner_wording_is_still_a_project_question(question: str) -> None:
    assert experimental.is_project_question(question)


@pytest.mark.parametrize("question", [
    "What does the checkout page do?",
    "Explain the push notification feature of this app.",
    "What does this project use to send email?",
    "How does this library connect to a database?",
])
def test_a_named_subject_is_not_a_project_question(question: str) -> None:
    assert not experimental.is_project_question(question)


def test_core_code_outranks_docs_sites_tool_configs_and_unasked_variants() -> None:
    paths = ["src/auth/login.ts", "src/auth-phone/login.ts", "website/app/page.tsx", "lint.config.js",
             "src/config/app.config.ts", "docs/guide.md"]
    plain = Priority(paths, ["how", "does", "login", "work"])
    assert plain.weight("src/auth/login.ts") == 1 == plain.weight("src/config/app.config.ts")
    assert plain.weight("docs/guide.md") == 1
    for minor in ("src/auth-phone/login.ts", "website/app/page.tsx", "lint.config.js"):
        assert plain.weight(minor) < 1
    asked = Priority(paths, ["phone", "website", "lint"])
    assert all(asked.weight(path) == 1 for path in paths)
    assert not is_tool_config("src/config/app.config.ts") and is_tool_config("website/next.config.js")
    # A repository that is only a website still treats it as its code.
    assert Priority(["website/page.tsx"]).weight("website/page.tsx") == 1


def _repo(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_entry_points_and_public_exports_come_from_the_manifest_and_entry_file(tmp_path: Path) -> None:
    texts = {
        "src/index.ts": "export { create, unstable_x } from './core.js';\nexport type { T } from './types';\n",
        "src/core.ts": "export function create() {}\n",
        "src/cli.ts": "export function run() {}\n",
        "scripts/seed/run.ts": "",
    }
    _repo(tmp_path, {**texts, "package.json": json.dumps({
        "bin": {"tool": "./dist/cli.js"}, "scripts": {"seed": "ts-node ./scripts/seed/run.ts"}})})
    assert entry_points(tmp_path, texts)[:2] == ["src/cli.ts", "src/index.ts"]
    assert public_exports(["src/index.ts"], texts) == [("src/core.ts", "create")]
    assert package_scripts(tmp_path) == {"scripts/seed/run.ts": ["seed"]}


def test_the_overview_starts_at_entry_points_not_tool_configuration() -> None:
    pages = wiki.topics(["lint.config.js", "test.config.mjs", "src/main.ts", "src/core.ts", "website/page.tsx"],
                        [("src/main.ts", "src/core.ts")], core=["src/main.ts"])
    assert pages[0].files[0] == "src/main.ts" and not {"lint.config.js", "website/page.tsx"} & set(pages[0].files)
    assert pages[-1].title == "Website"


# --- retrieval, wiki context and recovery -------------------------------------------------------


def _service_repo(root: Path) -> Path:
    handlers = "\n\n".join(
        f"export function format{n}(value) {{\n  // invoice total helper {n}\n" + "  value = value + 1;\n" * 60
        + "  return value;\n}" for n in range(14))
    return _repo(root, {
        "package.json": '{"name": "billing"}',
        "src/service.js": "export function computeInvoiceTotal(invoice) {\n  return invoice.lines.reduce((a, b) => a + b, 0);\n}\n",
        "src/routes.js": "import * as service from './service';\nexport class Routes {\n  @Post('total')\n  make(body) {\n"
                         "    return service.computeInvoiceTotal(body);\n  }\n}\n",
        "src/format.js": handlers,
    })


@pytest.fixture()
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, value in (("LOCALAPPDATA", str(tmp_path / "cache")), ("XDG_CACHE_HOME", str(tmp_path / "cache")),
                        ("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki")), ("IMPORTTRAIL_WIKI", "1"),
                        ("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")):
        monkeypatch.setenv(name, value)
    root = _service_repo(tmp_path / "repo")
    index_codebase_lexical(root)
    return root


QUESTION = "How is the invoice total computed?"


def _preview(root: Path):
    with open_lexical_index(root) as index:
        return qa.preview_codebase_evidence(index, QUESTION, max_context_chars=experimental.MAX_CONTEXT_CHARS)


def test_wiki_summaries_get_room_without_displacing_the_best_excerpts(indexed: Path, monkeypatch) -> None:
    monkeypatch.setattr(wiki, "related", lambda *_: [])
    plain = _preview(indexed)
    summary = "Totals are added up line by line. " * 16
    monkeypatch.setattr(wiki, "related", lambda *_: [{"summary": summary, "citations": []}] * 2)
    with_wiki = _preview(indexed)
    assert len(with_wiki.wiki_context) == 2
    best = [(e["path"], e["start_line"]) for e in plain.evidence[:6]]
    assert best == [(e["path"], e["start_line"]) for e in with_wiki.evidence[:6]]


class _Flaky:
    name, model, is_remote = "gemini", "test", False

    def __init__(self, error: LLMProviderError) -> None:
        self.error, self.calls = error, 0

    def generate(self, messages) -> str:
        self.calls += 1
        if self.calls == 1:
            raise self.error
        first = json.loads(messages[-1].content)["evidence"][0]["id"]
        return json.dumps({"answer": f"The lines are added up [{first}].", "citations": [first]})


BUSY = LLMProviderError("busy", code="provider_unavailable", status_code=503, retry_after=0)


@pytest.mark.parametrize("enabled, error, calls", [
    ("0", BUSY, 1),
    ("1", BUSY, 2),
    ("1", LLMProviderError("slow", code="timeout"), 1),
])
def test_only_an_enabled_503_is_retried_and_each_attempt_is_counted(
        indexed: Path, monkeypatch, enabled: str, error: LLMProviderError, calls: int) -> None:
    monkeypatch.setenv("IMPORTTRAIL_CHAT_503_RETRIES", enabled)
    qa._RETRY_TIMES.clear()
    provider, charged = _Flaky(error), []
    report = answer_codebase_lexical(indexed, QUESTION, provider, before_generate=lambda: charged.append(1))
    assert provider.calls == calls == len(charged)
    assert report.status == ("answered" if calls == 2 else "provider_error")


def test_retries_stop_at_the_hourly_budget(monkeypatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_CHAT_503_RETRIES", "1")
    qa._RETRY_TIMES.clear()
    assert [qa._may_retry(BUSY) for _ in range(7)] == [True] * 5 + [False] * 2


def test_the_route_that_calls_a_chosen_function_comes_with_it(indexed: Path) -> None:
    paths = [e["path"] for e in _preview(indexed).evidence]
    assert "src/routes.js" in paths[:4]


def test_documented_exports_come_before_the_rest(tmp_path: Path, monkeypatch) -> None:
    root = _repo(tmp_path, {
        "README.md": "# Lib\nUse `create` to make one, then `create` again.\n",
        "src/index.ts": "export { audit, create } from './core';\n",
        "src/core.ts": "export function audit() {}\n\nexport function create() {}\n",
    })
    for name, value in (("LOCALAPPDATA", str(root / "cache")), ("XDG_CACHE_HOME", str(root / "cache"))):
        monkeypatch.setenv(name, value)
    index_codebase_lexical(root)
    with open_lexical_index(root) as index, index.snapshot():
        picked = [chunk.name for chunk in core_chunks(root, index.list_chunks()) if chunk.name]
    assert picked == ["create", "audit"]
