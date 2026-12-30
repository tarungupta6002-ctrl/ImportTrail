"""Repository wiki with a mocked model: structure, consent, citations, sharing, limits and chat."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as app_module
from importtrail.api import wiki as wiki_api
from importtrail.rag import retrieval, wiki
from importtrail.rag.qa import preview_codebase_evidence
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

SECRET = "sk-" + "a1" * 20


class FakeModel:
    name, model, is_remote = "gemini", "mock-model", True

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.reply: str | None = None

    def generate(self, messages) -> str:
        user = messages[-1].content
        self.calls.append(user)
        if self.reply is not None:
            return self.reply
        data = json.loads(user)
        if "pages" in data:
            return json.dumps({"pages": [{"id": p["id"], "title": "Named " + p["current_title"],
                                          "summary": "What it does."} for p in data["pages"]] + [{"id": "invented"}]})
        first = data["evidence"][0]
        return json.dumps({"summary": f"The register code is in {first['path']} [E1].",
                           "sections": [{"heading": "How it works", "body": f"Read {first['path']} first [E1]."}]})


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_WIKI", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RPM", "100000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_MAX_RPM", "100000")
    monkeypatch.delenv("IMPORTTRAIL_WIKI_DIR", raising=False)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_MODEL", "mock-model")
    monkeypatch.setenv("GEMINI_API_KEY", "server-key-for-tests")
    monkeypatch.delenv("IMPORTTRAIL_HOSTED", raising=False)
    model = FakeModel()
    monkeypatch.setattr(wiki_api, "make_provider", lambda _model: model)
    root = tmp_path / "shop"
    for folder in ("controllers", "models", "routes", "utils", "tests"):
        (root / folder).mkdir(parents=True)
    files = {
        "README.md": "# Shop\n\nSells tea.\n",
        "models/user.js": "exports.saveUser = function saveUser(name) { return name; };\n",
        "controllers/user.js": "const m = require('../models/user');\n"
                               f"const apiKey = '{SECRET}';\n"
                               "exports.register = function register(name) { return m.saveUser(name); };\n",
        "routes/user.js": "const c = require('../controllers/user');\n"
                          "router.post('/register', c.register);\n",
        "utils/money.js": "exports.formatPrice = function formatPrice(value) { return value.toFixed(2); };\n",
        "tests/user.test.js": "test('register', () => {});\n",
    }
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    index_codebase_lexical(root)
    client = TestClient(app_module.app, client=("127.0.0.1", 50000))
    return root, model, client


def _generate(client: TestClient, root: Path, shown: dict, page_id: str, **changes):
    body = {"path": str(root), "page_id": page_id, "consent_digest": shown["consent_digest"],
            "consent_remote_source": True, "consent_share": True, **changes}
    return client.post("/api/wiki/generate", json=body)


def test_structure_and_diagrams_need_no_model(env) -> None:
    root, model, client = env
    shown = client.post("/api/wiki", json={"path": str(root)}).json()
    titles = {(p["section"], p["title"]) for p in shown["pages"]}
    short = {(section, title.split(":")[0]) for section, title in titles}
    assert {("Start here", "Overview of shop"), ("Features", "User API"), ("Code areas", "Utils")} <= short
    feature = next(p for p in shown["pages"] if p["title"].split(":")[0] == "User API")
    assert {f["path"] for f in feature["files"]} == {"models/user.js", "controllers/user.js", "routes/user.js"}
    assert ["controllers/user.js", "models/user.js"] in feature["diagram"]["edges"]
    assert "tests/" not in json.dumps(shown) and model.calls == [] and shown["shared"] is False


def test_file_conventions_are_not_features() -> None:
    files = ["app/api/a/route.js", "app/api/b/route.js"] + [f"components/w{i}/contract.js" for i in range(13)]
    assert not [page for page in wiki.topics(files, []) if page.section == "Features"]


def test_features_come_from_routes_handlers_and_module_folders() -> None:
    sources = {
        "app.js": "const users = require('./controllers/account');\nconst guard = require('./config/passport');\n"
                  "app.get('/login', users.getLogin);\napp.post('/login', guard.check, users.postLogin);\n",
        "article/article.controller.ts": "@Controller('articles')\nclass A { @Get('feed') feed() {} }\n",
        "article/article.service.ts": "export class ArticleService {}\n",
        "article/dto/create.ts": "export class CreateDto {}\n",
    }
    targets = {("app.js", "./controllers/account"): "controllers/account.js",
               ("app.js", "./config/passport"): "config/passport.js"}
    files = [*sources, "controllers/account.js", "config/passport.js"]
    pages = {p.title: p for p in wiki.topics(files, [], wiki.find_routes(sources, targets))
             if p.section == "Features"}
    assert pages["Account"].routes == ("GET /login", "POST /login")
    assert set(pages["Article"].files) == {"article/article.controller.ts", "article/article.service.ts",
                                            "article/dto/create.ts"}
    assert "Passport" not in pages


def test_guidance_reorders_only_and_keeps_the_gate(env, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _model, _client = env
    with open_lexical_index(root) as index:
        plan = wiki.build_plan(index)
        monkeypatch.setattr(wiki, "analyze_repository", lambda _root: pytest.fail("plan was not cached"))
        assert wiki.build_plan(index).pages == plan.pages
        assert "controllers/user.js" in wiki.guide(plan, "How does user register work?")
        verdicts = {}
        monkeypatch.delenv("IMPORTTRAIL_WIKI_GUIDANCE", raising=False)
        with monkeypatch.context() as patch:
            patch.setenv("IMPORTTRAIL_WIKI", "1")
            patch.setattr(wiki, "guide", lambda *_: pytest.fail("guidance ran while its flag was off"))
            preview_codebase_evidence(index, "How does register save the user name?", provider="mock", model="mock-1")
        for flag in ("0", "1"):
            monkeypatch.setenv("IMPORTTRAIL_WIKI", flag)
            monkeypatch.setenv("IMPORTTRAIL_WIKI_GUIDANCE", flag)
            verdicts[flag] = [preview_codebase_evidence(index, q, provider="mock", model="mock-1").status
                              for q in ("How does register save the user name?",
                                        "Which colour theme does the user screen use?")]
    assert verdicts["0"] == verdicts["1"] == ["ready", "insufficient_evidence"]


def test_budget_survives_restart_and_minute_ceiling(env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "disk"))
    monkeypatch.delenv("IMPORTTRAIL_WIKI_MAX_RPM")
    for _ in range(12):
        wiki.consume_budget("v", 10, pace=False)
    assert (tmp_path / "disk" / "wiki.sqlite3").is_file()
    with pytest.raises(wiki.WikiError) as refused:  # a new connection still sees all twelve
        wiki.consume_budget("v", 10, pace=False)
    assert refused.value.status_code == 429 and refused.value.retry_after


def test_only_sentences_their_citations_support_survive() -> None:
    evidence = [{"id": "E1", "path": "article/dto/index.ts", "code": "export { CreateDto } from './create';"},
                {"id": "E2", "path": "article/service.ts",
                 "code": "async create(data) { return this.repository.save(data); }"}]
    reply = {"summary": "This repository manages articles [E2]. The `create` method saves data [E2].", "sections": [
        {"heading": "Saving", "body": "The create method saves to the repository [E1, E2]. "
                                      "It validates the incoming format first [E1]. It calls `publishNow` [E2]. "
                                      "The service stores data with save [E2]. It returns what save gives back. "
                                      "Data is passed to save [E2]. The create export is listed here [E1]."}]}
    page = wiki.validate_page(json.dumps(reply), evidence)
    # A true sentence is narrowed to this page rather than deleted for its opening words.
    assert page["summary"] == "This part manages articles [E2]. The `create` method saves data [E2]."
    assert page["removed"] == 3
    body = page["sections"][0]["body"]
    assert "[E1][E2]" in body and "validates" not in body and "publishNow" not in body and "gives back" not in body
    with pytest.raises(ValueError):  # nothing left once the cited excerpt was never sent
        wiki.validate_page(json.dumps(reply), evidence[:0])


def test_ordinary_wording_is_not_read_as_an_unsupported_behaviour() -> None:
    evidence = [{"id": "E1", "path": "user/dto.ts", "code": "class LoginUserDto { email: string; password: string }"}]
    reply = {"summary": "Uncited.", "sections": [
        {"heading": "a", "body": "A DTO holds the email for logging in [E1]. It defines the format of a password [E1]."},
        {"heading": "b", "body": "The LoginUserDto has an email [E1]."}]}
    page = wiki.validate_page(json.dumps(reply), evidence)
    assert page["removed"] == 1
    assert page["summary"] == "A DTO holds the email for logging in [E1]. The LoginUserDto has an email [E1]."


def test_route_addresses_include_framework_prefixes() -> None:
    sources = {
        "main.ts": "app.setGlobalPrefix('api');\n",
        "tag.controller.ts": "@Controller('tags')\nclass T { @Get() all() {} }\n",
        "server.js": "const v1 = require('./v1');\napp.use('/rest', v1);\n",
        "v1.js": "router.use('/users', require('./users'));\n",
        "users.js": "router.get('/:id', (req, res) => {});\n",
        "next.config.js": "module.exports = { basePath: '/docs' };\n",
        "app/api/ping/route.ts": "export async function GET() {}\n",
    }
    targets = {("server.js", "./v1"): "v1.js", ("v1.js", "./users"): "users.js"}
    labels = {route.label for route in wiki.find_routes(sources, targets)}
    assert labels == {"GET /api/tags", "GET /rest/users/:id", "GET /docs/api/ping"}


def test_filler_verbs_are_ignored_only_by_the_keyword_gate(env) -> None:
    root, _model, _client = env
    question = "How does it know how register saves the name?"
    with open_lexical_index(root) as index:
        relaxed, strict = (retrieval.retrieve(index, question, mode="lexical", filter_stop_words=True,
                                              require_coverage=True, ignore_filler=flag) for flag in (True, False))
    assert "know" not in relaxed.hits[0].match_reasons[-1] and relaxed.hits[0].match_reasons[-1].endswith("concepts")
    assert int(relaxed.hits[0].match_reasons[-1].split("/")[1].split()[0]) == \
        int(strict.hits[0].match_reasons[-1].split("/")[1].split()[0]) - 1


def test_consent_preview_generation_cache_and_refresh(env) -> None:
    root, model, client = env
    shown = client.post("/api/wiki/preview", json={"path": str(root)}).json()
    assert model.calls == [] and SECRET not in json.dumps(shown)
    assert shown["requests"] == len(shown["pages"]) + 1 and shown["max_requests"] > shown["requests"]
    feature = next(p for p in shown["pages"] if p["title"] == "User")
    assert feature["tokens"] <= wiki.MAX_INPUT_TOKENS
    assert _generate(client, root, shown, feature["page_id"], consent_remote_source=False).status_code == 403
    assert _generate(client, root, shown, feature["page_id"], consent_digest="0" * 32).status_code == 409
    for page_id in ["outline", *(p["page_id"] for p in shown["pages"])]:
        assert _generate(client, root, shown, page_id).status_code == 200, page_id
    assert SECRET not in "".join(model.calls)
    calls = len(model.calls)
    assert _generate(client, root, shown, feature["page_id"]).status_code == 200 and len(model.calls) == calls
    read = client.post("/api/wiki", json={"path": str(root)}).json()
    page = next(p for p in read["pages"] if p["id"] == feature["page_id"])
    assert page["title"] == "Named User" and "invented" not in json.dumps(read)
    cite = page["content"]["citations"][0]
    source = (root / cite["path"]).read_text(encoding="utf-8").split("\n")
    assert cite["code"].split("\n")[0].strip() in source[cite["start_line"] - 1]
    # A change in one area leaves the other pages cached and voids the old consent.
    (root / "utils" / "money.js").write_text("exports.formatPrice = (v) => '$' + v;\n", encoding="utf-8")
    index_codebase_lexical(root)
    again = client.post("/api/wiki/preview", json={"path": str(root)}).json()
    assert "User" not in {p["title"] for p in again["pages"]} and "Utils" in {p["title"] for p in again["pages"]}
    assert _generate(client, root, shown, feature["page_id"]).status_code == 409


@pytest.mark.parametrize("reply", [
    "not json",
    json.dumps({"summary": "No citation.", "sections": [{"heading": "h", "body": "b [E1]."}]}),
    json.dumps({"summary": "ok [E1]", "sections": [{"heading": "h", "body": "made up [E99]."}]}),
])
def test_uncited_pages_are_rejected_after_one_retry(env, reply: str) -> None:
    root, model, client = env
    shown = client.post("/api/wiki/preview", json={"path": str(root)}).json()
    model.reply = reply
    assert _generate(client, root, shown, shown["pages"][0]["page_id"]).status_code == 502
    assert len(model.calls) == 2
    assert all(p["content"] is None for p in client.post("/api/wiki", json={"path": str(root)}).json()["pages"])


def test_pacing_and_daily_budget_stop_requests_before_the_model(env, monkeypatch: pytest.MonkeyPatch) -> None:
    root, model, client = env
    shown = client.post("/api/wiki/preview", json={"path": str(root)}).json()
    first, second = (p["page_id"] for p in shown["pages"][:2])
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RPM", "1")
    assert _generate(client, root, shown, first).status_code == 200
    blocked = _generate(client, root, shown, second)
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RPM", "100000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DAILY_REQUESTS", "1")
    assert _generate(client, root, shown, second).status_code == 429 and len(model.calls) == 1


class FakeGitHub:
    def __init__(self) -> None:
        self.visibility = "public"

    def get(self, _path: str, _limit: int = 0) -> dict[str, object]:
        return {"private": self.visibility != "public", "visibility": self.visibility}


def test_public_commit_is_shared_and_purged_once_private(env, tmp_path: Path, monkeypatch) -> None:
    source = env[0]
    github = FakeGitHub()
    roots = []
    for session in ("one", "two"):
        root = tmp_path / session / "source"
        for path in source.rglob("*"):
            if path.is_file():
                target = root / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
        (root.parent / "manifest.json").write_text(
            json.dumps({"owner": "example", "repo": "shop", "commit": "a" * 40}), encoding="utf-8")
        index_codebase_lexical(root)
        roots.append(root)
    model = env[1]
    with open_lexical_index(roots[0]) as index:
        plan = wiki.build_plan(index)
    assert plan.key.shared and wiki.verify_public(github, plan.key)
    consent = wiki.preview(plan, "mock-model")["consent_digest"]
    wiki.generate(plan, "overview", model="mock-model", consent_digest=consent, visitor="v", provider=lambda: model)
    with open_lexical_index(roots[1]) as index:
        other = wiki.build_plan(index)
    assert next(p for p in wiki.read_wiki(other)["pages"] if p["id"] == "overview")["content"]
    github.visibility = "private"
    monkeypatch.setattr(wiki, "_PUBLIC_RECHECK_SECONDS", 0)
    assert not wiki.verify_public(github, other.key)
    assert next(p for p in wiki.read_wiki(other)["pages"] if p["id"] == "overview")["content"] is None


def test_wiki_summaries_reach_chat_only_after_the_gate_passes(env, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _model, client = env
    question = "How does register save the user name?"

    def show(text: str):
        with open_lexical_index(root) as index:
            return preview_codebase_evidence(index, text, provider="mock", model="mock-1")

    before = show(question)
    shown = client.post("/api/wiki/preview", json={"path": str(root)}).json()
    for page in shown["pages"]:
        _generate(client, root, shown, page["page_id"])
    after = show(question)
    assert after.status == "ready" and after.wiki_context and "[E1]" not in after.wiki_context[0]
    assert after.consent_digest != before.consent_digest
    # The wiki says "login"; the code does not, so the wiki text cannot open the gate.
    refused = show("Which colour theme does the login screen animation use?")
    assert refused.status == "insufficient_evidence" and not refused.wiki_context
    monkeypatch.setenv("IMPORTTRAIL_WIKI", "0")
    assert show(question).consent_digest == before.consent_digest
    assert client.post("/api/wiki", json={"path": str(root)}).status_code == 404


def test_pages_cached_under_an_older_resolver_stay_out_of_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path))
    key = wiki.RepositoryKey("local:demo", "c1")
    plan = wiki.Plan(key, (), (), {"a.ts": "h"}, (), tmp_path)
    body = {"summary": "About a.", "sections": [], "files": {"a.ts": "h"}}
    monkeypatch.setattr(wiki, "RESOLVER_VERSION", "older")
    wiki._store(key, "page-a", "digest", "model", body)
    monkeypatch.setattr(wiki, "RESOLVER_VERSION", "newer")

    assert wiki._summaries(plan) == {}
    # An identical payload proves the page is still right: reused without a model call, and nothing is lost.
    assert wiki._cached(key, "page-a", "digest") == body
    assert wiki._summaries(plan) == {"page-a": "About a."}


def test_overview_follows_imports_when_there_are_few_entry_points() -> None:
    files = ["main.ts", "app.module.ts", "user.module.ts", "unused.ts"]
    imports = [("main.ts", "app.module.ts"), ("app.module.ts", "user.module.ts")]

    overview = wiki.topics(files, imports)[0]

    assert overview.files == ("main.ts", "unused.ts", "app.module.ts", "user.module.ts")


def test_display_titles_say_what_the_page_holds(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text('{"name": "demo-shop"}', encoding="utf-8")
    plan = wiki.Plan(wiki.RepositoryKey("local:demo", "c1"), (), (), {}, (), tmp_path)
    overview = wiki.Page("overview", "Overview", "Start here", ())
    feature = wiki.Page("f", "Article", "Features", (), routes=("GET /api/articles",))
    area = wiki.Page("a", "Shared", "Code areas", ("src/shared/base.controller.ts", "src/shared/index.ts"))

    assert wiki.display_title(plan, overview) == "Overview of demo-shop"
    urls = ["/api/articles", "/api/articles/:slug/comments", "/api/articles/:slug/comments/:id"]
    assert wiki.display_title(plan, feature, urls) == "Article API: comments"
    assert wiki.display_title(plan, area) == "Shared: base controller"
