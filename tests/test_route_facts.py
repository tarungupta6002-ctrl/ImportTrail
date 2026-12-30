"""Full request addresses: resolution from framework prefixes and completion of model text."""

import json

from importtrail.rag.route_facts import complete_paths, route_facts
from importtrail.rag.wiki_topics import Route


def _route(method: str, url: str, local: str, path: str = "src/a.ts") -> Route:
    return Route(method, url, path, path, local)


ROUTES = [
    _route("POST", "/api/users/login", "/users/login"),
    _route("DELETE", "/api/users/:slug", "/users/:slug"),
    _route("GET", "/api/user", "/user"),
]


def test_completes_each_way_a_local_address_is_written():
    assert complete_paths("Send `POST /users/login`.", ROUTES) == "Send `POST /api/users/login`."
    assert complete_paths("the `users/login` endpoint", ROUTES) == "the `/api/users/login` endpoint"
    assert complete_paths("GET or PUT on '/user'.", ROUTES) == "GET or PUT on '/api/user'."


def test_leaves_files_full_addresses_and_ordinary_words_alone():
    for text in ("/api/users/login is already full", "see [src/users/login.ts:L1-L2] and users/login.ts",
                 "every user can sign in", "the /user folder holds code", "```\nPOST /users/login\n```"):
        assert complete_paths(text, ROUTES) == text


def test_ambiguous_addresses_need_a_method_or_stay_as_written():
    two = [_route("GET", "/v1/items/all", "/items/all"), _route("POST", "/v2/items/all", "/items/all")]
    assert complete_paths("GET /items/all", two) == "GET /v1/items/all"
    assert complete_paths("call /items/all", two) == "call /items/all"
    mounted = [_route("POST", "/api/users/login", "/login")]
    assert complete_paths("`POST /users/login`", mounted) == "`POST /api/users/login`"


def test_facts_cover_only_the_given_files():
    routes = [_route("GET", "/api/a", "/a", "src/a.ts"), _route("GET", "/api/b", "/b", "src/b.ts")]
    assert route_facts(routes, ["src/b.ts"]) == ("GET /api/b (src/b.ts)",)


def test_answer_and_preview_carry_the_full_address(tmp_path, monkeypatch):
    from importtrail.rag.qa import ask_codebase, preview_codebase_evidence
    from importtrail.rag.service import index_codebase_lexical, open_lexical_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.ts").write_text("async function boot(app) { app.setGlobalPrefix('api'); }\n", encoding="utf-8")
    (repo / "login.controller.ts").write_text(
        "@Controller('users')\nexport class LoginController {\n  @Post('login')\n"
        "  login(email, password) { return this.checkPassword(email, password); }\n}\n", encoding="utf-8")
    index_codebase_lexical(repo)

    class Model:
        name, model, is_remote = "gemini", "m", True
        sent = None

        def generate(self, messages):
            self.sent = json.loads(messages[-1].content)
            identifier = self.sent["evidence"][0]["id"]
            return json.dumps({"answer": f"Login is `POST /users/login` [{identifier}].",
                               "citations": [identifier]})

    model, question = Model(), "How does login check the password?"
    with open_lexical_index(repo) as index:
        shown = preview_codebase_evidence(index, question, None, retrieval="lexical_graph")
        report = ask_codebase(index, question, None, model, retrieval="lexical_graph", consent_remote_source=True)
    assert shown.to_dict()["route_facts"] == model.sent["routes"] == ["POST /api/users/login (login.controller.ts)"]
    assert "`POST /api/users/login`" in report.answer
