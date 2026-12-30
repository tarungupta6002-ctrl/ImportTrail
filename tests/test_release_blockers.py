"""Regression tests for the five release blockers of the second live verification.

The code here is invented: each test states a general rule, not a fact about a verified repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.rag import qa, wiki, wiki_verify
from importtrail.rag.priority import core_chunks, entry_points
from importtrail.rag.service import index_codebase_lexical, open_lexical_index, preview_codebase_lexical
from importtrail.rag.wiki_topics import called_routes, find_features, find_routes

ROUTES = ("POST /api/orders/:id/ship", "PATCH /api/orders/:id", "GET /api/orders")


def _prune(text: str, code: str, path: str = "src/orders.ts", **context) -> tuple[str, list[str]]:
    removed: list[dict[str, str]] = []
    kept = wiki_verify.prune(text, {"E1": {"path": path, "code": code}}, removed, **context)
    return kept, [item["reason"] for item in removed]


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "1")

    def build(files: dict[str, str]) -> Path:
        root = tmp_path / "repo"
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8")
        index_codebase_lexical(root)
        return root
    return build


def _evidence(root: Path, question: str):
    return preview_codebase_lexical(root, question, max_context_chars=32_000, max_input_tokens=10_000)


# --- 1. false statements ------------------------------------------------------------------------


@pytest.mark.parametrize("sentence, wrong", [
    ("Send PATCH /orders/:id/ship to ship it.", True),
    ("Send POST `/api/orders/{id}/ship` to ship it.", False),
    ("PATCH /api/orders/:id changes it.", False),
    ("DELETE /api/orders removes everything.", True),
    ("POST /elsewhere is not one of ours.", False),
])
def test_a_request_method_must_match_the_known_route(sentence: str, wrong: bool) -> None:
    assert bool(wiki_verify.wrong_method(sentence, ROUTES)) is wrong


def test_a_method_is_judged_by_all_routes_not_only_those_listed_on_the_page() -> None:
    text, code = "PATCH /api/orders/:id changes an order [E1].", "handler.PATCH('/api/orders/:id', order)"
    assert _prune(text, code, facts=("DELETE /api/orders/:id",))[1]
    assert not _prune(text, code, facts=("DELETE /api/orders/:id",), routes=ROUTES)[1]


def test_a_statement_the_cited_text_denies_is_removed() -> None:
    code = "/** Limit in milliseconds. After it, the job keeps running unless it handles the signal. */"
    assert _prune("A limit will stop the job [E1].", code)[1] == ["says the opposite of the cited text"]
    assert _prune("After the limit the job keeps running [E1].", code)[1] == []
    assert _prune("A limit will stop the job [E1].", "function limit(job) { job.stop(); }")[1] == []


def test_a_claim_about_every_request_is_marked_once_unless_shown() -> None:
    text = "The hook runs on every request [E1]. The hook covers all routes [E1]."
    kept, removed = _prune(text, "scope.addHook('onRequest', checkHook)")
    assert not removed and kept.count(wiki_verify.EVERYWHERE_NOTE) == 1
    assert wiki_verify.EVERYWHERE_NOTE not in _prune(text, "app.use(hook) // every request")[0]


# --- 3. true statements -------------------------------------------------------------------------


@pytest.mark.parametrize("sentence, code", [
    ("When a user logs in, their id is added to the token [E1].", "if (user) { token.id = user.id; }"),
    ("It has zero dependencies and no build step [E1].", "Zero dependencies, zero build."),
    ("It checks that the email is not already used [E1].", "if (await findByEmail(email)) return 'taken';"),
])
def test_true_sentences_are_kept(sentence: str, code: str) -> None:
    assert _prune(sentence, code)[1] == []


def test_a_check_in_the_code_does_not_excuse_an_unrelated_absence() -> None:
    assert _prune("It ensures passwords are never logged [E1].", "if (ready) { start(password); }")[0] == ""
    assert _prune("It checks that no orders are lost [E1].", "if (ready) { start(password); }")[0] == ""


def test_opening_words_are_narrowed_and_pronouns_keep_a_subject() -> None:
    code = "export function ship(order) { return order; }"
    kept, removed = _prune("This repository provides ways to ship an order [E1].", code)
    assert kept.startswith("This part provides") and not removed
    kept, removed = _prune("Orders are encrypted [E1]. It ships an order [E1].", code)
    assert kept == "This part ships an order [E1]." and len(removed) == 1
    kept, removed = _prune("Orders are encrypted [E1]. They are shipped with an order [E1].", code)
    assert kept == "" and len(removed) == 2
    assert _prune("This repository only ships an order [E1].", code)[0] == ""


def test_a_numbered_chat_answer_counts_on_after_a_removal() -> None:
    code = {"E1": "src/a.ts\nexport function batch(fn) { fn(); }"}
    raw = json.dumps({"answer": "1. `batch` runs fn [E1].\n2. The batch is atomic [E1].\n3. Then batch ends [E1].",
                      "citations": ["E1"]})
    answer, removed = qa._drop_overreach(raw, code)
    assert removed == 1
    assert json.loads(answer)["answer"] == "1. `batch` runs fn [E1].\n2. Then batch ends [E1]."


# --- 2. execution paths -------------------------------------------------------------------------


def test_client_code_leads_to_the_handler_of_the_address_it_calls() -> None:
    sources = {"app/api/orders/route.ts": "export async function GET() {}\nexport async function POST() {}",
               "app/api/orders/[id]/route.ts": "export async function DELETE() {}"}
    routes = find_routes(sources, {})
    assert [r.label for r in called_routes("fetch(`${base}/api/orders`, { method: 'POST' })", routes)] == ["POST /api/orders"]
    assert [r.label for r in called_routes("fetch(`/api/orders/${id}`)", routes)] == ["DELETE /api/orders/[id]"]
    assert called_routes("fetch('/api/other'); go('/')", routes) == []


def test_the_answer_path_includes_the_handler_and_private_helpers(make) -> None:
    filler = "".join(f"export function unrelated{i}() {{ return {i}; }}\n" for i in range(12))
    root = make({
        "package.json": "{}",
        "hooks/use-order.ts": "export function submitOrder(order) {\n"
                              "  return fetch('/api/orders', { method: 'POST', body: order });\n}\n",
        "app/api/orders/route.ts": "export async function POST(request) {\n  const body = await request.json();\n"
                                   "  return persist(body);\n}\n",
        "src/courier.ts": "export class Courier {\n  dispatchParcel(parcel) {\n    return this.#wait(parcel);\n  }\n\n"
                          "  #wait(parcel) {\n    return setTimeout(() => parcel.go(), 10);\n  }\n}\n",
        "src/filler.ts": filler,
    })
    assert "app/api/orders/route.ts" in [e["path"] for e in _evidence(root, "What happens when I submit an order?").evidence]
    assert "#wait" in [e["symbol_name"] for e in _evidence(root, "How does the courier dispatch a parcel?").evidence]


def test_a_first_page_question_includes_the_page_and_the_middleware(make) -> None:
    root = make({
        "package.json": "{}", "README.md": "# Shop\nSells things.\n",
        "app/(shop)/page.tsx": "export default function Page() { return null; }\n",
        "middleware.ts": "import { NextResponse } from 'next/server';\n"
                         "export function middleware(request) { return NextResponse.redirect('/welcome'); }\n",
    })
    paths = [e["path"] for e in _evidence(root, "What does this app do and which page does a visitor see first?").evidence]
    assert {"app/(shop)/page.tsx", "middleware.ts"} <= set(paths)


def test_a_library_starts_at_its_source_and_the_methods_its_readme_calls(make) -> None:
    root = make({
        "package.json": json.dumps({"exports": {".": "./dist/index.js"}}),
        "README.md": "# Box\n```js\nbox.put(1);\nbox.put(2);\n```\n",
        "source/index.ts": "export default class Box {\n  audit() { return 1; }\n\n  put(value) { return value; }\n}\n",
    })
    assert entry_points(root, ["source/index.ts"]) == ["source/index.ts"]
    with open_lexical_index(root) as index, index.snapshot():
        names = [chunk.name for chunk in core_chunks(root, index.list_chunks())]
    assert "put" in names and "audit" not in names


# --- 4. the evidence gate -----------------------------------------------------------------------


SECRETS = {
    "package.json": "{}",
    "src/password-manager.ts": "export function scramble(password) { return derive(password); }\n",
    "src/colors.ts": "export function palette() { return ['red']; }\n",
    "src/clock.ts": "export function tick() { return Date.now(); }\n",
}


@pytest.mark.parametrize("question", ["How are passwords stored safely?", "How are passwords stored?",
                                      "Where is the password saved?"])
def test_plain_wording_finds_code_that_uses_other_verbs(make, question: str) -> None:
    preview = _evidence(make(SECRETS), question)
    assert preview.status == "ready" and "src/password-manager.ts" in [e["path"] for e in preview.evidence]


@pytest.mark.parametrize("question", ["How are invoices stored safely?", "Where are uploaded videos saved?",
                                      "How are payments processed securely?", "How is it kept safely?"])
def test_the_same_wording_does_not_admit_absent_subjects(make, question: str) -> None:
    assert _evidence(make(SECRETS), question).status == "insufficient_evidence"


# --- 5. wiki topics -----------------------------------------------------------------------------


OPTIONS = "{ schema: { body: OrderSchema, note: '" + "x" * 600 + "' } }"
ORDER_ROUTES = "import { OrderSchema } from '../../schemas/shapes';\nexport default async function plugin(fastify) {\n" + "".join(
    f"  fastify.{method}('{url}', {OPTIONS}, async function (request) {{\n    return {name}(request);\n  }});\n"
    for method, url, name in (("get", "/", "listAll"), ("get", "/:id", "readOne"), ("post", "/:id/ship", "shipOne"),
                              ("delete", "/:id", "dropOne"))) + "}\n"


def test_a_topic_is_named_by_its_route_file_and_keeps_every_route() -> None:
    sources = {"src/routes/orders/index.ts": ORDER_ROUTES, "src/schemas/shapes.ts": "export const OrderSchema = {};"}
    routes = find_routes(sources, {("src/routes/orders/index.ts", "../../schemas/shapes"): "src/schemas/shapes.ts"})
    assert {r.handler for r in routes} == {"src/routes/orders/index.ts"}
    features = find_features(sources, [], routes, {})
    assert [f.term for f in features if f.routes] == ["order"] and len(features[0].routes) == 4


def test_a_route_page_shows_each_declaration_with_its_body(make) -> None:
    root = make({"package.json": "{}", "src/routes/orders/index.ts": ORDER_ROUTES,
                 "src/schemas/shapes.ts": "export const OrderSchema = {};\n",
                 "bench.ts": "export function bench() {}\n", "test-d/index.test-d.ts": "export function typed() {}\n"})
    with open_lexical_index(root) as index:
        plan = wiki.build_plan(index)
    files = {path for page in plan.pages for path in page.files}
    assert not files & {"bench.ts", "test-d/index.test-d.ts"}
    page = next(p for p in plan.pages if p.title == "Order")
    evidence = wiki.page_payload(plan, page).evidence
    source = (root / "src/routes/orders/index.ts").read_text(encoding="utf-8").split("\n")
    for url, name in (("/:id/ship", "shipOne"), ("/:id", "dropOne")):
        assert any(f"'{url}'" in e["code"] and name in e["code"] for e in evidence)
    first = next(e for e in evidence if e["path"].endswith("orders/index.ts"))
    assert first["code"].split("\n")[0].strip() == source[first["start_line"] - 1].strip()  # lines stay exact
