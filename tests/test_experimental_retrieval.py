"""Behavior that exists only with the experimental retrieval flag."""

from __future__ import annotations

from pathlib import Path

import pytest

from importtrail.github.snapshots import SnapshotStore
from importtrail.rag import experimental
from importtrail.rag.project_docs import document_chunks, load_documents
from importtrail.rag.qa import _budgeted_tokens
from importtrail.rag.semantic_fusion import grade_signals
from importtrail.rag.service import (index_codebase_lexical, open_lexical_index,
                                     preview_codebase_lexical)
from test_github_snapshots import FixtureClient

FLAG = "IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "routes").mkdir(parents=True)
    (root / "controllers").mkdir()
    (root / "src").mkdir()
    (root / "controllers" / "auth.js").write_text(
        "exports.register = [\n  (req, res) => res.send('registered'),\n];\n", encoding="utf-8")
    (root / "routes" / "auth.js").write_text(
        "const Auth = require('../controllers/auth');\n"
        "router.post('/register', Auth.register);\n", encoding="utf-8")
    (root / "src" / "repo.ts").write_text(
        "export class UserService {\n  save(name: string) { return name; }\n}\n", encoding="utf-8")
    (root / "src" / "user.ts").write_text(
        "import { UserService } from './repo';\n"
        "export class UserController {\n"
        "  constructor(private readonly users: UserService) {}\n"
        "  create(name: string) { return this.users.save(name); }\n}\n", encoding="utf-8")
    for number in range(40):
        (root / "src" / f"invoice{number}.ts").write_text(
            f"export function invoiceTotal{number}(lines: number[]) {{\n"
            + "  // invoice total adds every invoice line amount\n" * 25
            + "  return lines.reduce((sum, line) => sum + line, 0);\n}\n", encoding="utf-8")
    return root


def _edges(root: Path) -> set[tuple[str, str]]:
    with open_lexical_index(root) as index, index.snapshot():
        paths = {chunk.id: chunk.path for chunk in index.list_chunks()}
        return {(paths[row["caller_chunk_id"]], paths[row["callee_chunk_id"]])
                for row in index.list_all_chunk_calls()}


@pytest.mark.parametrize("enabled", [False, True])
def test_route_handler_and_injected_call_edges_need_the_flag(
    repo: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    monkeypatch.setenv(FLAG, "1" if enabled else "0")
    index_codebase_lexical(repo)
    wanted = {("routes/auth.js", "controllers/auth.js"), ("src/user.ts", "src/repo.ts")}
    assert (wanted <= _edges(repo)) is enabled


def test_wider_evidence_stays_inside_the_token_budget_and_keeps_abstention(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_codebase_lexical(repo)
    question = "How is the invoice total added up from each line amount?"
    monkeypatch.setenv(FLAG, "0")
    narrow = preview_codebase_lexical(repo, question)
    monkeypatch.setenv(FLAG, "1")
    wide = preview_codebase_lexical(repo, question, provider="mock", model="mock-1")
    assert wide.status == "ready" and wide.consent_digest
    assert wide.evidence_count > narrow.evidence_count
    assert _budgeted_tokens(wide.input_tokens_estimate) <= 10_000
    unrelated = "How are blood pressure readings plotted for a patient?"
    assert preview_codebase_lexical(repo, unrelated).status == "insufficient_evidence"


# --- project documents -----------------------------------------------------------------------


def _documents_repo(tmp_path: Path) -> Path:
    root = tmp_path / "docs-repo"
    (root / "src").mkdir(parents=True)
    (root / "db" / "migrations").mkdir(parents=True)
    (root / "node_modules" / "x").mkdir(parents=True)
    (root / "src" / "main.ts").write_text(
        "export function calculateFare(distance: number) { return distance * 3; }\n", encoding="utf-8")
    (root / "README.md").write_text(
        "# Taxi\n\nBooks city rides.\n\n## Setup\n\n"
        "Use mongodb://admin:hunter2secret@db.example/app\n\nAPI_KEY=abcd1234efgh5678\n", encoding="utf-8")
    (root / "package.json").write_text('{\n  "name": "taxi",\n  "scripts": {"start": "node ."}\n}\n',
                                       encoding="utf-8")
    (root / "db" / "schema.sql").write_text(
        "CREATE TABLE rides (\n  id INT,\n  fare INT\n);\n"
        "INSERT INTO rides VALUES (1, 'private-row');\n", encoding="utf-8")
    (root / "db" / "migrations" / "001.sql").write_text("CREATE TABLE old_rides (id INT);\n", encoding="utf-8")
    (root / "node_modules" / "x" / "README.md").write_text("# dependency\n", encoding="utf-8")
    (root / ".env").write_text("TOKEN=never-read\n", encoding="utf-8")
    return root


def test_document_sections_are_line_exact_and_leave_out_rows_and_credentials(tmp_path: Path) -> None:
    root = _documents_repo(tmp_path)
    documents = load_documents(root)
    assert [path for path, _ in documents] == ["README.md", "package.json", "db/schema.sql"]
    chunks = document_chunks(documents)
    joined = "\n".join(chunk.text for chunk in chunks)
    for secret in ("hunter2secret", "abcd1234efgh5678", "private-row", "never-read", "old_rides"):
        assert secret not in joined
    table = next(chunk for chunk in chunks if chunk.path == "db/schema.sql")
    assert (table.name, table.start_line, table.end_line) == ("rides", 1, 4)
    setup = next(chunk for chunk in chunks if chunk.name == "Setup")
    assert (setup.start_line, setup.text.split("\n")[0]) == (5, "## Setup")


def test_project_question_is_answered_from_documents_only_with_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = _documents_repo(tmp_path)
    index_codebase_lexical(root)
    question = "What does this project do?"
    monkeypatch.setenv(FLAG, "0")
    assert preview_codebase_lexical(root, question).status == "insufficient_evidence"
    monkeypatch.setenv(FLAG, "1")
    shown = preview_codebase_lexical(root, question, provider="mock", model="mock-1")
    assert shown.status == "ready" and shown.consent_digest
    assert [item["path"] for item in shown.evidence][:1] == ["README.md"]
    assert "hunter2secret" not in str(shown.to_dict())
    # The README may not make a specific question look answerable.
    assert preview_codebase_lexical(
        root, "What does this project do to encrypt medical records?").status == "insufficient_evidence"
    # Editing a document after the preview invalidates the consent that covered it.
    (root / "README.md").write_text("# Changed\n", encoding="utf-8")
    assert preview_codebase_lexical(root, question, provider="mock", model="mock-1").consent_digest \
        != shown.consent_digest


@pytest.mark.parametrize(("question", "expected"), [
    ("Give me an overview of the architecture", True),
    ("What does this project do?", True),
    ("Explain the folder structure", True),
    ("What is the purpose of the login limiter?", False),
    ("How is the book list split into pages?", False),
])
def test_only_questions_about_the_whole_project_count_as_project_questions(
    question: str, expected: bool,
) -> None:
    assert experimental.is_project_question(question) is expected


# --- multi-hop search ------------------------------------------------------------------------


def test_second_hop_code_is_found_and_junk_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv(FLAG, "1")
    root = tmp_path / "hops"
    root.mkdir()
    (root / "checkout.ts").write_text(
        "import { settle } from './settle';\n"
        "export function checkoutBasket(basket: string) { return settle(basket); }\n", encoding="utf-8")
    (root / "settle.ts").write_text(
        "import { ledgerWrite } from './ledger';\n"
        "export function settle(basket: string) { return ledgerWrite(basket); }\n", encoding="utf-8")
    (root / "ledger.ts").write_text(
        "export function ledgerWrite(basket: string) { return basket.trim(); }\n", encoding="utf-8")
    (root / "generated.ts").write_text(
        "// @generated DO NOT EDIT\nexport function checkoutBasketStub(basket: string) { return basket; }\n",
        encoding="utf-8")
    index_codebase_lexical(root)

    def found() -> list[str]:
        with open_lexical_index(root) as index:
            return [chunk.path for chunk in experimental.search(
                index, "checkout basket", None, snapshot_id="", established=[])]

    paths = found()
    assert paths[0] == "checkout.ts"
    assert {"settle.ts", "ledger.ts"} <= set(paths) and "generated.ts" not in paths


# --- multi-signal grade ----------------------------------------------------------------------


def test_browser_scores_alone_never_authorize_an_answer() -> None:
    assert grade_signals(False, 1.0, 0.1, 0.0) == "none"      # nothing on the server supports it
    assert grade_signals(False, 1.0, 0.9, 0.8) != "strong"    # mostly unknown vocabulary
    assert grade_signals(True, 0.0, 0.9, 0.0) == "none"       # keywords and meaning disagree
    assert grade_signals(True, 0.4, 0.5, 0.0) == "strong"
    assert grade_signals(False, 0.4, 0.5, 0.2) == "strong"
    assert grade_signals(True, 0.25, 0.5, 0.0) == "weak"


# --- hosted import ---------------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [False, True])
def test_hosted_import_fetches_documents_only_with_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    monkeypatch.setenv(FLAG, "1" if enabled else "0")
    client = FixtureClient({
        "src/main.ts": b"export const answer = 42;\n", "README.md": b"# Demo\n",
        "package.json": b'{"name": "demo"}\n', "prisma/schema.prisma": b"model User {\n  id Int\n}\n",
        "config.json": b'{"password": "x"}\n', ".env": b"SECRET=1\n", "notes.md": b"private\n",
        "packages/big/README.md": b"x" * 200_001,
    })
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    snapshot = store.import_repository("https://github.com/example/demo", None, "a" * 64)
    assert (snapshot.file_count, snapshot.partial) == (1, False)
    text = {path.relative_to(snapshot.root).as_posix(): path.read_bytes()
            for path in snapshot.root.rglob("*") if path.is_file()}
    assert text["config.json"] == b""  # asset names are known, their content is not fetched
    assert (text["package.json"] != b"") is enabled
    assert ("README.md" in text) is enabled and ("prisma/schema.prisma" in text) is enabled
    assert not {".env", "notes.md", "packages/big/README.md"} & set(text)
    monkeypatch.setenv(FLAG, "0" if enabled else "1")
    other = store.import_repository("https://github.com/example/demo", None, "a" * 64)
    assert other.token != snapshot.token
