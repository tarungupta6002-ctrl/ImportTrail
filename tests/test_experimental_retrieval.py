"""The experimental retrieval flag widens evidence without changing what may be sent."""

from __future__ import annotations

from pathlib import Path

import pytest

from importtrail.rag.qa import _budgeted_tokens, _estimate_tokens
from importtrail.rag.service import (index_codebase_lexical, open_lexical_index,
                                     preview_codebase_lexical)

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
