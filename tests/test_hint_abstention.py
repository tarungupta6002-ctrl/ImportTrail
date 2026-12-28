"""Client chunk-ID hints must never turn an unanswerable question into evidence."""

import json
from pathlib import Path

import pytest

from importtrail.rag.qa import (
    _retrieval_query_for_graph,
    ask_codebase,
    preview_codebase_evidence,
)
from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.service import (
    index_codebase_lexical,
    open_lexical_index,
    search_codebase_lexical,
)

# Shares the single word "orders" with the repository and nothing else.
UNSUPPORTED = "How does the Kubernetes operator reschedule evicted pods for shipping orders?"
SUPPORTED = "How is the discount for orders calculated?"


class _LLM:
    name, model, is_remote = "mock", "mock-1", False

    def __init__(self) -> None:
        self.calls: list[object] = []

    def generate(self, messages: list[object]) -> str:
        self.calls.append(messages)
        return json.dumps({"answer": "Grounded [E1].", "citations": ["E1"]})


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    sources = {
        "orders.ts": "export function listOrders(store: Store) { return store.orders.slice(); }\n",
        "discount.ts": "export function calculateDiscount(orders: Order[]) "
                       "{ return orders.length > 5 ? 0.1 : 0; }\n",
        "theme.ts": "export function toggleTheme(mode: string) { return mode === 'dark'; }\n",
        "clock.ts": "export function currentTime() { return Date.now(); }\n",
    }
    for name, text in sources.items():
        (root / "src" / name).write_text(text, encoding="utf-8")
    database = tmp_path / "index.sqlite"
    index_codebase_lexical(root, database_path=database)
    return root, database


def test_hints_sharing_a_query_word_do_not_override_abstention(repo: tuple[Path, Path]) -> None:
    root, database = repo
    with open_lexical_index(root, database_path=database) as index:
        every_id = tuple(chunk.id for chunk in index.list_chunks())
        assert any("orders" in chunk.text for chunk in index.list_chunks())
        for hints in ((), every_id, tuple(reversed(every_id)), (*every_id, "missing:0-1:function")):
            preview = preview_codebase_evidence(
                index, UNSUPPORTED, None, retrieval="lexical_graph",
                hint_chunk_ids=hints, repo_scope="local:test")
            assert preview.status == "insufficient_evidence"
            assert preview.evidence_count == 0
            assert preview.hints_accepted == 0
            assert preview.hints_rejected == len(hints)
            assert preview.retrieval == "lexical_graph"


def test_unanswerable_question_with_hints_never_reaches_the_model(repo: tuple[Path, Path]) -> None:
    root, database = repo
    with open_lexical_index(root, database_path=database) as index:
        llm = _LLM()
        report = ask_codebase(
            index, UNSUPPORTED, None, llm, retrieval="lexical_graph", repo_scope="local:test",
            hint_chunk_ids=tuple(chunk.id for chunk in index.list_chunks()))
    assert report.status == "insufficient_evidence"
    assert llm.calls == []


def test_graph_search_applies_the_same_gate_with_and_without_hints(repo: tuple[Path, Path]) -> None:
    root, database = repo
    with open_lexical_index(root, database_path=database) as index:
        every_id = tuple(chunk.id for chunk in index.list_chunks())
        bare = retrieve_graph(index, UNSUPPORTED, require_coverage=True)
        hinted = retrieve_graph(index, UNSUPPORTED, seed_chunk_ids=every_id, require_coverage=True)
    assert bare.hits == hinted.hits == ()
    assert hinted.hints_rejected == len(every_id)
    assert not search_codebase_lexical(
        root, UNSUPPORTED, graph=True, database_path=database, hint_chunk_ids=every_id).hits


def test_relevant_hints_still_refine_an_answerable_question(repo: tuple[Path, Path]) -> None:
    root, database = repo
    with open_lexical_index(root, database_path=database) as index:
        ids = {chunk.name: chunk.id for chunk in index.list_chunks()}
        preview = preview_codebase_evidence(
            index, SUPPORTED, None, retrieval="lexical_graph", repo_scope="local:test",
            hint_chunk_ids=(ids["calculateDiscount"], ids["toggleTheme"]))
    assert preview.status == "ready"
    assert preview.hints_accepted == 1
    assert preview.hints_rejected == 1
    assert preview.evidence[0]["symbol_name"] == "calculateDiscount"


def test_leading_request_verb_is_not_a_search_concept(repo: tuple[Path, Path]) -> None:
    root, database = repo
    assert _retrieval_query_for_graph("Explain discounts") == "discounts"
    assert _retrieval_query_for_graph("please summarize the discount rules") == "the discount rules"
    # Only a leading request is stripped; the same word may name real code.
    assert _retrieval_query_for_graph("explain") == "explain"
    assert _retrieval_query_for_graph("How does query explain work?") == "How does query explain work"
    with open_lexical_index(root, database_path=database) as index:
        preview = preview_codebase_evidence(
            index, "Explain discounts", None, retrieval="lexical_graph", repo_scope="local:test")
    assert preview.status == "ready"
    assert preview.evidence[0]["symbol_name"] == "calculateDiscount"
