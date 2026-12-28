"""Regression tests for confirmed retrieval, ranking, and evidence-packing failure classes.

Every fixture is synthetic: no benchmark repository, question, or symbol is reused here.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Iterator

import pytest

from importtrail.rag.llm import LLMMessage
from importtrail.rag.qa import _fair_shares, ask_codebase, preview_codebase_evidence
from importtrail.rag.retrieval import _TEST_VERB_RE, _is_answerable, _is_non_prod_path, retrieve
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _RecordingLLM:
    name, model, is_remote = "mock", "mock-1", False

    def __init__(self) -> None:
        self.payload: dict[str, Any] = {}

    def generate(self, messages: list[LLMMessage]) -> str:
        self.payload = json.loads(messages[-1].content)
        return json.dumps({"answer": "Grounded [E1].", "citations": ["E1"]})


@contextmanager
def _index(tmp_path: Path, files: dict[str, str]) -> Iterator[Any]:
    repo = tmp_path / "repo"
    for name, text in files.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    database = tmp_path / "index.sqlite"
    index_codebase_lexical(repo, database_path=database)
    with open_lexical_index(repo, database_path=database) as index:
        yield index


def _preview(index: Any, question: str, **limits: Any) -> Any:
    options = {"limit": 6, "max_context_chars": 8_000, "max_input_tokens": 4_000, **limits}
    return preview_codebase_evidence(
        index, question, None, retrieval="lexical_graph", provider="mock", model="mock-1",
        repo_scope="local:evidence", **options)


def _long_function(name: str, noun: str, lines: int, middle: str = "") -> str:
    body = [f"  total += weigh{noun}(items[{i}], {i}); // {noun} step {i}" for i in range(lines)]
    if middle:
        body[lines // 2] = f"  {middle}"
    return f"export function {name}(items) {{\n  let total = 0;\n" + "\n".join(body) + "\n  return total;\n}\n"


WAREHOUSE = {
    "src/parcel.ts": (
        "export function routeParcel(parcel, depots) {\n"
        "  const nearest = depots.find((depot) => depot.zone === parcel.zone);\n"
        "  return nearest ?? depots[0];\n}\n"),
    "src/label.ts": "export function printLabel(text) {\n  return `<<${text}>>`;\n}\n",
    "src/scale.ts": "export function weigh(item) {\n  return item.grams / 1000;\n}\n",
}


# --- Retrieval: abstention is a per-query decision -------------------------------------


def test_natural_question_is_answered_when_no_chunk_matches_a_word_majority(tmp_path: Path) -> None:
    files = {**WAREHOUSE, **{
        f"src/{noun}.ts": f"export function {noun}Report(rows) {{\n  return rows.map((row) => row.{noun});\n}}\n"
        for noun in ("tax", "shift", "fuel", "badge", "audit", "truck", "pallet", "crew")}}
    question = "after goods come in, how is the nearest depot zone picked for a parcel before sending it onward"
    with _index(tmp_path, files) as index:
        preview = _preview(index, question)
    assert preview.status == "ready"
    assert preview.evidence[0]["symbol_name"] == "routeParcel"


@pytest.mark.parametrize("question", [
    "how does Kubernetes schedule pods across cluster nodes",
    "how are OAuth refresh tokens rotated and revoked",
    "where is the neural network trained with gradient descent",
])
def test_unrelated_question_still_abstains(tmp_path: Path, question: str) -> None:
    with _index(tmp_path, WAREHOUSE) as index:
        preview = _preview(index, question)
    assert preview.status == "insufficient_evidence"
    assert preview.evidence_count == 0


def test_common_terms_do_not_make_an_unrelated_question_answerable(tmp_path: Path) -> None:
    files = {f"src/{noun}.ts": f"export function {noun}Invoice(invoice) {{\n  return invoice.{noun};\n}}\n"
             for noun in ("post", "sum", "void", "tag", "sort")}
    with _index(tmp_path, files) as index:
        preview = _preview(index, "How does this export invoice PDF watermark thumbnails over S3?")
    assert preview.status == "insufficient_evidence"


def test_declaration_matching_only_by_file_path_is_not_a_hit(tmp_path: Path) -> None:
    files = {"src/shipment.ts": (
        "export function planShipment(shipment, carrier) {\n  return carrier.quote(shipment);\n}\n"
        "export function noop(value) {\n  return value;\n}\n")}
    with _index(tmp_path, files) as index:
        report = retrieve(index, "how is a shipment planned with a carrier", mode="lexical", provider=None,
                          limit=6, filter_stop_words=True, require_coverage=True)
    names = [hit.chunk.name for hit in report.hits]
    assert names[0] == "planShipment"
    assert "noop" not in names


def test_answerability_needs_informative_coverage() -> None:
    assert not _is_answerable([(1, 0.30, 0.0), (2, 0.20, 0.10)], 0.40)
    assert not _is_answerable([(1, 0.60, 0.0)], 0.60)  # one shared word is not evidence
    assert _is_answerable([(2, 0.50, 0.0)], 0.50)
    assert _is_answerable([(1, 0.10, 0.0)], 0.70)


# --- Ranking ---------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "is_verb"), [
    ("How does the matcher test paths", True),
    ("does isMatch test a value", True),
    ("how does the router test whether a path matches", True),
    ("does the login test cover expired sessions", False),
    ("does this package test suite run in parallel", False),
    ("where are the test files", False),
])
def test_test_as_a_verb_is_not_test_file_intent(question: str, is_verb: bool) -> None:
    assert bool(_TEST_VERB_RE.search(question)) is is_verb


def test_minified_bundles_are_not_production_source() -> None:
    assert _is_non_prod_path("lib/widget.min.js")
    assert not _is_non_prod_path("src/min.ts")
    assert not _is_non_prod_path("src.min.d/widget.ts")


# --- Packing: evidence must survive to the provider payload ------------------------------


def test_fair_shares_redistributes_unused_budget() -> None:
    assert _fair_shares([100, 5_000, 5_000], [1, 1, 1], 2_100) == [100, 1_000, 1_000]
    assert _fair_shares([10, 20], [1, 0.5], 500) == [10, 20]
    assert _fair_shares([], [], 500) == []


def test_long_leading_function_does_not_evict_other_implementations(tmp_path: Path) -> None:
    nouns = ("Pallet", "Crate", "Barrel")
    files = {f"src/{noun.lower()}.ts": _long_function(f"measure{noun}Freight", noun, 160)
             for noun in nouns}
    question = "how do measurePalletFreight, measureCrateFreight and measureBarrelFreight compute totals"
    with _index(tmp_path, files) as index:
        preview = _preview(index, question)
        llm = _RecordingLLM()
        ask_codebase(index, question, None, llm, retrieval="lexical_graph",
                     repo_scope="local:evidence", limit=6, max_context_chars=8_000,
                     max_input_tokens=4_000, expected_snapshot_id=preview.snapshot_id,
                     expected_evidence_digest=preview.evidence_digest,
                     expected_consent_digest=preview.consent_digest)
    sent = llm.payload["evidence"]
    assert {item["path"] for item in sent} == set(files)
    assert all(len(item["code"]) >= 500 for item in sent)
    assert sent == json.loads(json.dumps(list(preview.evidence)))
    assert preview.input_tokens_estimate <= 4_000


def test_windows_of_one_function_become_one_item_that_keeps_the_matched_lines(tmp_path: Path) -> None:
    middle = "if (humidity > dewpoint) { ventilateChamber(humidity, dewpoint); }"
    files = {"src/climate.ts": _long_function("regulateClimate", "Sensor", 400, middle)}
    with _index(tmp_path, files) as index:
        assert sum("#p" in chunk.id for chunk in index.list_chunks()) > 1
        preview = _preview(index, "when does regulateClimate ventilate the chamber for humidity above dewpoint")
    matching = [item for item in preview.evidence if item["symbol_name"] == "regulateClimate"]
    assert len(matching) == 1
    assert "ventilateChamber(humidity, dewpoint)" in matching[0]["code"]
    source = files["src/climate.ts"].splitlines()
    line = next(i for i, text in enumerate(source, 1) if "ventilateChamber" in text)
    assert any(start <= line <= end for start, end in matching[0]["excerpt_ranges"])


def test_copied_implementation_is_sent_once(tmp_path: Path) -> None:
    code = _long_function("sealContainer", "Gasket", 12)
    files = {"src/seal.ts": code, "vendored/seal.ts": code,
             "src/open.ts": "export function openContainer(box) {\n  return box.unseal();\n}\n"}
    with _index(tmp_path, files) as index:
        preview = _preview(index, "how does sealContainer seal a container gasket")
    assert [item["path"] for item in preview.evidence
            if item["symbol_name"] == "sealContainer"] == ["src/seal.ts"]


# --- Freshness: the faster check must stay as strict -------------------------------------


def test_changed_or_deleted_source_never_reaches_evidence(tmp_path: Path) -> None:
    question = "how does routeParcel choose the nearest depot"
    with _index(tmp_path, WAREHOUSE) as index:
        assert _preview(index, question).status == "ready"
        source = tmp_path / "repo" / "src" / "parcel.ts"
        source.write_text(source.read_text(encoding="utf-8") + "// edited\n", encoding="utf-8")
        assert all(item["path"] != "src/parcel.ts" for item in _preview(index, question).evidence)
        source.unlink()
        assert all(item["path"] != "src/parcel.ts" for item in _preview(index, question).evidence)
