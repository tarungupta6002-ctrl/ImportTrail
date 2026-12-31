"""Safety tests for the experiment. Run: python -m pytest evaluation/semantic/test_prototype.py"""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import prototype as P  # noqa: E402

from importtrail.rag import graph_retrieval, qa  # noqa: E402
from importtrail.rag.service import index_codebase_lexical, open_lexical_index  # noqa: E402

OPTIONS = {"limit": 6, "max_context_chars": 8_000, "max_input_tokens": 4_000,
           "repo_scope": "local:test", "provider": "mock", "model": "mock-1"}
ASK = {key: value for key, value in OPTIONS.items() if key not in ("provider", "model")}
PARAPHRASED = "How are visitors slowed down when they send too many calls?"
UNSUPPORTED = "How does the Kubernetes operator reschedule evicted pods?"


class _LLM:
    name, model, is_remote = "mock", "mock-1", False

    def __init__(self) -> None:
        self.calls: list = []

    def generate(self, messages: list) -> str:
        self.calls.append(messages)
        return json.dumps({"answer": "Grounded [E1].", "citations": ["E1"]})


@pytest.fixture
def repo(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    for name, text in {
        "limiter.ts": "/** Reject a visitor whose calls exceed the quota. */\n"
                      "export function throttle(key: string) { return hits.get(key)! > quota; }\n",
        "secret.ts": "export function connect() { const apiKey = '" + "sk-" + "abcdefghijklmnopqrstuvwxyz123456';"
                     " return open(apiKey); }\n",
        **{f"unit{n}.ts": f"export function unit{n}() {{ return {n}; }}\n" for n in range(12)},
    }.items():
        (root / "src" / name).write_text(text, encoding="utf-8")
    database = tmp_path / "index.sqlite"
    index_codebase_lexical(root, database_path=database)
    with open_lexical_index(root, database_path=database) as index:
        yield root, index


def _ids(index) -> dict[str, str]:
    return {chunk.name: chunk.id for chunk in index.list_chunks() if chunk.name}


def test_untrusted_candidates_are_bounded_and_scoped() -> None:
    raw = [("a", 0.5), ("a", 0.9), ("foreign", 0.9), ("b", float("nan")), ("b", float("inf")),
           ("b", True), ("b", "0.9"), (7, 0.9), "junk", ("b" * 300, 0.9), ("c", 99.0), None]
    kept, rejected = P.sanitize_candidates(raw, {"a", "b", "c"}, same_snapshot=True)
    assert kept == [("c", 1.0), ("a", 0.5)]
    assert rejected == len(raw) - 2
    assert P.sanitize_candidates(raw, {"a"}, same_snapshot=False) == ([], len(raw))
    many = [(str(n), 0.1) for n in range(500)]
    assert len(P.sanitize_candidates(many, {i for i, _ in many}, same_snapshot=True)[0]) == P.MAX_CANDIDATES


def test_perfect_client_scores_alone_never_produce_evidence(repo) -> None:
    _root, index = repo
    snapshot = qa.compute_snapshot_id(index)
    forged = [(chunk.id, 1.0) for chunk in index.list_chunks()]
    graded = P.preview(index, UNSUPPORTED, forged, candidate_snapshot=snapshot, **OPTIONS)
    assert graded.level == "none"
    assert graded.preview.evidence_count == 0
    llm = _LLM()
    report, level = P.ask(index, UNSUPPORTED, llm, forged, candidate_snapshot=snapshot,
                          expected=graded, **ASK)
    assert (report.status, level, llm.calls) == ("insufficient_evidence", "none", [])


def test_client_score_can_never_make_evidence_strong() -> None:
    policy = P.Policy()
    for support in (0.0, 0.1, 0.5, 1.0):
        assert P.grade(False, 1.0, support, policy) != "strong"
    assert P.grade(False, 1.0, policy.verify - 0.01, policy) == "none"
    assert P.grade(True, None, 0.0, policy) == "strong"      # keyword fallback is unchanged
    assert P.grade(False, None, 1.0, policy) == "none"


def test_wrong_snapshot_falls_back_to_keywords(repo) -> None:
    _root, index = repo
    ids = _ids(index)
    graded = P.preview(index, "How does throttle work?", [(ids["unit3"], 1.0)],
                       candidate_snapshot="stale", **OPTIONS)
    assert graded.level == "strong"
    assert (graded.assessment.accepted, graded.assessment.rejected) == (0, 1)
    assert graded.preview.evidence[0]["symbol_name"] == "throttle"


def test_changed_file_is_never_returned(repo) -> None:
    root, index = repo
    ids, snapshot = _ids(index), qa.compute_snapshot_id(index)
    (root / "src" / "limiter.ts").write_text("export const changed = 1;\n", encoding="utf-8")
    graded = P.preview(index, PARAPHRASED, [(ids["throttle"], 0.6)],
                       candidate_snapshot=snapshot, **OPTIONS)
    assert "src/limiter.ts" not in [item["path"] for item in graded.preview.evidence]


def test_weak_evidence_states_its_limits_and_is_bound_to_consent(repo, monkeypatch) -> None:
    _root, index = repo
    ids, snapshot = _ids(index), qa.compute_snapshot_id(index)
    candidates = [(ids["throttle"], 0.6), (ids["unit1"], 0.1)]
    # Force the weak grade so this checks behaviour, not a threshold.
    monkeypatch.setattr(P, "grade", lambda *_: "weak")
    graded = P.preview(index, PARAPHRASED, candidates, candidate_snapshot=snapshot, **OPTIONS)
    assert (graded.level, graded.notice) == ("weak", P.WEAK_NOTICE)
    llm = _LLM()
    report, level = P.ask(index, PARAPHRASED, llm, candidates, candidate_snapshot=snapshot,
                          expected=graded, **ASK)
    assert level == "weak" and report.answer.startswith(P.WEAK_ANSWER_PREFIX)
    system, user = llm.calls[0][0].content, llm.calls[0][-1].content
    assert P.WEAK_NOTICE in system and P.WEAK_NOTICE not in user
    assert json.loads(user)["evidence"] == json.loads(json.dumps(list(graded.preview.evidence)))

    # The same evidence shown with another confidence level needs new consent.
    monkeypatch.setattr(P, "grade", lambda *_: "strong")
    stronger = P.preview(index, PARAPHRASED, candidates, candidate_snapshot=snapshot, **OPTIONS)
    assert stronger.preview.evidence_digest == graded.preview.evidence_digest
    assert stronger.consent_digest != graded.consent_digest
    with pytest.raises(qa.ConsentMismatchError):
        P.ask(index, PARAPHRASED, _LLM(), candidates, candidate_snapshot=snapshot,
              expected=graded, **ASK)


def test_reordered_candidates_after_preview_need_new_consent(repo) -> None:
    _root, index = repo
    ids, snapshot = _ids(index), qa.compute_snapshot_id(index)
    question = "How does throttle work?"
    first = P.preview(index, question, [(ids["throttle"], 0.6), (ids["unit1"], 0.1)],
                      candidate_snapshot=snapshot, **OPTIONS)
    with pytest.raises(ValueError):
        P.ask(index, question, _LLM(), [(ids["connect"], 0.9), (ids["unit2"], 0.8), (ids["unit4"], 0.1)],
              candidate_snapshot=snapshot, expected=first, **ASK)


def test_redaction_and_production_functions_are_untouched(repo) -> None:
    _root, index = repo
    before = (qa.retrieve_graph, graph_retrieval.retrieve)
    ids, snapshot = _ids(index), qa.compute_snapshot_id(index)
    graded = P.preview(index, "How does connect open the api key?", [(ids["connect"], 0.7)],
                       candidate_snapshot=snapshot, **OPTIONS)
    assert graded.preview.evidence_count
    assert ("sk-" + "abcdefghijklmnopqrstuvwxyz123456") not in json.dumps(graded.preview.evidence)
    assert (qa.retrieve_graph, graph_retrieval.retrieve) == before


def test_structural_routing() -> None:
    for question in ("Which modules depend on the cache?", "What breaks if I change parse?",
                     "How does a request flow from the router to the database?",
                     "How are plugins wired into the core?"):
        assert P.is_structural(question), question
    for question in ("How is a password hashed?", "Where is the retry delay computed?",
                     "How are errors reported?"):
        assert not P.is_structural(question), question


def test_payload_lines_are_checked_against_source(tmp_path: Path) -> None:
    """Claimed line numbers count only when their text is really in the payload."""
    from run import verified_lines

    (tmp_path / "a.ts").write_text("export function f() {\n  one()\n  two()\n  three()\n};\n", encoding="utf-8")
    item = {"path": "a.ts", "excerpt_ranges": [[1, 2], [4, 5]],
            "code": "function f() {\n  one()\n... (L3-L3 omitted) ...\n  three()\n}"}
    assert verified_lines(tmp_path, item) == ({1, 2, 4, 5}, 0)
    assert verified_lines(tmp_path, {**item, "code": item["code"].replace("one", "other")}) == ({1, 4, 5}, 1)
