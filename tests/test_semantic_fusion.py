"""Opt-in semantic fusion: untrusted browser scores, graded evidence, and consent safety."""

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as api
from importtrail.ml.dashboard import lexical_dashboard_chunks
from importtrail.rag import qa, semantic_fusion as fusion
from importtrail.rag.semantic_fusion import SemanticCandidates, grade, sanitize_scores
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

OPTIONS = {"retrieval": "lexical_graph", "limit": 6, "max_context_chars": 8_000,
           "max_input_tokens": 4_000, "repo_scope": "local:test"}
MODEL = {"provider": "mock", "model": "mock-1"}
DIRECT = "How does throttle reject a visitor over quota?"
PARAPHRASED = "Are visitor calls slowed or delayed?"
UNSUPPORTED = "How does the Kubernetes operator reschedule evicted pods?"
SECRET = "sk-" + "abcdefghijklmnopqrstuvwxyz123456"


class _LLM:
    """Counts provider calls so a blocked request can be proven never to leave the server."""

    name, model, is_remote = "mock", "mock-1", True

    def __init__(self) -> None:
        self.calls: list = []

    def generate(self, messages) -> str:
        self.calls.append(messages)
        return json.dumps({"answer": "Grounded [E1].", "citations": ["E1"]})


def _write_repository(root: Path) -> None:
    (root / "src").mkdir(parents=True)
    files = {
        "limiter.ts": "/** Reject a visitor whose calls exceed the quota. */\n"
                      "export function throttle(key: string) { return hits.get(key)! > quota; }\n",
        "secret.ts": f"export function connect() {{ const apiKey = '{SECRET}'; return open(apiKey); }}\n",
        **{f"unit{n}.ts": f"export function unit{n}() {{ return {n}; }}\n" for n in range(12)},
    }
    for name, text in files.items():
        (root / "src" / name).write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path):
    root = tmp_path / "repo"
    _write_repository(root)
    database = tmp_path / "index.sqlite"
    index_codebase_lexical(root, database_path=database)
    with open_lexical_index(root, database_path=database) as index:
        yield root, index


def _ids(index) -> dict[str, str]:
    return {chunk.name: chunk.id for chunk in index.list_chunks() if chunk.name}


def _scores(index, *pairs, snapshot: str | None = None) -> SemanticCandidates:
    ids = _ids(index)
    return SemanticCandidates(snapshot or qa.compute_snapshot_id(index),
                              tuple((ids.get(name, name), score) for name, score in pairs))


def _preview(index, question, semantic=None, **options):
    return qa.preview_codebase_evidence(index, question, semantic=semantic, **OPTIONS, **MODEL, **options)


def _ask(index, question, llm, shown, semantic=None, **options):
    return qa.ask_codebase(
        index, question, None, llm, semantic=semantic, consent_remote_source=True,
        require_preview_consent=True, expected_snapshot_id=shown.snapshot_id,
        expected_evidence_digest=shown.evidence_digest,
        expected_consent_digest=shown.consent_digest, **OPTIONS, **options)


# --- untrusted input -------------------------------------------------------------------------


def test_scores_are_bounded_finite_unique_and_scoped_to_known_chunks() -> None:
    raw = [("a", 0.5), ("a", 0.9), ("foreign", 0.9), ("b", math.nan), ("b", math.inf),
           ("b", True), ("b", "0.9"), (7, 0.9), "junk", ("b" * 300, 0.9), ("c", 99.0), None]
    kept, rejected = sanitize_scores(raw, {"a", "b", "c"})
    assert kept == [("c", 1.0), ("a", 0.5)]
    assert rejected == len(raw) - 2
    many = [(str(n), 0.1) for n in range(500)]
    assert len(sanitize_scores(many, {i for i, _ in many})[0]) == fusion.MAX_SEMANTIC_CANDIDATES


def test_browser_score_alone_never_raises_confidence() -> None:
    for support in (0.0, 0.1, 0.5, 1.0):
        assert grade(False, 1.0, support) != "strong"
    assert grade(False, 1.0, 0.19) == "none"
    assert grade(True, 1.0, 0.0) == "none"
    assert grade(True, 0.40, 0.30) == "strong"
    assert grade(False, 0.40, 0.30) == "weak"


@pytest.mark.parametrize("retrieval", ["lexical", "lexical_graph"])
def test_forged_perfect_scores_cannot_authorize_generation(repo, retrieval) -> None:
    _root, index = repo
    forged = SemanticCandidates(qa.compute_snapshot_id(index),
                                tuple((chunk.id, 1.0) for chunk in index.list_chunks()))
    options = {**OPTIONS, "retrieval": retrieval}
    shown = qa.preview_codebase_evidence(index, UNSUPPORTED, semantic=forged, **options, **MODEL)
    assert (shown.status, shown.semantic.confidence, shown.evidence) == ("insufficient_evidence", "none", ())
    assert shown.consent_digest is None
    llm, quota = _LLM(), []
    report = qa.ask_codebase(index, UNSUPPORTED, None, llm, semantic=forged, consent_remote_source=True,
                             before_generate=lambda: quota.append(1), **options)
    assert report.status == "insufficient_evidence" and report.abstention_reason == "no_evidence"
    assert (llm.calls, quota) == ([], [])


# --- keyword fallback ------------------------------------------------------------------------


@pytest.mark.parametrize("snapshot,pairs,reason", [
    ("stale-snapshot", (("unit3", 1.0),), "snapshot_mismatch"),
    (None, (("src/other.ts:function:foreign", 1.0),), "no_valid_candidates"),
    (None, (), "no_valid_candidates"),
    (None, (("unit3", math.nan),), "no_valid_candidates"),
])
def test_unusable_scores_give_exactly_the_ordinary_keyword_evidence(repo, snapshot, pairs, reason) -> None:
    _root, index = repo
    for question in (DIRECT, UNSUPPORTED):
        plain = _preview(index, question)
        shown = _preview(index, question, _scores(index, *pairs, snapshot=snapshot))
        assert shown.semantic.to_dict() == {
            "applied": False, "confidence": None, "accepted": 0, "rejected": len(pairs),
            "fallback_reason": reason}
        assert (shown.status, shown.evidence, shown.retrieval, shown.evidence_digest) == (
            plain.status, plain.evidence, plain.retrieval, plain.evidence_digest)


def test_default_mode_payloads_do_not_mention_semantic_evidence(repo) -> None:
    _root, index = repo
    shown = _preview(index, DIRECT)
    assert shown.retrieval == "lexical_graph" and "semantic" not in shown.to_dict()
    report = _ask(index, DIRECT, _LLM(), shown)
    assert report.status == "answered" and "semantic" not in report.to_dict()
    arguments = {"repo_scope": "local:test", "snapshot_id": shown.snapshot_id, "question": DIRECT,
                 "evidence_digest": shown.evidence_digest, "history": (), **MODEL}
    assert shown.consent_digest == qa.compute_consent_digest(**arguments)
    # Pinned: consent digests of the default mode must not change between releases.
    assert qa.compute_consent_digest(
        repo_scope="r", snapshot_id="s", evidence_digest="e", question="q", history=(),
        provider="p", model="m") == "35b30a7d79aa4a9cd0dcd7d622e66812"


# --- strong, weak, none ----------------------------------------------------------------------


def test_strong_evidence_answers_after_consent_with_the_previewed_payload(repo) -> None:
    _root, index = repo
    semantic = _scores(index, ("throttle", 0.7), ("unit1", 0.1))
    shown = _preview(index, DIRECT, semantic)
    assert (shown.status, shown.retrieval, shown.semantic.confidence) == ("ready", "semantic_fusion", "strong")
    llm = _LLM()
    with pytest.raises(PermissionError):
        qa.ask_codebase(index, DIRECT, None, llm, semantic=semantic, **OPTIONS)
    assert llm.calls == []
    report = _ask(index, DIRECT, llm, shown, semantic)
    assert (report.status, report.semantic.confidence, len(llm.calls)) == ("answered", "strong", 1)
    sent = json.loads(llm.calls[0][-1].content)["evidence"]
    assert sent == json.loads(json.dumps(list(shown.evidence)))


def test_weak_evidence_is_previewed_but_never_sent(repo) -> None:
    _root, index = repo
    semantic = _scores(index, ("throttle", 0.7), ("unit1", 0.1))
    assert _preview(index, PARAPHRASED).status == "insufficient_evidence"
    shown = _preview(index, PARAPHRASED, semantic)
    assert (shown.status, shown.semantic.confidence) == ("insufficient_evidence", "weak")
    assert (shown.abstention_reason, shown.consent_digest) == ("weak_evidence", None)
    assert shown.evidence[0]["symbol_name"] == "throttle"
    llm, quota = _LLM(), []
    # A client that invents a consent digest is refused just like one that omits it.
    for digest in (None, "f" * 32):
        report = qa.ask_codebase(
            index, PARAPHRASED, None, llm, semantic=semantic, consent_remote_source=True,
            expected_snapshot_id=shown.snapshot_id, expected_evidence_digest=shown.evidence_digest,
            expected_consent_digest=digest, before_generate=lambda: quota.append(1), **OPTIONS)
        assert (report.status, report.abstention_reason) == ("insufficient_evidence", "weak_evidence")
        assert report.evidence_count == shown.evidence_count and report.citations == ()
    assert (llm.calls, quota) == ([], [])


def test_consent_is_bound_to_confidence_and_mode(repo, monkeypatch) -> None:
    _root, index = repo
    semantic = _scores(index, ("throttle", 0.7), ("unit1", 0.1))
    strong = _preview(index, DIRECT, semantic)
    arguments = {"repo_scope": "local:test", "snapshot_id": strong.snapshot_id, "question": DIRECT,
                 "evidence_digest": strong.evidence_digest, "history": (), **MODEL}
    assert strong.consent_digest != qa.compute_consent_digest(**arguments)
    llm = _LLM()
    # Consent given in semantic mode does not carry over to keyword mode, or to other scores.
    with pytest.raises(qa.ConsentMismatchError):
        _ask(index, DIRECT, llm, strong)
    with pytest.raises(qa.ConsentMismatchError):
        _ask(index, DIRECT, llm, strong,
             _scores(index, ("connect", 0.9), ("unit2", 0.8), ("throttle", 0.5), ("unit4", 0.1)))
    # Evidence that is no longer strong cannot be sent with an earlier consent.
    monkeypatch.setattr(fusion, "grade", lambda *_: "weak")
    monkeypatch.setattr(fusion, "grade_signals", lambda *_: "weak")
    assert _ask(index, DIRECT, llm, strong, semantic).abstention_reason == "weak_evidence"
    assert llm.calls == []


def test_changed_files_and_secrets_stay_out_of_semantic_evidence(repo) -> None:
    root, index = repo
    shown = _preview(index, "How does connect open the api key?", _scores(index, ("connect", 0.8)))
    assert shown.semantic.confidence == "strong"
    assert SECRET not in json.dumps(shown.to_dict())
    semantic = _scores(index, ("throttle", 0.7), ("unit1", 0.1))
    (root / "src" / "limiter.ts").write_text("export const changed = 1;\n", encoding="utf-8")
    changed = _preview(index, DIRECT, semantic)
    assert "src/limiter.ts" not in [item["path"] for item in changed.evidence]
    assert changed.semantic.accepted == 1


def test_semantic_mode_rejects_ambiguous_input(repo) -> None:
    _root, index = repo
    semantic = _scores(index, ("throttle", 0.7))
    with pytest.raises(ValueError, match="not both"):
        _preview(index, DIRECT, semantic, hint_chunk_ids=("x",))
    with pytest.raises(ValueError, match="lexical"):
        qa.preview_codebase_evidence(index, DIRECT, object(), retrieval="hybrid", semantic=semantic)


# --- HTTP ------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("IMPORTTRAIL_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "web"
    _write_repository(root)
    with TestClient(api.app) as http:
        assert http.post("/api/lexical/index", json={"path": str(root)}).status_code == 200
        yield http, root


def _semantic_body(root: Path, *pairs) -> dict:
    page = lexical_dashboard_chunks(root)
    ids = {chunk["name"]: chunk["id"] for chunk in page["chunks"]}
    return {"snapshot_id": page["index_snapshot_id"],
            "candidates": [{"chunk_id": ids[name], "score": score} for name, score in pairs]}


def test_browser_chunk_pages_carry_the_snapshot_that_the_server_checks(client) -> None:
    http, root = client
    # A declaration with a trivial module chunk makes the page smaller than the whole index.
    (root / "src" / "mixed.ts").write_text(
        "import { throttle } from './limiter';\nexport function mixed() { return throttle('a'); }\n",
        encoding="utf-8")
    assert http.post("/api/lexical/index", json={"path": str(root)}).status_code == 200
    with open_lexical_index(root) as index:
        expected = qa.compute_snapshot_id(index)
        assert index.count_chunks() > lexical_dashboard_chunks(root)["total_available"]
    assert lexical_dashboard_chunks(root)["index_snapshot_id"] == expected
    body = {"path": str(root), "question": DIRECT,
            "semantic": _semantic_body(root, ("throttle", 0.7), ("unit1", 0.1))}
    payload = http.post("/api/lexical/chat/preview", json=body).json()
    assert payload["semantic"] == {"applied": True, "confidence": "strong", "accepted": 2,
                                   "rejected": 0, "fallback_reason": None}


@pytest.mark.parametrize("stream", [False, True])
def test_http_weak_evidence_never_reaches_a_provider(client, monkeypatch, stream) -> None:
    http, root = client
    llm = _LLM()
    monkeypatch.setattr(api, "chat_provider", lambda *_args, **_options: llm)
    body = {"path": str(root), "question": PARAPHRASED, "provider": "gemini", "model": "gemini-2.5-flash",
            "semantic": _semantic_body(root, ("throttle", 0.7), ("unit1", 0.1))}
    shown = http.post("/api/lexical/chat/preview", json=body).json()
    assert (shown["status"], shown["semantic"]["confidence"], shown["consent_digest"]) == (
        "insufficient_evidence", "weak", None)
    assert shown["evidence_count"] >= 1
    response = http.post("/api/lexical/chat" + ("/stream" if stream else ""), json={
        **body, "consent_remote_source": True, "expected_snapshot_id": shown["snapshot_id"],
        "expected_evidence_digest": shown["evidence_digest"], "expected_consent_digest": "f" * 32})
    assert response.status_code == 200 and "weak_evidence" in response.text
    assert llm.calls == []


@pytest.mark.parametrize("change", [
    {"candidates": [{"chunk_id": "x", "score": 0.1}] * 61},
    {"candidates": [{"chunk_id": "x", "score": "0.9"}]},
    {"candidates": [{"chunk_id": "x", "score": True}]},
    {"candidates": [{"chunk_id": "x" * 257, "score": 0.9}]},
    {"snapshot_id": ""},
])
def test_http_rejects_malformed_semantic_input(client, change) -> None:
    http, root = client
    body = {"path": str(root), "question": DIRECT, "semantic": {**_semantic_body(root), **change}}
    assert http.post("/api/lexical/chat/preview", json=body).status_code == 422


def test_http_survives_non_finite_scores_and_mixed_input(client) -> None:
    http, root = client
    headers = {"content-type": "application/json"}
    body = {"path": str(root), "question": DIRECT,
            "semantic": _semantic_body(root, ("throttle", math.nan), ("unit1", math.inf))}
    response = http.post("/api/lexical/chat/preview", content=json.dumps(body), headers=headers)
    assert response.json()["semantic"]["fallback_reason"] == "no_valid_candidates"
    body["semantic"]["candidates"] *= 40
    response = http.post("/api/lexical/chat/preview", content=json.dumps(body), headers=headers)
    assert response.status_code == 422
    body["semantic"] = _semantic_body(root, ("throttle", 0.7))
    body["hint_chunk_ids"] = ["x"]
    assert http.post("/api/lexical/chat/preview", json=body).status_code == 422
