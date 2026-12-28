"""Offline regression tests for Milestone 3.4a: metadata-only SSE streaming & provider hooks."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as api_app
from importtrail.rag.indexing import index_repository_lexical
from importtrail.rag.llm import (
    GeminiProvider,
    LLMMessage,
    LLMProviderError,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from importtrail.rag.service import answer_codebase_lexical, preview_codebase_lexical


class _MockStreamTransport:
    def __init__(self, lines: list[str], *, on_line: Any = None) -> None:
        self.lines = lines
        self.on_line = on_line
        self.calls: list[dict[str, Any]] = []
        self.lines_yielded = 0

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        raise AssertionError("Should use stream_lines when available")

    def stream_lines(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        *,
        max_bytes: int = 262_144,
        is_cancelled: Any = None,
    ):
        self.calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        for line in self.lines:
            if is_cancelled is not None and is_cancelled():
                return
            self.lines_yielded += 1
            if self.on_line is not None:
                self.on_line(self.lines_yielded)
            yield line


class _MockNoStreamTransport:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls = 0

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.calls += 1
        return self.response


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _make_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "math.ts").write_text(
        "export function calculateDiscount(price: number, pct: number) {\n"
        "  return price * (1 - pct / 100);\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "cart.ts").write_text(
        "import { calculateDiscount } from './math';\n"
        "export function checkoutTotal(price: number) {\n"
        "  return calculateDiscount(price, 10);\n"
        "}\n",
        encoding="utf-8",
    )


def test_gemini_stream_generate_buffers_sse_and_reports_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-ascii-only")
    sse = [
        'data: {"candidates":[{"content":{"parts":[{"text":"{\\"answer\\":\\""}]}}]}\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"Uses calculateDiscount [E1].\\","}]}}]}\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"\\"citations\\":[\\"E1\\"]}"}]}}]}\n',
        "\n",
    ]
    transport = _MockStreamTransport(sse)
    provider = GeminiProvider("gemini-3.1-flash-lite", transport=transport)
    counts: list[int] = []
    out = provider.stream_generate((LLMMessage("user", "hi"),), on_progress=counts.append, max_chars=4096)
    assert json.loads(out) == {"answer": "Uses calculateDiscount [E1].", "citations": ["E1"]}
    assert counts == sorted(counts) and len(counts) == 3 and counts[-1] == len(out)
    assert len(transport.calls) == 1
    assert ":streamGenerateContent?alt=sse" in transport.calls[0]["url"]


def test_openai_compatible_and_ollama_stream_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    oa_lines = [
        'data: {"choices":[{"delta":{"content":"{\\"answer\\":\\"ok [E1]\\","}}]}\n',
        'data: {"choices":[{"delta":{"content":"\\"citations\\":[\\"E1\\"]}"}}]}\n',
        "data: [DONE]\n",
    ]
    oa_t = _MockStreamTransport(oa_lines)
    oa = OpenAICompatibleProvider("groq", "openai/gpt-oss-20b", transport=oa_t)
    oa_prog: list[int] = []
    assert json.loads(oa.stream_generate((LLMMessage("user", "hi"),), on_progress=oa_prog.append))["answer"] == "ok [E1]"
    assert oa_t.calls[0]["payload"]["stream"] is True
    assert len(oa_prog) == 2

    ol_lines = [
        json.dumps({"message": {"content": '{"answer":"local [E1]",'}, "done": False}) + "\n",
        json.dumps({"message": {"content": '"citations":["E1"]}'}, "done": True}) + "\n",
    ]
    ol_t = _MockStreamTransport(ol_lines)
    ol = OllamaProvider("llama3", transport=ol_t)
    ol_prog: list[int] = []
    assert json.loads(ol.stream_generate((LLMMessage("user", "hi"),), on_progress=ol_prog.append))["answer"] == "local [E1]"
    assert ol_t.calls[0]["payload"]["stream"] is True
    assert len(ol_prog) == 2


def test_stream_generate_enforces_max_chars_cap_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-ascii-only")
    huge = ['data: {"candidates":[{"content":{"parts":[{"text":"' + ("x" * 200) + '"}]}}]}\n'] * 10
    provider = GeminiProvider("gemini-3.1-flash-lite", transport=_MockStreamTransport(huge))
    with pytest.raises(LLMProviderError) as exc:
        provider.stream_generate((LLMMessage("user", "hi"),), max_chars=500)
    assert exc.value.code == "invalid_response"

    cancel = threading.Event()
    def _cancel_after_one(count: int) -> None:
        if count >= 1:
            cancel.set()

    t_cancel = _MockStreamTransport(huge, on_line=_cancel_after_one)
    provider_c = GeminiProvider("gemini-3.1-flash-lite", transport=t_cancel)
    out = provider_c.stream_generate((LLMMessage("user", "hi"),), is_cancelled=cancel.is_set, max_chars=4096)
    assert t_cancel.lines_yielded == 1
    assert len(out) == 200


def test_stream_generate_falls_back_when_transport_lacks_stream_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-ascii-only")
    t = _MockNoStreamTransport({"candidates": [{"content": {"parts": [{"text": '{"answer":"ok [E1]","citations":["E1"]}'}]}}]})
    provider = GeminiProvider("gemini-3.1-flash-lite", transport=t)
    prog: list[int] = []
    out = provider.stream_generate((LLMMessage("user", "hi"),), on_progress=prog.append)
    assert json.loads(out)["citations"] == ["E1"]
    assert t.calls == 1 and prog == [len(out)]


def test_cancel_before_dispatch_skips_quota_and_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    _make_repo(repo)
    index_repository_lexical(repo)
    charged: list[int] = []
    called: list[int] = []

    class _LLM:
        name = "gemini"
        model = "gemini-3.1-flash-lite"
        is_remote = True
        def generate(self, messages):
            called.append(1)
            return '{"answer":"x [E1]","citations":["E1"]}'

    rep = answer_codebase_lexical(
        repo, "How does checkoutTotal call calculateDiscount?", _LLM(),
        consent_remote_source=True,
        before_generate=lambda: charged.append(1),
        is_cancelled=lambda: True,
        use_streaming=True,
    )
    assert rep.status == "provider_error" and rep.error_code == "cancelled"
    assert charged == [] and called == []


def test_sse_stream_endpoint_emits_metadata_only_progress_and_atomic_validated_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-ascii-only")
    repo = tmp_path / "repo"
    _make_repo(repo)
    index_repository_lexical(repo)

    secret_prose = "UNIQUE_STREAM_PROSE_NEVER_LEAK_MID_STREAM"
    sse_lines = [
        "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": f'{{"answer":"{secret_prose} [E1].",'}]}}]}) + "\n",
        "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": '"citations":["E1"]}'}]}}]}) + "\n",
    ]
    transport = _MockStreamTransport(sse_lines)
    mock_provider = GeminiProvider("gemini-3.1-flash-lite", transport=transport)
    monkeypatch.setattr(api_app, "chat_provider", lambda *a, **kw: mock_provider)

    prev = preview_codebase_lexical(
        repo, "How does checkoutTotal call calculateDiscount?",
        provider="gemini", model="gemini-3.1-flash-lite",
    )
    client = TestClient(api_app.app)

    # 1. Missing consent flag -> real HTTP 403 before stream opens.
    r403 = client.post("/api/lexical/chat/stream", json={
        "path": str(repo),
        "question": "How does checkoutTotal call calculateDiscount?",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "consent_remote_source": False,
    })
    assert r403.status_code == 403
    assert len(transport.calls) == 0

    # 2. Tampered digest -> error event with status 409, zero provider calls.
    r409 = client.post("/api/lexical/chat/stream", json={
        "path": str(repo),
        "question": "How does checkoutTotal call calculateDiscount?",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "consent_remote_source": True,
        "expected_snapshot_id": prev.snapshot_id,
        "expected_evidence_digest": "000000000000000000000000",
        "expected_consent_digest": prev.consent_digest,
    })
    err_events = _parse_sse(r409.text)
    assert err_events[-1][0] == "error" and err_events[-1][1]["status"] == 409
    assert len(transport.calls) == 0

    # 3. Valid consent -> metadata-only stage/progress events + single validated complete event.
    resp = client.post("/api/lexical/chat/stream", json={
        "path": str(repo),
        "question": "How does checkoutTotal call calculateDiscount?",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "consent_remote_source": True,
        "expected_snapshot_id": prev.snapshot_id,
        "expected_evidence_digest": prev.evidence_digest,
        "expected_consent_digest": prev.consent_digest,
    })
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.headers.get("x-accel-buffering") == "no"
    assert resp.headers.get("x-content-type-options") == "nosniff"

    events = _parse_sse(resp.text)
    stage_names = [p["stage"] for name, p in events if name == "stage"]
    assert "retrieving_graph" in stage_names
    assert "packing_evidence" in stage_names
    assert "validating_consent" in stage_names
    assert "calling_provider" in stage_names
    assert "validating_citations" in stage_names
    # Assert zero unvalidated answer prose leaked into ANY stage or progress event!
    for name, payload in events:
        if name in ("stage", "progress"):
            assert secret_prose not in json.dumps(payload)
            assert "[E1]" not in json.dumps(payload)
    assert any(name == "progress" and payload["chars_received"] > 0 for name, payload in events)
    assert events[-1][0] == "complete"
    complete = events[-1][1]
    assert complete["status"] == "answered"
    assert secret_prose in complete["answer"]
    assert complete["citations"] and complete["evidence_digest"] == prev.evidence_digest
    assert len(transport.calls) == 1

    # 4. Invalid citation from provider -> atomic rejection inside complete event.
    bad_transport = _MockStreamTransport([
        "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": '{"answer":"Fake [E9].","citations":["E9"]}'}]}}]}) + "\n",
    ])
    bad_provider = GeminiProvider("gemini-3.1-flash-lite", transport=bad_transport)
    monkeypatch.setattr(api_app, "chat_provider", lambda *a, **kw: bad_provider)
    r_bad = client.post("/api/lexical/chat/stream", json={
        "path": str(repo),
        "question": "How does checkoutTotal call calculateDiscount?",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "consent_remote_source": True,
        "expected_snapshot_id": prev.snapshot_id,
        "expected_evidence_digest": prev.evidence_digest,
        "expected_consent_digest": prev.consent_digest,
    })
    bad_events = _parse_sse(r_bad.text)
    assert bad_events[-1][0] == "complete"
    assert bad_events[-1][1]["status"] == "insufficient_evidence"
    assert bad_events[-1][1]["abstention_reason"] == "invalid_citations"
    assert "Fake" not in bad_events[-1][1]["answer"]
