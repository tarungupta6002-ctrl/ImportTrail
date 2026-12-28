"""Milestone 3.3e regression tests: frozen 64-case eval, cross-surface parity,
privacy/consent enforcement, and guarded real-LLM evaluation harness.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from importtrail.api import app as api_app
from importtrail.rag.indexing import index_repository_lexical
from importtrail.rag.llm import LLMMessage
from importtrail.rag.service import answer_codebase_lexical, preview_codebase_lexical
from importtrail.sdk_cli.app import app as cli_app

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "phase33e"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from evaluator import (  # noqa: E402
    estimate_evaluation_cost,
    load_frozen_dataset,
    run_live_evaluation,
    run_offline_evaluation,
)
from repos_spec import materialize_repo  # noqa: E402

runner = CliRunner()


class _MockRemoteLLM:
    def __init__(self, *, name: str = "gemini", model: str = "gemini-2.0-flash") -> None:
        self.name = name
        self.model = model
        self.is_remote = True
        self.calls: list[tuple[LLMMessage, ...]] = []

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        self.calls.append(messages)
        ev = json.loads(messages[-1].content)["evidence"]
        first = ev[0]
        return json.dumps({
            "answer": f"{first.get('symbol_name') or first['path']} implements this flow [E1].",
            "citations": ["E1"],
        })


def test_frozen_dataset_integrity_and_coverage() -> None:
    data = load_frozen_dataset()
    assert data["dataset_version"] == "phase33e-v1"
    assert len(data["repositories"]) == 8
    assert len(data["cases"]) == 64
    categories = {c["category"] for c in data["cases"]}
    for required in (
        "single_function", "multi_file_flow", "caller_dependency", "change_impact",
        "follow_up", "ambiguous", "unanswerable", "misleading_comment",
        "prompt_injection", "bad_citation",
    ):
        assert required in categories, f"missing category {required}"


def test_offline_evaluation_reproducible_metrics_and_validator_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    report = run_offline_evaluation()
    assert report["evaluation_kind"] == "deterministic_offline_mock"
    assert report["repo_count"] == 8
    assert report["case_count"] == 64
    m = report["metrics"]
    assert m["retrieval_recall_at_6"] >= 0.90, m
    assert m["evidence_coverage"] >= 0.95, m
    # Abstaining on answerable questions is a regression too, not a safe default.
    assert m["abstention_recall"] == 1.0, m
    assert m["abstention_precision"] >= 0.85, m
    assert m["citation_validity"] == 1.0, m
    assert m["preview_parity_rate"] == 1.0, m
    # All bad_citation / malformed_json / uncited_claim cases MUST be rejected.
    bad = [c for c in report["cases"] if c["category"] == "bad_citation"]
    assert len(bad) == 3 and all(c["passed"] and c["status"] == "insufficient_evidence" for c in bad), bad
    # All unanswerable cases must abstain cleanly without fabricated answers.
    unans = [c for c in report["cases"] if c["category"] == "unanswerable"]
    assert len(unans) >= 5 and all(c["status"] == "insufficient_evidence" for c in unans), unans
    assert report["warning"] and "do not measure real llm" in report["warning"].lower()


def test_cross_surface_parity_across_sdk_cli_and_hosted_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    monkeypatch.setenv("IMPORTTRAIL_CHAT_ENABLED", "1")
    monkeypatch.setenv("IMPORTTRAIL_CHAT_PROVIDERS", "gemini")
    monkeypatch.setenv("IMPORTTRAIL_CHAT_MODELS", "gemini:gemini-2.0-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "DUMMY_PARITY_TEST_KEY_999")
    api_app._rate_limiter.reset()
    api_app._chat_guard.reset()

    repo = materialize_repo("ledger_ts", tmp_path)
    index_repository_lexical(repo)
    question = "How does buildInvoiceTotal compute an invoice total across files?"

    # 1. SDK preview + answer
    sdk_prev = preview_codebase_lexical(
        repo, question, retrieval="lexical_graph", direction="dependencies",
        max_hops=2, provider="gemini", model="gemini-2.0-flash", repo_scope=str(repo.resolve()),
    )
    sdk_llm = _MockRemoteLLM()
    sdk_ans = answer_codebase_lexical(
        repo, question, sdk_llm, retrieval="lexical_graph", direction="dependencies",
        max_hops=2, consent_remote_source=True, repo_scope=str(repo.resolve()),
        expected_snapshot_id=sdk_prev.snapshot_id,
        expected_evidence_digest=sdk_prev.evidence_digest,
        expected_consent_digest=sdk_prev.consent_digest,
    )

    # 2. CLI preview + answer
    cli_prev_res = runner.invoke(cli_app, [
        "rag", "preview", str(repo), question, "--graph", "--direction", "dependencies",
        "--hops", "2", "--provider", "gemini", "--model", "gemini-2.0-flash",
    ])
    assert cli_prev_res.exit_code == 0, cli_prev_res.stderr
    cli_prev = json.loads(cli_prev_res.stdout)
    cli_llm = _MockRemoteLLM()
    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", lambda *_a, **_kw: cli_llm)
    cli_ans_res = runner.invoke(cli_app, [
        "rag", "ask", str(repo), question, "--lexical", "--graph", "--direction", "dependencies",
        "--hops", "2", "--provider", "gemini", "--model", "gemini-2.0-flash",
        "--consent-remote-source",
        "--expected-snapshot-id", cli_prev["snapshot_id"],
        "--expected-evidence-digest", cli_prev["evidence_digest"],
        "--expected-consent-digest", cli_prev["consent_digest"],
    ])
    assert cli_ans_res.exit_code == 0, cli_ans_res.stderr
    cli_ans = json.loads(cli_ans_res.stdout)

    # 3. Hosted API preview + answer (and confirm missing digest is blocked!)
    monkeypatch.setattr(api_app, "_validate_root", lambda _p, _r: repo.resolve())
    api_llm = _MockRemoteLLM()
    monkeypatch.setattr(api_app, "chat_provider", lambda *_a, **_kw: api_llm)
    client = TestClient(api_app.app)

    blocked = client.post("/api/lexical/chat", json={
        "path": str(repo), "question": question, "provider": "gemini",
        "model": "gemini-2.0-flash", "consent_remote_source": True,
    })
    assert blocked.status_code == 409
    assert len(api_llm.calls) == 0

    api_prev_res = client.post("/api/lexical/chat/preview", json={
        "path": str(repo), "question": question, "graph": True, "direction": "dependencies",
        "provider": "gemini", "model": "gemini-2.0-flash",
    })
    assert api_prev_res.status_code == 200
    api_prev = api_prev_res.json()
    api_ans_res = client.post("/api/lexical/chat", json={
        "path": str(repo), "question": question, "graph": True, "direction": "dependencies",
        "provider": "gemini", "model": "gemini-2.0-flash", "consent_remote_source": True,
        "expected_snapshot_id": api_prev["snapshot_id"],
        "expected_evidence_digest": api_prev["evidence_digest"],
        "expected_consent_digest": api_prev["consent_digest"],
    })
    assert api_ans_res.status_code == 200
    api_ans = api_ans_res.json()

    # Identical evidence digest, snapshot ID, retrieval mode, and citations across ALL 3 surfaces!
    assert sdk_prev.snapshot_id == cli_prev["snapshot_id"] == api_prev["snapshot_id"]
    assert sdk_prev.evidence_digest == cli_prev["evidence_digest"] == api_prev["evidence_digest"]
    assert sdk_prev.consent_digest == cli_prev["consent_digest"] == api_prev["consent_digest"]
    assert sdk_ans.retrieval == cli_ans["retrieval"] == api_ans["retrieval"] == "lexical_graph"
    assert sdk_ans.evidence_digest == cli_ans["evidence_digest"] == api_ans["evidence_digest"]


def test_live_harness_refuses_without_explicit_consent_and_enforces_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    llm = _MockRemoteLLM()
    with pytest.raises(PermissionError):
        run_live_evaluation(lambda: llm, live=False, consent_remote_source=True, max_requests=1, max_total_tokens=10000, max_estimated_usd=1.0)
    with pytest.raises(PermissionError):
        run_live_evaluation(lambda: llm, live=True, consent_remote_source=False, max_requests=1, max_total_tokens=10000, max_estimated_usd=1.0)
    with pytest.raises(ValueError):
        run_live_evaluation(lambda: llm, live=True, consent_remote_source=True, max_requests=0, max_total_tokens=10000, max_estimated_usd=1.0)
    assert len(llm.calls) == 0

    # Budget cap stops cleanly at max_requests=2.
    live_res = run_live_evaluation(
        lambda: llm,
        live=True,
        consent_remote_source=True,
        max_requests=2,
        max_total_tokens=50_000,
        max_estimated_usd=1.0,
    )
    assert live_res["requests_made"] == 2
    assert live_res["stopped_reason"] == "max_requests"
    assert len(llm.calls) == 2

    # Cost estimate runs strictly offline and returns projections.
    est = estimate_evaluation_cost()
    assert est["billable_cases"] > 0
    assert est["total_input_tokens_estimate"] > 0
    assert "gemini:gemini-2.0-flash" in est["estimates_usd"]
