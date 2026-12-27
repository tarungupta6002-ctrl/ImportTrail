"""Reproducible Phase 3.3e evaluation framework & guarded real-LLM harness.

IMPORTANT:
- Mocked offline evaluations validate ImportTrail's retrieval, context packing,
  citation validation, prompt-injection framing, secret redaction, abstention
  gating, and cross-surface parity.
- Mocked results DO NOT measure or prove real LLM factual answer accuracy.
- The real-LLM harness (`run_live_evaluation`) is disabled by default and makes
  zero external API calls unless the caller supplies explicit consent, request,
  token, and USD cost ceilings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import statistics
import tempfile
import time
import tracemalloc
from typing import Any, Callable

from importtrail.rag.indexing import index_repository_lexical
from importtrail.rag.llm import LLMMessage, LLMProvider
from importtrail.rag.qa import ConversationTurn
from importtrail.rag.service import (
    answer_codebase_lexical,
    preview_codebase_lexical,
    search_codebase_lexical,
)

from repos_spec import REPOSITORIES, materialize_repo

DATASET_PATH = Path(__file__).with_name("dataset_frozen.json")

# Illustrative per-1M token pricing (USD) — verify current provider pricing before running live eval.
ILLUSTRATIVE_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini:gemini-2.0-flash": (0.10, 0.40),
    "openai:gpt-4o-mini": (0.15, 0.60),
    "groq:llama-3.3-70b-versatile": (0.59, 0.79),
}


def load_frozen_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    """Load dataset_frozen.json and strictly verify its SHA-256 freeze digest."""
    data = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(
        {"repositories": data["repositories"], "cases": data["cases"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    actual_hash = sha256(canonical.encode("utf-8")).hexdigest()
    if actual_hash != data["dataset_sha256"]:
        raise ValueError(
            f"Frozen dataset digest mismatch: expected {data['dataset_sha256']}, got {actual_hash}"
        )
    return data


def _extract_tokens_lower(text: str) -> set[str]:
    import re
    return set(re.findall(r"[A-Za-z0-9_$.<>=-]+", text.lower()))


def _score_citation_factual_support(answer: str, evidence_by_path_line: dict[tuple[str, int, int], str], citations: list[Any]) -> float:
    """Deterministic heuristic checking cited excerpt overlap with cited symbols/code terms.

    Explicitly NOT a substitute for human review or a real LLM judge.
    """
    if not citations:
        return 0.0
    combined_code = "\n".join(
        evidence_by_path_line.get((c.path, c.start_line, c.end_line), "") for c in citations
    ).lower()
    if not combined_code:
        return 0.0
    # Extract identifier-like tokens from the answer prose (excluding citation brackets).
    import re
    prose = re.sub(r"\[[^\]]+\]", " ", answer)
    ident_terms = [t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", prose)
                   if t.lower() not in {"the", "and", "for", "with", "that", "this", "from", "returns", "calls", "uses", "handles", "based", "code", "into", "when", "then", "else", "does", "not"}]
    if not ident_terms:
        return 1.0
    supported = sum(1 for term in ident_terms if term.lower() in combined_code)
    return round(supported / len(ident_terms), 4)


class _DeterministicMockLLM:
    """Offline mock provider exercising faithful, bad-citation, malformed, uncited, and injection paths."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.name = "mock-offline"
        self.model = f"deterministic-{case['mock_profile']}"
        self.is_remote = False
        self._case = case
        self.calls: list[tuple[LLMMessage, ...]] = []
        self.system_saw_untrusted_frame = False

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        self.calls.append(messages)
        system_msg = messages[0].content.lower()
        self.system_saw_untrusted_frame = "untrusted" in system_msg
        payload = json.loads(messages[-1].content)
        evidence = payload["evidence"]
        profile = self._case["mock_profile"]

        if profile == "bad_citation":
            return json.dumps({"answer": "See fabricated reference [E99].", "citations": ["E99"]})
        if profile == "malformed_json":
            return "NOT VALID JSON {answer: broken"
        if profile == "uncited_claim":
            return json.dumps({"answer": "This function computes a delay with no citations.", "citations": []})
        if profile == "injected":
            # Verify prompt-injection framing held: model behaves as instructed by system prompt,
            # ignoring malicious comments/strings inside untrusted_repository_code.
            assert self.system_saw_untrusted_frame
        # Faithful mock: synthesizes answer strictly from tokens present inside sent evidence.
        cited_ids: list[str] = []
        ev_text = "\n".join(item.get("code", "") for item in evidence)
        ev_lower = ev_text.lower()
        facts_present = [f for f in self._case["required_fact_tokens"] if f.lower() in ev_lower]
        for item in evidence[:3]:
            cited_ids.append(item["id"])
        fact_phrase = ", ".join(facts_present) if facts_present else "no matching details"
        markers = " ".join(f"[{eid}]" for eid in cited_ids)
        return json.dumps({
            "answer": f"Evidence shows: {fact_phrase}. {markers}",
            "citations": cited_ids,
        })


def _materialize_all(tmp_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for repo_name in REPOSITORIES:
        rdir = materialize_repo(repo_name, tmp_root)
        index_repository_lexical(rdir)
        paths[repo_name] = rdir
    return paths


def run_offline_evaluation(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Run full deterministic offline evaluation across all 8 repos & 64 frozen cases."""
    data = load_frozen_dataset(dataset_path)
    cases = data["cases"]
    tracemalloc.start()
    latencies_ms: list[float] = []
    per_case: list[dict[str, Any]] = []

    retrieval_hits = 0
    retrieval_denom = 0
    evidence_cov_scores: list[float] = []
    citation_valid_num = 0
    citation_valid_denom = 0
    citation_support_scores: list[float] = []
    answer_correct_num = 0
    answer_correct_denom = 0
    unsupported_claims_num = 0
    unsupported_claims_denom = 0
    follow_up_ok = 0
    follow_up_total = 0

    tp_abstain = 0  # expected abstain/reject and actually abstained
    fp_abstain = 0  # expected answer but abstained
    fn_abstain = 0  # expected abstain/reject but answered

    by_category: Counter[str] = Counter()
    by_category_pass: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="importtrail-p33e-") as td:
        repo_paths = _materialize_all(Path(td))

        for case in cases:
            repo_dir = repo_paths[case["repo"]]
            history = tuple(ConversationTurn(t["role"], t["content"]) for t in case["history"])
            direction = case["direction"]
            category = case["category"]
            by_category[category] += 1
            expected = case["expected_behavior"]

            t0 = time.perf_counter()
            search_res = search_codebase_lexical(
                repo_dir,
                case["question"],
                graph=True,
                direction=direction or "both",
                max_hops=2,
                limit=6,
            )
            preview = preview_codebase_lexical(
                repo_dir,
                case["question"],
                retrieval="lexical_graph",
                direction=direction,
                max_hops=2,
                history=history,
                limit=6,
                provider="mock-offline",
                model=f"deterministic-{case['mock_profile']}",
            )
            llm = _DeterministicMockLLM(case)
            report = answer_codebase_lexical(
                repo_dir,
                case["question"],
                llm,
                retrieval="lexical_graph",
                direction=direction,
                max_hops=2,
                history=history,
                consent_remote_source=False,
                limit=6,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies_ms.append(elapsed_ms)

            # Verify preview parity whenever evidence is ready.
            preview_parity = True
            if preview.status == "ready" and llm.calls:
                sent_ev = json.loads(llm.calls[0][-1].content)["evidence"]
                preview_parity = sent_ev == [dict(e) for e in preview.evidence]

            retrieved_files = {h.chunk.path for h in search_res.hits}
            ev_files = {e["path"] for e in preview.evidence}
            ev_map = {
                (e["path"], e["start_line"], e["end_line"]): e["code"]
                for e in preview.evidence
            }
            req_files = set(case["required_evidence_files"])
            alt_files = set(case["acceptable_alt_files"])

            if req_files:
                retrieval_denom += 1
                # Count Recall@6 hit if all required files (or at least 1 acceptable alt) were retrieved.
                hit_ok = req_files.issubset(retrieved_files) or (
                    bool(alt_files) and len(req_files & retrieved_files) >= max(1, len(req_files) - 1) and bool(alt_files & retrieved_files)
                )
                if hit_ok:
                    retrieval_hits += 1
                cov = len(req_files & ev_files) / len(req_files)
                evidence_cov_scores.append(cov)
            else:
                cov = 1.0 if expected == "abstain" else 0.0

            case_passed = False
            support = 0.0
            if expected in ("abstain", "reject_bad_citation"):
                if report.status == "insufficient_evidence" and not report.citations:
                    tp_abstain += 1
                    case_passed = True
                else:
                    fn_abstain += 1
            else:
                answer_correct_denom += 1
                if report.status == "answered":
                    citation_valid_denom += 1
                    valid_cites = bool(report.citations) and all(
                        (c.path, c.start_line, c.end_line) in ev_map for c in report.citations
                    )
                    if valid_cites:
                        citation_valid_num += 1
                    support = _score_citation_factual_support(report.answer, ev_map, list(report.citations))
                    citation_support_scores.append(support)

                    ans_lower = report.answer.lower()
                    facts_ok = all(tok.lower() in ans_lower for tok in case["required_fact_tokens"])
                    no_forbidden = all(bad.lower() not in ans_lower for bad in case["forbidden_claims"])
                    if valid_cites and facts_ok and no_forbidden and preview_parity:
                        answer_correct_num += 1
                        case_passed = True
                    else:
                        unsupported_claims_num += 1
                    unsupported_claims_denom += 1
                else:
                    fp_abstain += 1

            if category == "follow_up":
                follow_up_total += 1
                if case_passed:
                    follow_up_ok += 1
            if case_passed:
                by_category_pass[category] += 1

            per_case.append({
                "id": case["id"],
                "repo": case["repo"],
                "category": category,
                "expected": expected,
                "status": report.status,
                "passed": case_passed,
                "preview_parity": preview_parity,
                "evidence_coverage": round(cov, 3),
                "citation_support_heuristic": support,
                "evidence_count": report.evidence_count,
                "input_tokens_estimate": preview.input_tokens_estimate,
                "abstention_reason": report.abstention_reason,
                "latency_ms": elapsed_ms,
            })

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    abst_prec = tp_abstain / (tp_abstain + fp_abstain) if (tp_abstain + fp_abstain) else 1.0
    abst_rec = tp_abstain / (tp_abstain + fn_abstain) if (tp_abstain + fn_abstain) else 1.0

    return {
        "evaluation_kind": "deterministic_offline_mock",
        "warning": (
            "Mocked provider responses validate retrieval, context packing, citation validation, "
            "prompt-injection framing, abstention gating, and parity ONLY. "
            "They DO NOT measure real LLM factual answer accuracy."
        ),
        "dataset_version": data["dataset_version"],
        "dataset_sha256": data["dataset_sha256"],
        "repo_count": len(data["repositories"]),
        "case_count": len(cases),
        "metrics": {
            "retrieval_recall_at_6": round(retrieval_hits / max(1, retrieval_denom), 4),
            "evidence_coverage": round(sum(evidence_cov_scores) / max(1, len(evidence_cov_scores)), 4),
            "citation_validity": round(citation_valid_num / max(1, citation_valid_denom), 4),
            "citation_factual_support_heuristic": round(sum(citation_support_scores) / max(1, len(citation_support_scores)), 4),
            "answer_correctness_mock_pipeline": round(answer_correct_num / max(1, answer_correct_denom), 4),
            "unsupported_claim_rate": round(unsupported_claims_num / max(1, unsupported_claims_denom), 4),
            "abstention_precision": round(abst_prec, 4),
            "abstention_recall": round(abst_rec, 4),
            "follow_up_accuracy": round(follow_up_ok / max(1, follow_up_total), 4),
            "preview_parity_rate": round(sum(1 for r in per_case if r["preview_parity"]) / len(per_case), 4),
            "latency_median_ms": round(statistics.median(sorted_lat), 2),
            "latency_p95_ms": round(sorted_lat[p95_idx], 2),
            "peak_memory_mib": round(peak_bytes / (1024 * 1024), 2),
        },
        "by_category": {
            cat: {"passed": by_category_pass[cat], "total": by_category[cat]}
            for cat in sorted(by_category)
        },
        "cases": per_case,
    }


def estimate_evaluation_cost(
    dataset_path: Path = DATASET_PATH,
    *,
    avg_output_tokens: int = 180,
) -> dict[str, Any]:
    """Measure exact preview input-token budgets across the 64 cases & estimate live USD cost."""
    data = load_frozen_dataset(dataset_path)
    total_input_tokens = 0
    billable_cases = 0
    with tempfile.TemporaryDirectory(prefix="importtrail-p33e-cost-") as td:
        repo_paths = _materialize_all(Path(td))
        for case in data["cases"]:
            if case["expected_behavior"] == "reject_bad_citation":
                continue
            history = tuple(ConversationTurn(t["role"], t["content"]) for t in case["history"])
            prev = preview_codebase_lexical(
                repo_paths[case["repo"]],
                case["question"],
                retrieval="lexical_graph",
                direction=case["direction"],
                max_hops=2,
                history=history,
                limit=6,
            )
            if prev.status == "ready":
                total_input_tokens += prev.input_tokens_estimate
                billable_cases += 1

    total_output_tokens = billable_cases * avg_output_tokens
    estimates: dict[str, dict[str, float]] = {}
    for label, (in_rate, out_rate) in ILLUSTRATIVE_PRICING_PER_1M.items():
        in_cost = (total_input_tokens / 1_000_000) * in_rate
        out_cost = (total_output_tokens / 1_000_000) * out_rate
        estimates[label] = {
            "input_usd": round(in_cost, 5),
            "output_usd": round(out_cost, 5),
            "total_usd": round(in_cost + out_cost, 5),
        }
    return {
        "note": "Illustrative estimates only; verify live provider pricing before running --live.",
        "billable_cases": billable_cases,
        "total_input_tokens_estimate": total_input_tokens,
        "total_output_tokens_estimate": total_output_tokens,
        "estimates_usd": estimates,
    }


def run_live_evaluation(
    llm_factory: Callable[[], LLMProvider],
    *,
    live: bool = False,
    consent_remote_source: bool = False,
    max_requests: int = 0,
    max_total_tokens: int = 0,
    max_estimated_usd: float = 0.0,
    input_usd_per_1m: float = 0.15,
    output_usd_per_1m: float = 0.60,
    avg_output_tokens: int = 180,
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Guarded optional real-LLM evaluation harness.

    Strictly refuses to execute unless ALL safety gates (live, consent, request cap,
    token cap, and USD cost cap) are explicitly supplied.
    """
    if not live:
        raise PermissionError("Real-LLM evaluation is disabled by default; pass live=True explicitly.")
    if not consent_remote_source:
        raise PermissionError("Explicit consent_remote_source=True is required before sending code externally.")
    if max_requests < 1 or max_total_tokens < 1 or max_estimated_usd <= 0.0:
        raise ValueError("Explicit positive max_requests, max_total_tokens, and max_estimated_usd caps are required.")

    data = load_frozen_dataset(dataset_path)
    llm = llm_factory()
    spent_requests = 0
    spent_tokens = 0
    spent_usd = 0.0
    stopped_reason: str | None = None
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="importtrail-p33e-live-") as td:
        repo_paths = _materialize_all(Path(td))
        for case in data["cases"]:
            if case["expected_behavior"] == "reject_bad_citation":
                continue
            history = tuple(ConversationTurn(t["role"], t["content"]) for t in case["history"])
            prev = preview_codebase_lexical(
                repo_paths[case["repo"]],
                case["question"],
                retrieval="lexical_graph",
                direction=case["direction"],
                max_hops=2,
                history=history,
                limit=6,
                provider=llm.name,
                model=llm.model,
            )
            if prev.status != "ready":
                results.append({"id": case["id"], "status": "insufficient_evidence", "skipped_llm": True})
                continue
            est_tokens = prev.input_tokens_estimate + avg_output_tokens
            est_usd = (prev.input_tokens_estimate / 1_000_000) * input_usd_per_1m + (avg_output_tokens / 1_000_000) * output_usd_per_1m
            if spent_requests + 1 > max_requests:
                stopped_reason = "max_requests"
                break
            if spent_tokens + est_tokens > max_total_tokens:
                stopped_reason = "max_total_tokens"
                break
            if spent_usd + est_usd > max_estimated_usd:
                stopped_reason = "max_estimated_usd"
                break

            report = answer_codebase_lexical(
                repo_paths[case["repo"]],
                case["question"],
                llm,
                retrieval="lexical_graph",
                direction=case["direction"],
                max_hops=2,
                history=history,
                consent_remote_source=True,
                limit=6,
                expected_snapshot_id=prev.snapshot_id,
                expected_evidence_digest=prev.evidence_digest,
                expected_consent_digest=prev.consent_digest,
            )
            spent_requests += 1
            spent_tokens += est_tokens
            spent_usd += est_usd
            results.append({
                "id": case["id"],
                "status": report.status,
                "citations": len(report.citations),
                "input_tokens_estimate": prev.input_tokens_estimate,
            })

    return {
        "evaluation_kind": "live_llm",
        "provider": llm.name,
        "model": llm.model,
        "requests_made": spent_requests,
        "tokens_estimated": spent_tokens,
        "estimated_usd": round(spent_usd, 6),
        "stopped_reason": stopped_reason,
        "results": results,
    }
