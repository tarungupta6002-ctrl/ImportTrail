"""Offline Quick Wiki vs Detailed Wiki preflight generator for Phase DW-5 (optimized).

Makes ZERO live AI calls, ZERO database mutations, and compares before/after:
- Unbatched per-section requests (incl. subfeatures) vs lazy batched requests (default)
- Cross-section evidence deduplication token savings
- Estimated and maximum USD cost per repository and combined
- Archetype profile & workspace package detection
- Exact consent digests & redacted payload samples (zero raw secrets exposed)
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import tracemalloc
from typing import Any

from importtrail.rag import wiki, wiki_v2
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

MODEL = "gemini-3.1-flash-lite"
INPUT_USD_PER_M = 0.25
OUTPUT_USD_PER_M = 1.50


def _cost(inp: int, max_out: int) -> dict[str, float]:
    typ_out = int(max_out * 0.45)
    return {
        "estimated_usd": round((inp * INPUT_USD_PER_M + typ_out * OUTPUT_USD_PER_M) / 1_000_000, 6),
        "max_usd": round((inp * INPUT_USD_PER_M + max_out * OUTPUT_USD_PER_M) / 1_000_000, 6),
    }


def preflight_repo(label: str, category: str, repo_path: Path, commit: str) -> dict[str, Any]:
    tracemalloc.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "idx.sqlite3"
            index_codebase_lexical(repo_path, database_path=db)
            with open_lexical_index(repo_path, database_path=db) as idx:
                # Quick Wiki v1 preview (1 equivalent feature page)
                q_plan = wiki.build_plan(idx)
                q_prev = wiki.preview(q_plan, MODEL)
                q_feature = next((p for p in q_plan.pages if p.id != "overview"), q_plan.pages[0])
                q_feat_prev = next((x for x in q_prev["pages"] if x["page_id"] == q_feature.id), None)
                q_in = int(q_feat_prev["tokens"]) if q_feat_prev else 0
                q_out = wiki.MAX_OUTPUT_TOKENS if q_feat_prev else 0

                # Detailed Wiki v2 preview: pick 1 richest top-level feature page (NOT just overview!)
                d_plan = wiki_v2.build_detailed_plan(idx)
                feature_candidates = [p for p in d_plan.pages if p.level == 2 and p.page_id != "overview"]
                feature_candidates.sort(key=lambda p: (-len(p.diagrams), -len(p.sections), -len(p.files), p.title))
                chosen = feature_candidates[0] if feature_candidates else d_plan.pages[0]

                # BEFORE baseline (subfeatures expanded, unbatched sections)
                d_prev_expanded = wiki_v2.preview_detailed(
                    d_plan, idx, model=MODEL, feature_ids=[chosen.page_id], include_subfeatures=True
                )
                # AFTER optimized (lazy parent-only default + token-aware deduplicated batching)
                d_prev = wiki_v2.preview_detailed(
                    d_plan, idx, model=MODEL, feature_ids=[chosen.page_id], include_subfeatures=False
                )
                d_data = wiki_v2.read_detailed_wiki(d_plan, idx, model=None)
                diag_types = Counter(d["type"] for d in chosen.diagrams)
                det_tables = sum(1 for s in chosen.sections if s.deterministic_table is not None)
                redacted_sample = [
                    {
                        "section_id": s["section_id"],
                        "path": e["path"],
                        "lines": f"L{e['start_line']}-L{e['end_line']}",
                        "chars": len(e.get("code", "")),
                    }
                    for s in d_prev["sections"][:3]
                    for e in s["evidence"][:1]
                ]
    finally:
        _cur, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return {
        "repo": label,
        "category": category,
        "commit": commit,
        "archetypes": d_data["archetypes"]["labels"],
        "workspace_packages": d_data["archetypes"].get("workspace_packages", []),
        "peak_python_alloc_mib": round(peak_bytes / (1024 * 1024), 2),
        "quick_wiki": {
            "total_pages": len(q_plan.pages),
            "sample_feature_id": q_feature.id,
            "sample_feature_title": q_feature.title,
            "requests": 1 if q_feat_prev else 0,
            "input_tokens_est": q_in,
            "max_output_tokens": q_out,
            **_cost(q_in, q_out),
            "consent_digest": q_prev["consent_digest"],
        },
        "detailed_wiki": {
            "total_pages": len(d_plan.pages),
            "missing_core_files": len(d_plan.report.missing_core_files),
            "sample_feature_id": chosen.page_id,
            "sample_feature_title": chosen.title,
            "sample_feature_files": len(chosen.files),
            "adaptive_sections": len(chosen.sections),
            "deterministic_tables": det_tables,
            "diagram_types": dict(sorted(diag_types.items())),
            # BEFORE (old unbatched + subfeatures expanded)
            "before_unbatched_expanded_requests": d_prev_expanded["unbatched_requests"],
            "before_unbatched_expanded_max_usd": d_prev_expanded["unbatched_max_cost_usd"],
            # AFTER (lazy parent-only + token-aware batching + dedup)
            "unbatched_requests": d_prev["unbatched_requests"],
            "requests": d_prev["requests"],
            "input_tokens_est": d_prev["input_tokens_estimate"],
            "unbatched_input_tokens_est": d_prev["unbatched_input_tokens_estimate"],
            "dedup_saved_tokens": d_prev["dedup_saved_tokens"],
            "max_output_tokens": d_prev["max_output_tokens"],
            "estimated_usd": d_prev["estimated_cost_usd"],
            "max_usd": d_prev["max_cost_usd"],
            "consent_digest": d_prev["consent_digest"],
            "batches": [
                {
                    "batch_id": b["batch_id"],
                    "sections": len(b["section_ids"]),
                    "evidence": b["evidence_count"],
                    "raw_evidence": b["raw_evidence_count"],
                    "input_tokens": b["input_tokens_estimate"],
                    "dedup_saved": b["dedup_saved_tokens"],
                    "max_out": b["max_output_tokens"],
                }
                for b in d_prev["batches"]
            ],
            "redacted_payload_sample": redacted_sample,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", required=True, help="LABEL|CATEGORY|COMMIT|PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results = []
    for raw in args.entry:
        label, category, commit, path_str = raw.split("|", 3)
        results.append(preflight_repo(label, category, Path(path_str), commit))

    total_q_req = sum(r["quick_wiki"]["requests"] for r in results)
    total_before_req = sum(r["detailed_wiki"]["before_unbatched_expanded_requests"] for r in results)
    total_before_max = round(sum(r["detailed_wiki"]["before_unbatched_expanded_max_usd"] for r in results), 6)
    total_d_unbatched = sum(r["detailed_wiki"]["unbatched_requests"] for r in results)
    total_d_req = sum(r["detailed_wiki"]["requests"] for r in results)
    total_q_max = round(sum(r["quick_wiki"]["max_usd"] for r in results), 6)
    total_d_max = round(sum(r["detailed_wiki"]["max_usd"] for r in results), 6)
    total_d_est = round(sum(r["detailed_wiki"]["estimated_usd"] for r in results), 6)
    total_d_in = sum(r["detailed_wiki"]["input_tokens_est"] for r in results)
    total_d_saved = sum(r["detailed_wiki"]["dedup_saved_tokens"] for r in results)
    total_d_out = sum(r["detailed_wiki"]["max_output_tokens"] for r in results)

    payload = {
        "model": MODEL,
        "live_ai_calls_made": 0,
        "target_budget_usd": 0.15,
        "totals": {
            "quick_wiki_requests": total_q_req,
            "before_detailed_requests": total_before_req,
            "before_detailed_max_usd": total_before_max,
            "detailed_unbatched_parent_requests": total_d_unbatched,
            "detailed_batched_requests": total_d_req,
            "combined_requests": total_q_req + total_d_req,
            "quick_wiki_max_usd": total_q_max,
            "detailed_input_tokens_est": total_d_in,
            "detailed_dedup_saved_tokens": total_d_saved,
            "detailed_max_output_tokens": total_d_out,
            "detailed_estimated_usd": total_d_est,
            "detailed_max_usd": total_d_max,
            "combined_max_usd": round(total_q_max + total_d_max, 6),
            "within_target_budget": round(total_q_max + total_d_max, 6) <= 0.15,
        },
        "repos": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
