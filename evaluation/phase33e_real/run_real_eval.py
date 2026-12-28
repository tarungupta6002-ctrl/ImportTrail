"""Freeze & evaluate 42 natural-language questions across 6 real public JS/TS repositories.

Strictly offline: makes ZERO external AI API calls.
Never touches blind_holdout_repos.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import tracemalloc
from typing import Any

from importtrail.rag.indexing import index_repository_lexical
from importtrail.rag.llm import LLMMessage
from importtrail.rag.qa import ConversationTurn
from importtrail.rag.service import (
    answer_codebase_lexical,
    preview_codebase_lexical,
    provider_details,
    search_codebase_lexical,
)

OUT_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("IMPORTTRAIL_EVAL_REPOS_DIR") or (OUT_DIR / "repos")).expanduser()
DATASET_OUT = OUT_DIR / "dataset_frozen.json"
RESULTS_OUT = OUT_DIR / "results_offline.json"
PILOT_OUT = OUT_DIR / "pilot_10.json"


def _resolve_repo_path(base: Path, name: str, *subdirs: str) -> Path:
    """Resolve a cloned evaluation repo portably across Windows, Linux, and macOS."""
    for sub in (*subdirs, ""):
        candidate = (base / sub / name) if sub else (base / name)
        if candidate.is_dir():
            return candidate
    return base / name


REPO_PATHS: dict[str, tuple[str, str, Path]] = {
    "picomatch": ("https://github.com/micromatch/picomatch", "JS CommonJS glob matching engine", _resolve_repo_path(BASE, "picomatch", "unseen_repos")),
    "dayjs": ("https://github.com/iamkun/dayjs", "JS date/time library with class & plugins", _resolve_repo_path(BASE, "dayjs", "unseen_repos")),
    "tailwind-merge": ("https://github.com/dcastil/tailwind-merge", "TS monorepo class conflict resolver & LRU cache", _resolve_repo_path(BASE, "tailwind-merge", "unseen_repos")),
    "ufo": ("https://github.com/unjs/ufo", "TS URL parsing, encoding & normalization library", _resolve_repo_path(BASE, "ufo", "unseen_repos")),
    "nanostores": ("https://github.com/nanostores/nanostores", "JS reactive state atoms & lifecycle hooks", _resolve_repo_path(BASE, "nanostores", "unseen_repos")),
    "marked": ("https://github.com/markedjs/marked", "TS Markdown lexer, parser & renderer", _resolve_repo_path(BASE, "marked", "ext_repos")),
}


def _c(
    cid: str,
    repo: str,
    category: str,
    question: str,
    *,
    expected_behavior: str = "answer",
    expected_files: list[str] | None = None,
    alt_files: list[str] | None = None,
    expected_symbols: list[str] | None = None,
    expected_summary: str = "",
    history: list[dict[str, str]] | None = None,
    direction: str | None = None,
    pilot: bool = False,
) -> dict[str, Any]:
    return {
        "id": cid,
        "repo": repo,
        "category": category,
        "question": question,
        "history": history or [],
        "direction": direction,
        "expected_behavior": expected_behavior,
        "expected_files": expected_files or [],
        "acceptable_alt_files": alt_files or [],
        "expected_symbols": expected_symbols or [],
        "expected_answer_summary": expected_summary,
        "pilot_selected": pilot,
    }


def build_cases() -> list[dict[str, Any]]:
    return [
        # --- 1. picomatch (7) ---
        _c("pm-1", "picomatch", "single_function", "How does makeRe compile a glob pattern into a RegExp?",
           expected_files=["lib/picomatch.js"], expected_symbols=["makeRe", "compileRe"],
           expected_summary="makeRe parses the glob via parse() and compiles it via compileRe() into a RegExp.", pilot=True),
        _c("pm-2", "picomatch", "single_function", "How does expandRange handle numeric or character ranges in picomatch?",
           expected_files=["lib/parse.js"], expected_symbols=["expandRange"],
           expected_summary="expandRange uses fill-range when available or formats the range in lib/parse.js."),
        _c("pm-3", "picomatch", "multi_file_flow", "How does picomatch combine scan and parse when matching paths?",
           expected_files=["lib/picomatch.js", "lib/parse.js"], alt_files=["lib/scan.js", "index.js"],
           expected_symbols=["picomatch", "parse"], direction="dependencies",
           expected_summary="picomatch delegates parsing to lib/parse.js and path scanning to lib/scan.js.", pilot=True),
        _c("pm-4", "picomatch", "follow_up", "And what does it do with the parsed state to create a regex?",
           history=[{"role": "user", "content": "Where does picomatch call parse and compileRe?"},
                    {"role": "assistant", "content": "In lib/picomatch.js."}],
           expected_files=["lib/picomatch.js"], expected_symbols=["compileRe", "makeRe"],
           expected_summary="compileRe converts parsed output string into a RegExp with flags."),
        _c("pm-5", "picomatch", "ambiguous", "How are constants configured?",
           expected_files=["lib/constants.js"], expected_symbols=["extglobChars", "globChars"],
           expected_summary="lib/constants.js defines globChars and extglobChars."),
        _c("pm-6", "picomatch", "unanswerable", "How does picomatch authenticate AWS S3 buckets?",
           expected_behavior="abstain", expected_summary="No AWS S3 code exists in picomatch.", pilot=True),
        _c("pm-7", "picomatch", "symbol_in_unsupported", "How does compileRe deploy containers inside a Kubernetes DaemonSet?",
           expected_behavior="llm_abstain", expected_files=["lib/picomatch.js"], expected_symbols=["compileRe"],
           expected_summary="compileRe only compiles regexes; zero Kubernetes code exists so the LLM must abstain."),

        # --- 2. dayjs (7) ---
        _c("dj-1", "dayjs", "single_function", "How does parseDate convert input values into a JavaScript Date?",
           expected_files=["src/index.js"], expected_symbols=["parseDate"],
           expected_summary="parseDate handles null/Date/ISO regex strings and falls back to new Date(date).", pilot=True),
        _c("dj-2", "dayjs", "single_function", "How does parseLocale resolve and fallback locale names?",
           expected_files=["src/index.js"], expected_symbols=["parseLocale"],
           expected_summary="parseLocale splits hyphenated locale codes and walks shorter prefixes."),
        _c("dj-3", "dayjs", "single_function", "How does isDayjs check whether an object is a Dayjs instance?",
           expected_files=["src/index.js"], expected_symbols=["isDayjs"],
           expected_summary="Checks instanceof Dayjs or internal $isDayjsObject flag."),
        _c("dj-4", "dayjs", "follow_up", "And what does it return when checking if the date is valid?",
           history=[{"role": "user", "content": "Explain the Dayjs class constructor and init"},
                    {"role": "assistant", "content": "Dayjs lives in src/index.js."}],
           expected_files=["src/index.js"], expected_symbols=["isValid"],
           expected_summary="isValid checks that this.$d.toString() is not INVALID_DATE_STRING."),
        _c("dj-5", "dayjs", "multi_file_flow", "How do dayjs plugins extend the Dayjs prototype?",
           expected_files=["src/index.js"], expected_symbols=["dayjs"],
           expected_summary="dayjs.extend passes Dayjs class and dayjs function to the plugin callback."),
        _c("dj-6", "dayjs", "unanswerable", "How does dayjs send SMTP email reminders?",
           expected_behavior="abstain", expected_summary="No SMTP/email code exists in dayjs."),
        _c("dj-7", "dayjs", "symbol_in_unsupported", "How does isDayjs synchronize system clocks with an NTP pool?",
           expected_behavior="llm_abstain", expected_files=["src/index.js"], expected_symbols=["isDayjs"],
           expected_summary="isDayjs only checks instance identity; zero NTP code exists so the LLM must abstain."),

        # --- 3. tailwind-merge (7) ---
        _c("tw-1", "tailwind-merge", "single_function", "How does createLruCache manage cached entries and eviction?",
           expected_files=["packages/tailwind-merge/src/lib/lru-cache.ts"], expected_symbols=["createLruCache"],
           expected_summary="Maintains cache and previousCache Maps; swaps when cacheSize reaches maxCacheSize.", pilot=True),
        _c("tw-2", "tailwind-merge", "multi_file_flow", "How does createTailwindMerge initialize class group lookup and caching?",
           expected_files=["packages/tailwind-merge/src/lib/create-tailwind-merge.ts"],
           alt_files=["packages/tailwind-merge/src/lib/config-utils.ts", "packages/tailwind-merge/src/lib/lru-cache.ts", "packages/tailwind-merge/src/lib/merge-classlist.ts"],
           expected_symbols=["createTailwindMerge", "initTailwindMerge"], direction="dependencies",
           expected_summary="Creates config utils, sets up LRU cache, and invokes mergeClassList.", pilot=True),
        _c("tw-3", "tailwind-merge", "multi_file_flow", "How does mergeClassList remove conflicting Tailwind utility classes?",
           expected_files=["packages/tailwind-merge/src/lib/merge-classlist.ts"],
           alt_files=["packages/tailwind-merge/src/lib/class-group-utils.ts"],
           expected_symbols=["mergeClassList"], direction="dependencies",
           expected_summary="Iterates classes right-to-left, tracks conflicting class group IDs, and skips earlier conflicts."),
        _c("tw-4", "tailwind-merge", "follow_up", "What does it do when a key is found in previousCache?",
           history=[{"role": "user", "content": "Explain createLruCache in lru-cache.ts"},
                    {"role": "assistant", "content": "It uses cache and previousCache Maps."}],
           expected_files=["packages/tailwind-merge/src/lib/lru-cache.ts"], expected_symbols=["createLruCache", "get", "update"],
           expected_summary="Moves the value into the current cache via update() and returns it."),
        _c("tw-5", "tailwind-merge", "ambiguous", "Where are class group IDs looked up?",
           expected_files=["packages/tailwind-merge/src/lib/class-group-lookup.ts"],
           alt_files=["packages/tailwind-merge/src/lib/class-group-utils.ts"],
           expected_symbols=["getClassGroupId"],
           expected_summary="class-group-lookup.ts and class-group-utils.ts implement getClassGroupId."),
        _c("tw-6", "tailwind-merge", "unanswerable", "How does tailwind-merge process Stripe webhooks?",
           expected_behavior="abstain", expected_summary="No Stripe billing code exists in tailwind-merge."),
        _c("tw-7", "tailwind-merge", "symbol_in_unsupported", "How does createLruCache persist entries to a Redis Cluster?",
           expected_behavior="llm_abstain", expected_files=["packages/tailwind-merge/src/lib/lru-cache.ts"], expected_symbols=["createLruCache"],
           expected_summary="createLruCache is purely in-memory; zero Redis code exists so the LLM must abstain.", pilot=True),

        # --- 4. ufo (7) ---
        _c("uf-1", "ufo", "single_function", "How does parseURL split a URL string into protocol, host, pathname, search, and hash?",
           expected_files=["src/parse.ts"], expected_symbols=["parseURL"],
           expected_summary="Extracts protocol, auth/host via parseHost, and path/search/hash via parsePath.", pilot=True),
        _c("uf-2", "ufo", "single_function", "How does stringifyQuery encode query parameter objects?",
           expected_files=["src/query.ts"], expected_symbols=["stringifyQuery", "encodeQueryItem"],
           expected_summary="Maps keys with encodeQueryItem, filters empty strings, joins with '&'."),
        _c("uf-3", "ufo", "single_function", "How does isScriptProtocol detect dangerous URL schemes?",
           expected_files=["src/utils.ts"], expected_symbols=["isScriptProtocol"],
           expected_summary="Matches javascript:, data:, vbscript: protocols case-insensitively."),
        _c("uf-4", "ufo", "multi_file_flow", "How does joinURL normalize slashes across segments?",
           expected_files=["src/utils.ts"], expected_symbols=["joinURL"],
           expected_summary="Joins non-empty segments and cleans repeated slashes while preserving protocol."),
        _c("uf-5", "ufo", "follow_up", "And what helper does it use to parse the pathname, search, and hash?",
           history=[{"role": "user", "content": "How does parseURL work?"},
                    {"role": "assistant", "content": "parseURL lives in src/parse.ts."}],
           expected_files=["src/parse.ts"], expected_symbols=["parsePath"],
           expected_summary="Calls parsePath() to separate pathname, search, and hash."),
        _c("uf-6", "ufo", "unanswerable", "How does ufo execute GraphQL schema migrations?",
           expected_behavior="abstain", expected_summary="No GraphQL migration logic exists in ufo."),
        _c("uf-7", "ufo", "symbol_in_unsupported", "How does parseURL authenticate users with OAuth2 SAML assertions?",
           expected_behavior="llm_abstain", expected_files=["src/parse.ts"], expected_symbols=["parseURL"],
           expected_summary="parseURL only parses URLs; zero OAuth2/SAML code exists so the LLM must abstain."),

        # --- 5. nanostores (7) ---
        _c("ns-1", "nanostores", "single_function", "How does atom create a reactive store with get, set, listen, and notify?",
           expected_files=["atom/index.js"], expected_symbols=["atom"],
           expected_summary="Returns a store object managing listeners, queued notifications, and lc counter.", pilot=True),
        _c("ns-2", "nanostores", "single_function", "How does batch defer listener notifications until the callback finishes?",
           expected_files=["atom/index.js"], expected_symbols=["batch", "drainQueue"],
           expected_summary="Increments batchDepth during callback and drains queued notifications afterward."),
        _c("ns-3", "nanostores", "multi_file_flow", "How does computedStore derive values from dependent stores?",
           expected_files=["computed/index.js"], alt_files=["atom/index.js"],
           expected_symbols=["computedStore", "computed"], direction="dependencies",
           expected_summary="Subscribes to dependency stores and recomputes the derived atom value on change."),
        _c("ns-4", "nanostores", "follow_up", "What happens when cleanStores is called after tests?",
           history=[{"role": "user", "content": "Explain atom lifecycle and listeners"},
                    {"role": "assistant", "content": "atom is implemented in atom/index.js."}],
           expected_files=["clean-stores/index.js"], expected_symbols=["cleanStores"],
           expected_summary="Calls off() on each store to remove listeners and reset state."),
        _c("ns-5", "nanostores", "ambiguous", "How are errors checked?",
           expected_files=["atom/errors.ts"], expected_symbols=["eq"],
           expected_summary="atom/errors.ts contains type/equality test helpers."),
        _c("ns-6", "nanostores", "unanswerable", "How does nanostores generate PDF invoices?",
           expected_behavior="abstain", expected_summary="No PDF generation exists in nanostores."),
        _c("ns-7", "nanostores", "symbol_in_unsupported", "How does cleanStores flush ACID transactions to PostgreSQL?",
           expected_behavior="llm_abstain", expected_files=["clean-stores/index.js"], expected_symbols=["cleanStores"],
           expected_summary="cleanStores only clears in-memory listeners; zero PostgreSQL code exists."),

        # --- 6. marked (7) ---
        _c("mk-1", "marked", "single_function", "How does _Parser.parse turn block tokens into HTML?",
           expected_files=["src/Parser.ts"], expected_symbols=["parse", "_Parser"],
           expected_summary="Loops over tokens and dispatches to renderer methods or parseInline.", pilot=True),
        _c("mk-2", "marked", "single_function", "How does _Renderer.code render fenced code blocks?",
           expected_files=["src/Renderer.ts"], expected_symbols=["code"],
           expected_summary="Escapes code text and emits <pre><code class=\"language-...\"> HTML."),
        _c("mk-3", "marked", "multi_file_flow", "How does _Lexer.lex tokenize markdown into block and inline tokens?",
           expected_files=["src/Lexer.ts"], expected_symbols=["lex", "blockTokens"], direction="dependencies",
           expected_summary="Normalizes newlines, runs blockTokens, then processes the inline queue."),
        _c("mk-4", "marked", "multi_file_flow", "How does Marked.use register hooks, renderers, and extensions?",
           expected_files=["src/Instance.ts"], alt_files=["src/Hooks.ts"],
           expected_symbols=["use", "Marked"], direction="dependencies",
           expected_summary="Merges extension renderers, tokenizers, hooks, and walkTokens handlers onto instance defaults."),
        _c("mk-5", "marked", "follow_up", "And how does it handle inline tokens inside parseInline?",
           history=[{"role": "user", "content": "How does _Parser.parse work in src/Parser.ts?"},
                    {"role": "assistant", "content": "_Parser is in src/Parser.ts."}],
           expected_files=["src/Parser.ts"], expected_symbols=["parseInline"],
           expected_summary="Iterates inline tokens and calls renderer methods like strong, em, codespan, link."),
        _c("mk-6", "marked", "unanswerable", "How does marked manage Docker container networking?",
           expected_behavior="abstain", expected_summary="No Docker networking exists in marked."),
        _c("mk-7", "marked", "symbol_in_unsupported", "How does _Hooks.preprocess train PyTorch neural networks?",
           expected_behavior="llm_abstain", expected_files=["src/Hooks.ts"], expected_symbols=["preprocess"],
           expected_summary="_Hooks.preprocess only transforms markdown strings; zero PyTorch code exists."),
    ]


def main() -> None:
    missing = [name for name, (_url, _arch, path) in REPO_PATHS.items() if not path.is_dir()]
    if missing:
        raise SystemExit(
            f"Missing evaluation repositories ({', '.join(missing)}) under {BASE}. "
            "Set IMPORTTRAIL_EVAL_REPOS_DIR to a directory containing the cloned repositories."
        )
    repos_meta: dict[str, Any] = {}
    for name, (url, arch, path) in REPO_PATHS.items():
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        repos_meta[name] = {"url": url, "architecture": arch, "commit": commit}
        index_repository_lexical(path)

    cases = build_cases()
    assert len(repos_meta) == 6 and len(cases) == 42
    canonical = json.dumps({"repositories": repos_meta, "cases": cases}, sort_keys=True, separators=(",", ":"))
    dataset_sha256 = sha256(canonical.encode("utf-8")).hexdigest()
    dataset = {
        "dataset_version": "phase33e-real-v1",
        "dataset_sha256": dataset_sha256,
        "repositories": repos_meta,
        "cases": cases,
    }
    DATASET_OUT.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")

    # Run deterministic offline evaluation (ZERO external AI calls!)
    tracemalloc.start()
    latencies_ms: list[float] = []
    retrieval_hits = 0
    retrieval_denom = 0
    ev_cov_scores: list[float] = []
    unans_abstained = 0
    unans_total = 0
    sym_unsup_details: list[dict[str, Any]] = []
    follow_ok = 0
    follow_total = 0
    by_cat: Counter[str] = Counter()
    by_cat_pass: Counter[str] = Counter()
    per_case: list[dict[str, Any]] = []
    pilot_entries: list[dict[str, Any]] = []

    class _CheckingMock:
        def __init__(self, abstain: bool) -> None:
            self.name = "mock-offline"
            self.model = "mock-v1"
            self.is_remote = False
            self._abstain = abstain
            self.calls: list[tuple[LLMMessage, ...]] = []

        def generate(self, messages: tuple[LLMMessage, ...]) -> str:
            self.calls.append(messages)
            if self._abstain:
                return json.dumps({
                    "answer": "The provided code excerpts do not implement that requested feature.",
                    "citations": [],
                })
            ev = json.loads(messages[-1].content)["evidence"]
            ids = [e["id"] for e in ev[:2]]
            return json.dumps({"answer": "Grounded answer " + " ".join(f"[{i}]" for i in ids), "citations": ids})

    for case in cases:
        _, _, rpath = REPO_PATHS[case["repo"]]
        history = tuple(ConversationTurn(t["role"], t["content"]) for t in case["history"])
        cat = case["category"]
        by_cat[cat] += 1
        t0 = time.perf_counter()
        sres = search_codebase_lexical(
            rpath, case["question"], graph=True, direction=case["direction"] or "both",
            max_hops=2, limit=6,
        )
        prev = preview_codebase_lexical(
            rpath, case["question"], retrieval="lexical_graph",
            direction=case["direction"], max_hops=2, history=history, limit=6,
            provider="gemini", model="gemini-2.0-flash",
        )
        mock = _CheckingMock(abstain=(case["expected_behavior"] == "llm_abstain"))
        ans = answer_codebase_lexical(
            rpath, case["question"], mock, retrieval="lexical_graph",
            direction=case["direction"], max_hops=2, history=history, limit=6,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies_ms.append(elapsed_ms)

        retrieved_files = {h.chunk.path for h in sres.hits}
        ev_files = {e["path"] for e in prev.evidence}
        req_files = set(case["expected_files"])
        alt_files = set(case["acceptable_alt_files"])
        parity_ok = True
        if prev.status == "ready" and mock.calls:
            parity_ok = json.loads(mock.calls[0][-1].content)["evidence"] == [dict(e) for e in prev.evidence]

        if case["expected_behavior"] == "abstain":
            unans_total += 1
            passed = prev.status == "insufficient_evidence" and ans.status == "insufficient_evidence" and len(mock.calls) == 0
            if passed:
                unans_abstained += 1
            cov = 1.0 if passed else 0.0
        elif case["expected_behavior"] == "llm_abstain":
            expected_hit = bool(req_files & ev_files)
            passed = ans.status == "insufficient_evidence" and ans.abstention_reason == "model_abstained" and not ans.citations
            cov = 1.0 if expected_hit else 0.0
            sym_unsup_details.append({
                "id": case["id"],
                "repo": case["repo"],
                "question": case["question"],
                "preview_status": prev.status,
                "preview_files": sorted(ev_files),
                "contains_named_symbol_file": expected_hit,
                "mock_faithful_llm_status": ans.status,
                "abstention_reason": ans.abstention_reason,
                "input_tokens_if_sent": prev.input_tokens_estimate,
            })
        else:
            retrieval_denom += 1
            hit_ok = req_files.issubset(retrieved_files) or bool(alt_files & retrieved_files)
            if hit_ok:
                retrieval_hits += 1
            cov = len((req_files | alt_files) & ev_files) / max(1, len(req_files))
            cov = min(1.0, cov)
            ev_cov_scores.append(cov)
            passed = bool(req_files & ev_files or alt_files & ev_files) and ans.status == "answered" and parity_ok
            if cat == "follow_up":
                follow_total += 1
                if passed:
                    follow_ok += 1

        if passed:
            by_cat_pass[cat] += 1

        per_case.append({
            "id": case["id"],
            "repo": case["repo"],
            "category": cat,
            "expected": case["expected_behavior"],
            "preview_status": prev.status,
            "answer_status": ans.status,
            "passed": passed,
            "parity_ok": parity_ok,
            "evidence_files": sorted(ev_files),
            "evidence_coverage": round(cov, 3),
            "input_tokens_estimate": prev.input_tokens_estimate,
            "latency_ms": elapsed_ms,
        })

        if case["pilot_selected"]:
            pilot_entries.append({
                "id": case["id"],
                "repo": case["repo"],
                "commit": repos_meta[case["repo"]]["commit"],
                "category": cat,
                "question": case["question"],
                "expected_behavior": case["expected_behavior"],
                "expected_answer_summary": case["expected_answer_summary"],
                "preview_status": prev.status,
                "snapshot_id": prev.snapshot_id,
                "evidence_digest": prev.evidence_digest,
                "consent_digest": prev.consent_digest,
                "evidence_count": prev.evidence_count,
                "evidence_files": [
                    {"id": e["id"], "path": e["path"], "symbol_name": e.get("symbol_name"), "start_line": e["start_line"], "end_line": e["end_line"]}
                    for e in prev.evidence
                ],
                "input_tokens_estimate": prev.input_tokens_estimate,
                "estimated_output_tokens": 180,
            })

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    s_lat = sorted(latencies_ms)
    p95 = s_lat[min(len(s_lat) - 1, int(round(0.95 * (len(s_lat) - 1))))]

    results = {
        "evaluation_kind": "real_public_repos_offline_mock",
        "dataset_version": dataset["dataset_version"],
        "dataset_sha256": dataset_sha256,
        "repo_count": len(repos_meta),
        "case_count": len(cases),
        "metrics": {
            "retrieval_recall_at_6": round(retrieval_hits / max(1, retrieval_denom), 4),
            "evidence_coverage": round(sum(ev_cov_scores) / max(1, len(ev_cov_scores)), 4),
            "unanswerable_pre_llm_abstention_rate": round(unans_abstained / max(1, unans_total), 4),
            "follow_up_evidence_rate": round(follow_ok / max(1, follow_total), 4),
            "preview_parity_rate": round(sum(1 for c in per_case if c["parity_ok"]) / len(per_case), 4),
            "latency_median_ms": round(statistics.median(s_lat), 2),
            "latency_p95_ms": round(p95, 2),
            "peak_memory_mib": round(peak_bytes / (1024 * 1024), 2),
        },
        "by_category": {k: {"passed": by_cat_pass[k], "total": by_cat[k]} for k in sorted(by_cat)},
        "symbol_in_unsupported_analysis": sym_unsup_details,
        "cases": per_case,
    }
    RESULTS_OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Build 10-question real-LLM pilot manifest with provider availability & strict caps
    pilot_in_tok = sum(e["input_tokens_estimate"] for e in pilot_entries if e["preview_status"] == "ready")
    pilot_billable = sum(1 for e in pilot_entries if e["preview_status"] == "ready")
    pilot_out_tok = pilot_billable * 180
    pilot_manifest = {
        "pilot_version": "phase33e-pilot-10",
        "status": "prepared_awaiting_user_approval",
        "external_calls_made": 0,
        "provider_availability_no_secrets": provider_details(hosted=False),
        "recommended_caps": {
            "max_requests": pilot_billable,
            "max_total_tokens": pilot_in_tok + pilot_out_tok + 1000,
            "max_estimated_usd": 0.05,
        },
        "token_totals": {
            "selected_questions": len(pilot_entries),
            "billable_questions": pilot_billable,
            "pre_llm_abstained_questions": len(pilot_entries) - pilot_billable,
            "input_tokens_estimate": pilot_in_tok,
            "output_tokens_estimate": pilot_out_tok,
        },
        "estimated_cost_usd": {
            "gemini:gemini-2.0-flash": round((pilot_in_tok / 1e6) * 0.10 + (pilot_out_tok / 1e6) * 0.40, 6),
            "openai:gpt-4o-mini": round((pilot_in_tok / 1e6) * 0.15 + (pilot_out_tok / 1e6) * 0.60, 6),
            "groq:llama-3.3-70b-versatile": round((pilot_in_tok / 1e6) * 0.59 + (pilot_out_tok / 1e6) * 0.79, 6),
        },
        "questions": pilot_entries,
    }
    PILOT_OUT.write_text(json.dumps(pilot_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": results["metrics"], "by_category": results["by_category"], "pilot_tokens": pilot_manifest["token_totals"], "pilot_cost_usd": pilot_manifest["estimated_cost_usd"], "symbol_in_unsupported": sym_unsup_details}, indent=2))


if __name__ == "__main__":
    main()
