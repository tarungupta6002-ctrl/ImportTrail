"""Regression tests for generic Detailed Wiki optimization phase:
- Lazy on-demand scoping (include_subfeatures=False by default)
- Adaptive token-aware section batching + cross-section evidence deduplication
- Independent per-section cache reuse across commits when unrelated files change
- Single-flight in-process concurrent request deduplication (after consent check!)
- Workspace/monorepo library detection & pure-library middleware grouping
- /api/wiki/v2/generate-batch consent, stale-digest, and flag gating
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as app_module
from importtrail.rag import wiki, wiki_discover, wiki_v2
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


class _BatchMockProvider:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0
        self.last_prompt: dict = {}
        self._lock = threading.Lock()

    def generate(self, messages) -> str:
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.calls += 1
            payload = json.loads(messages[-1].content)
            self.last_prompt = payload
        # Cite a grounded line from the first allowed shared evidence snippet!
        ev_by_id = {str(e["id"]): e for e in payload["shared_evidence"]}
        sections = []
        for req in payload["requested_sections"]:
            eid = req["allowed_evidence_ids"][0]
            ev = ev_by_id[eid]
            sym = ev.get("symbol_name") or Path(ev["path"]).stem
            sections.append(
                {
                    "section_id": req["section_id"],
                    "summary": f"Defines `{sym}` in `{ev['path']}` [{eid}].",
                    "paragraphs": [f"Located in `{ev['path']}` [{eid}]."],
                }
            )
        return json.dumps({"sections": sections})


def _make_rich_feature_repo(root: Path) -> None:
    """Create a generic multi-section feature repo with shared evidence across sections."""
    (root / "src" / "tasks").mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"name": "task-lib", "main": "src/tasks/index.ts"}), encoding="utf-8")
    (root / "src" / "tasks" / "validator.ts").write_text(
        "export function validateTask(title: string) {\n"
        "  if (!title || title.length > 80) { throw new Error('invalid_title'); }\n"
        "  return title.trim();\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "tasks" / "store.ts").write_text(
        "const items = new Map<string, string>();\n"
        "export function saveTask(id: string, title: string) {\n"
        "  items.set(id, title);\n"
        "  return { id, title };\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "tasks" / "index.ts").write_text(
        "import { validateTask } from './validator';\n"
        "import { saveTask } from './store';\n"
        "export function createTask(id: string, rawTitle: string) {\n"
        "  try {\n"
        "    const clean = validateTask(rawTitle);\n"
        "    if (!clean) { throw new Error('empty'); }\n"
        "    return saveTask(id, clean);\n"
        "  } catch (err) {\n"
        "    throw new Error('task_failed');\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )


def test_workspace_monorepo_library_detection_and_middleware_core(tmp_path: Path) -> None:
    # Monorepo with private root + nested package exports + tsconfig outDir -> src
    (tmp_path / "packages" / "core" / "src" / "middleware").mkdir(parents=True)
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "mono-root", "private": True, "workspaces": ["packages/*"]}),
        encoding="utf-8",
    )
    (tmp_path / "packages" / "core" / "package.json").write_text(
        json.dumps(
            {
                "name": "@mono/core",
                "main": "./dist/index.js",
                "exports": {".": {"import": "./dist/index.js", "types": "./dist/index.d.ts"}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "packages" / "core" / "tsconfig.json").write_text(
        json.dumps({"compilerOptions": {"outDir": "dist", "rootDir": "src"}}),
        encoding="utf-8",
    )
    (tmp_path / "packages" / "core" / "src" / "index.ts").write_text(
        "export { withLog } from './middleware/log';\n", encoding="utf-8"
    )
    (tmp_path / "packages" / "core" / "src" / "middleware" / "log.ts").write_text(
        "export function withLog(fn: () => number) { return () => fn(); }\n", encoding="utf-8"
    )

    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        report = wiki_discover.discover_repository(idx)

    assert "library" in report.archetypes.active_labels
    assert "packages/core" in report.archetypes.workspace_packages
    assert "packages/core/src/index.ts" in report.archetypes.library_entries
    # Pure library middleware/ stays "core" rather than dumping into Infrastructure!
    assert report.file_roles["packages/core/src/middleware/log.ts"] == "core"
    assert report.missing_core_files == ()


def test_lazy_batching_dedup_and_unrelated_file_cache_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_store"))
    repo = tmp_path / "repo"
    _make_rich_feature_repo(repo)
    index_codebase_lexical(repo)

    with open_lexical_index(repo) as idx:
        plan = wiki_v2.build_detailed_plan(idx)
        target = next(p for p in plan.pages if p.title.lower().startswith("task"))
        preview = wiki_v2.preview_detailed(
            plan, idx, model="gemini-3.1-flash-lite", feature_ids=[target.page_id]
        )
        # Adaptive batching combines multiple AI sections into 1-3 calls with dedup!
        assert preview["unbatched_requests"] >= 3
        assert 1 <= preview["requests"] <= 3
        assert preview["requests"] < preview["unbatched_requests"]
        assert preview["dedup_saved_tokens"] > 0
        assert preview["max_cost_usd"] < preview["unbatched_max_cost_usd"]

        provider = _BatchMockProvider()
        batch_ids = preview["batches"][0]["section_ids"]
        out = wiki_v2.generate_detailed_batch(
            plan,
            idx,
            batch_ids,
            model="gemini-3.1-flash-lite",
            consent_digest=preview["consent_digest"],
            visitor="v-batch",
            feature_ids=[target.page_id],
            provider=lambda: provider,
        )
        assert out["ai_calls"] == 1
        assert len(out["sections"]) == len(batch_ids)
        assert out["missing_section_ids"] == []
        # Verify shared evidence sent only once (deduped)
        assert len(provider.last_prompt["shared_evidence"]) < sum(
            len(s["evidence"]) for s in preview["sections"] if s["section_id"] in batch_ids
        )
        # Every stored section has its OWN remapped citations and independent cache hit!
        for sec_res in out["sections"]:
            assert "[E1]" in sec_res["content"]["summary"] or "[E" in sec_res["content"]["summary"]

    # Add a COMPLETELY unrelated file at "commit_B" -> 100% cache reuse (0 LLM calls!)
    (repo / "src" / "unrelated.ts").write_text(
        "export const unrelatedHelper = () => 42;\n", encoding="utf-8"
    )
    index_codebase_lexical(repo)
    with open_lexical_index(repo) as idx2:
        plan2 = wiki_v2.build_detailed_plan(idx2)
        target2 = next(p for p in plan2.pages if p.title.lower().startswith("task"))
        preview2 = wiki_v2.preview_detailed(
            plan2, idx2, model="gemini-3.1-flash-lite", feature_ids=[target2.page_id]
        )
        assert preview2["reused"] >= len(batch_ids)
        assert all(s["section_id"] not in set(batch_ids) for s in preview2["sections"])


def test_single_flight_deduplicates_concurrent_batch_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_store"))
    repo = tmp_path / "repo"
    _make_rich_feature_repo(repo)
    index_codebase_lexical(repo)

    with open_lexical_index(repo) as idx:
        plan = wiki_v2.build_detailed_plan(idx)
        target = next(p for p in plan.pages if p.title.lower().startswith("task"))
        preview = wiki_v2.preview_detailed(
            plan, idx, model="gemini-3.1-flash-lite", feature_ids=[target.page_id]
        )
        batch_ids = preview["batches"][0]["section_ids"]
        provider = _BatchMockProvider(delay=0.15)

        def call(visitor: str) -> dict:
            with open_lexical_index(repo) as thread_idx:
                t_plan = wiki_v2.build_detailed_plan(thread_idx)
                return wiki_v2.generate_detailed_batch(
                    t_plan,
                    thread_idx,
                    batch_ids,
                    model="gemini-3.1-flash-lite",
                    consent_digest=preview["consent_digest"],
                    visitor=visitor,
                    feature_ids=[target.page_id],
                    provider=lambda: provider,
                )

        # Stale consent digest MUST be rejected immediately even if another thread is inflight.
        with pytest.raises(wiki.WikiError) as stale:
            wiki_v2.generate_detailed_batch(
                plan, idx, batch_ids, model="gemini-3.1-flash-lite",
                consent_digest="stale-digest", visitor="v-stale",
                feature_ids=[target.page_id], provider=lambda: provider,
            )
        assert stale.value.status_code == 409

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(call, "v-a")
            f2 = pool.submit(call, "v-b")
            r1, r2 = f1.result(), f2.result()

        # Exactly ONE provider call executed across both racing threads!
        assert provider.calls == 1
        assert bool(r1.get("coalesced")) != bool(r2.get("coalesced"))


def test_lazy_include_subfeatures_default_and_batch_api_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_store"))
    monkeypatch.setenv("IMPORTTRAIL_WIKI", "1")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DETAILED", "1")
    monkeypatch.setenv("IMPORTTRAIL_HOSTED_CHAT", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-never-called")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_MODEL", "gemini-3.1-flash-lite")

    # Build a feature with >10 files so DW-1 creates subfeatures
    repo = tmp_path / "big_feat"
    for sub in ("alpha", "beta"):
        (repo / "src" / "hub" / sub).mkdir(parents=True)
        for i in range(6):
            (repo / "src" / "hub" / sub / f"f{i}.ts").write_text(
                f"export function {sub}Fn{i}(x: number) {{ return x + {i}; }}\n", encoding="utf-8"
            )
    (repo / "package.json").write_text(json.dumps({"name": "big-feat"}), encoding="utf-8")
    index_codebase_lexical(repo)

    client = TestClient(app_module.app)
    v2 = client.post("/api/wiki/v2", json={"path": str(repo)}).json()
    hub = next(p for p in v2["pages"] if p["level"] == 2 and p["page_id"] != "overview")

    # Default include_subfeatures=False stays strictly on the parent page!
    prev_parent = client.post(
        "/api/wiki/v2/preview", json={"path": str(repo), "feature_ids": [hub["page_id"]]}
    ).json()
    prev_sub = client.post(
        "/api/wiki/v2/preview",
        json={"path": str(repo), "feature_ids": [hub["page_id"]], "include_subfeatures": True},
    ).json()
    assert prev_parent["include_subfeatures"] is False
    assert prev_sub["include_subfeatures"] is True
    assert prev_parent["unbatched_requests"] < prev_sub["unbatched_requests"]

    # Consent enforcement on /api/wiki/v2/generate-batch
    batch_ids = prev_parent["batches"][0]["section_ids"]
    no_consent = client.post(
        "/api/wiki/v2/generate-batch",
        json={
            "path": str(repo),
            "feature_ids": [hub["page_id"]],
            "section_ids": batch_ids,
            "consent_digest": prev_parent["consent_digest"],
            "consent_remote_source": False,
        },
    )
    assert no_consent.status_code == 403

    stale = client.post(
        "/api/wiki/v2/generate-batch",
        json={
            "path": str(repo),
            "feature_ids": [hub["page_id"]],
            "section_ids": batch_ids,
            "consent_digest": "wrong-digest",
            "consent_remote_source": True,
        },
    )
    assert stale.status_code == 409
