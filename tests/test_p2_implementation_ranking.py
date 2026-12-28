"""Regression tests for P2: route vs core weighting, shared-callee promotion, and non-evicting ordering."""

from pathlib import Path

from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.qa import _order_multifile_candidates
from importtrail.rag.retrieval import _file_role_multiplier
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def test_http_route_handlers_rank_below_core_libs_unless_route_intent() -> None:
    core_w = _file_role_multiplier("src/lib/session.ts", {"authentication"})
    route_w = _file_role_multiplier("src/app/api/orders/[id]/route.ts", {"authentication"})
    assert core_w > route_w
    route_explicit = _file_role_multiplier("src/app/api/orders/[id]/route.ts", {"api", "route"})
    assert route_explicit > 1.0


def test_shared_relevant_callee_promoted_without_promoting_generic_error_helper(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "lib").mkdir(parents=True)
    (repo / "src" / "app" / "api" / "one").mkdir(parents=True)
    (repo / "src" / "app" / "api" / "two").mkdir(parents=True)

    (repo / "src" / "lib" / "auth.ts").write_text(
        "export function verifyTokenSession(token: string) {\n"
        "  if (!token) throw new Error('missing');\n"
        "  return { userId: token.slice(0, 8) };\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "lib" / "responses.ts").write_text(
        "export function makeErrorPayload(msg: string) {\n"
        "  return { ok: false, error: msg };\n"
        "}\n",
        encoding="utf-8",
    )
    for slot in ("one", "two"):
        (repo / "src" / "app" / "api" / slot / "route.ts").write_text(
            "import { verifyTokenSession } from '../../../lib/auth';\n"
            "import { makeErrorPayload } from '../../../lib/responses';\n"
            "export function GET(token: string) {\n"
            "  if (!token) return makeErrorPayload('Authentication required');\n"
            "  return verifyTokenSession(token);\n"
            "}\n",
            encoding="utf-8",
        )

    db = tmp_path / "idx.sqlite"
    index_codebase_lexical(repo, database_path=db)
    with open_lexical_index(repo, database_path=db) as idx:
        report = retrieve_graph(
            idx, "how does authentication work", None,
            direction="dependencies", limit=4, seed_limit=4,
            filter_stop_words=True, require_coverage=True,
        )
    names = [h.chunk.name for h in report.hits]
    assert "verifyTokenSession" in names[:3], f"Expected shared auth callee near top, got {names}"
    assert "makeErrorPayload" not in names[:3], f"Generic helper should not be over-promoted: {names}"


def test_order_multifile_candidates_ignores_graph_context_promotion() -> None:
    class FakeChunk:
        def __init__(self, path: str) -> None:
            self.path = path

    cands = [
        (FakeChunk("a.ts"), "hybrid_seed", (), ("a.ts",), (), ()),
        (FakeChunk("a.ts"), "hybrid_seed", (), ("a.ts",), (), ()),
        (FakeChunk("a.ts"), "hybrid_seed", (), ("a.ts",), (), ()),
        (FakeChunk("generic.ts"), "graph_context", (), ("generic.ts",), (), ()),
        (FakeChunk("b.ts"), "hybrid_seed", (), ("b.ts",), (), ()),
    ]
    reordered = _order_multifile_candidates(cands)
    assert reordered[1][0].path == "b.ts"
    assert reordered[1][1] == "hybrid_seed"
