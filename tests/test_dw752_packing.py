"""Unit tests for Phase DW-7.5.2 redundancy-aware evidence replacement safety."""

from __future__ import annotations

from importtrail.ml.models import Chunk
from importtrail.rag import experimental


def _mk_chunk(path: str, start: int, end: int, name: str | None, kind: str, text: str) -> Chunk:
    return Chunk(
        id=f"{path}:{start}-{end}:{kind}",
        path=path,
        name=name,
        kind=kind,
        start_line=start,
        end_line=end,
        text=text,
    )


def _build_item(cid, chunk, reason, steps, path, sym_docs, call_edges, code, ranges):
    return {
        "id": cid,
        "path": chunk.path,
        "symbol_name": chunk.name,
        "symbol_kind": chunk.kind,
        "start_line": ranges[0][0],
        "end_line": ranges[-1][1],
        "excerpt_ranges": [[s, e] for s, e in ranges],
        "code": code,
        "reason": reason,
        "graph_evidence": list(steps),
        "call_edges": list(call_edges),
    }


def _excerpt(chunk, _qterms, share):
    return chunk.text[:share], ((chunk.start_line, chunk.end_line),)


def test_dw752_flags_match_approved_defaults() -> None:
    assert experimental._ENABLE_DW752_REDUNDANCY_REPLACE is True
    assert experimental._ENABLE_DW752_ADAPTIVE_ITEMS is False


def test_replacement_never_evicts_graph_chain_or_referenced_unique_symbol() -> None:
    # Fill cap_items=10 with leading chunks + tail chunks that have ZERO novel query terms
    # but DO carry graph_evidence / call_edges / referenced symbol / non-overlapping large body.
    mod_def = _mk_chunk("core.js", 1, 20, None, "module", "const FORMULAS = { exp: (n) => 2 ** n };\nexport default FORMULAS;\n")
    cands = [
        (_mk_chunk("core.js", 21, 40, "compute", "function", "export function compute(x) { return helperRef(x); }"), "hybrid_seed", (), ("core.js",), (), ()),
        (_mk_chunk("a.js", 1, 10, "a1", "function", "export function a1() { return 1; }"), "lexical_match", (), ("a.js",), (), ()),
        (_mk_chunk("b.js", 1, 10, "b1", "function", "export function b1() { return 2; }"), "lexical_match", (), ("b.js",), (), ()),
        (_mk_chunk("c.js", 1, 10, "c1", "function", "export function c1() { return 3; }"), "lexical_match", (), ("c.js",), (), ()),
        (_mk_chunk("d.js", 1, 10, "d1", "function", "export function d1() { return 4; }"), "lexical_match", (), ("d.js",), (), ()),
        (_mk_chunk("e.js", 1, 10, "e1", "function", "export function e1() { return 5; }"), "lexical_match", (), ("e.js",), (), ()),
        # Protected 1: carries verified graph_evidence
        (_mk_chunk("f.js", 1, 10, "f1", "function", "export function f1() { return 6; }"), "graph_context", ({"edge": 1},), ("f.js",), (), ()),
        # Protected 2: referenced directly by core.js::compute()
        (_mk_chunk("f.js", 20, 30, "helperRef", "function", "export function helperRef(x) { return x; }"), "lexical_match", (), ("f.js",), (), ()),
        # Protected 3: large non-overlapping implementation (>15 lines)
        (_mk_chunk("g.js", 1, 30, "gLong", "function", "export function gLong() {\n" + "  return 1;\n" * 20 + "}"), "lexical_match", (), ("g.js",), (), ()),
        (_mk_chunk("g.js", 40, 70, "gPeer", "function", "export function gPeer() {\n" + "  return 2;\n" * 20 + "}"), "lexical_match", (), ("g.js",), (), ()),
        # Candidate module definition for top file core.js (appears after cap_items=10)
        (mod_def, "lexical_match", (), ("core.js",), (), ()),
    ]
    packed = experimental.pack(
        cands, {"compute"}, 20_000, 10_000, _build_item,
        lambda items: sum(len(i["code"]) for i in items) // 4,
        _excerpt, lambda s, multiline=False: s, lambda n: n, max_items=10,
    )
    packed_syms = {it["symbol_name"] for it, _ in packed}
    assert "f1" in packed_syms
    assert "helperRef" in packed_syms
    assert "gLong" in packed_syms
    assert "gPeer" in packed_syms


def test_replacement_evicts_truly_redundant_tiny_helper_for_module_formula() -> None:
    mod_def = _mk_chunk("core.js", 1, 20, None, "module", "const FORMULAS = { exp: (n) => 2 ** n };\nexport default FORMULAS;\n")
    cands = [
        (_mk_chunk("core.js", 21, 40, "compute", "function", "export function compute(x) { return x + 1; }"), "hybrid_seed", (), ("core.js",), (), ()),
        (_mk_chunk("a.js", 1, 10, "a1", "function", "export function a1() { return 1; }"), "lexical_match", (), ("a.js",), (), ()),
        (_mk_chunk("b.js", 1, 10, "b1", "function", "export function b1() { return 2; }"), "lexical_match", (), ("b.js",), (), ()),
        (_mk_chunk("c.js", 1, 10, "c1", "function", "export function c1() { return 3; }"), "lexical_match", (), ("c.js",), (), ()),
        (_mk_chunk("d.js", 1, 10, "d1", "function", "export function d1() { return 4; }"), "lexical_match", (), ("d.js",), (), ()),
        (_mk_chunk("e.js", 1, 10, "e1", "function", "export function e1() { return 5; }"), "lexical_match", (), ("e.js",), (), ()),
        (_mk_chunk("f.js", 1, 10, "f1", "function", "export function f1() { return 6; }"), "lexical_match", (), ("f.js",), (), ()),
        (_mk_chunk("g.js", 1, 10, "g1", "function", "export function g1() { return 7; }"), "lexical_match", (), ("g.js",), (), ()),
        (_mk_chunk("h.js", 1, 10, "h1", "function", "export function h1() { return 8; }"), "lexical_match", (), ("h.js",), (), ()),
        # Unreferenced tiny helper duplicate on h.js (zero novel query terms, no graph edge, <=15 lines)
        (_mk_chunk("h.js", 20, 26, "tinyUnused", "function", "function tinyUnused() { return 0; }"), "lexical_match", (), ("h.js",), (), ()),
        (mod_def, "lexical_match", (), ("core.js",), (), ()),
    ]
    packed = experimental.pack(
        cands, {"compute"}, 20_000, 10_000, _build_item,
        lambda items: sum(len(i["code"]) for i in items) // 4,
        _excerpt, lambda s, multiline=False: s, lambda n: n, max_items=10,
    )
    assert len(packed) == 10
    assert any(it["path"] == "core.js" and it["symbol_kind"] == "module" for it, _ in packed)
    assert all(it["symbol_name"] != "tinyUnused" for it, _ in packed)
    # IDs remain contiguous E1..E10
    assert [it["id"] for it, _ in packed] == [f"E{i}" for i in range(1, 11)]
