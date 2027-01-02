"""Regression tests for generic architecture/startup-order evidence preservation."""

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


def test_adaptive_budget_preserves_full_token_cap_for_architecture_startup_queries() -> None:
    q_startup = "How are middleware, routers, and handlers ordered at startup?"
    chars, tokens, items = experimental.adaptive_budget(q_startup, max_context_chars=32_000, max_input_tokens=8_000)
    assert chars == 28_000
    assert tokens == 8_000
    assert items == 16

    q_bootstrap = "Trace the application initialization and bootstrap sequence."
    _, b_tokens, _ = experimental.adaptive_budget(q_bootstrap, max_context_chars=32_000, max_input_tokens=8_000)
    assert b_tokens == 8_000

    # Simple single-function queries remain compact.
    q_simple = "What does clamp return?"
    s_chars, s_tokens, s_items = experimental.adaptive_budget(q_simple, max_context_chars=32_000, max_input_tokens=8_000)
    assert (s_chars, s_tokens, s_items) == (16_000, 5_000, 10)

    # Caller's explicit lower ceiling is always respected.
    _, low_tokens, _ = experimental.adaptive_budget(q_startup, max_context_chars=12_000, max_input_tokens=4_000)
    assert low_tokens == 4_000


def test_entrypoint_module_not_starved_at_startup_budget() -> None:
    # Fill ~6,200 budgeted tokens before the entrypoint module (~1,300 budgeted tokens):
    # under the old 7,200 cap the entrypoint was skipped in favor of tiny helpers;
    # under the startup 8,000 cap it packs intact.
    big_a = _mk_chunk("routes/pages.js", 1, 200, None, "module", "a" * 5200)
    big_b = _mk_chunk("routes/api.js", 1, 150, None, "module", "b" * 4000)
    entry = _mk_chunk("bootstrap.js", 1, 90, None, "module", "use(a); use(b); listen();\n" * 60)
    tiny = _mk_chunk("helpers/x.js", 1, 10, "x", "function", "export function x() { return 1; }")

    q = "How are middleware and routes ordered at startup?"
    _chars, tok_cap, max_items = experimental.adaptive_budget(q, max_context_chars=32_000, max_input_tokens=8_000)
    cands = [
        (big_a, "hybrid_seed", (), ("routes/pages.js",), (), ()),
        (big_b, "hybrid_seed", (), ("routes/api.js",), (), ()),
        (entry, "hybrid_seed", (), ("bootstrap.js",), (), ()),
        (tiny, "lexical_match", (), ("helpers/x.js",), (), ()),
    ]
    packed = experimental.pack(
        cands,
        {"middleware", "routes", "ordered", "startup"},
        _chars,
        tok_cap,
        _build_item,
        lambda items: sum(len(i["code"]) for i in items) // 4,
        _excerpt,
        lambda s, multiline=False: s,
        lambda n: int(n * 1.2),
        max_items=max_items,
    )
    assert any(it["path"] == "bootstrap.js" for it, _ in packed)
