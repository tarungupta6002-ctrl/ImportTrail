"""Regression tests for P0: dynamic-path citations and test-d classification."""

from importtrail.rag.qa import AnswerCitation, _PATH_CITATION, _source_marker
from importtrail.rag.retrieval import _is_test_path


def test_source_marker_and_path_citation_handle_dynamic_routes() -> None:
    paths = [
        "src/app/api/orders/[id]/route.ts",
        "src/app/blog/[slug]/page.tsx",
        "src/app/(auth)/[...params]/page.tsx",
        "src/app/[[...catchall]]/route.ts",
        r"src/weird\]name.ts",
    ]
    for path in paths:
        citation = AnswerCitation(
            id="E1",
            path=path,
            start_line=10,
            end_line=25,
            chunk_id=f"{path}:1:1:function",
            reason="hybrid_seed",
            excerpt_ranges=((10, 14), (20, 25)),
        )
        marker = _source_marker(citation)
        assert _PATH_CITATION.fullmatch(marker), f"Failed to match dynamic marker: {marker}"


def test_is_test_path_recognizes_test_d_directories() -> None:
    assert _is_test_path("test-d/hooks.ts") is True
    assert _is_test_path("packages/pkg/test-d/types.ts") is True
    assert _is_test_path("source/types.test-d.ts") is True
    assert _is_test_path("src/lib/auth.ts") is False
    assert _is_test_path("source/core/Ky.ts") is False
