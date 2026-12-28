"""Regression tests for P1: general-purpose morphology, concept groups, and unsupported rejection."""

from importtrail.rag.retrieval import _concept_groups, _stem_token, extract_query_terms


def test_stemmer_handles_common_engineering_derivations() -> None:
    assert _stem_token("authentication") == _stem_token("authenticated")
    assert _stem_token("initialization") == _stem_token("initialize")
    assert _stem_token("normalization") == _stem_token("normalize")
    assert _stem_token("validation") == _stem_token("validate")
    assert _stem_token("serialization") == _stem_token("serialize")
    assert _stem_token("tokenization") == _stem_token("tokenize")


def test_concept_groups_keep_equivalents_in_one_group() -> None:
    groups, labels = _concept_groups("how does authentication works")
    assert labels == ["authentication"]
    assert len(groups) == 1
    assert {"auth", "authentication", "authenticated"} <= groups[0]
    terms = {t.lower() for t in extract_query_terms("how does authentication works")}
    assert "auth" in terms


def test_single_identifier_queries_skip_equivalents() -> None:
    terms = extract_query_terms("getAuthenticatedUser")
    assert "getAuthenticatedUser" in terms
    assert "auth" not in {t.lower() for t in terms}


def test_unsupported_concepts_stay_distinct_for_coverage_rejection() -> None:
    groups, labels = _concept_groups("how does Kubernetes Helm rollback work")
    assert labels == ["kubernetes", "helm", "rollback"]
    assert len(groups) == 3
    groups2, labels2 = _concept_groups("how are requests executed across modules")
    assert labels2 == ["requests"]
