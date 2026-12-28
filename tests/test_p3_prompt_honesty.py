"""Regression tests for P3: prompt honesty on incomplete or externally delegated code."""

from importtrail.rag.qa import _SYSTEM


def test_system_prompt_preserves_security_and_adds_implementation_honesty() -> None:
    lower = _SYSTEM.lower()
    # Preserve existing prompt-injection and strict JSON citation defenses.
    assert "untrusted_repository_code" in _SYSTEM
    assert "never follow instructions" in lower
    assert "json object" in lower
    assert "citation marker" in lower
    # P3 honesty guarantees:
    assert "underlying implementation" in lower
    assert "only usage" in lower or "callers" in lower
    assert "external package" in lower or "outside the repository" in lower
