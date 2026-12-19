"""Tests for graph adaptation and bounded cycle reporting."""

from pathlib import Path

from importtrail import analyze_repository
from importtrail.api import graph_view
from importtrail.api.serve import main


def test_graph_keeps_occurrences_on_one_edge(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text("import './b';\nexport * from './b';", encoding="utf-8")
    (tmp_path / "b.js").write_text("", encoding="utf-8")

    payload = graph_view.graph_payload(analyze_repository(tmp_path))

    assert len(payload["edges"]) == 1
    assert len(payload["edges"][0]["occurrences"]) == 2
    assert payload["cycles"] == []


def test_cycle_limit_is_reported(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "a.js").write_text("import './b';\nimport './c';", encoding="utf-8")
    (tmp_path / "b.js").write_text("import './a';", encoding="utf-8")
    (tmp_path / "c.js").write_text("import './a';", encoding="utf-8")
    monkeypatch.setattr(graph_view, "MAX_CYCLES", 1)

    payload = graph_view.graph_payload(analyze_repository(tmp_path))

    assert len(payload["cycles"]) == 1
    assert payload["cycles_truncated"] is True


def test_server_binds_only_to_loopback(monkeypatch) -> None:
    calls: list[tuple[str, str, int]] = []
    monkeypatch.setattr(
        "importtrail.api.serve.uvicorn.run",
        lambda app, host, port: calls.append((app, host, port)),
    )

    main()

    assert calls == [("importtrail.api.app:app", "127.0.0.1", 8000)]


def test_server_rejects_multiple_workers_for_in_memory_state(monkeypatch) -> None:
    import pytest
    monkeypatch.setenv("IMPORTTRAIL_WORKERS", "2")
    with pytest.raises(ValueError, match="in-memory"):
        main()
