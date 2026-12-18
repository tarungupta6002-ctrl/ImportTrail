"""Local dotenv loading never prints or evaluates provider secrets."""

import json
import os

from fastapi.testclient import TestClient

from importtrail.api.app import app
from importtrail.rag.config import load_local_env
from importtrail.rag.llm import GeminiProvider, LLMMessage, OpenAICompatibleProvider
from importtrail.rag.service import provider_status


class Transport:
    def __init__(self, response):
        self.response = response
        self.headers = None

    def post_json(self, _url, headers, _payload, _timeout):
        self.headers = headers
        return self.response


def test_known_keys_load_from_local_env_without_exposing_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("UNRELATED_SECRET", raising=False)
    (tmp_path / ".env").write_text(
        "# local configuration\nGEMINI_API_KEY='gemini-test-secret'\n"
        "GROQ_API_KEY=groq-test-secret\nUNRELATED_SECRET=ignored\n", encoding="utf-8")

    status = provider_status()
    assert status["gemini"] and status["groq"]
    assert "UNRELATED_SECRET" not in os.environ
    assert "test-secret" not in json.dumps(status)
    response = TestClient(app).get("/api/rag/providers")
    assert response.json()["gemini"] and response.json()["groq"]
    assert "test-secret" not in response.text

    gemini = Transport({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    groq = Transport({"choices": [{"message": {"content": "ok"}}]})
    messages = (LLMMessage("user", "test"),)
    assert GeminiProvider("test-model", transport=gemini).generate(messages) == "ok"
    assert OpenAICompatibleProvider("groq", "test-model", transport=groq).generate(messages) == "ok"
    assert gemini.headers == {"x-goog-api-key": "gemini-test-secret"}
    assert groq.headers == {"Authorization": "Bearer groq-test-secret"}


def test_existing_environment_wins_and_values_are_not_evaluated(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "already-set")
    monkeypatch.setenv("GROQ_API_KEY", "")
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=from-file\nGROQ_API_KEY=$(do-not-execute)\n", encoding="utf-8")
    load_local_env(tmp_path / ".env")
    assert os.environ["GEMINI_API_KEY"] == "already-set"
    assert os.environ["GROQ_API_KEY"] == "$(do-not-execute)"


def test_missing_file_and_empty_values_do_not_configure_provider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    load_local_env()
    (tmp_path / ".env").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    assert provider_status()["gemini"] is False
