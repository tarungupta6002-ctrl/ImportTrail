"""Offline contract tests for the supported chat adapters."""

import pytest

from importtrail.rag import (GeminiProvider, LLMMessage, LLMProviderError,
                             OllamaProvider, OpenAICompatibleProvider)


class Transport:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post_json(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        return self.response


MESSAGES = (LLMMessage("system", "Be precise"), LLMMessage("user", "Question"),
            LLMMessage("assistant", "Prior answer"), LLMMessage("user", "Follow-up"))


def test_ollama_local_payload_and_response():
    transport = Transport({"message": {"content": "local answer"}})
    provider = OllamaProvider("installed-model", transport=transport)
    assert provider.generate(MESSAGES) == "local answer"
    url, headers, payload, timeout = transport.calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert headers == {} and timeout == 60
    assert payload["stream"] is False and payload["model"] == "installed-model"
    assert [message["role"] for message in payload["messages"]] == [
        "system", "user", "assistant", "user"]
    assert not provider.is_remote
    with pytest.raises(ValueError):
        OllamaProvider("model", base_url="https://example.com")


def test_gemini_payload_and_environment_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    transport = Transport({"candidates": [{"content": {"parts": [{"text": "Gemini answer"}]}}]})
    provider = GeminiProvider("gemini-test", transport=transport)
    assert provider.generate(MESSAGES) == "Gemini answer"
    url, headers, payload, _ = transport.calls[0]
    assert url.endswith("/models/gemini-test:generateContent")
    assert headers == {"x-goog-api-key": "secret"}
    assert payload["systemInstruction"]["parts"][0]["text"] == "Be precise"
    assert [item["role"] for item in payload["contents"]] == ["user", "model", "user"]
    assert provider.is_remote


@pytest.mark.parametrize(("name", "base", "key_name"), [
    ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    ("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
])
def test_compatible_providers(monkeypatch, name, base, key_name):
    monkeypatch.setenv(key_name, "private-token")
    transport = Transport({"choices": [{"message": {"content": "answer"}}]})
    provider = OpenAICompatibleProvider(name, "selected-model", transport=transport)
    assert provider.generate(MESSAGES) == "answer"
    url, headers, payload, _ = transport.calls[0]
    assert url == base + "/chat/completions"
    assert headers == {"Authorization": "Bearer private-token"}
    assert payload["messages"][-1] == {"role": "user", "content": "Follow-up"}
    assert payload["stream"] is False and provider.is_remote


def test_missing_key_and_bad_responses_are_safe(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    transport = Transport({"choices": []})
    provider = OpenAICompatibleProvider("openai", "model", transport=transport)
    with pytest.raises(LLMProviderError, match="OPENAI_API_KEY"):
        provider.generate(MESSAGES)
    assert not transport.calls
    monkeypatch.setenv("OPENAI_API_KEY", "private-token")
    with pytest.raises(LLMProviderError, match="unexpected response") as error:
        provider.generate(MESSAGES)
    assert "private-token" not in str(error.value)
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("custom", "model", base_url="http://example.com",
                                 api_key_env="CUSTOM_KEY")
