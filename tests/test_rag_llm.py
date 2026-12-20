"""Offline contract tests for the supported chat adapters."""

import pytest
from urllib.request import ProxyHandler

from importtrail import __version__
from importtrail.rag import (GeminiProvider, LLMMessage, LLMProviderError,
                             OllamaProvider, OpenAICompatibleProvider)
from importtrail.rag.llm import UrllibTransport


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


def test_missing_key_and_bad_responses_are_safe(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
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


@pytest.mark.parametrize(("env_name", "provider"), [
    ("GEMINI_API_KEY", lambda transport: GeminiProvider("model", transport=transport)),
    ("GROQ_API_KEY", lambda transport: OpenAICompatibleProvider("groq", "model",
                                                                 transport=transport)),
])
def test_invalid_header_key_is_rejected_without_exposure(monkeypatch, env_name, provider):
    secret = "private-token\nInjected: header"
    monkeypatch.setenv(env_name, secret)
    transport = Transport({})
    with pytest.raises(LLMProviderError, match="Invalid API key value") as error:
        provider(transport).generate(MESSAGES)
    assert secret not in str(error.value)
    assert error.value.__context__ is None
    assert not transport.calls


def test_loopback_transport_disables_proxy_but_remote_keeps_proxy_discovery(monkeypatch):
    seen = []
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def read(self, _limit):
            return b'{"ok":true}'

    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            return Response()

    def opener(*handlers):
        seen.append(handlers)
        return Opener()

    monkeypatch.setattr("importtrail.rag.llm.build_opener", opener)
    transport = UrllibTransport()
    for url in ("http://127.0.0.1:11434/api/chat",
                "http://localhost:9000/chat/completions",
                "https://[::1]:9000/models/test:generateContent",
                "https://api.example.com/v1/chat/completions"):
        assert transport.post_json(url, {}, {}, 1) == {"ok": True}
    assert all(any(isinstance(handler, ProxyHandler) and handler.proxies == {}
                   for handler in handlers) for handlers in seen[:3])
    assert not any(isinstance(handler, ProxyHandler) for handler in seen[3])
    assert all(request.get_header("User-agent") == f"ImportTrail/{__version__}"
               and request.get_header("Accept") == "application/json"
               for request in requests)


@pytest.mark.parametrize("failure", [ValueError("bad JSON"), RecursionError("too deep")])
def test_transport_normalizes_decoder_failures(monkeypatch, failure):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def read(self, _limit):
            return b"{}"

    class Opener:
        def open(self, request, timeout):
            return Response()

    monkeypatch.setattr("importtrail.rag.llm.build_opener", lambda *_handlers: Opener())
    monkeypatch.setattr("importtrail.rag.llm.json.loads", lambda _body: (_ for _ in ()).throw(failure))
    with pytest.raises(LLMProviderError, match="invalid JSON"):
        UrllibTransport().post_json("http://127.0.0.1:11434/api/chat", {}, {}, 1)
