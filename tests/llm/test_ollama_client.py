import json
from urllib.error import URLError
from urllib.request import Request

import pytest

from llm.ollama_client import OllamaClient


class FakeHTTPResponse:
    """Fake HTTP response for testing."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_client_initialization() -> None:
    """Test Ollama client configuration."""

    client = OllamaClient(
        base_url="http://localhost:11434/",
        model_name="qwen2.5:3b",
    )

    assert client.base_url == "http://localhost:11434"
    assert client.model_name == "qwen2.5:3b"


def test_generate(monkeypatch) -> None:
    """Test successful Ollama generation."""

    def fake_urlopen(
        request: Request,
        timeout: float,
    ) -> FakeHTTPResponse:
        assert request.full_url == ("http://localhost:11434/api/chat")
        assert timeout == 120.0

        body = json.loads(request.data.decode("utf-8"))

        assert body["model"] == "qwen2.5:3b"
        assert body["stream"] is False
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"

        return FakeHTTPResponse(
            {"message": {"content": "RAG retrieves relevant context."}}
        )

    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(
        base_url="http://localhost:11434",
        model_name="qwen2.5:3b",
    )

    result = client.generate(
        system_prompt="You are a helpful assistant.",
        user_prompt="What is RAG?",
    )

    assert result == "RAG retrieves relevant context."


def test_empty_system_prompt() -> None:
    """Test rejection of an empty system prompt."""

    client = OllamaClient()

    with pytest.raises(ValueError):
        client.generate(
            system_prompt="   ",
            user_prompt="What is RAG?",
        )


def test_empty_user_prompt() -> None:
    """Test rejection of an empty user prompt."""

    client = OllamaClient()

    with pytest.raises(ValueError):
        client.generate(
            system_prompt="You are helpful.",
            user_prompt="   ",
        )


def test_invalid_url() -> None:
    """Test rejection of an empty Ollama URL."""

    with pytest.raises(ValueError):
        OllamaClient(base_url="   ")


def test_invalid_model() -> None:
    """Test rejection of an empty model name."""

    with pytest.raises(ValueError):
        OllamaClient(model_name="   ")


def test_invalid_timeout() -> None:
    """Test rejection of an invalid timeout."""

    with pytest.raises(ValueError):
        OllamaClient(timeout=0)


def test_connection_error(monkeypatch) -> None:
    """Test Ollama connection failure handling."""

    def fake_urlopen(
        request: Request,
        timeout: float,
    ):
        raise URLError("Connection refused")

    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        fake_urlopen,
    )

    client = OllamaClient()

    with pytest.raises(
        RuntimeError,
        match="Could not connect to Ollama",
    ):
        client.generate(
            system_prompt="System",
            user_prompt="Question",
        )


def test_invalid_response(monkeypatch) -> None:
    """Test handling of an invalid Ollama response."""

    def fake_urlopen(
        request: Request,
        timeout: float,
    ) -> FakeHTTPResponse:
        return FakeHTTPResponse(
            {
                "unexpected": "response",
            }
        )

    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        fake_urlopen,
    )

    client = OllamaClient()

    with pytest.raises(
        RuntimeError,
        match="invalid response",
    ):
        client.generate(
            system_prompt="System",
            user_prompt="Question",
        )


def test_empty_response(monkeypatch) -> None:
    """Test handling of an empty Ollama response."""

    def fake_urlopen(
        request: Request,
        timeout: float,
    ) -> FakeHTTPResponse:
        return FakeHTTPResponse(
            {
                "message": {
                    "content": "   ",
                }
            }
        )

    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        fake_urlopen,
    )

    client = OllamaClient()

    with pytest.raises(
        RuntimeError,
        match="empty response",
    ):
        client.generate(
            system_prompt="System",
            user_prompt="Question",
        )
