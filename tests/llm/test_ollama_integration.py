"""Integration tests for the local Ollama model."""

import os

import pytest

from llm.ollama_client import OllamaClient


@pytest.mark.integration
def test_ollama_generate_real_model() -> None:
    """Verify that the configured Ollama model can generate text."""
    if os.getenv("RUN_OLLAMA_INTEGRATION") != "1":
        pytest.skip(
            "Set RUN_OLLAMA_INTEGRATION=1 to run the Ollama integration test."
        )

    client = OllamaClient()

    response = client.generate(
        system_prompt="You are a helpful assistant.",
        user_prompt="Explain RAG in one short sentence.",
    )

    assert isinstance(response, str)
    assert response.strip()
