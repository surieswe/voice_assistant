"""Tests for the query rewriting node."""

from agent.nodes.query_rewriting import query_rewriting_node


class FakeLLM:
    """Fake language model for testing."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        return "Explain retrieval augmented generation"


def test_query_rewriting_rewrites_question() -> None:
    state = {
        "question": "What exactly is RAG?",
    }

    result = query_rewriting_node(state, FakeLLM())

    assert result["question"] == ("Explain retrieval augmented generation")
    assert result["needs_retrieval"] is True
    assert result["error"] is None


def test_query_rewriting_rejects_empty_question() -> None:
    state = {
        "question": "   ",
    }

    result = query_rewriting_node(state, FakeLLM())

    assert result["error"] == "Question cannot be empty."


def test_query_rewriting_handles_llm_error() -> None:
    class FailingLLM:
        def generate(
            self,
            system_prompt: str,
            user_prompt: str,
        ) -> str:
            raise RuntimeError("Ollama unavailable")

    state = {
        "question": "What is RAG?",
    }

    result = query_rewriting_node(state, FailingLLM())

    assert result["error"] == ("Query rewriting failed: Ollama unavailable")


def test_query_rewriting_handles_empty_llm_response() -> None:
    class EmptyLLM:
        def generate(
            self,
            system_prompt: str,
            user_prompt: str,
        ) -> str:
            return "   "

    state = {
        "question": "What is RAG?",
    }

    result = query_rewriting_node(state, EmptyLLM())

    assert result["error"] == ("Query rewriting returned an empty result.")
