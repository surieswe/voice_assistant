"""Tests for the agentic RAG graph."""

from unittest.mock import Mock

import pytest

from agent.graph import build_agent_graph


@pytest.fixture
def dependencies():
    """Create mocked dependencies for graph tests."""

    retrieval_pipeline = Mock()
    answer_generator = Mock()
    llm = Mock()
    llm.generate.return_value = "What is RAG?"

    citation_parser = Mock()
    context_builder = Mock()

    return {
        "retrieval_pipeline": retrieval_pipeline,
        "answer_generator": answer_generator,
        "llm": llm,
        "citation_parser": citation_parser,
        "context_builder": context_builder,
    }


def test_build_agent_graph_compiles(dependencies):
    """Test that the agent graph compiles successfully."""

    graph = build_agent_graph(**dependencies)

    assert graph is not None


def test_build_agent_graph_rejects_invalid_retry_limit(dependencies):
    """Test that an invalid retry limit raises an error."""

    with pytest.raises(ValueError, match="at least 1"):
        build_agent_graph(
            **dependencies,
            max_retrieval_attempts=0,
        )


def test_graph_handles_empty_question(dependencies):
    """Test that an empty question is handled safely."""

    graph = build_agent_graph(**dependencies)

    result = graph.invoke({"question": "   "})

    assert result["error"] == "Question cannot be empty."
    dependencies["retrieval_pipeline"].retrieve.assert_not_called()


def test_graph_retrieves_for_valid_question(dependencies):
    """Test retrieval retries when no relevant chunks are found."""

    graph = build_agent_graph(**dependencies)

    dependencies["retrieval_pipeline"].retrieve.return_value = []

    result = graph.invoke({"question": "What is RAG?"})

    assert result["question"] == "What is RAG?"

    assert dependencies["retrieval_pipeline"].retrieve.call_count == 3

    assert result["retrieval_attempts"] == 3

    assert result["error"] is not None
