"""Tests for the AgenticRAG public interface."""

from unittest.mock import Mock

import pytest

import agent.agentic_rag as agentic_rag_module
from agent.agentic_rag import AgenticRAG


@pytest.fixture
def dependencies():
    """Create mocked dependencies."""

    return {
        "retrieval_pipeline": Mock(),
        "answer_generator": Mock(),
        "llm": Mock(),
        "citation_parser": Mock(),
        "context_builder": Mock(),
    }


def test_agentic_rag_initializes_graph(
    dependencies,
    monkeypatch,
):
    """Test that AgenticRAG initializes its graph."""

    mock_graph = Mock()
    mock_builder = Mock(return_value=mock_graph)

    monkeypatch.setattr(
        agentic_rag_module,
        "build_agent_graph",
        mock_builder,
    )

    assistant = AgenticRAG(**dependencies)

    assert assistant.graph is mock_graph
    mock_builder.assert_called_once()


def test_agentic_rag_invoke_calls_graph(
    dependencies,
    monkeypatch,
):
    """Test that invoke sends the question to the graph."""

    mock_graph = Mock()
    mock_graph.invoke.return_value = {
        "question": "What is RAG?",
        "answer": "RAG combines retrieval and generation.",
        "error": None,
    }

    monkeypatch.setattr(
        agentic_rag_module,
        "build_agent_graph",
        Mock(return_value=mock_graph),
    )

    assistant = AgenticRAG(**dependencies)

    result = assistant.invoke("  What is RAG?  ")

    assert result["question"] == "What is RAG?"
    assert result["answer"] == "RAG combines retrieval and generation."

    graph_input = mock_graph.invoke.call_args.args[0]

    assert graph_input["question"] == "What is RAG?"
    assert graph_input["retrieval_attempts"] == 0
    assert graph_input["retrieved_chunks"] == []
    assert graph_input["context"] == ""
    assert graph_input["citations"] == []


def test_agentic_rag_query_alias(
    dependencies,
    monkeypatch,
):
    """Test that query delegates to invoke."""

    monkeypatch.setattr(
        agentic_rag_module,
        "build_agent_graph",
        Mock(return_value=Mock()),
    )

    assistant = AgenticRAG(**dependencies)
    assistant.graph.invoke.return_value = {"answer": "Test answer"}

    result = assistant.query("What is RAG?")

    assert result["answer"] == "Test answer"
    assistant.graph.invoke.assert_called_once()


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123],
)
def test_agentic_rag_rejects_invalid_question(
    dependencies,
    monkeypatch,
    question,
):
    """Test that invalid questions raise ValueError."""

    monkeypatch.setattr(
        agentic_rag_module,
        "build_agent_graph",
        Mock(return_value=Mock()),
    )

    assistant = AgenticRAG(**dependencies)

    with pytest.raises(ValueError, match="Question cannot be empty"):
        assistant.invoke(question)
