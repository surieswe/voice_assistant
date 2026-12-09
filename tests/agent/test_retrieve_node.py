"""Tests for the retrieval agent node."""

from unittest.mock import Mock

import pytest

from agent.nodes.retrieve import RetrieveNode


def test_retrieve_node_requires_question() -> None:
    """Retrieval should reject an empty question."""
    pipeline = Mock()
    node = RetrieveNode(pipeline)

    with pytest.raises(ValueError, match="question cannot be empty"):
        node({"question": ""})


def test_retrieve_node_updates_state() -> None:
    """Retrieval should add chunks and increment attempts."""
    pipeline = Mock()
    pipeline.retrieve.return_value = ["chunk-1", "chunk-2"]

    node = RetrieveNode(
        retrieval_pipeline=pipeline,
        top_k=5,
    )

    state = {
        "question": "What is RAG?",
        "retrieval_attempts": 0,
        "needs_retrieval": True,
    }

    result = node(state)

    assert result["question"] == "What is RAG?"
    assert result["retrieved_chunks"] == ["chunk-1", "chunk-2"]
    assert result["retrieval_attempts"] == 1
    assert result["needs_retrieval"] is False
    assert result["error"] is None

    pipeline.retrieve.assert_called_once_with(
        "What is RAG?",
        top_k=5,
    )
