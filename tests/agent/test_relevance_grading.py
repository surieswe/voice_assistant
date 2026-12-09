"""Tests for the relevance grading node."""

from agent.nodes.relevance_grading import relevance_grading_node


def test_relevance_grading_accepts_retrieved_chunks() -> None:
    state = {
        "question": "What is RAG?",
        "retrieved_chunks": [
            {
                "text": "RAG combines retrieval with generation.",
            }
        ],
    }

    result = relevance_grading_node(state)

    assert result["needs_retrieval"] is False
    assert result["error"] is None


def test_relevance_grading_requests_retrieval_when_empty() -> None:
    state = {
        "question": "What is RAG?",
        "retrieved_chunks": [],
    }

    result = relevance_grading_node(state)

    assert result["needs_retrieval"] is True
    assert result["error"] is None


def test_relevance_grading_rejects_empty_question() -> None:
    state = {
        "question": "   ",
        "retrieved_chunks": [],
    }

    result = relevance_grading_node(state)

    assert result["needs_retrieval"] is False
    assert result["error"] == "Question cannot be empty."
