"""Tests for the query analysis node."""

from agent.nodes.query_analysis import query_analysis_node


def test_query_analysis_requires_retrieval() -> None:
    state = {
        "question": "What is retrieval augmented generation?",
    }

    result = query_analysis_node(state)

    assert result["question"] == ("What is retrieval augmented generation?")
    assert result["needs_retrieval"] is True
    assert result["retrieval_attempts"] == 0
    assert result["error"] is None


def test_query_analysis_rejects_empty_question() -> None:
    state = {
        "question": "   ",
    }

    result = query_analysis_node(state)

    assert result["needs_retrieval"] is False
    assert result["error"] == "Question cannot be empty."
