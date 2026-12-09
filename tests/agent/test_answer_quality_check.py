"""Tests for the answer quality checking node."""

from agent.nodes.answer_quality_check import answer_quality_check_node
from rag.citation_parser import Citation


def test_answer_quality_check_accepts_valid_answer() -> None:
    state = {
        "answer": "RAG retrieves relevant information.",
        "citations": [
            Citation(
                source="rag.txt",
                page=1,
            )
        ],
        "error": None,
    }

    result = answer_quality_check_node(state)

    assert result["error"] is None


def test_answer_quality_check_rejects_empty_answer() -> None:
    state = {
        "answer": "   ",
        "citations": [
            Citation(
                source="rag.txt",
                page=1,
            )
        ],
        "error": None,
    }

    result = answer_quality_check_node(state)

    assert result["error"] == "Answer cannot be empty."


def test_answer_quality_check_rejects_missing_citations() -> None:
    state = {
        "answer": "RAG retrieves relevant information.",
        "citations": [],
        "error": None,
    }

    result = answer_quality_check_node(state)

    assert result["error"] == (
        "Answer quality check failed: no valid citations."
    )


def test_answer_quality_check_preserves_existing_error() -> None:
    state = {
        "answer": "RAG retrieves relevant information.",
        "citations": [],
        "error": "Answer contains invalid citations.",
    }

    result = answer_quality_check_node(state)

    assert result["error"] == "Answer contains invalid citations."
