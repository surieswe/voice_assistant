"""Tests for the hallucination checking node."""

from dataclasses import dataclass

from agent.nodes.hallucination_check import hallucination_check_node
from rag.citation_parser import CitationParser


@dataclass
class FakeChunk:
    """Minimal chunk used by the tests."""

    metadata: dict


def test_hallucination_check_accepts_valid_citation() -> None:
    state = {
        "answer": (
            "RAG combines retrieval and generation [source: rag.txt, page: 1]"
        ),
        "retrieved_chunks": [
            FakeChunk(
                metadata={
                    "file_name": "rag.txt",
                }
            )
        ],
    }

    result = hallucination_check_node(
        state,
        CitationParser(),
    )

    assert len(result["citations"]) == 1
    assert result["citations"][0].source == "rag.txt"
    assert result["citations"][0].page == 1
    assert result["error"] is None


def test_hallucination_check_rejects_missing_citations() -> None:
    state = {
        "answer": "RAG combines retrieval and generation.",
        "retrieved_chunks": [
            FakeChunk(
                metadata={
                    "file_name": "rag.txt",
                }
            )
        ],
    }

    result = hallucination_check_node(
        state,
        CitationParser(),
    )

    assert result["citations"] == []
    assert result["error"] == "Answer contains no citations."


def test_hallucination_check_rejects_invalid_source() -> None:
    state = {
        "answer": (
            "RAG combines retrieval and generation "
            "[source: unknown.txt, page: 1]"
        ),
        "retrieved_chunks": [
            FakeChunk(
                metadata={
                    "file_name": "rag.txt",
                }
            )
        ],
    }

    result = hallucination_check_node(
        state,
        CitationParser(),
    )

    assert result["citations"] == []
    assert result["error"] == "Answer contains invalid citations."


def test_hallucination_check_rejects_empty_answer() -> None:
    state = {
        "answer": "   ",
        "retrieved_chunks": [],
    }

    result = hallucination_check_node(
        state,
        CitationParser(),
    )

    assert result["error"] == "Answer cannot be empty."
