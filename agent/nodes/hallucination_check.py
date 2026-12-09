"""Hallucination checking node for the agentic RAG workflow."""

from agent.state import AgentState
from rag.citation_parser import CitationParser


def hallucination_check_node(
    state: AgentState,
    citation_parser: CitationParser,
) -> AgentState:
    """Validate answer citations against retrieved sources."""
    answer = state.get("answer", "").strip()
    chunks = state.get("retrieved_chunks", [])

    if not answer:
        return {
            **state,
            "error": "Answer cannot be empty.",
        }

    available_sources = [
        chunk.metadata.get("file_name", "")
        for chunk in chunks
        if chunk.metadata.get("file_name")
    ]

    citations = citation_parser.parse(answer)

    if not citations:
        lower_answer = answer.lower()
        if (
            "couldn't find" in lower_answer
            or "not found" in lower_answer
            or "does not contain" in lower_answer
            or "not contain enough" in lower_answer
        ):
            return {
                **state,
                "citations": [],
                "error": None,
            }
        return {
            **state,
            "citations": [],
            "error": "Answer contains no citations.",
        }

    valid_citations = citation_parser.validate(
        citations,
        available_sources,
    )

    if len(valid_citations) != len(citations):
        return {
            **state,
            "citations": valid_citations,
            "error": "Answer contains invalid citations.",
        }

    return {
        **state,
        "citations": valid_citations,
        "error": None,
    }
