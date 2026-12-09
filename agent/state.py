"""State definitions for the agentic RAG workflow."""

from typing import TypedDict

from ingestion.metadata import DocumentChunk
from rag.citation_parser import Citation


class AgentState(TypedDict, total=False):
    """Shared state passed between agentic RAG nodes."""

    question: str
    chat_history: list[dict[str, str]]
    retrieved_chunks: list[DocumentChunk]
    context: str
    answer: str
    citations: list[Citation]
    retrieval_attempts: int
    needs_retrieval: bool
    error: str | None
