"""Context-building node for the agentic RAG workflow."""

from agent.state import AgentState
from rag.context_builder import ContextBuilder


class BuildContextNode:
    """Build prompt context from retrieved document chunks."""

    def __init__(self, context_builder: ContextBuilder) -> None:
        self.context_builder = context_builder

    def __call__(self, state: AgentState) -> AgentState:
        """Build context from retrieved chunks."""
        chunks = state.get("retrieved_chunks", [])

        context = self.context_builder.build_context(chunks)

        return {
            **state,
            "context": context,
            "error": None,
        }
