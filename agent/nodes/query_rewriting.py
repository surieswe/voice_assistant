"""Query rewriting node for the agentic RAG workflow."""

from typing import Protocol

from agent.state import AgentState


class QueryRewriter(Protocol):
    """Interface for rewriting retrieval queries."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a rewritten query."""
        ...


def query_rewriting_node(
    state: AgentState,
    llm: QueryRewriter,
) -> AgentState:
    """Rewrite the question to improve retrieval results."""
    question = state.get("question", "").strip()

    if not question:
        return {
            **state,
            "error": "Question cannot be empty.",
        }

    system_prompt = (
        "You are a search query optimization assistant. "
        "Rewrite the user's question into a concise search query "
        "that improves document retrieval. Preserve its original "
        "meaning. Return only the rewritten query."
    )

    user_prompt = f"Original question:\n{question}\n\nRewritten search query:"

    try:
        rewritten_question = llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        ).strip()
    except Exception as exc:
        return {
            **state,
            "error": f"Query rewriting failed: {exc}",
        }

    if not rewritten_question:
        return {
            **state,
            "error": "Query rewriting returned an empty result.",
        }

    return {
        **state,
        "question": rewritten_question,
        "needs_retrieval": True,
        "error": None,
    }
