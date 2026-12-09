"""Query analysis node for the agentic RAG workflow."""

from agent.state import AgentState


def query_analysis_node(state: AgentState) -> AgentState:
    """Analyze the question and determine whether retrieval is needed."""
    question = state.get("question", "").strip()

    if not question:
        return {
            **state,
            "needs_retrieval": False,
            "error": "Question cannot be empty.",
        }

    return {
        **state,
        "question": question,
        "needs_retrieval": True,
        "retrieval_attempts": state.get("retrieval_attempts", 0),
        "error": None,
    }
