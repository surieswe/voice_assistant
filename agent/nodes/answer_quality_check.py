"""Answer quality checking node for the agentic RAG workflow."""

from agent.state import AgentState


def answer_quality_check_node(state: AgentState) -> AgentState:
    """Check whether the generated answer is acceptable."""
    answer = state.get("answer", "").strip()
    citations = state.get("citations", [])
    error = state.get("error")

    if error:
        return {
            **state,
            "error": error,
        }

    if not answer:
        return {
            **state,
            "error": "Answer cannot be empty.",
        }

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
                "error": None,
            }
        return {
            **state,
            "error": "Answer quality check failed: no valid citations.",
        }

    return {
        **state,
        "error": None,
    }
