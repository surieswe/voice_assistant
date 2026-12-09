"""Tests for agent state definitions."""

from agent.state import AgentState


def test_agent_state_accepts_question() -> None:
    """Agent state should accept a user question."""
    state: AgentState = {
        "question": "What is RAG?",
    }

    assert state["question"] == "What is RAG?"


def test_agent_state_accepts_retrieval_data() -> None:
    """Agent state should accept retrieval metadata."""
    state: AgentState = {
        "question": "What is RAG?",
        "retrieval_attempts": 1,
        "needs_retrieval": True,
        "error": None,
    }

    assert state["retrieval_attempts"] == 1
    assert state["needs_retrieval"] is True
    assert state["error"] is None
