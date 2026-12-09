"""Tests for retrieval routing logic."""

from agent.edges.retrieval_edges import route_after_relevance


def test_route_after_relevance_retrieves_when_needed() -> None:
    state = {
        "needs_retrieval": True,
    }

    assert route_after_relevance(state) == "retrieve"


def test_route_after_relevance_builds_context_when_ready() -> None:
    state = {
        "needs_retrieval": False,
    }

    assert route_after_relevance(state) == "build_context"
