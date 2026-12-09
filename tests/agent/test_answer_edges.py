"""Tests for answer routing logic."""

from agent.edges.answer_edges import (
    route_after_hallucination_check,
    route_after_quality_check,
)


def test_hallucination_check_routes_valid_answer() -> None:
    state = {"error": None}

    assert route_after_hallucination_check(state) == "answer_quality_check"


def test_hallucination_check_routes_invalid_answer() -> None:
    state = {"error": "Invalid citations."}

    assert route_after_hallucination_check(state) == "retry_retrieval"


def test_quality_check_routes_valid_answer() -> None:
    state = {"error": None}

    assert route_after_quality_check(state) == "end"


def test_quality_check_routes_invalid_answer() -> None:
    state = {"error": "Quality check failed."}

    assert route_after_quality_check(state) == "retry_retrieval"
