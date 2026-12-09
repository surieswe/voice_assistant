"""Routing functions for answer validation edges."""

from __future__ import annotations

from typing import Any


def route_after_hallucination_check(state: dict[str, Any]) -> str:
    """Route after hallucination check node.

    Returns 'answer_quality_check' when the answer passes the check,
    or 'retry_retrieval' when an error is present.
    """
    if state.get("error"):
        return "retry_retrieval"
    return "answer_quality_check"


def route_after_quality_check(state: dict[str, Any]) -> str:
    """Route after answer quality check node.

    Returns 'end' when the answer passes the quality check,
    or 'retry_retrieval' when an error is present.
    """
    if state.get("error"):
        return "retry_retrieval"
    return "end"
