"""Routing functions for retrieval edges."""

from __future__ import annotations

from typing import Any


def route_after_relevance(state: dict[str, Any]) -> str:
    """Route after relevance grading node.

    Returns 'retrieve' when more retrieval is needed,
    or 'build_context' when retrieved chunks are relevant enough.
    """
    if state.get("needs_retrieval", False):
        return "retrieve"
    return "build_context"
