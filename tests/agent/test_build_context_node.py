"""Tests for the context-building node."""

from unittest.mock import Mock

from agent.nodes.build_context import BuildContextNode


def test_build_context_node_builds_context() -> None:
    context_builder = Mock()
    context_builder.build_context.return_value = (
        "Source: test.txt\nContent:\nRAG combines retrieval and generation."
    )

    node = BuildContextNode(context_builder)

    state = {
        "retrieved_chunks": [Mock()],
    }

    result = node(state)

    assert result["context"] == (
        "Source: test.txt\nContent:\nRAG combines retrieval and generation."
    )
    context_builder.build_context.assert_called_once_with(
        state["retrieved_chunks"]
    )


def test_build_context_node_handles_no_chunks() -> None:
    context_builder = Mock()
    context_builder.build_context.return_value = ""

    node = BuildContextNode(context_builder)

    state = {
        "retrieved_chunks": [],
    }

    result = node(state)

    assert result["context"] == ""
    context_builder.build_context.assert_called_once_with([])
