import pytest

from rag.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_user_prompt,
)


def test_system_prompt_exists() -> None:
    """Test that system instructions are defined."""

    assert SYSTEM_PROMPT
    assert "provided context" in SYSTEM_PROMPT


def test_user_prompt_template_exists() -> None:
    """Test that the user prompt has required placeholders."""

    assert "{context}" in USER_PROMPT_TEMPLATE
    assert "{question}" in USER_PROMPT_TEMPLATE


def test_build_user_prompt() -> None:
    """Test user prompt generation."""

    prompt = build_user_prompt(
        question="What is RAG?",
        context="RAG combines retrieval with generation.",
    )

    assert "What is RAG?" in prompt
    assert "RAG combines retrieval with generation." in prompt


def test_empty_question() -> None:
    """Test rejection of an empty question."""

    with pytest.raises(ValueError):
        build_user_prompt(
            question="   ",
            context="Some context",
        )


def test_empty_context() -> None:
    """Test rejection of empty context."""

    with pytest.raises(ValueError):
        build_user_prompt(
            question="What is RAG?",
            context="   ",
        )
