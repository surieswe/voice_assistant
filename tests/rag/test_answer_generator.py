import pytest

from rag.answer_generator import (
    AnswerGenerator,
    GeneratedAnswer,
)


class FakeRAGChain:
    """Fake RAG chain for testing."""

    def invoke(
        self,
        question: str,
        context: str,
    ) -> str:
        return f"Generated answer for: {question}"


def test_generate_answer() -> None:
    """Test successful answer generation."""

    generator = AnswerGenerator(FakeRAGChain())

    result = generator.generate(
        question="What is RAG?",
        context="RAG combines retrieval and generation.",
    )

    assert isinstance(result, GeneratedAnswer)
    assert result.question == "What is RAG?"
    assert result.answer == "Generated answer for: What is RAG?"
    assert result.context == "RAG combines retrieval and generation."


def test_empty_question() -> None:
    """Test rejection of an empty question."""

    generator = AnswerGenerator(FakeRAGChain())

    with pytest.raises(ValueError):
        generator.generate(
            question="   ",
            context="Some context.",
        )


def test_empty_context() -> None:
    """Test rejection of empty context."""

    generator = AnswerGenerator(FakeRAGChain())

    with pytest.raises(ValueError):
        generator.generate(
            question="What is RAG?",
            context="   ",
        )


def test_question_is_stripped() -> None:
    """Test whitespace removal from the stored question."""

    generator = AnswerGenerator(FakeRAGChain())

    result = generator.generate(
        question="  What is RAG?  ",
        context="Some context.",
    )

    assert result.question == "What is RAG?"
