"""Tests for the answer generation node."""

from dataclasses import dataclass

from agent.nodes.answer_generation import answer_generation_node


@dataclass
class FakeGeneratedAnswer:
    """Fake generated answer for testing."""

    answer: str


class FakeAnswerGenerator:
    """Fake answer generator."""

    def generate(
        self,
        question: str,
        context: str,
    ) -> FakeGeneratedAnswer:
        return FakeGeneratedAnswer(
            answer=f"Answer to: {question}",
        )


def test_answer_generation_creates_answer() -> None:
    state = {
        "question": "What is RAG?",
        "context": "RAG retrieves relevant documents.",
    }

    result = answer_generation_node(
        state,
        FakeAnswerGenerator(),
    )

    assert result["answer"] == "Answer to: What is RAG?"
    assert result["error"] is None


def test_answer_generation_rejects_empty_question() -> None:
    state = {
        "question": "   ",
        "context": "Some context.",
    }

    result = answer_generation_node(
        state,
        FakeAnswerGenerator(),
    )

    assert result["error"] == "Question cannot be empty."


def test_answer_generation_rejects_empty_context() -> None:
    state = {
        "question": "What is RAG?",
        "context": "   ",
    }

    result = answer_generation_node(
        state,
        FakeAnswerGenerator(),
    )

    assert result["error"] == "Context cannot be empty."


def test_answer_generation_handles_generation_error() -> None:
    class FailingAnswerGenerator:
        def generate(
            self,
            question: str,
            context: str,
        ) -> FakeGeneratedAnswer:
            raise RuntimeError("generation failed")

    state = {
        "question": "What is RAG?",
        "context": "Some context.",
    }

    result = answer_generation_node(
        state,
        FailingAnswerGenerator(),
    )

    assert result["error"] == ("Answer generation failed: generation failed")
