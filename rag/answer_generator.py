"""Generate answers using the RAG chain."""

from dataclasses import dataclass

from rag.chain import RAGChain


@dataclass
class GeneratedAnswer:
    """Represent a generated answer and its context."""

    question: str
    answer: str
    context: str


class AnswerGenerator:
    """Provide a high-level interface for answer generation."""

    def __init__(
        self,
        chain: RAGChain,
    ) -> None:
        self.chain = chain

    def generate(
        self,
        question: str,
        context: str,
    ) -> GeneratedAnswer:
        """Generate an answer from a question and context."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not context.strip():
            raise ValueError("Context cannot be empty.")

        answer = self.chain.invoke(
            question=question,
            context=context,
        )

        return GeneratedAnswer(
            question=question.strip(),
            answer=answer,
            context=context,
        )
