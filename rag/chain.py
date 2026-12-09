"""Connect RAG prompts with a language model."""

from typing import Protocol

from rag.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)


class LanguageModel(Protocol):
    """Interface expected from a language model."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response from the supplied prompts."""
        ...


class RAGChain:
    """Generate context-grounded answers using an LLM."""

    def __init__(
        self,
        llm: LanguageModel,
    ) -> None:
        self.llm = llm

    def invoke(
        self,
        question: str,
        context: str,
    ) -> str:
        """Build prompts and generate an answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not context.strip():
            raise ValueError("Context cannot be empty.")

        user_prompt = build_user_prompt(
            question=question,
            context=context,
        )

        response = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if not isinstance(response, str):
            raise TypeError("Language model response must be a string.")

        if not response.strip():
            raise ValueError("Language model returned an empty response.")

        return response.strip()
