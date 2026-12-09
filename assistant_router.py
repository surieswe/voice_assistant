"""Route questions between document RAG and the NLP domain model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agent.agentic_rag import AgenticRAG
from llm.ollama_client import OllamaClient


class AssistantRouter:
    """Route questions between document RAG and the NLP model."""

    def __init__(
        self,
        agent: AgenticRAG,
        has_documents: Callable[[], bool],
        nlp_model_name: str = "voice-assistant-nlp",
    ) -> None:
        self.agent = agent
        self.has_documents = has_documents
        self.nlp_client = OllamaClient(
            model_name=nlp_model_name,
            timeout=300.0,
        )

    def invoke(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Answer using RAG when documents exist, otherwise NLP model."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()

        if self.has_documents():
            try:
                return self.agent.invoke(
                    question,
                    chat_history=chat_history or [],
                )
            except TypeError:
                return self.agent.invoke(question)

        answer = self.nlp_client.generate(
            system_prompt=(
                "You are an NLP domain assistant. "
                "Answer questions about Natural Language Processing "
                "clearly, accurately, and concisely. "
                "Use examples when helpful. "
                "You are specialized in NLP topics including "
                "tokenization, stemming, lemmatization, "
                "named entity recognition, embeddings, transformers, "
                "language models, information retrieval, RAG, "
                "LLMs, text classification, sequence labeling, "
                "machine translation, summarization, and related "
                "Natural Language Processing concepts. "
                "Do not claim that information came from an uploaded "
                "document."
            ),
            user_prompt=self._build_nlp_prompt(
                question,
                chat_history,
            ),
        )

        return {
            "question": question,
            "answer": answer,
            "citations": [],
            "retrieved_chunks": [],
            "retrieved_contexts": [],
            "contexts": [],
        }

    @staticmethod
    def _build_nlp_prompt(
        question: str,
        chat_history: list[dict[str, str]] | None,
    ) -> str:
        """Build an NLP prompt while preserving recent conversation context."""

        if not chat_history:
            return question

        history_lines: list[str] = []

        for message in chat_history[-6:]:
            role = message.get("role", "user")
            content = message.get("content", "").strip()

            if content:
                history_lines.append(
                    f"{role.capitalize()}: {content}"
                )

        if not history_lines:
            return question

        history = "\n".join(history_lines)

        return (
            "Conversation history:\n"
            f"{history}\n\n"
            "Current question:\n"
            f"{question}"
        )