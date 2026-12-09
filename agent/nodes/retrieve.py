"""Retrieval node for the agentic RAG workflow."""

from agent.state import AgentState
from retrieval.retrieval_pipeline import RetrievalPipeline

_FOLLOWUP_MARKERS = (
    "it",
    "this",
    "that",
    "these",
    "those",
    "second",
    "first",
    "third",
    "point",
    "above",
    "previous",
    "more detail",
    "elaborate",
    "which page",
)


def _contextualize_retrieval_query(
    question: str,
    chat_history: list[dict[str, str]],
) -> str:
    """Enrich referential follow-up questions with recent topic context."""
    if not chat_history:
        return question

    lower = f" {question.lower()} "
    is_followup = len(question.split()) <= 10 and any(
        f" {marker}" in lower for marker in _FOLLOWUP_MARKERS
    )
    if not is_followup:
        return question

    previous_user = next(
        (
            turn["content"].strip()
            for turn in reversed(chat_history)
            if turn.get("role") == "user" and turn.get("content", "").strip()
        ),
        "",
    )
    if not previous_user:
        return question

    return f"{previous_user} {question}"


class RetrieveNode:
    """Retrieve relevant document chunks for the current question."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        top_k: int | None = None,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.top_k = top_k

    def __call__(self, state: AgentState) -> AgentState:
        question = state.get("question", "").strip()

        if not question:
            raise ValueError("Agent state question cannot be empty.")

        retrieval_query = _contextualize_retrieval_query(
            question,
            state.get("chat_history") or [],
        )

        chunks = self.retrieval_pipeline.retrieve(
            retrieval_query,
            top_k=self.top_k,
        )

        return {
            **state,
            "retrieved_chunks": chunks,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "needs_retrieval": False,
            "error": None,
        }
