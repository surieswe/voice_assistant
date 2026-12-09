"""Relevance grading node for the agentic RAG workflow."""

from agent.state import AgentState
from ingestion.metadata import DocumentChunk
from retrieval.reranker import predict_cross_encoder_scores


class RelevanceGrader:
    """Grade retrieved chunks using a cross-encoder model."""

    def __init__(
        self,
        reranker,
        minimum_score: float = -2.0,
    ) -> None:
        if not -100 <= minimum_score <= 100:
            raise ValueError("minimum_score must be between -100 and 100.")

        self.reranker = reranker
        self.minimum_score = minimum_score

    def grade(
        self,
        question: str,
        chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        """Return chunks whose relevance score meets the threshold."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not chunks:
            return []

        pairs = [(question, chunk.text) for chunk in chunks]

        try:
            scores = predict_cross_encoder_scores(self.reranker.model, pairs)
        except RuntimeError as exc:
            if "not enough memory" in str(exc).lower():
                return chunks
            raise

        return [
            chunk
            for chunk, score in zip(
                chunks,
                scores,
                strict=True,
            )
            if float(score) >= self.minimum_score
        ]


def relevance_grading_node(
    state: AgentState,
    grader: RelevanceGrader | None = None,
) -> AgentState:
    """Grade retrieved chunks and retain only relevant context."""

    question = state.get("question", "").strip()
    chunks = state.get("retrieved_chunks", [])

    if not question:
        return {
            **state,
            "error": "Question cannot be empty.",
            "needs_retrieval": False,
        }

    if not chunks:
        return {
            **state,
            "needs_retrieval": True,
            "error": None,
        }

    if grader is None:
        return {
            **state,
            "needs_retrieval": False,
            "error": None,
        }

    try:
        relevant_chunks = grader.grade(
            question,
            chunks,
        )
    except Exception as exc:
        return {
            **state,
            "error": f"Relevance grading failed: {exc}",
            "needs_retrieval": True,
        }

    return {
        **state,
        "retrieved_chunks": relevant_chunks,
        "needs_retrieval": not bool(relevant_chunks),
        "error": None,
    }
