import gc
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from config.settings import settings
from ingestion.metadata import DocumentChunk


def predict_cross_encoder_scores(
    model: Any,
    pairs: list[tuple[str, str]],
) -> Any:
    """Score query-chunk pairs with bounded batch size and OOM fallback."""
    with torch.inference_mode():
        for batch_size in (4, 1):
            try:
                return model.predict(pairs, batch_size=batch_size)
            except TypeError:
                return model.predict(pairs)
            except RuntimeError as exc:
                if "not enough memory" not in str(exc).lower():
                    raise
                gc.collect()
                if batch_size == 1:
                    raise


class Reranker:
    """Rerank retrieved document chunks using a cross-encoder."""

    def __init__(
        self,
        model_name: str | None = None,
        top_k: int | None = None,
    ) -> None:
        """Initialize the cross-encoder reranker."""

        self.model_name = (
            model_name if model_name is not None else settings.reranker_model
        )

        self.top_k = top_k if top_k is not None else settings.top_k_rerank

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        self.model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int | None = None,
    ) -> list[DocumentChunk]:
        """Rank chunks by query-document relevance."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not chunks:
            return []

        result_limit = top_k if top_k is not None else self.top_k

        if result_limit <= 0:
            raise ValueError("top_k must be greater than zero.")

        pairs = [(query, chunk.text) for chunk in chunks]

        try:
            scores = predict_cross_encoder_scores(self.model, pairs)
        except RuntimeError as exc:
            if "not enough memory" in str(exc).lower():
                return chunks[:result_limit]
            raise

        ranked_chunks = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        return [chunk for chunk, _ in ranked_chunks[:result_limit]]
