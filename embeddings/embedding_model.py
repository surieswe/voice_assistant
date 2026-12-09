from typing import Any

import torch
from sentence_transformers import SentenceTransformer

from config.settings import settings


class EmbeddingModel:
    """Generate dense vector embeddings for text."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        """Initialize the embedding model."""

        self.model_name = (
            model_name if model_name is not None else settings.embedding_model
        )

        self.device = (
            device if device is not None else settings.embedding_device
        )

        if self.device == "cpu" and torch.get_num_threads() > 4:
            torch.set_num_threads(4)

        self._model: Any = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""

        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(
                "Embedding model did not return a vector dimension."
            )

        return int(dimension)

    def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for one text."""

        if not text.strip():
            raise ValueError("Cannot generate an embedding for empty text.")

        with torch.inference_mode():
            embedding = self._model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        if hasattr(embedding, "tolist"):
            return embedding.tolist()

        return list(embedding)

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot generate embeddings for empty text.")

        with torch.inference_mode():
            embeddings = self._model.encode(
                texts,
                batch_size=8,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        if hasattr(embeddings, "tolist"):
            return embeddings.tolist()

        return [list(embedding) for embedding in embeddings]
