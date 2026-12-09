from embeddings.embedding_model import EmbeddingModel


class EmbeddingFactory:
    """Factory for creating embedding models."""

    @staticmethod
    def create(
        model_name: str | None = None,
        device: str | None = None,
    ) -> EmbeddingModel:
        """Create an embedding model."""

        return EmbeddingModel(
            model_name=model_name,
            device=device,
        )
