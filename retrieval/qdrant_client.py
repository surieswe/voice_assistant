from qdrant_client import QdrantClient as QdrantSDKClient
from qdrant_client.http import models

from config.settings import settings


class QdrantClient:
    """Manage the application's Qdrant connection."""

    def __init__(
        self,
        client: QdrantSDKClient | None = None,
    ) -> None:
        """Initialize the Qdrant client."""

        if client is not None:
            self.client = client
        else:
            self.client = QdrantSDKClient(
                url=settings.qdrant_url,
            )

    def collection_exists(
        self,
        collection_name: str | None = None,
    ) -> bool:
        """Check whether a collection exists."""

        name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection
        )

        return self.client.collection_exists(name)

    def create_collection(
        self,
        vector_size: int,
        collection_name: str | None = None,
    ) -> None:
        """Create a cosine-similarity collection."""

        name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection
        )

        if self.collection_exists(name):
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def ensure_collection(
        self,
        vector_size: int,
        collection_name: str | None = None,
    ) -> None:
        """Create the collection when it does not exist."""

        self.create_collection(
            vector_size=vector_size,
            collection_name=collection_name,
        )

    def get_collection(
        self,
        collection_name: str | None = None,
    ) -> models.CollectionInfo:
        """Return collection information."""

        name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection
        )

        return self.client.get_collection(name)

    def delete_collection(
        self,
        collection_name: str | None = None,
    ) -> None:
        """Delete a collection."""

        name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection
        )

        self.client.delete_collection(name)
