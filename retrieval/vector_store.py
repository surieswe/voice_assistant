"""Store and search document chunks in Qdrant."""

from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client.http import models

from config.settings import settings
from embeddings.embedding_model import EmbeddingModel
from ingestion.metadata import DocumentChunk
from retrieval.qdrant_client import QdrantClient


class VectorStore:
    """Store and search document chunks in Qdrant."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        """Initialize the vector store."""

        self.qdrant = (
            qdrant_client if qdrant_client is not None else QdrantClient()
        )

        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else EmbeddingModel()
        )

        self.collection_name = settings.qdrant_collection

        self.qdrant.ensure_collection(
            vector_size=self.embedding_model.dimension,
            collection_name=self.collection_name,
        )

    @staticmethod
    def _build_document_filter(
        document_id: str | Sequence[str],
    ) -> models.Filter:
        """Build a Qdrant filter for one or multiple document IDs."""
        if isinstance(document_id, str):
            condition = models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        else:
            doc_ids = [str(doc_id) for doc_id in document_id]
            condition = models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=doc_ids),
            )
        return models.Filter(must=[condition])

    def delete_document(
        self,
        document_id: str,
    ) -> None:
        """Delete all vector points belonging to a single document."""
        if not document_id:
            return
        try:
            if not self.qdrant.collection_exists(self.collection_name):
                return
            self.qdrant.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=self._build_document_filter(document_id)
                ),
            )
        except Exception:
            pass

    def clear(self) -> None:
        """Clear all stored vectors and reset the Qdrant collection."""
        try:
            if self.qdrant.collection_exists(self.collection_name):
                self.qdrant.delete_collection(self.collection_name)
        except Exception:
            pass

        self.qdrant.ensure_collection(
            vector_size=self.embedding_model.dimension,
            collection_name=self.collection_name,
        )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Convert a chunk ID into a deterministic UUID."""

        return str(uuid5(NAMESPACE_URL, chunk_id))

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        """Embed and store document chunks."""

        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_model.embed_texts(texts)

        points: list[models.PointStruct] = []

        for chunk, embedding in zip(
            chunks,
            embeddings,
            strict=True,
        ):
            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "chunk_index": chunk.chunk_index,
                **chunk.metadata,
            }

            points.append(
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=embedding,
                    payload=payload,
                )
            )

        self.qdrant.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        return len(points)

    def search(
        self,
        query: str,
        limit: int | None = None,
        document_id: str | Sequence[str] | None = None,
    ) -> list[models.ScoredPoint]:
        """Search Qdrant with an optional document filter."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if (
            document_id is not None
            and not isinstance(document_id, str)
            and len(document_id) == 0
        ):
            return []

        top_k = limit if limit is not None else settings.top_k_semantic

        query_vector = self.embedding_model.embed_text(query)

        query_filter = None

        if document_id is not None:
            query_filter = self._build_document_filter(document_id)

        response = self.qdrant.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        return response.points

    def get_document_chunks(
        self,
        document_id: str | Sequence[str],
    ) -> list[DocumentChunk]:
        """Retrieve all chunks from one or more documents in source order."""

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        query_filter = self._build_document_filter(document_id)

        chunks: list[DocumentChunk] = []
        offset = None

        while True:
            records, next_offset = self.qdrant.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for record in records:
                payload = record.payload or {}

                chunks.append(
                    DocumentChunk(
                        chunk_id=payload["chunk_id"],
                        document_id=payload["document_id"],
                        text=payload["text"],
                        chunk_index=payload["chunk_index"],
                        metadata={
                            key: value
                            for key, value in payload.items()
                            if key
                            not in {
                                "chunk_id",
                                "document_id",
                                "text",
                                "chunk_index",
                            }
                        },
                    )
                )

            if next_offset is None:
                break

            offset = next_offset

        return sorted(
            chunks,
            key=lambda chunk: (
                int(chunk.metadata.get("page_number") or 0),
                chunk.chunk_index,
            ),
        )
