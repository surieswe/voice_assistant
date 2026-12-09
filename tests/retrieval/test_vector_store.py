from qdrant_client import QdrantClient as QdrantSDKClient

from ingestion.metadata import DocumentChunk
from retrieval.qdrant_client import QdrantClient
from retrieval.vector_store import VectorStore


class FakeEmbeddingModel:
    """Fake embedding model for vector-store tests."""

    @property
    def dimension(self) -> int:
        """Return the fake vector dimension."""
        return 4

    def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """Return a deterministic embedding."""

        if not text.strip():
            raise ValueError("empty text")

        if "retrieval" in text.lower():
            return [1.0, 0.0, 0.0, 0.0]

        return [0.0, 1.0, 0.0, 0.0]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Return deterministic embeddings."""

        return [self.embed_text(text) for text in texts]


def create_vector_store() -> VectorStore:
    """Create an in-memory vector store."""
    sdk_client = QdrantSDKClient(
        location=":memory:",
    )

    qdrant = QdrantClient(
        client=sdk_client,
    )

    return VectorStore(
        qdrant_client=qdrant,
        embedding_model=FakeEmbeddingModel(),
    )


def create_chunk(
    chunk_id: str,
    text: str,
) -> DocumentChunk:
    """Create a test document chunk."""
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        text=text,
        chunk_index=0,
        metadata={
            "file_name": "test.txt",
            "file_type": "txt",
            "page_number": 1,
        },
    )


def test_add_chunks() -> None:
    """Test storing document chunks."""
    store = create_vector_store()

    chunks = [
        create_chunk(
            "chunk-1",
            "Retrieval augmented generation.",
        ),
        create_chunk(
            "chunk-2",
            "Vector databases store embeddings.",
        ),
    ]

    count = store.add_chunks(chunks)

    assert count == 2


def test_search() -> None:
    """Test semantic vector search."""
    store = create_vector_store()

    chunks = [
        create_chunk(
            "chunk-1",
            "Retrieval augmented generation.",
        ),
        create_chunk(
            "chunk-2",
            "Vector databases store embeddings.",
        ),
    ]

    store.add_chunks(chunks)

    results = store.search(
        "What is retrieval augmented generation?",
        limit=2,
    )

    assert len(results) == 2
    assert results[0].payload is not None
    assert results[0].payload["chunk_id"] == "chunk-1"


def test_empty_search_query() -> None:
    """Verify empty search queries are rejected."""
    store = create_vector_store()

    try:
        store.search("   ")
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError for empty query.")
