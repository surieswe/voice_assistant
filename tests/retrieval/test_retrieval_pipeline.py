from types import SimpleNamespace

import pytest

from ingestion.metadata import DocumentChunk
from retrieval.retrieval_config import RetrievalConfig
from retrieval.retrieval_pipeline import RetrievalPipeline


class FakeVectorStore:
    """Fake semantic vector store."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        self.chunks = chunks
        return len(chunks)

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SimpleNamespace]:
        """Return results in Qdrant-compatible format."""

        return [
            SimpleNamespace(
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata,
                }
            )
            for chunk in self.chunks[:limit]
        ]


class FakeBM25Retriever:
    """Fake BM25 retriever."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []

    def index(
        self,
        chunks: list[DocumentChunk],
    ) -> None:
        self.chunks = chunks

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        return self.chunks[:top_k]


class FakeReranker:
    """Fake reranker."""

    def rerank(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int | None = None,
    ) -> list[DocumentChunk]:
        return list(reversed(chunks))[:top_k]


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


@pytest.fixture
def chunks() -> list[DocumentChunk]:
    """Provide sample document chunks."""

    return [
        create_chunk("1", "Python programming"),
        create_chunk("2", "Vector databases"),
    ]


def test_index_chunks(
    chunks: list[DocumentChunk],
) -> None:
    """Test indexing chunks in both stores."""

    vector_store = FakeVectorStore()
    bm25 = FakeBM25Retriever()

    pipeline = RetrievalPipeline(
        config=RetrievalConfig(
            use_reranker=False,
        ),
        vector_store=vector_store,
        bm25_retriever=bm25,
    )

    count = pipeline.index(chunks)

    assert count == 2
    assert len(vector_store.chunks) == 2
    assert len(bm25.chunks) == 2


def test_retrieve_chunks(
    chunks: list[DocumentChunk],
) -> None:
    """Test hybrid retrieval and reranking."""

    vector_store = FakeVectorStore()
    bm25 = FakeBM25Retriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        config=RetrievalConfig(),
        vector_store=vector_store,
        bm25_retriever=bm25,
        reranker=reranker,
    )

    pipeline.index(chunks)

    results = pipeline.retrieve(
        "Python programming",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "2"


def test_empty_query() -> None:
    """Test rejection of empty queries."""

    pipeline = RetrievalPipeline.__new__(
        RetrievalPipeline,
    )

    pipeline.config = RetrievalConfig()

    with pytest.raises(ValueError):
        pipeline.retrieve("   ")


def test_empty_index() -> None:
    """Test handling of empty document collections."""

    pipeline = RetrievalPipeline(
        config=RetrievalConfig(
            use_reranker=False,
        ),
        vector_store=FakeVectorStore(),
        bm25_retriever=FakeBM25Retriever(),
    )

    assert pipeline.index([]) == 0


def test_invalid_top_k() -> None:
    """Test rejection of invalid result limits."""

    pipeline = RetrievalPipeline.__new__(
        RetrievalPipeline,
    )

    pipeline.config = RetrievalConfig()

    with pytest.raises(ValueError):
        pipeline.retrieve(
            "Python",
            top_k=0,
        )
