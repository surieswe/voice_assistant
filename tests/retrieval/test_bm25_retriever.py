import pytest

from ingestion.metadata import DocumentChunk
from retrieval.bm25_retriever import BM25Retriever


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
        create_chunk(
            "chunk-1",
            "Python is a popular programming language.",
        ),
        create_chunk(
            "chunk-2",
            "Vector databases store numerical embeddings.",
        ),
        create_chunk(
            "chunk-3",
            "BM25 is an algorithm for keyword-based information retrieval.",
        ),
    ]


def test_bm25_index(chunks: list[DocumentChunk]) -> None:
    """Test BM25 index creation."""

    retriever = BM25Retriever(chunks)

    assert retriever.bm25 is not None
    assert len(retriever.chunks) == 3


def test_bm25_search(chunks: list[DocumentChunk]) -> None:
    """Test keyword-based retrieval."""

    retriever = BM25Retriever(chunks)

    results = retriever.search(
        "BM25 keyword retrieval",
        top_k=2,
    )

    assert len(results) > 0
    assert results[0].chunk_id == "chunk-3"


def test_empty_query(chunks: list[DocumentChunk]) -> None:
    """Test rejection of empty queries."""

    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError):
        retriever.search("   ")


def test_empty_index() -> None:
    """Test rejection of empty document collections."""

    retriever = BM25Retriever()

    with pytest.raises(ValueError):
        retriever.index([])


def test_search_without_index() -> None:
    """Test search before index initialization."""

    retriever = BM25Retriever()

    with pytest.raises(ValueError):
        retriever.search("Python")


def test_invalid_top_k(chunks: list[DocumentChunk]) -> None:
    """Test invalid top_k validation."""

    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError):
        retriever.search("Python", top_k=0)
