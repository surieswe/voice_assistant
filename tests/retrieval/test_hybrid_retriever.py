import pytest

from ingestion.metadata import DocumentChunk
from retrieval.hybrid_retriever import HybridRetriever


def create_chunk(
    chunk_id: str,
    text: str,
) -> DocumentChunk:
    """Create a test chunk."""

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


def test_reciprocal_rank_fusion() -> None:
    """Test combining two ranked lists."""

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60

    chunk_a = create_chunk("a", "Python programming")
    chunk_b = create_chunk("b", "Vector databases")
    chunk_c = create_chunk("c", "Machine learning")

    results = retriever.reciprocal_rank_fusion(
        [
            [chunk_a, chunk_b],
            [chunk_a, chunk_c],
        ]
    )

    assert len(results) == 3
    assert results[0].chunk_id == "a"


def test_rrf_empty_lists() -> None:
    """Test fusion with empty result lists."""

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60

    results = retriever.reciprocal_rank_fusion([[], []])

    assert results == []


def test_invalid_rrf_k() -> None:
    """Test invalid RRF constant."""

    with pytest.raises(ValueError):
        HybridRetriever(rrf_k=0)


def test_invalid_search_query() -> None:
    """Test rejection of empty queries."""

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60

    with pytest.raises(ValueError):
        retriever.search("   ")


def test_invalid_top_k() -> None:
    """Test rejection of invalid top_k."""

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60

    with pytest.raises(ValueError):
        retriever.search("Python", top_k=0)
