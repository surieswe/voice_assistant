import pytest

from ingestion.metadata import DocumentChunk
from retrieval.reranker import Reranker


class FakeCrossEncoder:
    """Fake cross-encoder for unit testing."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        """Return deterministic relevance scores."""

        return [0.9 if "python" in text.lower() else 0.2 for _, text in pairs]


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


@pytest.fixture
def reranker() -> Reranker:
    """Create a reranker with a fake model."""

    instance = Reranker.__new__(Reranker)
    instance.top_k = 2
    instance.model = FakeCrossEncoder()

    return instance


def test_rerank(reranker: Reranker) -> None:
    """Test relevance-based reranking."""

    chunks = [
        create_chunk("1", "Vector databases"),
        create_chunk("2", "Python programming"),
        create_chunk("3", "Machine learning"),
    ]

    results = reranker.rerank(
        "Explain Python",
        chunks,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "2"


def test_empty_chunks(reranker: Reranker) -> None:
    """Test empty input."""

    assert reranker.rerank("Python", []) == []


def test_empty_query(reranker: Reranker) -> None:
    """Test empty query validation."""

    with pytest.raises(ValueError):
        reranker.rerank("   ", [])


def test_invalid_top_k() -> None:
    """Test invalid top_k validation."""

    with pytest.raises(ValueError):
        Reranker(top_k=0)


def test_custom_top_k(reranker: Reranker) -> None:
    """Test custom result limit."""

    chunks = [
        create_chunk("1", "Vector databases"),
        create_chunk("2", "Python programming"),
        create_chunk("3", "Machine learning"),
    ]

    results = reranker.rerank(
        "Explain Python",
        chunks,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk_id == "2"
