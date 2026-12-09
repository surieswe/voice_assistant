import pytest

from ingestion.metadata import DocumentChunk
from rag.context_builder import ContextBuilder


def create_chunk(
    chunk_id: str,
    text: str,
    file_name: str = "sample.pdf",
    page_number: int | None = 1,
) -> DocumentChunk:
    """Create a sample document chunk."""

    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        text=text,
        chunk_index=0,
        metadata={
            "file_name": file_name,
            "file_type": "pdf",
            "page_number": page_number,
        },
    )


def test_format_chunk() -> None:
    """Test formatting a chunk with source metadata."""

    chunk = create_chunk(
        "chunk-1",
        "RAG combines retrieval and generation.",
    )

    result = ContextBuilder.format_chunk(chunk, 1)

    assert "[1]" in result
    assert "sample.pdf" in result
    assert "Page: 1" in result
    assert "RAG combines retrieval and generation." in result


def test_format_chunk_without_page() -> None:
    """Test formatting when page number is unavailable."""

    chunk = create_chunk(
        "chunk-2",
        "Sample content.",
        page_number=None,
    )

    result = ContextBuilder.format_chunk(chunk, 1)

    assert "sample.pdf" in result
    assert "Page:" not in result


def test_build_context() -> None:
    """Test building context from multiple chunks."""

    chunks = [
        create_chunk("1", "First document content."),
        create_chunk("2", "Second document content."),
    ]

    builder = ContextBuilder()

    context = builder.build_context(chunks)

    assert "First document content." in context
    assert "Second document content." in context
    assert "sample.pdf" in context


def test_empty_chunks() -> None:
    """Test empty chunk handling."""

    builder = ContextBuilder()

    assert builder.build_context([]) == ""


def test_context_character_limit() -> None:
    """Test that context respects the configured limit."""

    chunks = [
        create_chunk("1", "A" * 100),
        create_chunk("2", "B" * 100),
    ]

    builder = ContextBuilder(max_context_chars=150)

    context = builder.build_context(chunks)

    assert len(context) <= 150


def test_invalid_context_limit() -> None:
    """Test rejection of invalid context limits."""

    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=0)
