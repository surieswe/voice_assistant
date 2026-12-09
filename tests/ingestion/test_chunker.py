from datetime import datetime, timezone

from ingestion.chunker import DocumentChunker
from ingestion.metadata import (
    Document,
    DocumentMetadata,
)


def test_document_chunker() -> None:
    """Test document chunk generation."""

    metadata = DocumentMetadata(
        document_id="test-document",
        file_name="test.txt",
        file_path="test.txt",
        file_type="txt",
        file_size=100,
        page_count=1,
        page_number=1,
        ingested_at=datetime.now(timezone.utc),
        content_hash="abc123",
    )

    document = Document(
        document_id="test-document",
        text="This is a test document. " * 100,
        metadata=metadata,
    )

    chunker = DocumentChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk.document_id == "test-document"

        assert chunk.chunk_index == index
        assert chunk.text
        assert chunk.source == "test.txt"
