from datetime import datetime

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata associated with a source document."""

    document_id: str
    file_name: str
    file_path: str
    file_type: str
    file_size: int

    page_count: int = 0
    page_number: int | None = None

    ingested_at: datetime
    content_hash: str


class Document(BaseModel):
    """Normalized document representation."""

    document_id: str
    text: str
    metadata: DocumentMetadata


class DocumentChunk(BaseModel):
    """A chunk generated from a document."""

    chunk_id: str
    document_id: str
    text: str

    chunk_index: int

    metadata: dict = Field(default_factory=dict)

    @property
    def source(self) -> str:
        """Return the original document name."""
        return self.metadata.get(
            "file_name",
            "unknown",
        )

    @property
    def page_number(self) -> int | None:
        """Return the source page number."""
        return self.metadata.get("page_number")
