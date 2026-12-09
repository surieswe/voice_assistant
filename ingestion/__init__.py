"""Document ingestion package."""

from ingestion.chunker import DocumentChunker
from ingestion.document_processor import DocumentProcessor
from ingestion.metadata import (
    Document,
    DocumentChunk,
    DocumentMetadata,
)

__all__ = [
    "Document",
    "DocumentChunk",
    "DocumentChunker",
    "DocumentMetadata",
    "DocumentProcessor",
    "IngestionPipeline",
]


def __getattr__(name: str):
    """Load IngestionPipeline lazily to avoid circular imports."""

    if name == "IngestionPipeline":
        from ingestion.ingestion_pipeline import IngestionPipeline

        return IngestionPipeline

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
