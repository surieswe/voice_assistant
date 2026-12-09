"""End-to-end document ingestion pipeline."""

from pathlib import Path

from ingestion.chunker import DocumentChunker
from ingestion.document_processor import DocumentProcessor
from ingestion.metadata import DocumentChunk


class IngestionPipeline:
    """Load and split documents into retrieval-friendly chunks."""

    def __init__(self) -> None:
        self.processor = DocumentProcessor()
        self.chunker = DocumentChunker()

    def ingest_file(
        self,
        file_path: str | Path,
    ) -> list[DocumentChunk]:
        """Load and chunk a single document."""

        path = Path(file_path)

        documents = self.processor.process(path)

        return self.chunker.chunk_documents(documents)

    def ingest_directory(
        self,
        directory: str | Path,
    ) -> list[DocumentChunk]:
        """Ingest supported files in a directory."""

        directory_path = Path(directory)

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        supported_extensions = {
            ".pdf",
            ".docx",
            ".txt",
        }

        chunks: list[DocumentChunk] = []

        for file_path in directory_path.iterdir():
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in supported_extensions:
                continue

            chunks.extend(self.ingest_file(file_path))

        return chunks
