from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from ingestion.loader import BaseDocumentLoader
from ingestion.metadata import (
    Document,
    DocumentMetadata,
)
from utils.hash_utils import calculate_file_hash


class TXTLoader(BaseDocumentLoader):
    """Loader for plain-text files."""

    supported_extensions = (".txt",)

    def load(
        self,
        file_path: Path,
    ) -> list[Document]:
        """Load a TXT file."""

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).strip()

        if not text:
            raise ValueError(f"Document is empty: {file_path}")

        content_hash = calculate_file_hash(file_path)
        document_id = str(uuid5(NAMESPACE_URL, content_hash))

        metadata = DocumentMetadata(
            document_id=document_id,
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            file_type="txt",
            file_size=file_path.stat().st_size,
            page_count=1,
            page_number=1,
            ingested_at=datetime.now(timezone.utc),
            content_hash=content_hash,
        )

        document = Document(
            document_id=document_id,
            text=text,
            metadata=metadata,
        )

        return [document]
