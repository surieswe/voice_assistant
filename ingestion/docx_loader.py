from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from docx import Document as DocxDocument

from ingestion.loader import BaseDocumentLoader
from ingestion.metadata import (
    Document,
    DocumentMetadata,
)
from utils.hash_utils import calculate_file_hash


class DOCXLoader(BaseDocumentLoader):
    """Loader for Microsoft Word documents."""

    supported_extensions = (".docx",)

    def load(
        self,
        file_path: Path,
    ) -> list[Document]:
        """Load a DOCX file."""

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        docx = DocxDocument(file_path)

        paragraphs = [
            paragraph.text.strip()
            for paragraph in docx.paragraphs
            if paragraph.text.strip()
        ]

        text = "\n\n".join(paragraphs)

        content_hash = calculate_file_hash(file_path)
        document_id = str(uuid5(NAMESPACE_URL, content_hash))

        metadata = DocumentMetadata(
            document_id=document_id,
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            file_type="docx",
            file_size=file_path.stat().st_size,
            page_count=0,
            page_number=None,
            ingested_at=datetime.now(timezone.utc),
            content_hash=content_hash,
        )

        document = Document(
            document_id=document_id,
            text=text,
            metadata=metadata,
        )

        return [document]
