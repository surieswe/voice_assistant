import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pymupdf

from ingestion.loader import BaseDocumentLoader
from ingestion.metadata import (
    Document,
    DocumentMetadata,
)
from utils.hash_utils import calculate_file_hash
from utils.logger import get_logger

logger = get_logger(__name__)


def _clean_extracted_text(text: str) -> str:
    """Normalize PDF extraction artifacts while preserving structure."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ")
    # Rejoin hyphenated words split across line breaks
    cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)
    # Collapse runs of spaces/tabs on a line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Collapse 3+ consecutive newlines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_page_text_with_ocr_fallback(page: pymupdf.Page) -> str:
    """Extract text from a PDF page, attempting OCR for scanned pages."""
    text = _clean_extracted_text(page.get_text("text"))
    if text:
        return text

    # Scanned/image-only page fallback
    if not page.get_images(full=False):
        return ""

    try:
        import io

        import pytesseract
        from PIL import Image

        pixmap = page.get_pixmap(dpi=200)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        ocr_text = pytesseract.image_to_string(image)
        return _clean_extracted_text(ocr_text)
    except ImportError:
        logger.warning(
            "Scanned PDF page detected, but pytesseract is not installed "
            "for OCR fallback."
        )
    except Exception as exc:
        logger.warning("OCR fallback failed on scanned page: %s", exc)

    return ""


class PDFLoader(BaseDocumentLoader):
    """Loader for PDF documents."""

    supported_extensions = (".pdf",)

    def load(
        self,
        file_path: Path,
    ) -> list[Document]:
        """Load a PDF with page-level metadata."""

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not self.supports(file_path):
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        content_hash = calculate_file_hash(file_path)
        document_id = str(uuid5(NAMESPACE_URL, content_hash))

        try:
            pdf = pymupdf.open(file_path)
        except Exception as exc:
            raise ValueError(
                f"Could not read PDF '{file_path.name}': {exc}"
            ) from exc

        try:
            page_count = len(pdf)

            documents: list[Document] = []

            for page_number, page in enumerate(
                pdf,
                start=1,
            ):
                text = _extract_page_text_with_ocr_fallback(page)

                if not text:
                    continue

                metadata = DocumentMetadata(
                    document_id=document_id,
                    file_name=file_path.name,
                    file_path=str(file_path.resolve()),
                    file_type="pdf",
                    file_size=file_path.stat().st_size,
                    page_count=page_count,
                    page_number=page_number,
                    ingested_at=datetime.now(timezone.utc),
                    content_hash=content_hash,
                )

                document = Document(
                    document_id=document_id,
                    text=text,
                    metadata=metadata,
                )

                documents.append(document)

            return documents

        finally:
            pdf.close()
