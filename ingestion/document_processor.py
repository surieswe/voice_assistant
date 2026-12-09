from pathlib import Path

from ingestion.docx_loader import DOCXLoader
from ingestion.loader import BaseDocumentLoader
from ingestion.metadata import Document
from ingestion.pdf_loader import PDFLoader
from ingestion.txt_loader import TXTLoader


class DocumentProcessor:
    """Select the appropriate loader for each file."""

    def __init__(self) -> None:
        self.loaders: list[BaseDocumentLoader] = [
            PDFLoader(),
            DOCXLoader(),
            TXTLoader(),
        ]

    def get_loader(
        self,
        file_path: Path,
    ) -> BaseDocumentLoader:
        """Return a loader capable of processing the file."""

        for loader in self.loaders:
            if loader.supports(file_path):
                return loader

        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    def process(
        self,
        file_path: Path,
    ) -> list[Document]:
        """Process a document."""

        loader = self.get_loader(file_path)

        return loader.load(file_path)
