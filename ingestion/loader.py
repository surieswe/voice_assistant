from abc import ABC, abstractmethod
from pathlib import Path

from ingestion.metadata import Document


class BaseDocumentLoader(ABC):
    """Abstract base class for document loaders."""

    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(
        self,
        file_path: Path,
    ) -> list[Document]:
        """Load a file and return documents."""
        raise NotImplementedError

    def supports(
        self,
        file_path: Path,
    ) -> bool:
        """Return whether this loader supports the file."""

        return file_path.suffix.lower() in self.supported_extensions
