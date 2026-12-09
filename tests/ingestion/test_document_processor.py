from pathlib import Path

import pytest

from ingestion.document_processor import DocumentProcessor


def test_unsupported_file_type(tmp_path: Path) -> None:
    """Verify unsupported file types are rejected."""

    file_path = tmp_path / "sample.csv"

    file_path.write_text(
        "name,value",
        encoding="utf-8",
    )

    processor = DocumentProcessor()

    with pytest.raises(ValueError, match="Unsupported"):
        processor.process(file_path)


def test_missing_file(tmp_path: Path) -> None:
    """Verify missing files are rejected."""

    file_path = tmp_path / "missing.txt"

    processor = DocumentProcessor()

    with pytest.raises(FileNotFoundError):
        processor.process(file_path)
