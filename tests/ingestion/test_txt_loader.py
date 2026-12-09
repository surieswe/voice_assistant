from pathlib import Path

import pytest

from ingestion.txt_loader import TXTLoader


def test_txt_loader(
    tmp_path: Path,
) -> None:
    """Test TXT document loading."""

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Hello from the RAG ingestion pipeline.",
        encoding="utf-8",
    )

    loader = TXTLoader()

    documents = loader.load(file_path)

    assert len(documents) == 1

    document = documents[0]

    assert document.text == ("Hello from the RAG ingestion pipeline.")

    assert document.metadata.file_name == "sample.txt"
    assert document.metadata.file_type == "txt"
    assert document.metadata.page_count == 1
    assert document.metadata.page_number == 1
    assert document.metadata.content_hash


def test_empty_txt_file_rejected(
    tmp_path: Path,
) -> None:
    """Verify empty TXT files are rejected."""

    file_path = tmp_path / "empty.txt"

    file_path.write_text(
        "   \n\n   ",
        encoding="utf-8",
    )

    loader = TXTLoader()

    with pytest.raises(
        ValueError,
        match="Document is empty",
    ):
        loader.load(file_path)
