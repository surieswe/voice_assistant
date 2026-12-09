from pathlib import Path

from docx import Document as DocxDocument

from ingestion.docx_loader import DOCXLoader


def test_docx_loader(tmp_path: Path) -> None:
    """Test DOCX document loading."""

    file_path = tmp_path / "sample.docx"

    document = DocxDocument()

    document.add_paragraph("This is the first paragraph.")

    document.add_paragraph("This is the second paragraph.")

    document.save(file_path)

    loader = DOCXLoader()

    documents = loader.load(file_path)

    assert len(documents) == 1

    loaded_document = documents[0]

    assert "This is the first paragraph." in (loaded_document.text)

    assert "This is the second paragraph." in (loaded_document.text)

    assert loaded_document.metadata.file_name == ("sample.docx")

    assert loaded_document.metadata.file_type == "docx"
    assert loaded_document.metadata.file_size > 0
    assert loaded_document.metadata.content_hash
