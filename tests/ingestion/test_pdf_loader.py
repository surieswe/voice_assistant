from pathlib import Path

import fitz

from ingestion.pdf_loader import PDFLoader


def test_pdf_loader(tmp_path: Path) -> None:
    """Test PDF document loading."""

    file_path = tmp_path / "sample.pdf"

    pdf = fitz.open()

    page_one = pdf.new_page()
    page_one.insert_text(
        (72, 72),
        "This is page one of the test PDF.",
    )

    page_two = pdf.new_page()
    page_two.insert_text(
        (72, 72),
        "This is page two of the test PDF.",
    )

    pdf.save(file_path)
    pdf.close()

    loader = PDFLoader()

    documents = loader.load(file_path)

    assert len(documents) == 2

    assert documents[0].text
    assert documents[1].text

    assert documents[0].metadata.file_name == "sample.pdf"
    assert documents[0].metadata.file_type == "pdf"

    assert documents[0].metadata.page_count == 2
    assert documents[1].metadata.page_count == 2

    assert documents[0].metadata.page_number == 1
    assert documents[1].metadata.page_number == 2

    assert (
        documents[0].metadata.content_hash
        == documents[1].metadata.content_hash
    )
