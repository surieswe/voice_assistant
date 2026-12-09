from pathlib import Path

from ingestion.ingestion_pipeline import IngestionPipeline


def test_ingest_txt_file(tmp_path: Path) -> None:
    """Test end-to-end TXT ingestion."""

    file_path = tmp_path / "knowledge.txt"

    file_path.write_text(
        (
            "Retrieval Augmented Generation combines "
            "retrieval with language model generation. "
        )
        * 50,
        encoding="utf-8",
    )

    pipeline = IngestionPipeline()

    chunks = pipeline.ingest_file(file_path)

    assert chunks

    for index, chunk in enumerate(chunks):
        assert chunk.chunk_id
        assert chunk.document_id
        assert chunk.text
        assert chunk.chunk_index == index
        assert chunk.source == "knowledge.txt"
        assert chunk.page_number == 1
