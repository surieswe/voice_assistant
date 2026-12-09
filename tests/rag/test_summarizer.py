"""Unit tests for hierarchical summarization and PDF/follow-up fixes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent.nodes.answer_generation import _format_question_with_history
from agent.nodes.retrieve import _contextualize_retrieval_query
from ingestion.chunker import DocumentChunker
from ingestion.metadata import Document, DocumentChunk, DocumentMetadata
from ingestion.pdf_loader import PDFLoader, _clean_extracted_text
from rag.summarizer import DocumentSummarizer
from retrieval.retrieval_pipeline import RetrievalPipeline


class FakeSummarizerLLM:
    """Fake LLM recording map and reduce calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if "<excerpts>" in user_prompt:
            return f"Batch summary #{len(self.calls)} [Page 1]"
        return "Final coherent document summary."


def _make_chunk(index: int, page: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"doc1_p{page}_c{index}",
        document_id="doc1",
        text=text,
        chunk_index=index,
        metadata={"file_name": "manual.pdf", "page_number": page},
    )


def test_single_pass_summarization() -> None:
    """Small documents summarize in a single LLM call."""
    llm = FakeSummarizerLLM()
    summarizer = DocumentSummarizer(llm=llm, batch_char_limit=2000)
    chunks = [_make_chunk(0, 1, "Short document about SIM cards.")]

    result = summarizer.summarize("Give me a short summary", chunks)

    assert result == "Final coherent document summary."
    assert len(llm.calls) == 1
    assert "3 to 5" in llm.calls[0][1]


def test_hierarchical_map_reduce_summarization() -> None:
    """Long documents trigger map-reduce across all chunks."""
    llm = FakeSummarizerLLM()
    summarizer = DocumentSummarizer(llm=llm, batch_char_limit=120)
    chunks = [
        _make_chunk(0, 1, "Page one discusses mobile hardware and SIM."),
        _make_chunk(1, 2, "Page two discusses battery capacity 5000 mAh."),
        _make_chunk(2, 3, "Page three discusses 5G network protocols."),
    ]

    result = summarizer.summarize("Give me a detailed summary", chunks)

    assert result == "Final coherent document summary."
    # 3 map calls + 1 reduce call
    assert len(llm.calls) == 4
    assert "<section_summaries>" in llm.calls[-1][1]


def test_overview_phrases_include_new_summary_commands() -> None:
    """Ensure all summary, chapter, page, and numerical queries match."""
    queries = [
        "Give me a detailed summary.",
        "Give me a short summary.",
        "Summarize chapter by chapter.",
        "Summarize page by page.",
        "Give me an executive summary.",
        "Summarize this PDF in simple English.",
        "What are the important numerical values?",
    ]
    for q in queries:
        assert RetrievalPipeline.is_document_overview_query(q) is True


def test_clean_extracted_text_fixes_hyphenation_and_whitespace() -> None:
    """Hyphenated line breaks and excess spaces are normalized."""
    raw = "Intro-\nduction   to   RAG.\r\n\r\n\r\nSecond\u00a0paragraph."
    cleaned = _clean_extracted_text(raw)
    assert cleaned == "Introduction to RAG.\n\nSecond paragraph."


def test_corrupted_pdf_raises_clear_value_error(tmp_path: Path) -> None:
    """Corrupted PDFs fail gracefully with a descriptive ValueError."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf header")

    with pytest.raises(ValueError, match="Could not read PDF"):
        PDFLoader().load(bad_pdf)


def test_chunk_documents_assigns_monotonic_chunk_index() -> None:
    """Chunks across multiple pages have monotonically increasing indices."""
    meta1 = DocumentMetadata(
        document_id="doc1",
        file_name="multi.pdf",
        file_path="/tmp/multi.pdf",
        file_type="pdf",
        file_size=100,
        page_count=2,
        page_number=1,
        ingested_at=datetime.now(timezone.utc),
        content_hash="abc",
    )
    meta2 = meta1.model_copy(update={"page_number": 2})
    docs = [
        Document(document_id="doc1", text="Page 1 text.", metadata=meta1),
        Document(document_id="doc1", text="Page 2 text.", metadata=meta2),
    ]

    chunks = DocumentChunker().chunk_documents(docs)
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_followup_contextualization() -> None:
    """Follow-up questions inherit topic context for retrieval and LLM."""
    history = [
        {"role": "user", "content": "What are the main features of SIM?"},
        {"role": "assistant", "content": "1. Identity 2. Roaming."},
    ]
    retrieval_q = _contextualize_retrieval_query(
        "Explain the second point in more detail",
        history,
    )
    assert "What are the main features of SIM?" in retrieval_q

    prompt_q = _format_question_with_history(
        "Explain the second point in more detail",
        history,
    )
    assert "Recent conversation:" in prompt_q
    assert "Current question:" in prompt_q
