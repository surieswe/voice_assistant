import pytest

from ingestion.metadata import DocumentChunk
from rag.answer_generator import GeneratedAnswer
from rag.context_builder import ContextBuilder
from rag.rag_pipeline import RAGPipeline


class FakeRetrievalPipeline:
    """Fake retrieval pipeline."""

    def __init__(
        self,
        chunks: list[DocumentChunk] | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.indexed_chunks: list[DocumentChunk] = []

    def index(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        self.indexed_chunks = chunks
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[DocumentChunk]:
        return self.chunks[:top_k]


class FakeAnswerGenerator:
    """Fake answer generator."""

    def __init__(self) -> None:
        self.question = ""
        self.context = ""

    def generate(
        self,
        question: str,
        context: str,
    ) -> GeneratedAnswer:
        self.question = question
        self.context = context

        return GeneratedAnswer(
            question=question,
            answer=(
                "RAG combines retrieval and generation "
                "[source: sample.pdf, page: 1]"
            ),
            context=context,
        )


def create_chunk(
    chunk_id: str,
    text: str,
) -> DocumentChunk:
    """Create a test document chunk."""

    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        text=text,
        chunk_index=0,
        metadata={
            "file_name": "sample.pdf",
            "file_type": "pdf",
            "page_number": 1,
        },
    )


@pytest.fixture
def chunks() -> list[DocumentChunk]:
    """Provide sample document chunks."""

    return [
        create_chunk(
            "chunk-1",
            "RAG combines retrieval and generation.",
        )
    ]


def test_index_documents(
    chunks: list[DocumentChunk],
) -> None:
    """Test indexing through the RAG pipeline."""

    retrieval = FakeRetrievalPipeline()
    generator = FakeAnswerGenerator()

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        answer_generator=generator,
    )

    count = pipeline.index(chunks)

    assert count == 1
    assert retrieval.indexed_chunks == chunks


def test_query_generates_response(
    chunks: list[DocumentChunk],
) -> None:
    """Test complete RAG query execution."""

    retrieval = FakeRetrievalPipeline(chunks)
    generator = FakeAnswerGenerator()

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        answer_generator=generator,
    )

    response = pipeline.query("What is RAG?")

    assert response.question == "What is RAG?"
    assert "RAG combines retrieval and generation" in response.answer
    assert len(response.retrieved_chunks) == 1
    assert len(response.citations) == 1
    assert response.citations[0].source == "sample.pdf"
    assert generator.context


def test_query_without_results() -> None:
    """Test behavior when retrieval returns no results."""

    pipeline = RAGPipeline(
        retrieval_pipeline=FakeRetrievalPipeline(),
        answer_generator=FakeAnswerGenerator(),
    )

    response = pipeline.query("What is RAG?")

    assert response.citations == []
    assert response.retrieved_chunks == []
    assert "could not find relevant information" in response.answer


def test_empty_question() -> None:
    """Test rejection of an empty question."""

    pipeline = RAGPipeline(
        retrieval_pipeline=FakeRetrievalPipeline(),
        answer_generator=FakeAnswerGenerator(),
    )

    with pytest.raises(ValueError):
        pipeline.query("   ")


def test_custom_context_builder(
    chunks: list[DocumentChunk],
) -> None:
    """Test injecting a custom context builder."""

    builder = ContextBuilder(max_context_chars=1000)

    pipeline = RAGPipeline(
        retrieval_pipeline=FakeRetrievalPipeline(chunks),
        answer_generator=FakeAnswerGenerator(),
        context_builder=builder,
    )

    response = pipeline.query("What is RAG?")

    assert response.retrieved_chunks == chunks
