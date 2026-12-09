"""Orchestrate the complete retrieval-augmented generation pipeline."""

from dataclasses import dataclass, field

from ingestion.metadata import DocumentChunk
from rag.answer_generator import AnswerGenerator
from rag.citation_parser import Citation, CitationParser
from rag.context_builder import ContextBuilder
from retrieval.retrieval_pipeline import RetrievalPipeline


@dataclass
class RAGResponse:
    """Represent the complete RAG response."""

    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[DocumentChunk] = field(default_factory=list)


class RAGPipeline:
    """Coordinate retrieval, context building, and answer generation."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: AnswerGenerator,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.answer_generator = answer_generator
        self.context_builder = (
            context_builder
            if context_builder is not None
            else ContextBuilder()
        )

    def index(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        """Index document chunks for retrieval."""

        return self.retrieval_pipeline.index(chunks)

    def query(
        self,
        question: str,
        top_k: int | None = None,
    ) -> RAGResponse:
        """Retrieve context and generate a grounded answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks = self.retrieval_pipeline.retrieve(
            query=question,
            top_k=top_k,
        )

        if not chunks:
            return RAGResponse(
                question=question.strip(),
                answer=(
                    "I could not find relevant information "
                    "in the available documents."
                ),
            )

        context = self.context_builder.build_context(chunks)

        if not context.strip():
            return RAGResponse(
                question=question.strip(),
                answer=(
                    "I could not find usable context "
                    "in the retrieved documents."
                ),
                retrieved_chunks=chunks,
            )

        generated = self.answer_generator.generate(
            question=question,
            context=context,
        )

        available_sources = list(
            dict.fromkeys(
                str(chunk.metadata["file_name"])
                for chunk in chunks
                if chunk.metadata.get("file_name")
            )
        )

        citations = CitationParser.parse(generated.answer)

        valid_citations = CitationParser.validate(
            citations,
            available_sources,
        )

        return RAGResponse(
            question=generated.question,
            answer=generated.answer,
            citations=valid_citations,
            retrieved_chunks=chunks,
        )
