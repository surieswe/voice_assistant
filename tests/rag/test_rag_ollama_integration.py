"""End-to-end RAG integration test using the local Ollama model."""

import os
from datetime import datetime, timezone

import pytest

from embeddings.embedding_model import EmbeddingModel
from ingestion.metadata import DocumentChunk, DocumentMetadata
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.chain import RAGChain
from rag.context_builder import ContextBuilder
from rag.rag_pipeline import RAGPipeline
from retrieval.reranker import Reranker
from retrieval.retrieval_config import RetrievalConfig
from retrieval.retrieval_pipeline import RetrievalPipeline
from retrieval.vector_store import VectorStore


@pytest.mark.integration
def test_rag_pipeline_with_real_ollama() -> None:
    """Verify retrieval, context building, and Ollama generation."""
    if os.getenv("RUN_OLLAMA_INTEGRATION") != "1":
        pytest.skip(
            "Set RUN_OLLAMA_INTEGRATION=1 to run the Ollama integration test."
        )

    document_id = "rag-test-document"

    metadata = DocumentMetadata(
        document_id=document_id,
        file_name="rag_test.txt",
        file_path="data/rag_test.txt",
        file_type="txt",
        file_size=512,
        page_count=1,
        page_number=None,
        ingested_at=datetime.now(timezone.utc),
        content_hash="rag-test-content-hash",
    )

    chunks = [
        DocumentChunk(
            chunk_id="rag-test-1",
            document_id=document_id,
            text=(
                "Retrieval-Augmented Generation (RAG) combines "
                "information retrieval with language generation. "
                "A retriever finds relevant documents, and the "
                "language model uses those documents as context "
                "when generating an answer."
            ),
            metadata=metadata.model_dump(),
            chunk_index=0,
        ),
    ]

    embedding_model = EmbeddingModel()

    vector_store = VectorStore(
        embedding_model=embedding_model,
    )

    retrieval_pipeline = RetrievalPipeline(
        vector_store=vector_store,
        reranker=Reranker(),
        config=RetrievalConfig(),
    )

    retrieval_pipeline.index(chunks)

    llm = OllamaClient()

    answer_generator = AnswerGenerator(
        chain=RAGChain(llm),
    )

    rag_pipeline = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        answer_generator=answer_generator,
        context_builder=ContextBuilder(),
    )

    response = rag_pipeline.query(
        "What is RAG and how does it work?",
    )

    assert response.answer
    assert "RAG" in response.answer.upper()
    assert response.retrieved_chunks
