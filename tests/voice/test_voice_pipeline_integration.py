"""End-to-end voice pipeline integration test."""

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent.agentic_rag import AgenticRAG
from embeddings.embedding_model import EmbeddingModel
from ingestion.metadata import DocumentChunk, DocumentMetadata
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.chain import RAGChain
from rag.context_builder import ContextBuilder
from retrieval.reranker import Reranker
from retrieval.retrieval_config import RetrievalConfig
from retrieval.retrieval_pipeline import RetrievalPipeline
from retrieval.vector_store import VectorStore
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech
from voice.voice_pipeline import VoicePipeline


@pytest.mark.integration
def test_voice_pipeline_end_to_end(tmp_path: Path) -> None:
    """Verify STT, AgenticRAG, and TTS work together."""

    if os.getenv("RUN_VOICE_INTEGRATION") != "1":
        pytest.skip(
            "Set RUN_VOICE_INTEGRATION=1 to run the voice integration test."
        )

    project_root = Path(__file__).resolve().parents[2]

    piper_model = project_root / "models" / "tts" / "en_US-lessac-medium.onnx"

    if not piper_model.exists():
        pytest.fail(f"Piper model not found: {piper_model}")

    document_id = "voice-integration-document"

    metadata = DocumentMetadata(
        document_id=document_id,
        file_name="voice_test.txt",
        file_path="data/voice_test.txt",
        file_type="txt",
        file_size=512,
        page_count=1,
        page_number=None,
        ingested_at=datetime.now(timezone.utc),
        content_hash="voice-integration-content-hash",
    )

    chunks = [
        DocumentChunk(
            chunk_id="voice-test-1",
            document_id=document_id,
            text=(
                "Retrieval-Augmented Generation, or RAG, "
                "combines information retrieval with language "
                "generation. A retriever finds relevant information "
                "from a knowledge base, and a language model uses "
                "that information as context to generate an answer."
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

    agent = AgenticRAG(
        retrieval_pipeline=retrieval_pipeline,
        answer_generator=answer_generator,
        llm=llm,
        context_builder=ContextBuilder(),
    )

    speech_to_text = SpeechToText(
        model_size="base",
        device="cpu",
        compute_type="int8",
        language="en",
    )

    text_to_speech = TextToSpeech(
        model_path=piper_model,
    )

    pipeline = VoicePipeline(
        agent=agent,
        speech_to_text=speech_to_text,
        text_to_speech=text_to_speech,
    )

    input_audio = tmp_path / "input.wav"
    output_audio = tmp_path / "response.wav"

    text_to_speech.synthesize(
        "What is RAG and how does it work?",
        input_audio,
    )

    result = pipeline.process_audio(
        input_audio,
        output_audio,
    )

    assert result["transcription"]["text"]
    assert result["question"]
    assert result["answer"]
    assert result["response_audio"] == output_audio
    assert output_audio.exists()
    assert output_audio.stat().st_size > 44
