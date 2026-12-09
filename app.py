"""NLP Lens Streamlit application entry point."""

from __future__ import annotations

import hashlib
import uuid

import streamlit as st

from agent.agentic_rag import AgenticRAG
from assistant_router import AssistantRouter
from config.logging_config import setup_logging
from frontend.chat_view import render_chat_view
from frontend.db import init_db
from frontend.evaluation_dashboard import render_evaluation_dashboard
from frontend.ingest import (
    UPLOAD_DIRECTORY,
    display_filename,
    sync_documents_from_disk,
    sync_selected_docs_state,
)
from frontend.sidebar import render_sidebar
from frontend.theme import apply_theme
from frontend.voice import get_whisper_model  # noqa: F401 - cached Whisper resource
from ingestion.ingestion_pipeline import IngestionPipeline
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.chain import RAGChain
from rag.context_builder import ContextBuilder
from retrieval.retrieval_pipeline import RetrievalPipeline
from utils.logger import get_logger

SUPPORTED_EXTENSIONS = {".pdf"}

logger = get_logger(__name__)


@st.cache_resource(show_spinner="Loading Qdrant and retrieval system...")
def get_retrieval_pipeline() -> RetrievalPipeline:
    """Build and cache the Qdrant + BM25 retrieval pipeline."""
    pipeline = RetrievalPipeline()
    ingestion_pipeline = IngestionPipeline()

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    files = sorted(
        (
            path
            for path in UPLOAD_DIRECTORY.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.stat().st_mtime,
    )

    seen_hashes: set[str] = set()
    all_chunks = []

    for file_path in files:
        try:
            file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if file_hash in seen_hashes:
                logger.info("Skipping duplicate upload: %s", file_path.name)
                continue
            seen_hashes.add(file_hash)

            chunks = ingestion_pipeline.ingest_file(file_path)
            clean_name = display_filename(file_path.name)
            for chunk in chunks:
                chunk.metadata["file_name"] = clean_name
            if chunks:
                all_chunks.extend(chunks)
        except Exception:
            logger.exception("Failed to ingest document: %s", file_path.name)

    if all_chunks:
        pipeline.index(all_chunks)

    logger.info(
        "Retrieval pipeline initialized with %s chunks.", len(all_chunks)
    )
    return pipeline


@st.cache_resource(show_spinner="Initializing agent...")
def get_agent(
    _retrieval_pipeline: RetrievalPipeline,
    knowledge_base_version: int,
) -> AgenticRAG:
    """Create the cached Agentic RAG system."""
    del knowledge_base_version

    llm = OllamaClient(timeout=300.0)
    rag_chain = RAGChain(llm=llm)
    answer_generator = AnswerGenerator(chain=rag_chain)
    context_builder = ContextBuilder(max_context_chars=5000)

    return AgenticRAG(
        retrieval_pipeline=_retrieval_pipeline,
        answer_generator=answer_generator,
        llm=llm,
        context_builder=context_builder,
    )


@st.cache_resource(show_spinner="Initializing NLP Lens...")
def get_assistant(
    _retrieval_pipeline: RetrievalPipeline,
    knowledge_base_version: int,
) -> AssistantRouter:
    """Create the unified NLP Lens assistant router."""
    rag_agent = get_agent(_retrieval_pipeline, knowledge_base_version)
    return AssistantRouter(
        agent=rag_agent,
        has_documents=lambda: bool(st.session_state.get("selected_docs")),
        nlp_model_name="voice-assistant-nlp",
    )


def _initialize_session_state() -> None:
    """Initialize required Streamlit session state keys cleanly."""
    defaults = {
        "active_chat_id": uuid.uuid4().hex,
        "chat_filter": "All",
        "mode": "chat",
        "selected_docs": [],
        "answer_routing": "Auto",
        "app_navigation": "Chat",
        "knowledge_base_version": 0,
        "active_document_id": None,
        "active_document_name": None,
        "current_document_count": 0,
        "chat_messages": [],
        "voice_messages": [],
        "current_sources": [],
        "current_contexts": [],
        "current_evaluation": None,
        "evaluation_error": None,
        "confirm_delete_chat_id": None,
        "uploader_nonce": 0,
        "voice_input_nonce": 0,
        "pending_chat_question": None,
        "pending_voice_audio": None,
        "last_interaction": None,
        "docs_synced": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    """Run the NLP Lens Streamlit application."""
    setup_logging()
    init_db()

    st.set_page_config(
        page_title="NLP Lens",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _initialize_session_state()
    apply_theme()

    try:
        retrieval_pipeline = get_retrieval_pipeline()

        if not st.session_state.get("docs_synced"):
            sync_documents_from_disk(retrieval_pipeline)
            st.session_state.docs_synced = True
        else:
            sync_selected_docs_state(retrieval_pipeline)

        selected_page = render_sidebar(retrieval_pipeline=retrieval_pipeline)

        if selected_page == "Evaluation":
            render_evaluation_dashboard(retrieval_pipeline)
            return

        assistant = get_assistant(
            retrieval_pipeline,
            st.session_state.knowledge_base_version,
        )
        render_chat_view(
            assistant_router=assistant,
            retrieval_pipeline=retrieval_pipeline,
        )

    except Exception as exc:
        logger.exception("Application initialization failed.")
        st.error(f"Application error: {exc}")


if __name__ == "__main__":
    main()
