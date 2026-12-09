
"""Unit and Streamlit AppTest checks for the frontend UI."""

from __future__ import annotations

import math
import re
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from evaluation.ragas_evaluator import RagasEvaluator
from frontend.chat import _answer_payload
from frontend.documents import _display_filename
from frontend.evaluation_dashboard import _get_score
from ingestion.metadata import DocumentChunk
from retrieval.bm25_retriever import BM25Retriever
from retrieval.retrieval_config import RetrievalConfig
from retrieval.retrieval_pipeline import RetrievalPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def test_all_frontend_vm_css_classes_exist_in_stylesheet() -> None:
    """Ensure every vm-* class referenced in frontend HTML exists in CSS."""
    css_text = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")

    referenced_classes: set[str] = set()
    for py_file in FRONTEND_DIR.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for match in re.findall(r'class="([^"]+)"', content):
            for class_name in match.split():
                if class_name.startswith("vm-"):
                    referenced_classes.add(class_name)

    missing = [
        name
        for name in sorted(referenced_classes)
        if f".{name}" not in css_text
    ]
    assert missing == [], f"Missing CSS classes in styles.css: {missing}"


def test_answer_payload_extracts_retrieved_chunks() -> None:
    """Ensure live evaluation receives text from AgentState chunks."""
    chunk = DocumentChunk(
        chunk_id="c1",
        document_id="d1",
        text="Grounded knowledge passage.",
        chunk_index=0,
        metadata={"file_name": "guide.pdf", "page_number": 1},
    )

    answer, citations, contexts = _answer_payload(
        {
            "answer": "Grounded answer.",
            "citations": [],
            "retrieved_chunks": [chunk],
        }
    )

    assert answer == "Grounded answer."
    assert citations == []
    assert contexts == ["Grounded knowledge passage."]


def test_display_filename_strips_uuid_prefix() -> None:
    """Strip internal 32-hex UUID prefixes when displaying filenames."""
    prefixed = Path(
        "070fd8479fd242a48d6f59f2daeb0021_AI_ML_Beginner_Guide.pdf"
    )
    plain = Path("notes_v1.txt")

    assert _display_filename(prefixed) == "AI_ML_Beginner_Guide.pdf"
    assert _display_filename(plain) == "notes_v1.txt"


def test_get_score_rejects_non_finite_values() -> None:
    """Ensure NaN and infinite scores do not propagate to metrics."""
    assert _get_score({"faithfulness": 0.85}, "faithfulness") == 0.85
    assert _get_score({"faithfulness": math.nan}, "faithfulness") is None
    assert _get_score({"faithfulness": math.inf}, "faithfulness") is None
    assert _get_score({"faithfulness": "bad"}, "faithfulness") is None


def test_ragas_evaluator_exposes_batch_and_live_methods() -> None:
    """Ensure both batch evaluate and evaluate_live exist on RagasEvaluator."""
    assert callable(getattr(RagasEvaluator, "evaluate", None))
    assert callable(getattr(RagasEvaluator, "evaluate_live", None))


def test_document_overview_queries_match_all_user_phrases() -> None:
    """Ensure all high-level queries are recognized as overview queries."""
    user_queries = [
        "Summarize this document.",
        "Give me a summary.",
        "What is this document about?",
        "Give me an overview.",
        "What are the main ideas?",
        "What are the key points?",
        "What are the important points?",
        "What are the main topics?",
        "What are the important takeaways?",
        "Explain the document briefly.",
        "Give me the important concepts from this document.",
    ]

    for query in user_queries:
        assert RetrievalPipeline.is_document_overview_query(query) is True, (
            f"Failed to identify overview query: {query}"
        )


def test_document_isolation_and_clear() -> None:
    """Ensure document isolation: clearing removes old document state."""
    bm25 = BM25Retriever()

    class InMemoryVectorStore:
        def __init__(self):
            self.chunks: list[DocumentChunk] = []

        def clear(self):
            self.chunks = []

        def add_chunks(self, chunks):
            self.chunks.extend(chunks)
            return len(chunks)

        def get_document_chunks(self, document_id):
            return [c for c in self.chunks if c.document_id == document_id]

        def search(self, query, limit=5, document_id=None):
            from types import SimpleNamespace

            filtered = [
                c
                for c in self.chunks
                if document_id is None or c.document_id == document_id
            ]
            return [
                SimpleNamespace(
                    payload={
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "text": c.text,
                        "chunk_index": c.chunk_index,
                        **c.metadata,
                    }
                )
                for c in filtered[:limit]
            ]

    vector_store = InMemoryVectorStore()
    pipeline = RetrievalPipeline(
        config=RetrievalConfig(
            use_hybrid=False, use_semantic=True, use_reranker=False
        ),
        vector_store=vector_store,
        bm25_retriever=bm25,
    )

    doc_a = DocumentChunk(
        chunk_id="a1",
        document_id="mobile-phone-doc",
        text="A SIM card is a subscriber identity module in mobile phones.",
        chunk_index=0,
        metadata={"file_name": "Mobile_Phone.pdf"},
    )
    pipeline.index([doc_a])
    pipeline.set_active_document("mobile-phone-doc")

    results_a = pipeline.retrieve("What is SIM?")
    assert len(results_a) == 1
    assert "SIM card" in results_a[0].text

    pipeline.clear()
    assert pipeline.active_document_id is None
    assert len(vector_store.chunks) == 0

    doc_b = DocumentChunk(
        chunk_id="b1",
        document_id="python-doc",
        text="Python is a language created by Guido van Rossum.",
        chunk_index=0,
        metadata={"file_name": "Python.pdf"},
    )
    pipeline.index([doc_b])
    pipeline.set_active_document("python-doc")

    sim_results = pipeline.retrieve("What is SIM?")
    assert not any("mobile-phone-doc" == c.document_id for c in sim_results), (
        "Document isolation violated: old document leaked after clear!"
    )

    python_results = pipeline.retrieve("What is Python?")
    assert len(python_results) == 1
    assert "Guido van Rossum" in python_results[0].text


@pytest.mark.integration
def test_app_renders_all_pages_without_errors(monkeypatch) -> None:
    """Render Chat and Evaluation navigation in Streamlit AppTest."""
    import streamlit as st

    import frontend.documents as documents_module
    import ingestion.ingestion_pipeline as ingestion_module
    import llm.ollama_client as llm_module
    import retrieval.retrieval_pipeline as retrieval_module

    class FakePipeline:
        def __init__(self) -> None:
            self.reranker = None

        def set_active_document(self, document_id: str | None) -> None:
            del document_id

        def index(self, chunks: list[DocumentChunk]) -> int:
            return len(chunks)

    class FakeIngestionPipeline:
        def ingest_file(self, file_path: Path) -> list[DocumentChunk]:
            del file_path
            return []

    st.cache_resource.clear()

    monkeypatch.setattr(
        retrieval_module,
        "RetrievalPipeline",
        FakePipeline,
    )
    monkeypatch.setattr(
        ingestion_module,
        "IngestionPipeline",
        FakeIngestionPipeline,
    )
    monkeypatch.setattr(
        llm_module,
        "OllamaClient",
        Mock,
    )
    monkeypatch.setattr(
        documents_module,
        "_list_documents",
        lambda: [],
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)

    assert not at.exception
    assert not at.error
    assert "voice_messages" in at.session_state
    assert "chat_messages" in at.session_state
    assert at.session_state["app_navigation"] == "Chat"

    # Navigate from Chat to Evaluation.
    at.button(key="nlp_lens_nav_eval").click().run(timeout=15)

    assert at.session_state["app_navigation"] == "Evaluation"
    assert not at.exception
    assert not at.error

    # Navigate back from Evaluation to Chat.
    at.button(key="nlp_lens_nav_eval").click().run(timeout=15)

    assert at.session_state["app_navigation"] == "Chat"
    assert not at.exception
    assert not at.error

    st.cache_resource.clear()
