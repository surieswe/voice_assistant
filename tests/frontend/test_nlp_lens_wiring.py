"""Unit tests for NLP Lens DB, ingestion, adapters, and voice."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from frontend.adapters import (
    answer_from_pdf,
    answer_with_nlp_model,
    route_question,
)
from frontend.db import (
    add_message,
    delete_chat,
    delete_document_record,
    format_chat_title,
    get_chat_evaluation,
    get_in_use_doc_ids,
    get_messages,
    init_db,
    list_chat_evaluations,
    list_chats,
    list_documents,
    set_document_in_use,
    upsert_document,
)
from frontend.evaluation_dashboard import evaluate_chat_by_id
from frontend.ingest import (
    MAX_PDF_SIZE_BYTES,
    ingest_uploaded_pdfs,
    validate_pdf_upload,
)
from frontend.voice import transcribe_audio_bytes
from ingestion.metadata import DocumentChunk
from retrieval.bm25_retriever import BM25Retriever
from retrieval.retrieval_config import RetrievalConfig
from retrieval.retrieval_pipeline import RetrievalPipeline


def _make_wav_bytes(amplitude: float = 0.25, duration: float = 0.6) -> bytes:
    sr = 16000
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    samples = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(
        np.int16
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_sqlite_chat_lifecycle_and_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "test_nlp_lens.db"
    init_db(db_path)

    assert list_chats("All", db_path=db_path) == []
    assert format_chat_title(
        "   What is the difference between stemming and lemmatization? "
    ) == ("What is the difference between")

    add_message(
        "chat-nlp",
        "user",
        "What is tokenization in natural language processing?",
        is_voice=False,
        db_path=db_path,
    )
    add_message(
        "chat-nlp",
        "assistant",
        "Tokenization splits text into tokens.",
        source="nlp",
        db_path=db_path,
    )

    add_message(
        "chat-pdf",
        "user",
        "Which metric does paper use?",
        is_voice=True,
        db_path=db_path,
    )
    add_message(
        "chat-pdf",
        "assistant",
        "It uses F1 score.",
        source="pdf",
        page_refs=[6],
        citations=[{"source": "Research_paper.pdf", "page": 6, "text": "F1"}],
        db_path=db_path,
    )

    all_chats = list_chats("All", db_path=db_path)
    assert len(all_chats) == 2
    assert all_chats[0]["id"] == "chat-pdf"
    assert [c["id"] for c in list_chats("NLP", db_path=db_path)] == [
        "chat-nlp"
    ]
    assert [c["id"] for c in list_chats("PDF", db_path=db_path)] == [
        "chat-pdf"
    ]

    msgs = get_messages("chat-pdf", db_path=db_path)
    assert len(msgs) == 2
    assert msgs[0]["is_voice"] is True
    assert msgs[1]["source"] == "pdf"
    assert msgs[1]["page_refs"] == [6]

    assert delete_chat("chat-nlp", db_path=db_path) is True
    assert list_chats("NLP", db_path=db_path) == []


def test_per_chat_evaluation_persists_and_averages(tmp_path: Path) -> None:
    db_path = tmp_path / "eval.db"
    init_db(db_path)

    add_message("chat-a", "user", "Q1?", db_path=db_path)
    add_message(
        "chat-a",
        "assistant",
        "A1.",
        source="pdf",
        contexts=["ctx1"],
        db_path=db_path,
    )
    add_message("chat-a", "user", "Q2?", db_path=db_path)
    add_message(
        "chat-a",
        "assistant",
        "A2.",
        source="pdf",
        contexts=["ctx2"],
        db_path=db_path,
    )
    add_message("chat-b", "user", "NLP Q?", db_path=db_path)
    add_message("chat-b", "assistant", "NLP A.", source="nlp", db_path=db_path)

    fake_eval = Mock()
    fake_eval.evaluate_live.side_effect = [
        {
            "faithfulness": 0.8,
            "answer_relevancy": 0.9,
            "context_precision": 0.7,
        },
        {
            "faithfulness": 1.0,
            "answer_relevancy": 0.7,
            "context_precision": 0.9,
        },
    ]

    report = evaluate_chat_by_id(
        "chat-a",
        evaluator=fake_eval,
        db_path=db_path,
    )
    assert report["samples"] == 2
    assert report["scores"]["faithfulness"] == pytest.approx(0.9)
    assert report["scores"]["answer_relevancy"] == pytest.approx(0.8)
    assert report["scores"]["context_precision"] == pytest.approx(0.8)
    assert len(report["turns"]) == 2

    loaded = get_chat_evaluation("chat-a", db_path=db_path)
    assert loaded is not None and loaded["samples"] == 2
    assert len(list_chat_evaluations(db_path=db_path)) == 1

    with pytest.raises(ValueError, match="no PDF-grounded"):
        evaluate_chat_by_id("chat-b", evaluator=fake_eval, db_path=db_path)

    delete_chat("chat-a", db_path=db_path)
    assert get_chat_evaluation("chat-a", db_path=db_path) is None


def test_sqlite_documents_in_use_toggle_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "docs.db"
    upsert_document(
        "doc-1",
        "a.pdf",
        str(tmp_path / "a.pdf"),
        file_hash="h1",
        in_use=True,
        db_path=db_path,
    )
    upsert_document(
        "doc-2",
        "b.pdf",
        str(tmp_path / "b.pdf"),
        file_hash="h2",
        in_use=True,
        db_path=db_path,
    )
    assert set(get_in_use_doc_ids(db_path=db_path)) == {"doc-1", "doc-2"}

    set_document_in_use("doc-1", False, db_path=db_path)
    assert get_in_use_doc_ids(db_path=db_path) == ["doc-2"]

    deleted = delete_document_record("doc-1", db_path=db_path)
    assert deleted is not None
    assert len(list_documents(db_path=db_path)) == 1


def test_pdf_validation_rejects_wrong_type_and_oversized() -> None:
    assert "not a PDF" in (validate_pdf_upload("notes.txt", b"hello") or "")
    assert "empty" in (validate_pdf_upload("empty.pdf", b"") or "")
    assert "valid PDF" in (validate_pdf_upload("fake.pdf", b"not a pdf") or "")

    too_big = b"%PDF-1.4\n" + b"0" * (MAX_PDF_SIZE_BYTES + 10)
    err = validate_pdf_upload("huge.pdf", too_big)
    assert err is not None and "20 MB" in err
    assert validate_pdf_upload("ok.pdf", b"%PDF-1.4\ncontent") is None


def test_ingest_ignores_exact_duplicates(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "dup.db"
    upload_dir = tmp_path / "uploads"

    class FakeUploadedFile:
        def __init__(self, name: str, data: bytes) -> None:
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    class FakeIngestion:
        def ingest_file(self, path: Path) -> list[DocumentChunk]:
            return [
                DocumentChunk(
                    chunk_id=f"c_{path.name}",
                    document_id="doc-abc",
                    text="Sample PDF content about NLP.",
                    chunk_index=0,
                    metadata={"file_name": path.name, "page_number": 1},
                )
            ]

    monkeypatch.setattr("frontend.ingest.IngestionPipeline", FakeIngestion)
    pipeline = Mock()

    pdf_bytes = b"%PDF-1.4\n%%EOF"
    res1 = ingest_uploaded_pdfs(
        [FakeUploadedFile("paper.pdf", pdf_bytes)],
        pipeline,
        upload_directory=upload_dir,
        db_path=db_path,
    )
    assert res1["added"] == ["paper.pdf"]
    assert res1["errors"] == []

    res2 = ingest_uploaded_pdfs(
        [FakeUploadedFile("paper_copy.pdf", pdf_bytes)],
        pipeline,
        upload_directory=upload_dir,
        db_path=db_path,
    )
    assert res2["added"] == []
    assert len(res2["duplicates"]) == 1


def test_multi_doc_filtering_and_vector_removal() -> None:
    bm25 = BM25Retriever()

    class MemoryStore:
        def __init__(self) -> None:
            self.chunks: list[DocumentChunk] = []

        def add_chunks(self, chunks: list[DocumentChunk]) -> int:
            self.chunks.extend(chunks)
            return len(chunks)

        def delete_document(self, document_id: str) -> None:
            self.chunks = [
                c for c in self.chunks if c.document_id != document_id
            ]

        def get_document_chunks(self, document_id) -> list[DocumentChunk]:
            ids = (
                {document_id}
                if isinstance(document_id, str)
                else set(document_id)
            )
            return [c for c in self.chunks if c.document_id in ids]

        def search(self, query: str, limit: int = 5, document_id=None):
            if document_id is None:
                filtered = self.chunks
            else:
                ids = (
                    {document_id}
                    if isinstance(document_id, str)
                    else set(document_id)
                )
                filtered = [c for c in self.chunks if c.document_id in ids]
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

    pipeline = RetrievalPipeline(
        config=RetrievalConfig(
            use_hybrid=False, use_semantic=True, use_reranker=False
        ),
        vector_store=MemoryStore(),
        bm25_retriever=bm25,
    )
    pipeline.index(
        [
            DocumentChunk(
                chunk_id="c1",
                document_id="d1",
                text="Alpha paper mentions BLEU score.",
                chunk_index=0,
                metadata={"file_name": "a.pdf", "page_number": 2},
            ),
            DocumentChunk(
                chunk_id="c2",
                document_id="d2",
                text="Beta notes mention BERT.",
                chunk_index=0,
                metadata={"file_name": "b.pdf", "page_number": 1},
            ),
        ]
    )
    pipeline.set_active_documents(["d1"])
    hits = pipeline.retrieve("BLEU")
    assert [c.document_id for c in hits] == ["d1"]

    pipeline.set_active_documents([])
    assert pipeline.retrieve("BLEU") == []

    pipeline.remove_document("d1")
    assert all(c.document_id != "d1" for c in pipeline.vector_store.chunks)


def test_adapters_and_auto_routing() -> None:
    pipeline = Mock()
    agent = Mock()
    router = Mock()
    router.agent = agent
    router._build_nlp_prompt.side_effect = lambda q, h=None: q
    router.nlp_client = Mock()
    router.nlp_client.generate.return_value = "Stemming strips suffixes."

    agent.invoke.return_value = {
        "answer": (
            "The paper reports F1 on test split.\n\n"
            "[source: paper.pdf, page: 6]"
        ),
        "citations": [{"source": "paper.pdf", "page": 6}],
        "retrieved_chunks": [
            DocumentChunk(
                chunk_id="1",
                document_id="d1",
                text="F1 score on test split",
                chunk_index=0,
                metadata={"file_name": "paper.pdf", "page_number": 6},
            )
        ],
    }

    pdf_res = answer_from_pdf(
        "Which metric?",
        ["d1"],
        retrieval_pipeline=pipeline,
        agent=agent,
    )
    assert pdf_res["source"] == "pdf"
    assert pdf_res["answer"] == "The paper reports F1 on test split."
    assert pdf_res["page_refs"] == [6]

    # Auto falls back to NLP expert when PDF lacks the answer
    agent.invoke.return_value = {
        "answer": "I couldn't find this information in the uploaded document.",
        "citations": [],
        "retrieved_chunks": [],
    }
    auto_res = route_question(
        "What is stemming?",
        routing_mode="Auto",
        doc_ids=["d1"],
        retrieval_pipeline=pipeline,
        assistant_router=router,
    )
    assert auto_res["source"] == "nlp"
    assert auto_res["answer"] == "Stemming strips suffixes."

    nlp_res = answer_with_nlp_model(
        "What is stemming?", assistant_router=router
    )
    assert nlp_res["source"] == "nlp"
    assert nlp_res["page_refs"] == []


def test_voice_handles_empty_silent_and_valid_audio() -> None:
    with pytest.raises(ValueError, match="No audio was captured"):
        transcribe_audio_bytes(b"")

    silent_wav = _make_wav_bytes(amplitude=0.0, duration=0.5)
    with pytest.raises(ValueError, match="silent"):
        transcribe_audio_bytes(silent_wav)

    fake_stt = Mock()
    fake_stt.transcribe.return_value = {
        "text": "What is LoRA?",
        "duration": 0.6,
    }
    valid_wav = _make_wav_bytes(amplitude=0.2, duration=0.6)
    res = transcribe_audio_bytes(valid_wav, whisper_model=fake_stt)
    assert res["text"] == "What is LoRA?"


def test_queue_user_question_persists_user_before_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """User message must persist and append before answer generation runs."""
    import frontend.chat_view as cv

    db_path = tmp_path / "queue_test.db"
    init_db(db_path)

    fake_state: dict[str, object] = {
        "active_chat_id": "chat-immediate",
        "chat_messages": [],
        "selected_docs": [],
        "answer_routing": "Auto",
    }

    class _FakeState(dict):
        def __getattr__(self, name: str):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name: str, value: object) -> None:
            self[name] = value

    state_obj = _FakeState(fake_state)
    monkeypatch.setattr(cv.st, "session_state", state_obj)
    monkeypatch.setattr(
        cv,
        "add_message",
        lambda **kw: add_message(**kw, db_path=db_path),
    )

    pending = cv._queue_user_question(
        "What is stemming?",
        is_voice=False,
        speak_response=False,
    )
    assert pending is not None
    assert len(state_obj["chat_messages"]) == 1
    assert state_obj["chat_messages"][0]["role"] == "user"
    assert state_obj["chat_messages"][0]["content"] == "What is stemming?"
    assert state_obj["pending_chat_question"] == pending

    stored = get_messages("chat-immediate", db_path=db_path)
    assert len(stored) == 1
    assert stored[0]["content"] == "What is stemming?"

    monkeypatch.setattr(
        cv,
        "route_question",
        lambda *args, **kwargs: {
            "answer": "Stemming strips word suffixes.",
            "source": "nlp",
            "page_refs": [],
            "citations": [],
            "contexts": [],
        },
    )
    cv._generate_and_save_answer(
        pending,
        retrieval_pipeline=Mock(),
        assistant_router=Mock(),
    )
    assert len(state_obj["chat_messages"]) == 2
    assert state_obj["chat_messages"][1]["role"] == "assistant"


@pytest.mark.integration
def test_sidebar_and_chat_view_widget_interactions() -> None:
    """Verify sidebar + chat_view render without DuplicateWidgetID."""
    from streamlit.testing.v1 import AppTest

    def _app_fn() -> None:
        import uuid
        from unittest.mock import Mock

        import streamlit as st

        import frontend.chat_view as cv
        import frontend.sidebar as sb
        from frontend.theme import apply_theme

        sb.list_documents = lambda: []
        sb.list_chats = lambda chat_filter="All": []
        cv.list_documents = lambda: []

        defaults = {
            "active_chat_id": uuid.uuid4().hex,
            "chat_filter": "All",
            "mode": "chat",
            "selected_docs": [],
            "answer_routing": "Auto",
            "app_navigation": "Chat",
            "chat_messages": [],
            "current_sources": [],
            "current_contexts": [],
            "uploader_nonce": 0,
            "voice_input_nonce": 0,
        }
        for k, v in defaults.items():
            st.session_state.setdefault(k, v)

        apply_theme()
        rp = Mock(reranker=None)
        ar = Mock()
        ar.agent = Mock()
        sb.render_sidebar(rp)
        cv.render_chat_view(ar, rp)

    at = AppTest.from_function(_app_fn)
    at.run(timeout=60)
    assert not at.exception
    assert not at.error

    at.button(key="nlp_lens_mode_voice").click().run(timeout=60)
    assert at.session_state["mode"] == "voice"
    assert not at.exception

    at.button(key="nlp_lens_filter_pdf").click().run(timeout=60)
    assert at.session_state["chat_filter"] == "PDF"
    assert not at.exception

    at.button(key="nlp_lens_new_chat").click().run(timeout=60)
    assert not at.exception
