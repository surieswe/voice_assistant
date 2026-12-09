"""Thin backend adapters wiring NLP Lens UI to RAG and NLP backends."""

from __future__ import annotations

from typing import Any

from agent.agentic_rag import AgenticRAG
from assistant_router import AssistantRouter
from rag.citation_parser import CitationParser
from retrieval.retrieval_pipeline import RetrievalPipeline

NO_DOCUMENT_MATCH_PHRASES = (
    "i couldn't find this information in the uploaded document",
    "i could not find this information in the uploaded document",
    "no readable information found in the uploaded document",
)


def _strip_inline_citations(text: str) -> str:
    """Remove inline [source: ..., page: ...] markers for clean answer text."""
    return CitationParser.CITATION_PATTERN.sub("", text or "").strip()


def _serialize_citations(
    citations: list[Any],
    chunks: list[Any],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Normalize citations into UI dicts and sorted page numbers."""
    serialized: list[dict[str, Any]] = []
    pages: list[int] = []
    seen_pages: set[int] = set()

    chunk_lookup: list[tuple[str, int | None, str]] = []
    for chunk in chunks or []:
        meta = getattr(chunk, "metadata", {}) or {}
        fname = str(
            meta.get("file_name") or meta.get("source") or "Uploaded document"
        )
        pg = meta.get("page_number")
        pg_int = int(pg) if pg is not None else None
        text = str(getattr(chunk, "text", "") or "").strip()
        chunk_lookup.append((fname, pg_int, text))

    for index, citation in enumerate(citations or []):
        if isinstance(citation, dict):
            src = str(citation.get("source") or "Uploaded document")
            page = citation.get("page")
            snippet = str(citation.get("text") or "")
        else:
            src = str(getattr(citation, "source", "Uploaded document"))
            page = getattr(citation, "page", None)
            snippet = str(getattr(citation, "text", "") or "")

        page_int = int(page) if page is not None else None
        if page_int is not None and page_int not in seen_pages:
            seen_pages.add(page_int)
            pages.append(page_int)

        if not snippet:
            for fname, pg_int, c_text in chunk_lookup:
                if pg_int == page_int and fname.casefold() in src.casefold():
                    snippet = c_text
                    break
            if not snippet and 0 <= index < len(chunk_lookup):
                snippet = chunk_lookup[index][2]

        serialized.append(
            {
                "source": src,
                "page": page_int,
                "text": snippet,
            }
        )

    if not serialized and chunk_lookup:
        seen_chunk_keys: set[tuple[str, int | None]] = set()
        for fname, pg_int, c_text in chunk_lookup:
            key = (fname, pg_int)
            if key in seen_chunk_keys:
                continue
            seen_chunk_keys.add(key)
            if pg_int is not None and pg_int not in seen_pages:
                seen_pages.add(pg_int)
                pages.append(pg_int)
            serialized.append(
                {
                    "source": fname,
                    "page": pg_int,
                    "text": c_text,
                }
            )

    return serialized, sorted(pages)


def _extract_contexts(result: dict[str, Any]) -> list[str]:
    """Extract retrieved text snippets from an AgentState result."""
    raw = (
        result.get("retrieved_contexts")
        or result.get("contexts")
        or result.get("retrieved_chunks")
        or []
    )
    texts: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())
        elif isinstance(item, dict):
            val = (
                item.get("text")
                or item.get("page_content")
                or item.get("content")
            )
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
        else:
            val = (
                getattr(item, "text", None)
                or getattr(item, "page_content", None)
                or getattr(item, "content", None)
            )
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
    return texts


def answer_from_pdf(
    question: str,
    doc_ids: list[str],
    *,
    retrieval_pipeline: RetrievalPipeline,
    agent: AgenticRAG,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Thin adapter calling AgenticRAG pipeline scoped to doc_ids."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    active_ids = [str(doc_id) for doc_id in (doc_ids or []) if doc_id]
    if not active_ids:
        return {
            "question": cleaned_question,
            "answer": (
                "No PDFs are currently turned 'In use'. "
                "Upload a PDF or toggle one to 'In use' in the sidebar."
            ),
            "source": "pdf",
            "page_refs": [],
            "citations": [],
            "contexts": [],
            "found": False,
        }

    set_multi = getattr(retrieval_pipeline, "set_active_documents", None)
    if callable(set_multi):
        set_multi(active_ids)
    else:
        retrieval_pipeline.set_active_document(
            active_ids[0] if len(active_ids) == 1 else None
        )

    try:
        result = agent.invoke(
            cleaned_question,
            chat_history=chat_history or [],
        )
    except TypeError:
        result = agent.invoke(cleaned_question)

    raw_answer = str(result.get("answer") or "").strip()
    if not raw_answer:
        error = result.get("error")
        if error:
            raise RuntimeError(str(error))
        raw_answer = AgenticRAG.NO_ANSWER_MESSAGE

    clean_answer = _strip_inline_citations(raw_answer)
    chunks = result.get("retrieved_chunks") or []
    serialized_citations, page_refs = _serialize_citations(
        result.get("citations") or [],
        chunks,
    )
    contexts = _extract_contexts(result)

    lower_answer = clean_answer.lower()
    not_found = any(
        phrase in lower_answer for phrase in NO_DOCUMENT_MATCH_PHRASES
    ) or (not chunks and not serialized_citations)

    return {
        "question": cleaned_question,
        "answer": clean_answer,
        "source": "pdf",
        "page_refs": page_refs if not not_found else [],
        "citations": serialized_citations if not not_found else [],
        "contexts": contexts if not not_found else [],
        "found": not not_found,
    }


def answer_with_nlp_model(
    question: str,
    *,
    assistant_router: AssistantRouter,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Thin adapter calling the fine-tuned NLP model via AssistantRouter."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    user_prompt = assistant_router._build_nlp_prompt(
        cleaned_question,
        chat_history,
    )
    answer = assistant_router.nlp_client.generate(
        system_prompt=(
            "You are an NLP domain assistant. "
            "Answer questions about Natural Language Processing "
            "clearly, accurately, and concisely. "
            "Use examples when helpful. "
            "You are specialized in NLP topics including "
            "tokenization, stemming, lemmatization, "
            "named entity recognition, embeddings, transformers, "
            "language models, information retrieval, RAG, "
            "LLMs, text classification, sequence labeling, "
            "machine translation, summarization, and related "
            "Natural Language Processing concepts. "
            "Do not claim that information came from an uploaded "
            "document."
        ),
        user_prompt=user_prompt,
    )

    return {
        "question": cleaned_question,
        "answer": _strip_inline_citations(answer),
        "source": "nlp",
        "page_refs": [],
        "citations": [],
        "contexts": [],
        "found": True,
    }


def route_question(
    question: str,
    *,
    routing_mode: str,
    doc_ids: list[str],
    retrieval_pipeline: RetrievalPipeline,
    assistant_router: AssistantRouter,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Route a question according to Auto / My PDFs / NLP expert selection."""
    mode = (routing_mode or "Auto").strip()

    if mode == "NLP expert":
        return answer_with_nlp_model(
            question,
            assistant_router=assistant_router,
            chat_history=chat_history,
        )

    if mode == "My PDFs":
        return answer_from_pdf(
            question,
            doc_ids,
            retrieval_pipeline=retrieval_pipeline,
            agent=assistant_router.agent,
            chat_history=chat_history,
        )

    # Auto mode: use PDFs when relevant, else fall back to NLP model.
    if doc_ids:
        pdf_result = answer_from_pdf(
            question,
            doc_ids,
            retrieval_pipeline=retrieval_pipeline,
            agent=assistant_router.agent,
            chat_history=chat_history,
        )
        if pdf_result.get("found"):
            return pdf_result

    return answer_with_nlp_model(
        question,
        assistant_router=assistant_router,
        chat_history=chat_history,
    )
