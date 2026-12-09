"""PDF upload validation, ingestion, vector indexing, and toggle management."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pymupdf
import streamlit as st

from evaluation.ragas_evaluator import RagasEvaluator
from frontend.db import (
    DEFAULT_DB_PATH,
    delete_document_record,
    get_document_by_hash,
    get_in_use_doc_ids,
    list_documents,
    set_document_in_use,
    upsert_document,
)
from ingestion.ingestion_pipeline import IngestionPipeline
from retrieval.retrieval_pipeline import RetrievalPipeline

UPLOAD_DIRECTORY = Path("data/uploads")
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024
MAX_PDF_SIZE_MB = 20


def display_filename(filename: str | Path) -> str:
    """Strip internal 32-hex UUID prefixes from uploaded filenames."""
    name = Path(filename).name
    if "_" in name:
        prefix, remainder = name.split("_", maxsplit=1)
        if len(prefix.replace("-", "")) == 32 and remainder:
            return remainder
    return name


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> str | None:
    """Validate extension, non-empty content, and 20 MB size limit."""
    clean_name = Path(filename or "").name
    if Path(clean_name).suffix.lower() != ".pdf":
        return f"'{clean_name}' is not a PDF. Only .pdf files are accepted."
    if not file_bytes:
        return f"'{clean_name}' is empty (0 bytes)."
    if len(file_bytes) > max_size_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        return (
            f"'{clean_name}' is {size_mb:.1f} MB, which exceeds the "
            f"{MAX_PDF_SIZE_MB} MB limit."
        )
    if not file_bytes.lstrip().startswith(b"%PDF"):
        return f"'{clean_name}' does not appear to be a valid PDF file."
    return None


def sync_selected_docs_state(
    retrieval_pipeline: RetrievalPipeline | None,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[str]:
    """Sync session_state.selected_docs and retrieval_pipeline with DB."""
    in_use_ids = get_in_use_doc_ids(db_path=db_path)
    st.session_state.selected_docs = in_use_ids

    all_docs = list_documents(db_path=db_path)
    st.session_state.current_document_count = len(in_use_ids)

    first_active = next((d for d in all_docs if d["in_use"]), None)
    st.session_state.active_document_id = (
        first_active["id"] if first_active else None
    )
    st.session_state.active_document_name = (
        first_active["filename"] if first_active else None
    )

    if retrieval_pipeline is not None:
        set_multi = getattr(retrieval_pipeline, "set_active_documents", None)
        if callable(set_multi):
            set_multi(in_use_ids)
        else:
            retrieval_pipeline.set_active_document(
                in_use_ids[0] if len(in_use_ids) == 1 else None
            )

    return in_use_ids


def sync_documents_from_disk(
    retrieval_pipeline: RetrievalPipeline | None,
    upload_directory: Path = UPLOAD_DIRECTORY,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Ensure existing uploaded PDFs on disk are registered in SQLite."""
    upload_directory.mkdir(parents=True, exist_ok=True)
    existing_docs = list_documents(db_path=db_path)
    known_hashes = {
        doc["file_hash"] for doc in existing_docs if doc["file_hash"]
    }
    known_paths = {
        str(Path(doc["path"]).resolve())
        for doc in existing_docs
        if doc["path"]
    }

    pdf_files = sorted(
        (
            path
            for path in upload_directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for pdf_path in pdf_files:
        resolved = str(pdf_path.resolve())
        if resolved in known_paths:
            continue
        file_bytes = pdf_path.read_bytes()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        if file_hash in known_hashes:
            continue
        doc_id = str(uuid5(NAMESPACE_URL, file_hash))
        upsert_document(
            doc_id=doc_id,
            filename=display_filename(pdf_path.name),
            path=resolved,
            file_hash=file_hash,
            file_size=len(file_bytes),
            status="ready",
            in_use=True,
            db_path=db_path,
        )
        known_hashes.add(file_hash)
        known_paths.add(resolved)

    # Remove stale DB rows whose underlying files were deleted externally.
    for doc in list_documents(db_path=db_path):
        if doc["path"] and not Path(doc["path"]).is_file():
            delete_document_record(doc["id"], db_path=db_path)

    sync_selected_docs_state(retrieval_pipeline, db_path=db_path)
    return list_documents(db_path=db_path)


def ingest_uploaded_pdfs(
    uploaded_files: list[Any],
    retrieval_pipeline: RetrievalPipeline,
    upload_directory: Path = UPLOAD_DIRECTORY,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, list[str]]:
    """Validate, deduplicate, save, chunk, embed, and index uploaded PDFs."""
    upload_directory.mkdir(parents=True, exist_ok=True)
    ingestion = IngestionPipeline()

    added: list[str] = []
    skipped_duplicates: list[str] = []
    errors: list[str] = []

    for uploaded_file in uploaded_files:
        file_name = Path(getattr(uploaded_file, "name", "document.pdf")).name
        file_bytes = uploaded_file.getvalue()

        validation_error = validate_pdf_upload(file_name, file_bytes)
        if validation_error:
            errors.append(validation_error)
            continue

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        existing = get_document_by_hash(file_hash, db_path=db_path)
        if existing is not None:
            skipped_duplicates.append(
                f"'{file_name}' matches already uploaded "
                f"'{existing['filename']}' (ignored)."
            )
            continue

        saved_path = upload_directory / f"{uuid.uuid4().hex}_{file_name}"
        saved_path.write_bytes(file_bytes)

        try:
            chunks = ingestion.ingest_file(saved_path)
            if not chunks:
                saved_path.unlink(missing_ok=True)
                errors.append(
                    f"'{file_name}' contains no readable text "
                    "(even after OCR fallback)."
                )
                continue

            # Normalize file_name metadata so citations display the clean name.
            for chunk in chunks:
                chunk.metadata["file_name"] = file_name

            retrieval_pipeline.index(chunks)
            doc_id = chunks[0].document_id

            upsert_document(
                doc_id=doc_id,
                filename=file_name,
                path=str(saved_path.resolve()),
                file_hash=file_hash,
                file_size=len(file_bytes),
                status="ready",
                in_use=True,
                db_path=db_path,
            )
            added.append(file_name)
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            errors.append(f"Failed to index '{file_name}': {exc}")

    if added:
        RagasEvaluator.clear_current_report()
        st.session_state.pop("current_evaluation", None)
        st.session_state.pop("evaluation_error", None)
        st.session_state.knowledge_base_version = (
            st.session_state.get("knowledge_base_version", 0) + 1
        )

    sync_selected_docs_state(retrieval_pipeline, db_path=db_path)

    return {
        "added": added,
        "duplicates": skipped_duplicates,
        "errors": errors,
    }


def toggle_document_in_use(
    doc_id: str,
    in_use: bool,
    retrieval_pipeline: RetrievalPipeline,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Toggle whether a document participates in retrieval."""
    set_document_in_use(doc_id, in_use, db_path=db_path)
    sync_selected_docs_state(retrieval_pipeline, db_path=db_path)


def remove_document(
    doc_id: str,
    retrieval_pipeline: RetrievalPipeline,
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """Remove document record, file on disk, and Qdrant/BM25 vectors."""
    record = delete_document_record(doc_id, db_path=db_path)
    if record is None:
        return False

    try:
        retrieval_pipeline.remove_document(doc_id)
    except Exception:
        pass

    file_path = record.get("path")
    if file_path:
        try:
            Path(file_path).unlink(missing_ok=True)
        except OSError:
            pass

    RagasEvaluator.clear_current_report()
    st.session_state.pop("current_evaluation", None)
    st.session_state.pop("evaluation_error", None)
    st.session_state.current_sources = []
    st.session_state.current_contexts = []
    st.session_state.knowledge_base_version = (
        st.session_state.get("knowledge_base_version", 0) + 1
    )

    sync_selected_docs_state(retrieval_pipeline, db_path=db_path)
    return True


def get_full_page_text(
    filename_or_path: str,
    page_number: int | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[str, int | None, str]:
    """Load full extracted text of a specific page from an uploaded PDF."""
    docs = list_documents(db_path=db_path)
    clean_target = display_filename(filename_or_path).casefold()

    matched_path: Path | None = None
    matched_name = display_filename(filename_or_path)

    for doc in docs:
        if (
            doc["filename"].casefold() == clean_target
            or Path(doc["path"]).name.casefold()
            == Path(filename_or_path).name.casefold()
        ):
            candidate = Path(doc["path"])
            if candidate.is_file():
                matched_path = candidate
                matched_name = doc["filename"]
                break

    if matched_path is None:
        direct = Path(filename_or_path)
        if direct.is_file():
            matched_path = direct

    if matched_path is None:
        return (
            matched_name,
            page_number,
            "Original PDF file could not be located on disk.",
        )

    try:
        with pymupdf.open(matched_path) as pdf:
            if len(pdf) == 0:
                return matched_name, page_number, "This PDF has no pages."
            page_idx = (
                max(0, min(len(pdf) - 1, int(page_number) - 1))
                if page_number is not None
                else 0
            )
            page_text = pdf[page_idx].get_text("text").strip()
            if not page_text:
                page_text = "(No selectable text on this page.)"
            return matched_name, page_idx + 1, page_text
    except Exception as exc:
        return matched_name, page_number, f"Could not read page: {exc}"
