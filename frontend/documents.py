
"""NLP Lens document upload and indexing interface."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from evaluation.ragas_evaluator import RagasEvaluator
from ingestion.ingestion_pipeline import IngestionPipeline
from retrieval.retrieval_pipeline import RetrievalPipeline

UPLOAD_DIRECTORY = Path("data/uploads")

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}


# =========================================================
# DOCUMENT UTILITIES
# =========================================================

def save_uploaded_file(
    uploaded_file,
    upload_directory: str | Path = UPLOAD_DIRECTORY,
) -> Path:
    """Save an uploaded document using a unique filename."""

    destination = Path(
        upload_directory
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = Path(
        uploaded_file.name
    ).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Only PDF, DOCX, and TXT files are supported."
        )

    safe_name = Path(
        uploaded_file.name
    ).name

    target = destination / (
        f"{uuid.uuid4().hex}_{safe_name}"
    )

    target.write_bytes(
        uploaded_file.getvalue()
    )

    return target


def _list_documents() -> list[Path]:
    """Return saved documents sorted by newest first."""

    UPLOAD_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    return sorted(
        (
            path
            for path in UPLOAD_DIRECTORY.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in SUPPORTED_EXTENSIONS
            )
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _display_filename(
    filename: str | Path,
) -> str:
    """Strip internal UUID prefixes from uploaded filenames."""

    name = Path(
        filename
    ).name

    if "_" in name:
        prefix, remainder = name.split(
            "_",
            maxsplit=1,
        )

        if (
            len(prefix.replace("-", "")) == 32
            and remainder
        ):
            return remainder

    return name


# =========================================================
# RETRIEVAL REBUILD
# =========================================================

def rebuild_retrieval_index(
    retrieval_pipeline: RetrievalPipeline,
) -> None:
    """Rebuild retrieval index from all remaining documents."""

    ingestion = IngestionPipeline()

    documents = _list_documents()

    all_chunks = []

    for document in documents:
        try:
            chunks = ingestion.ingest_file(
                document
            )

            if chunks:
                all_chunks.extend(
                    chunks
                )

        except Exception as exc:
            st.warning(
                f"Could not re-index "
                f"{_display_filename(document.name)}: "
                f"{exc}"
            )

    try:
        retrieval_pipeline.clear()
    except Exception:
        pass

    if all_chunks:
        retrieval_pipeline.index(
            all_chunks
        )

        latest_document_id = (
            all_chunks[-1].document_id
        )

        retrieval_pipeline.set_active_document(
            latest_document_id
        )

        st.session_state.active_document_id = (
            latest_document_id
        )

        latest_document = documents[0]

        st.session_state.active_document_name = (
            latest_document.name
        )

    else:
        st.session_state.active_document_id = None
        st.session_state.active_document_name = None


# =========================================================
# DELETE DOCUMENT
# =========================================================

def delete_document(
    document_path: str | Path,
    retrieval_pipeline: RetrievalPipeline,
) -> bool:
    """Delete one document and rebuild the remaining index."""

    document = Path(
        document_path
    )

    if not document.exists():
        return False

    active_name = st.session_state.get(
        "active_document_name"
    )

    was_active = (
        active_name
        and (
            Path(str(active_name)).name
            == document.name
            or _display_filename(active_name)
            == _display_filename(document.name)
        )
    )

    try:
        document.unlink()
    except OSError as exc:
        st.error(
            f"Could not delete "
            f"{_display_filename(document.name)}: "
            f"{exc}"
        )
        return False

    # Clear current evaluation because the knowledge base changed.
    RagasEvaluator.clear_current_report()

    st.session_state.pop(
        "current_evaluation",
        None,
    )

    st.session_state.pop(
        "evaluation_error",
        None,
    )

    st.session_state.knowledge_base_version = (
        st.session_state.get(
            "knowledge_base_version",
            0,
        )
        + 1
    )

    # Rebuild retrieval from remaining files.
    rebuild_retrieval_index(
        retrieval_pipeline
    )

    remaining = _list_documents()

    st.session_state.current_document_count = (
        len(remaining)
    )

    if was_active:
        if remaining:
            st.session_state.active_document_name = (
                remaining[0].name
            )
        else:
            st.session_state.active_document_name = None
            st.session_state.active_document_id = None

    # Clear source panel because the previous answer may
    # have referenced the deleted document.
    st.session_state.current_sources = []

    # Clear cached agent so the next request sees the
    # rebuilt retrieval index.
    st.session_state.pop(
        "last_interaction",
        None,
    )

    return True


# =========================================================
# ACTIVE DOCUMENT
# =========================================================

def render_active_document() -> None:
    """Display the current active source document."""

    active_name = st.session_state.get(
        "active_document_name"
    )

    if not active_name:
        return

    display_name = _display_filename(
        active_name
    )

    st.markdown(
        f"""
        <div class="vm-doc-bar">
            <div class="vm-doc-status">
                <span>📄</span>
                <div>
                    <div style="
                        font-size:10px;
                        color:#a18d95;
                        font-weight:700;
                        letter-spacing:.8px;
                    ">ACTIVE SOURCE</div>

                    <div style="
                        color:#29151d;
                        font-size:13px;
                        font-weight:700;
                    ">
                        {display_name}
                    </div>
                </div>
            </div>

            <span class="vm-doc-pill vm-badge-ready">
                In use
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# DOCUMENT LIST
# =========================================================

def render_document_list(
    retrieval_pipeline: RetrievalPipeline | None = None,
) -> None:
    """Display uploaded documents with delete actions."""

    documents = _list_documents()

    st.markdown(
        """
        <div style="
            color:#881337;
            font-size:17px;
            font-weight:750;
            margin:20px 0 5px;
        ">
            Your documents
        </div>

        <div style="
            color:#a18d95;
            font-size:12px;
            margin-bottom:14px;
        ">
            Documents available in your local workspace
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not documents:
        st.markdown(
            """
            <div style="
                background:#ffffff;
                border:1px dashed #d9aabb;
                border-radius:17px;
                padding:30px 18px;
                text-align:center;
            ">
                <div style="font-size:30px;">
                    📁
                </div>

                <div style="
                    color:#881337;
                    font-size:14px;
                    font-weight:700;
                    margin-top:9px;
                ">
                    No documents yet
                </div>

                <div style="
                    color:#a18d95;
                    font-size:12px;
                    margin-top:6px;
                ">
                    Upload your first PDF, DOCX, or TXT
                    file to build your knowledge base.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    active_name = st.session_state.get(
        "active_document_name"
    )

    for index, document in enumerate(
        documents
    ):
        is_active = (
            active_name is not None
            and (
                Path(str(active_name)).name
                == document.name
                or _display_filename(active_name)
                == _display_filename(document.name)
            )
        )

        extension = (
            document.suffix
            .upper()
            .replace(
                ".",
                "",
            )
        )

        size_bytes = document.stat().st_size

        if size_bytes < 1024 * 1024:
            file_size = (
                f"{size_bytes / 1024:.1f} KB"
            )
        else:
            file_size = (
                f"{size_bytes / (1024 * 1024):.2f} MB"
            )

        col_info, col_delete = st.columns(
            [7, 1],
            gap="small",
        )

        with col_info:
            status = (
                "In use"
                if is_active
                else "Uploaded"
            )

            st.markdown(
                f"""
                <div class="vm-doc-row">
                    <div style="
                        display:flex;
                        align-items:center;
                        gap:12px;
                        min-width:0;
                    ">
                        <div style="
                            width:40px;
                            height:40px;
                            border-radius:12px;
                            background:#fce7ef;
                            display:flex;
                            align-items:center;
                            justify-content:center;
                            font-size:18px;
                            flex-shrink:0;
                        ">
                            📄
                        </div>

                        <div style="
                            min-width:0;
                        ">
                            <div style="
                                color:#29151d;
                                font-size:12px;
                                font-weight:700;
                                overflow-wrap:anywhere;
                            ">
                                {_display_filename(
                                    document.name
                                )}
                            </div>

                            <div style="
                                color:#a18d95;
                                font-size:10px;
                                margin-top:4px;
                            ">
                                {extension}
                                ·
                                {file_size}
                                ·
                                {status}
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_delete:
            if st.button(
                "×",
                key=f"delete_document_{index}",
                help=(
                    "Delete "
                    f"{_display_filename(document.name)}"
                ),
            ):
                if retrieval_pipeline is None:
                    st.error(
                        "Retrieval pipeline is unavailable."
                    )
                elif delete_document(
                    document,
                    retrieval_pipeline,
                ):
                    st.success(
                        "Document deleted."
                    )
                    st.rerun()


# =========================================================
# COMPACT DOCUMENT BAR
# =========================================================

def render_compact_document_bar() -> None:
    """Render the compact active-document bar."""

    active_name = st.session_state.get(
        "active_document_name"
    )

    if not active_name:
        return

    display_name = _display_filename(
        active_name
    )

    st.markdown(
        f"""
        <div class="vm-doc-bar">
            <div class="vm-doc-status">
                <span>📄</span>
                <span>{display_name}</span>
            </div>

            <span class="vm-doc-pill vm-badge-ready">
                Document active
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# CLEAR DOCUMENTS
# =========================================================

def clear_all_documents() -> None:
    """Clear saved documents from the upload directory."""

    for document in _list_documents():
        try:
            document.unlink()
        except OSError:
            continue

    st.session_state.active_document_id = None
    st.session_state.active_document_name = None
    st.session_state.current_document_count = 0

    st.session_state.pop(
        "current_evaluation",
        None,
    )

    st.session_state.pop(
        "evaluation_error",
        None,
    )

    st.session_state.current_sources = []

    RagasEvaluator.clear_current_report()


# =========================================================
# DOCUMENT UPLOADER
# =========================================================

def render_sidebar_pdf_uploader(
    retrieval_pipeline: RetrievalPipeline,
) -> None:
    """Render the direct PDF picker used by the sidebar."""

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        accept_multiple_files=False,
        help=(
            "Choose a PDF to add to your "
            "knowledge base."
        ),
        key="nlp_lens_sidebar_pdf_upload",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        return

    file_bytes = uploaded_file.getvalue()

    file_signature = (
        f"{uploaded_file.name}:"
        f"{uploaded_file.size}:"
        f"{hashlib.sha256(file_bytes).hexdigest()}"
    )

    if (
        st.session_state.get(
            "nlp_lens_last_sidebar_upload"
        )
        == file_signature
    ):
        return

    st.session_state.nlp_lens_last_sidebar_upload = (
        file_signature
    )

    RagasEvaluator.clear_current_report()

    st.session_state.pop(
        "current_evaluation",
        None,
    )

    st.session_state.pop(
        "evaluation_error",
        None,
    )

    st.session_state.knowledge_base_version = (
        st.session_state.get(
            "knowledge_base_version",
            0,
        )
        + 1
    )

    ingestion = IngestionPipeline()

    with st.spinner(
        "Indexing PDF..."
    ):
        try:
            saved_path = save_uploaded_file(
                uploaded_file
            )

            chunks = ingestion.ingest_file(
                saved_path
            )

            if not chunks:
                st.error(
                    "No readable text was found in the PDF."
                )
                return

            retrieval_pipeline.index(
                chunks
            )

            document_id = chunks[-1].document_id

            retrieval_pipeline.set_active_document(
                document_id
            )

            st.session_state.active_document_id = (
                document_id
            )

            st.session_state.active_document_name = (
                saved_path.name
            )

            st.session_state.current_document_count = (
                len(_list_documents())
            )

            st.session_state.current_sources = []

            st.session_state.app_navigation = "Chat"

            st.success(
                f"{uploaded_file.name} is ready."
            )

            st.rerun()

        except Exception as exc:
            st.error(
                f"Could not index "
                f"{uploaded_file.name}: {exc}"
            )


def render_document_uploader(
    retrieval_pipeline: RetrievalPipeline,
    on_indexed: Callable[[], None] | None = None,
) -> None:
    """Upload, ingest, and index documents."""

    st.markdown(
        """
        <div class="vm-page-header">
            <div class="vm-page-eyebrow">
                NLP LENS · KNOWLEDGE BASE
            </div>

            <div class="vm-page-title">
                Your documents.
            </div>

            <div class="vm-page-description">
                Build your private knowledge base.
                Upload documents, index their content,
                and ask your AI assistant questions
                with source references.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="vm-upload-card">
            <div class="vm-upload-icon">
                ☁
            </div>

            <div class="vm-upload-card-title">
                Add to your knowledge base
            </div>

            <div class="vm-upload-card-description">
                Upload PDF, DOCX, or TXT documents.
                NLP Lens will extract, process, and index
                the content for intelligent search.
            </div>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:7px;
                margin-bottom:8px;
            ">
                <span class="vm-doc-pill"
                    style="
                        background:#fce7ef;
                        color:#881337;
                    ">
                    PDF
                </span>

                <span class="vm-doc-pill"
                    style="
                        background:#fce7ef;
                        color:#881337;
                    ">
                    DOCX
                </span>

                <span class="vm-doc-pill"
                    style="
                        background:#fce7ef;
                        color:#881337;
                    ">
                    TXT
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=[
            "pdf",
            "docx",
            "txt",
        ],
        accept_multiple_files=True,
        help=(
            "Supported formats: "
            "PDF, DOCX, and TXT."
        ),
        key="nlp_lens_document_uploader",
    )

    if uploaded_files:

        st.markdown(
            f"""
            <div class="vm-file-count">
                ✓ {len(uploaded_files)} file(s) selected
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Upload and index documents",
            type="primary",
            use_container_width=True,
            key="index_documents",
        ):
            RagasEvaluator.clear_current_report()

            st.session_state.pop(
                "current_evaluation",
                None,
            )

            st.session_state.pop(
                "evaluation_error",
                None,
            )

            st.session_state.knowledge_base_version = (
                st.session_state.get(
                    "knowledge_base_version",
                    0,
                )
                + 1
            )

            ingestion = IngestionPipeline()

            indexed_count = 0
            errors: list[str] = []
            all_chunks = []

            last_document_id = None
            last_document_name = None

            progress = st.progress(
                0,
                text="Preparing documents...",
            )

            for index, uploaded_file in enumerate(
                uploaded_files
            ):
                try:
                    saved_path = save_uploaded_file(
                        uploaded_file
                    )

                    chunks = ingestion.ingest_file(
                        saved_path
                    )

                    if chunks:
                        all_chunks.extend(
                            chunks
                        )

                        last_document_id = (
                            chunks[-1].document_id
                        )

                        last_document_name = (
                            saved_path.name
                        )

                        indexed_count += 1

                    else:
                        errors.append(
                            f"{uploaded_file.name}: "
                            "no readable text found"
                        )

                except Exception as exc:
                    errors.append(
                        f"{uploaded_file.name}: {exc}"
                    )

                progress.progress(
                    (index + 1)
                    / len(uploaded_files),
                    text=(
                        f"Processed "
                        f"{index + 1} "
                        f"of "
                        f"{len(uploaded_files)}"
                    ),
                )

            progress.empty()

            if all_chunks:
                retrieval_pipeline.index(
                    all_chunks
                )

                if last_document_id is not None:
                    retrieval_pipeline.set_active_document(
                        last_document_id
                    )

                    st.session_state.active_document_id = (
                        last_document_id
                    )

                    st.session_state.active_document_name = (
                        last_document_name
                    )

            if indexed_count:
                st.session_state.current_document_count = (
                    len(_list_documents())
                )

                st.success(
                    f"Successfully indexed "
                    f"{indexed_count} document(s). "
                    "Your workspace is ready."
                )

                if on_indexed:
                    on_indexed()

                st.rerun()

            if errors:
                st.markdown(
                    "### Some documents could not "
                    "be processed"
                )

                for error in errors:
                    st.error(
                        error
                    )

    # Active document is intentionally not rendered here.
    render_document_list(
        retrieval_pipeline=retrieval_pipeline
    )
