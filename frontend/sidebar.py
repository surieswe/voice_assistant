"""NLP Lens application sidebar."""

from __future__ import annotations

import uuid

import streamlit as st

from config.settings import settings
from frontend.db import (
    delete_chat,
    get_chat_evaluation,
    get_messages,
    list_chats,
    list_documents,
)
from frontend.ingest import (
    MAX_PDF_SIZE_MB,
    ingest_uploaded_pdfs,
    remove_document,
    toggle_document_in_use,
)
from retrieval.retrieval_pipeline import RetrievalPipeline

CHAT_FILTERS = ["All", "NLP", "PDF"]


@st.dialog("Settings")
def _show_settings_dialog() -> None:
    """Display workspace model and service configuration."""
    st.markdown("**Models & Services**")
    st.caption(f"RAG LLM (Ollama): `{settings.ollama_model}`")
    st.caption("Fine-tuned NLP model: `voice-assistant-nlp`")
    st.caption(f"Whisper STT: `{settings.whisper_model}`")
    st.caption(f"Vector store (Qdrant): `{settings.qdrant_url}`")
    tts_state = "Enabled" if settings.tts_enabled else "Disabled"
    st.caption(f"Spoken replies (TTS): `{tts_state}`")


def _start_new_chat() -> None:
    """Switch to a fresh empty chat without creating duplicate empty chats."""
    current_messages = st.session_state.get("chat_messages") or []
    if current_messages:
        st.session_state.active_chat_id = uuid.uuid4().hex
        st.session_state.chat_messages = []
        st.session_state.current_sources = []
        st.session_state.current_contexts = []
        st.session_state.last_interaction = None
        st.session_state.pending_chat_question = None

    st.session_state.confirm_delete_chat_id = None
    st.session_state.pending_voice_audio = None
    st.session_state.current_evaluation = None
    st.session_state.eval_target_chat_id = st.session_state.get(
        "active_chat_id"
    )
    st.session_state.app_navigation = "Chat"
    st.session_state.focus_chat_input = True


def _load_chat_into_session(chat_id: str) -> None:
    """Load persisted messages for a selected chat into session_state."""
    messages = get_messages(chat_id)
    st.session_state.active_chat_id = chat_id
    st.session_state.chat_messages = messages
    st.session_state.pending_chat_question = None
    st.session_state.pending_voice_audio = None
    st.session_state.confirm_delete_chat_id = None
    st.session_state.app_navigation = "Chat"

    latest_sources: list[dict] = []
    latest_contexts: list[str] = []
    latest_interaction = None

    last_user_q = ""
    for msg in messages:
        if msg.get("role") == "user":
            last_user_q = msg.get("content", "")
        elif msg.get("role") == "assistant":
            if msg.get("source") == "pdf" and (
                msg.get("citations") or msg.get("contexts")
            ):
                latest_sources = msg.get("citations") or []
                latest_contexts = msg.get("contexts") or []
                if last_user_q:
                    latest_interaction = {
                        "question": last_user_q,
                        "answer": msg.get("content", ""),
                        "contexts": latest_contexts,
                    }

    st.session_state.current_sources = latest_sources
    st.session_state.current_contexts = latest_contexts
    st.session_state.last_interaction = latest_interaction
    st.session_state.eval_target_chat_id = chat_id
    st.session_state.current_evaluation = get_chat_evaluation(chat_id)


def _render_upload_feedback() -> None:
    """Display results of the latest PDF upload batch once."""
    feedback = st.session_state.pop("upload_feedback", None)
    if not feedback:
        return

    for fname in feedback.get("added", []):
        st.success(f"{fname} indexed and set to In use.")
    for dup in feedback.get("duplicates", []):
        st.info(dup)
    for err in feedback.get("errors", []):
        st.error(err)


def _render_documents_section(retrieval_pipeline: RetrievalPipeline) -> None:
    """Render PDF uploader and docs list with In use/Off toggle and X."""
    st.markdown(
        '<div class="nl-section">Your documents</div>',
        unsafe_allow_html=True,
    )

    nonce = st.session_state.get("uploader_nonce", 0)
    uploaded_files = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"PDF files only, up to {MAX_PDF_SIZE_MB} MB each.",
        key=f"nlp_lens_sidebar_pdf_upload_{nonce}",
        label_visibility="collapsed",
    )

    if uploaded_files:
        with st.spinner(
            "Extracting text, chunking, and indexing in Qdrant..."
        ):
            result = ingest_uploaded_pdfs(
                uploaded_files=list(uploaded_files),
                retrieval_pipeline=retrieval_pipeline,
            )
        st.session_state.upload_feedback = result
        st.session_state.uploader_nonce = nonce + 1
        st.rerun()

    _render_upload_feedback()

    docs = list_documents()
    if not docs:
        st.markdown(
            '<div class="nl-empty">No PDFs uploaded yet.</div>',
            unsafe_allow_html=True,
        )
        return

    for doc in docs:
        doc_id = doc["id"]
        filename = doc["filename"]
        in_use = bool(doc["in_use"])
        toggle_label = "In use" if in_use else "Off"
        state_cls = "on" if in_use else "off"

        name_col, toggle_col, del_col = st.columns(
            [4.5, 2.2, 1.3],
            gap="small",
        )

        with name_col:
            st.markdown(
                f'<div class="nl-doc-name-pill nl-doc-{state_cls}" '
                f'title="{filename}">{filename}</div>',
                unsafe_allow_html=True,
            )

        with toggle_col:
            if st.button(
                toggle_label,
                key=f"nlp_lens_doc_toggle_{state_cls}_{doc_id}",
                use_container_width=True,
                help=(
                    "Turn Off to exclude from search"
                    if in_use
                    else "Turn In use to include in search"
                ),
            ):
                toggle_document_in_use(
                    doc_id=doc_id,
                    in_use=not in_use,
                    retrieval_pipeline=retrieval_pipeline,
                )
                st.rerun()

        with del_col:
            if st.button(
                "×",
                key=f"nlp_lens_doc_delete_{doc_id}",
                use_container_width=True,
                help=f"Remove {filename} and delete its vectors",
            ):
                if remove_document(doc_id, retrieval_pipeline):
                    st.rerun()


def _render_recent_chats_section() -> None:
    """Render All / NLP / PDF filter and persistent chat history list."""
    st.markdown(
        '<div class="nl-section">Recent chats</div>',
        unsafe_allow_html=True,
    )

    current_filter = st.session_state.get("chat_filter", "All")
    if current_filter not in CHAT_FILTERS:
        current_filter = "All"

    with st.container(border=False, key="nl_filter_bar"):
        filter_cols = st.columns(3, gap="small")
        for col, label in zip(filter_cols, CHAT_FILTERS):
            is_selected = current_filter == label
            with col:
                if st.button(
                    label,
                    key=f"nlp_lens_filter_{label.lower()}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.chat_filter = label
                    st.rerun()

    chats = list_chats(chat_filter=st.session_state.get("chat_filter", "All"))

    active_chat_id = st.session_state.get("active_chat_id")
    confirm_delete_id = st.session_state.get("confirm_delete_chat_id")

    with st.container(border=False, key="nl_sidebar_chats"):
        if not chats:
            empty_messages = {
                "All": "No saved chats yet. Ask a question to start.",
                "NLP": "No NLP chats yet",
                "PDF": "No PDF chats yet",
            }
            empty_text = empty_messages.get(
                st.session_state.get("chat_filter", "All"),
                "No chats yet",
            )
            st.markdown(
                f'<div class="nl-empty">{empty_text}</div>',
                unsafe_allow_html=True,
            )
            return

        for chat in chats:
            chat_id = chat["id"]
            is_active = chat_id == active_chat_id
            badge = "PDF" if chat["type"] == "pdf" else "NLP"
            sublabel = "Document chat" if badge == "PDF" else "Expert model"
            label = f"{chat['title']}\n{badge}  ·  {sublabel}"

            row_col, del_col = st.columns([6, 1.3], gap="small")
            with row_col:
                state_key = "active" if is_active else "item"
                if st.button(
                    label,
                    key=f"nlp_lens_recent_{state_key}_{chat_id}",
                    use_container_width=True,
                    help=chat["title"],
                ):
                    _load_chat_into_session(chat_id)
                    st.rerun()

            with del_col:
                if st.button(
                    "×",
                    key=f"nlp_lens_chat_del_req_{chat_id}",
                    use_container_width=True,
                    help="Delete this chat",
                ):
                    st.session_state.confirm_delete_chat_id = (
                        None if confirm_delete_id == chat_id else chat_id
                    )
                    st.rerun()

            if confirm_delete_id == chat_id:
                st.caption(f"Delete '{chat['title']}'?")
                c_yes, c_no = st.columns(2, gap="small")
                with c_yes:
                    if st.button(
                        "Delete",
                        key=f"nlp_lens_chat_del_yes_{chat_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        delete_chat(chat_id)
                        st.session_state.confirm_delete_chat_id = None
                        if st.session_state.get("active_chat_id") == chat_id:
                            st.session_state.active_chat_id = uuid.uuid4().hex
                            st.session_state.chat_messages = []
                            st.session_state.current_sources = []
                            st.session_state.current_contexts = []
                            st.session_state.last_interaction = None
                        st.rerun()
                with c_no:
                    if st.button(
                        "Cancel",
                        key=f"nlp_lens_chat_del_no_{chat_id}",
                        use_container_width=True,
                    ):
                        st.session_state.confirm_delete_chat_id = None
                        st.rerun()


def render_sidebar(
    retrieval_pipeline: RetrievalPipeline,
) -> str:
    """Render the NLP Lens sidebar and return the active page name."""
    if "app_navigation" not in st.session_state:
        st.session_state.app_navigation = "Chat"
    if "chat_filter" not in st.session_state:
        st.session_state.chat_filter = "All"

    with st.sidebar:
        st.markdown(
            """
            <div class="nl-brand">
                <div class="nl-logo">
                    <svg width="20" height="20"
                         viewBox="0 0 24 24"
                         fill="none"
                         stroke="#fff"
                         stroke-width="2"
                         stroke-linecap="round"
                         stroke-linejoin="round">
                        <circle cx="11" cy="11" r="7"/>
                        <path d="M21 21l-4.3-4.3"/>
                        <path d="M8 11h6"/>
                        <path d="M11 8v6"/>
                    </svg>
                </div>
                <div class="nl-name">NLP Lens</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "＋  New chat",
            key="nlp_lens_new_chat",
            use_container_width=True,
            type="primary",
        ):
            _start_new_chat()
            st.rerun()

        _render_documents_section(retrieval_pipeline)
        _render_recent_chats_section()

        with st.container(border=False, key="nl_sidebar_footer"):
            st.markdown("<hr class='nl-divider'/>", unsafe_allow_html=True)

            is_eval = st.session_state.app_navigation == "Evaluation"
            if st.button(
                " Evaluation" if not is_eval else " Back to Chat",
                key="nlp_lens_nav_eval",
                use_container_width=True,
            ):
                if is_eval:
                    st.session_state.app_navigation = "Chat"
                else:
                    st.session_state.eval_target_chat_id = (
                        st.session_state.get("active_chat_id")
                    )
                    st.session_state.app_navigation = "Evaluation"
                st.rerun()

            if st.button(
                "⚙  Settings",
                key="nlp_lens_nav_settings",
                use_container_width=True,
            ):
                _show_settings_dialog()

    return st.session_state.app_navigation
