"""Unified Chat & Voice workspace view for NLP Lens."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from assistant_router import AssistantRouter
from frontend.adapters import route_question
from frontend.components import safe_text
from frontend.db import add_message, get_chat_evaluation, list_documents
from frontend.ingest import display_filename, get_full_page_text
from frontend.voice import synthesize_speech, transcribe_audio_bytes
from retrieval.retrieval_pipeline import RetrievalPipeline


@st.dialog("Source Page Preview", width="large")
def _show_full_page_dialog(source_name: str, page_number: int | None) -> None:
    """Display full extracted PDF page text in a modal dialog."""
    resolved_name, resolved_page, page_text = get_full_page_text(
        source_name,
        page_number=page_number,
    )
    page_suffix = (
        f" · Page {resolved_page}" if resolved_page is not None else ""
    )
    st.markdown(f"**{resolved_name}{page_suffix}**")
    st.text_area(
        "Extracted page text",
        value=page_text,
        height=420,
        disabled=True,
        label_visibility="collapsed",
        key=f"full_page_text_{resolved_name}_{resolved_page}",
    )


def _render_copy_button(plain_text: str, button_uid: str) -> None:
    """Render clipboard copy button with 2-second 'Copied' feedback."""
    safe_json = json.dumps(plain_text).replace("</", "<\\/")
    safe_uid = "".join(ch for ch in button_uid if ch.isalnum() or ch in "_-")
    html_snippet = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          background: transparent;
          font-family: Inter, -apple-system, sans-serif;
        }}
        .nl-copy-btn {{
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 4px 12px;
          font-size: 12px;
          font-weight: 600;
          color: #4A2A32;
          background: #FFFFFF;
          border: 1px solid #E9DCDD;
          border-radius: 8px;
          cursor: pointer;
          transition: all 0.15s ease;
        }}
        .nl-copy-btn:hover {{
          background: #FCE7EF;
          border-color: #D98BA0;
          color: #881337;
        }}
        .nl-copy-btn.copied {{
          background: #FCE7EF;
          border-color: #881337;
          color: #881337;
        }}
      </style>
    </head>
    <body>
      <button id="copy_{safe_uid}" class="nl-copy-btn" type="button">
        <span>Copy</span>
      </button>
      <script>
        (function() {{
          const textToCopy = {safe_json};
          const btn = document.getElementById("copy_{safe_uid}");
          let resetTimer = null;

          function markCopied() {{
            btn.classList.add("copied");
            btn.innerHTML = "<span>Copied</span>";
            if (resetTimer) clearTimeout(resetTimer);
            resetTimer = setTimeout(function() {{
              btn.classList.remove("copied");
              btn.innerHTML = "<span>Copy</span>";
            }}, 2000);
          }}

          function fallbackCopy(text) {{
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.setAttribute("readonly", "");
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            try {{
              document.execCommand("copy");
              markCopied();
            }} finally {{
              document.body.removeChild(ta);
            }}
          }}

          btn.addEventListener("click", function() {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              navigator.clipboard.writeText(textToCopy).then(
                markCopied,
                function() {{ fallbackCopy(textToCopy); }}
              );
            }} else {{
              fallbackCopy(textToCopy);
            }}
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_snippet, height=34)


def _focus_chat_input_if_requested() -> None:
    """Focus the Streamlit chat input box after clicking New chat."""
    if not st.session_state.pop("focus_chat_input", False):
        return
    components.html(
        """
        <script>
        setTimeout(function() {
          try {
            const doc = window.parent.document;
            const sel = '[data-testid="stChatInput"] textarea';
            const input = doc.querySelector(sel);
            if (input) { input.focus(); }
          } catch (e) {}
        }, 80);
        </script>
        """,
        height=0,
    )


def _render_header() -> None:
    """Render 'Ask anything' title + persistent Chat/Voice toggle."""
    mode = st.session_state.get("mode", "chat")
    left_col, right_col = st.columns([3.4, 1.6], vertical_alignment="center")

    with left_col:
        st.markdown(
            """
            <div class="nlp-chat-header">
                <div class="nlp-chat-title">Ask anything</div>
                <div class="nlp-chat-desc">
                    Uses your PDFs when relevant, otherwise the NLP model
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(border=False, key="nl_mode_bar"):
            chat_col, voice_col = st.columns(2, gap="small")
            with chat_col:
                if st.button(
                    "Chat",
                    key="nlp_lens_mode_chat",
                    type="primary" if mode == "chat" else "secondary",
                    use_container_width=True,
                ):
                    if mode != "chat":
                        st.session_state.mode = "chat"
                        st.rerun()
            with voice_col:
                if st.button(
                    " Voice",
                    key="nlp_lens_mode_voice",
                    type="primary" if mode == "voice" else "secondary",
                    use_container_width=True,
                ):
                    if mode != "voice":
                        st.session_state.mode = "voice"
                        st.rerun()


def _format_source_badge_html(message: dict[str, Any]) -> str:
    """Render pink provenance badge and page pills for an answer."""
    source = message.get("source") or "nlp"
    citations = message.get("citations") or []
    page_refs = message.get("page_refs") or []

    if source == "pdf":
        primary_doc = ""
        if citations and isinstance(citations[0], dict):
            primary_doc = display_filename(citations[0].get("source", ""))
        doc_part = f" · {html.escape(primary_doc)}" if primary_doc else ""
        page_pills = "".join(
            f'<span class="nl-page-pill">p. {html.escape(str(page))}</span>'
            for page in page_refs
        )
        return (
            '<div class="nl-badge-row">'
            f'<span class="nl-source-badge">From your PDF{doc_part}</span>'
            f"{page_pills}"
            "</div>"
        )

    return (
        '<div class="nl-badge-row">'
        '<span class="nl-source-badge">'
        "NLP expert model"
        "</span>"
        "</div>"
    )


def _render_welcome_state(in_use_docs: list[dict[str, Any]]) -> None:
    """Render welcome state when active chat has no messages yet."""
    doc_hint = (
        f"{len(in_use_docs)} PDF document(s) ready for questions."
        if in_use_docs
        else "Upload a PDF in the sidebar or ask any NLP question right away."
    )
    st.markdown(
        f"""
        <div class="nl-welcome-card">
            <div class="nl-welcome-title">Welcome to NLP Lens</div>
            <div class="nl-welcome-sub">
                Ask questions about your uploaded PDFs with page citations,
                or tap the fine-tuned NLP expert model via text or voice.
            </div>
            <div class="nl-welcome-status">{html.escape(doc_hint)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_messages(messages: list[dict[str, Any]]) -> None:
    """Render messages in order with badges, audio, and Copy buttons."""
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue

        if role == "user":
            with st.chat_message("user"):
                if msg.get("is_voice"):
                    st.markdown(
                        '<div class="nl-voice-tag">Voice message</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(content)
            continue

        with st.chat_message("assistant"):
            st.markdown(_format_source_badge_html(msg), unsafe_allow_html=True)

            audio_path = msg.get("audio_path")
            if audio_path and Path(str(audio_path)).is_file():
                st.audio(str(audio_path))

            st.markdown(content)

            msg_uid = str(msg.get("id") or f"msg_{idx}")
            _render_copy_button(content, msg_uid)


def _queue_user_question(
    question: str,
    *,
    is_voice: bool,
    speak_response: bool = False,
) -> dict[str, Any] | None:
    """Persist user question immediately and queue assistant generation."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        return None

    chat_id = st.session_state.active_chat_id
    messages = st.session_state.setdefault("chat_messages", [])
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]

    user_msg = add_message(
        chat_id=chat_id,
        role="user",
        content=cleaned_q,
        is_voice=is_voice,
    )
    messages.append(user_msg)

    pending = {
        "chat_id": chat_id,
        "question": cleaned_q,
        "prior_history": prior_history,
        "is_voice": is_voice,
        "speak_response": speak_response,
    }
    st.session_state.pending_chat_question = pending
    return pending


def _generate_and_save_answer(
    pending: dict[str, Any],
    *,
    retrieval_pipeline: RetrievalPipeline,
    assistant_router: AssistantRouter,
) -> None:
    """Run routing, optional TTS, persist answer, and update session state."""
    chat_id = str(pending["chat_id"])
    cleaned_q = str(pending["question"])
    prior_history = list(pending.get("prior_history") or [])
    speak_response = bool(pending.get("speak_response", False))
    messages = st.session_state.setdefault("chat_messages", [])

    doc_ids = list(st.session_state.get("selected_docs") or [])
    routing_mode = st.session_state.get("answer_routing", "Auto")

    try:
        response = route_question(
            cleaned_q,
            routing_mode=routing_mode,
            doc_ids=doc_ids,
            retrieval_pipeline=retrieval_pipeline,
            assistant_router=assistant_router,
            chat_history=prior_history,
        )
        answer_text = str(response.get("answer") or "").strip()
        source = response.get("source", "nlp")
        page_refs = response.get("page_refs") or []
        citations = response.get("citations") or []
        contexts = response.get("contexts") or []

        audio_path_str: str | None = None
        if speak_response and answer_text:
            generated_audio = synthesize_speech(answer_text)
            if generated_audio is not None:
                audio_path_str = str(generated_audio)

        assistant_msg = add_message(
            chat_id=chat_id,
            role="assistant",
            content=answer_text,
            source=source,
            page_refs=page_refs,
            citations=citations,
            contexts=contexts,
            is_voice=speak_response,
            audio_path=audio_path_str,
        )
        messages.append(assistant_msg)

        if source == "pdf":
            st.session_state.current_sources = citations
            st.session_state.current_contexts = contexts
            st.session_state.last_interaction = {
                "question": cleaned_q,
                "answer": answer_text,
                "contexts": contexts,
            }
        else:
            st.session_state.current_sources = []
            st.session_state.current_contexts = []

    except Exception as exc:
        err_text = f"I couldn't complete that request: {exc}"
        err_msg = add_message(
            chat_id=chat_id,
            role="assistant",
            content=err_text,
            source="nlp",
        )
        messages.append(err_msg)


def _submit_question(
    question: str,
    *,
    is_voice: bool,
    retrieval_pipeline: RetrievalPipeline,
    assistant_router: AssistantRouter,
    speak_response: bool = False,
) -> None:
    """Process a user question synchronously, persisting both turns."""
    pending = _queue_user_question(
        question,
        is_voice=is_voice,
        speak_response=speak_response,
    )
    if pending is None:
        return
    st.session_state.pop("pending_chat_question", None)
    with st.spinner("Thinking and retrieving grounded context..."):
        _generate_and_save_answer(
            pending,
            retrieval_pipeline=retrieval_pipeline,
            assistant_router=assistant_router,
        )


def _process_pending_submission(
    pending_slot: Any,
    *,
    retrieval_pipeline: RetrievalPipeline,
    assistant_router: AssistantRouter,
) -> None:
    """Handle queued voice STT or text answer generation inside chat area."""
    active_chat_id = st.session_state.get("active_chat_id")

    pending_voice = st.session_state.pop("pending_voice_audio", None)
    if isinstance(pending_voice, dict) and (
        pending_voice.get("chat_id") == active_chat_id
    ):
        try:
            with pending_slot.container():
                with st.chat_message("user"):
                    st.markdown(
                        '<div class="nl-voice-tag">Voice message</div>',
                        unsafe_allow_html=True,
                    )
                    with st.spinner("Transcribing voice message..."):
                        stt_result = transcribe_audio_bytes(
                            pending_voice["audio_bytes"]
                        )
            transcript = stt_result["text"]
            queued = _queue_user_question(
                transcript,
                is_voice=True,
                speak_response=True,
            )
            if queued is None:
                st.session_state.voice_error_message = (
                    "Could not detect speech. Please record again."
                )
        except Exception as exc:
            st.session_state.voice_error_message = str(exc)
        st.rerun()

    pending = st.session_state.pop("pending_chat_question", None)
    if isinstance(pending, dict) and pending.get("chat_id") == active_chat_id:
        with pending_slot.container():
            with st.chat_message("assistant"):
                with st.spinner("Thinking and retrieving grounded context..."):
                    _generate_and_save_answer(
                        pending,
                        retrieval_pipeline=retrieval_pipeline,
                        assistant_router=assistant_router,
                    )
        st.rerun()


def _render_voice_composer() -> None:
    """Render st.audio_input flow: Record, Stop, Preview, Send."""
    nonce = st.session_state.get("voice_input_nonce", 0)
    audio_file = st.audio_input(
        "Record your question",
        key=f"nlp_lens_voice_recorder_{nonce}",
    )

    voice_error = st.session_state.pop("voice_error_message", None)
    if voice_error:
        st.error(voice_error)

    if audio_file is None:
        st.caption(
            "Click the microphone to record, stop when finished, then "
            "preview and Send. If mic permission is denied, enable it in "
            "your browser site settings."
        )
        return

    audio_bytes = audio_file.getvalue()
    st.audio(audio_bytes)

    send_col, rerecord_col = st.columns([1.4, 1], gap="small")
    with send_col:
        if st.button(
            "Send voice question",
            key=f"nlp_lens_voice_send_{nonce}",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pending_voice_audio = {
                "chat_id": st.session_state.get("active_chat_id"),
                "audio_bytes": audio_bytes,
            }
            st.session_state.voice_input_nonce = nonce + 1
            st.rerun()

    with rerecord_col:
        if st.button(
            "Re-record",
            key=f"nlp_lens_voice_rerecord_{nonce}",
            use_container_width=True,
        ):
            st.session_state.voice_input_nonce = nonce + 1
            st.session_state.pop("voice_error_message", None)
            st.rerun()


def _render_source_preview_column(
    citations: list[Any],
    contexts: list[str],
) -> None:
    """Render the right Source preview column + legend."""
    st.markdown(
        """
        <div class="nlp-source-panel">
            <div class="nlp-source-panel-title">Source preview</div>
            <div class="nlp-source-panel-subtitle">
                References supporting the active PDF answer
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not citations:
        st.markdown(
            """
            <div class="nlp-source-empty">
                <div class="nlp-source-empty-icon">◇</div>
                <div class="nlp-source-empty-title">No PDF source active</div>
                <div class="nlp-source-empty-text">
                    When an answer comes from your uploaded PDFs,
                    highlighted passages and page previews appear here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for index, citation in enumerate(citations, start=1):
            if isinstance(citation, dict):
                raw_source = citation.get("source") or "Uploaded document"
                page = citation.get("page")
                preview = str(citation.get("text") or "").strip()
            else:
                raw_source = getattr(citation, "source", "Uploaded document")
                page = getattr(citation, "page", None)
                preview = str(getattr(citation, "text", "") or "").strip()

            source_name = display_filename(raw_source)
            if not preview and 0 <= index - 1 < len(contexts):
                preview = contexts[index - 1]

            page_label = f"p. {page}" if page is not None else ""
            if preview:
                snippet = preview[:220].rstrip() + (
                    "..." if len(preview) > 220 else ""
                )
                safe_snippet = safe_text(snippet)
                preview_html = (
                    f'<div class="nlp-source-highlight">{safe_snippet}</div>'
                )
            else:
                preview_html = (
                    '<div class="nlp-source-placeholder">'
                    "Passage retrieved from your uploaded PDF."
                    "</div>"
                )

            safe_src = safe_text(source_name)
            safe_page = safe_text(page_label, "")
            st.markdown(
                f"""
                <div class="nlp-source-card">
                    <div class="nlp-source-card-top">
                        <div class="nlp-source-name">{safe_src}</div>
                        <div class="nlp-source-page">{safe_page}</div>
                    </div>
                    {preview_html}
                    <div class="nlp-source-number">Source {index}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "Open full page",
                key=f"nlp_source_open_{index}_{source_name}_{page}",
                use_container_width=True,
            ):
                _show_full_page_dialog(source_name, page)

    st.markdown(
        """
        <div class="nl-legend-card">
            <div class="nl-legend-title">HOW ANSWERS ARE CHOSEN</div>
            <div class="nl-legend-item">
                <span class="nl-legend-pill">PDF</span>
                <span>Found in your In use PDFs, with page references.</span>
            </div>
            <div class="nl-legend-item">
                <span class="nl-legend-pill">Model</span>
                <span>General NLP knowledge from the fine-tuned model.</span>
            </div>
            <div class="nl-legend-item">
                <span class="nl-legend-pill">Voice</span>
                <span>
                    Speech transcribed by Whisper, answered, and read aloud.
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_chat_id = st.session_state.get("active_chat_id")
    messages = st.session_state.get("chat_messages") or []
    if active_chat_id and messages:
        chat_eval = get_chat_evaluation(active_chat_id)
        if chat_eval is not None:
            scores = chat_eval.get("scores") or {}
            f_val = scores.get("faithfulness")
            r_val = scores.get("answer_relevancy")
            p_val = scores.get("context_precision")
            f_txt = f"{f_val:.2f}" if isinstance(f_val, (int, float)) else "—"
            r_txt = f"{r_val:.2f}" if isinstance(r_val, (int, float)) else "—"
            p_txt = f"{p_val:.2f}" if isinstance(p_val, (int, float)) else "—"
            st.markdown(
                f"""
                <div class="nl-legend-card">
                    <div class="nl-legend-title">THIS CHAT EVALUATION</div>
                    <div class="nl-legend-item">
                        <span>
                            Faithfulness: <strong>{f_txt}</strong> ·
                            Relevancy: <strong>{r_txt}</strong> ·
                            Precision: <strong>{p_txt}</strong>
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn_label = "View / re-run chat eval"
        else:
            btn_label = "Evaluate this chat"

        if st.button(
            btn_label,
            key=f"nlp_lens_open_chat_eval_{active_chat_id}",
            use_container_width=True,
        ):
            st.session_state.eval_target_chat_id = active_chat_id
            st.session_state.app_navigation = "Evaluation"
            st.rerun()


def render_chat_view(
    assistant_router: AssistantRouter,
    retrieval_pipeline: RetrievalPipeline,
) -> None:
    """Render the 3-section NLP Lens workspace."""
    all_docs = list_documents()
    in_use_docs = [doc for doc in all_docs if doc["in_use"]]
    messages = st.session_state.setdefault("chat_messages", [])
    current_sources = st.session_state.get("current_sources", [])
    current_contexts = st.session_state.get("current_contexts", [])

    mode = st.session_state.get("mode", "chat")
    chat_col, source_col = st.columns([7, 3], gap="medium")

    with chat_col:
        _render_header()

        history_box = st.container(
            height=450,
            border=False,
            key="nl_chat_scroll",
        )
        with history_box:
            if not messages and not (
                st.session_state.get("pending_voice_audio")
                or st.session_state.get("pending_chat_question")
            ):
                _render_welcome_state(in_use_docs)
            else:
                _render_messages(messages)
            pending_slot = st.empty()

        if mode == "voice":
            _render_voice_composer()

    with source_col:
        source_box = st.container(
            height=560,
            border=False,
            key="nl_source_scroll",
        )
        with source_box:
            _render_source_preview_column(current_sources, current_contexts)

    if mode != "voice":
        prompt = st.chat_input(
            "Ask anything...",
            key="nlp_lens_chat_input",
        )
        _focus_chat_input_if_requested()
        if prompt and prompt.strip():
            _queue_user_question(
                prompt.strip(),
                is_voice=False,
                speak_response=False,
            )
            st.rerun()

    _process_pending_submission(
        pending_slot,
        retrieval_pipeline=retrieval_pipeline,
        assistant_router=assistant_router,
    )
