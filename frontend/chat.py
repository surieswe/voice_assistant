"""NLP Lens text chat interface."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.components import render_source_panel


def _extract_context_texts(
    result: dict[str, Any],
) -> list[str]:
    """Extract text passages from agent state."""

    contexts = (
        result.get("retrieved_contexts")
        or result.get("contexts")
        or result.get("retrieved_chunks")
        or []
    )

    context_texts: list[str] = []

    for item in contexts:
        if isinstance(item, str):
            if item.strip():
                context_texts.append(
                    item.strip()
                )

        elif isinstance(item, dict):
            text = (
                item.get("text")
                or item.get("page_content")
                or item.get("content")
            )

            if (
                isinstance(text, str)
                and text.strip()
            ):
                context_texts.append(
                    text.strip()
                )

        else:
            text = (
                getattr(
                    item,
                    "text",
                    None,
                )
                or getattr(
                    item,
                    "page_content",
                    None,
                )
                or getattr(
                    item,
                    "content",
                    None,
                )
            )

            if (
                isinstance(text, str)
                and text.strip()
            ):
                context_texts.append(
                    text.strip()
                )

    if not context_texts:
        raw_context = result.get(
            "context"
        )

        if (
            isinstance(raw_context, str)
            and raw_context.strip()
        ):
            context_texts.append(
                raw_context.strip()
            )

    return context_texts


def _answer_payload(
    result: dict[str, Any],
) -> tuple[str, list[Any], list[str]]:
    """Extract answer, citations, and contexts."""

    answer = result.get(
        "answer",
        "",
    )

    citations = result.get(
        "citations",
        [],
    ) or []

    if (
        not isinstance(answer, str)
        or not answer.strip()
    ):
        error = result.get(
            "error"
        )

        if error:
            raise RuntimeError(
                str(error)
            )

        raise RuntimeError(
            "The assistant returned an empty response."
        )

    return (
        answer.strip(),
        citations,
        _extract_context_texts(result),
    )


def _store_last_interaction(
    question: str,
    answer: str,
    contexts: list[str],
) -> None:
    """Store the latest interaction for evaluation."""

    st.session_state.last_interaction = {
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }


def _render_chat_header() -> None:
    """Render the compact ChatGPT-style header."""

    st.markdown(
        """
        <div class="nlp-chat-header">
            <div class="nlp-chat-title">
                Ask anything
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chat_col, voice_col = st.columns(
        [1, 1],
        gap="small",
    )

    with chat_col:
        st.markdown(
            """
            <div class="nlp-mode-button nlp-mode-active">
                ◔&nbsp;&nbsp;Chat
            </div>
            """,
            unsafe_allow_html=True,
        )

    with voice_col:
        if st.button(
            "♩  Voice",
            key="nlp_lens_voice_mode",
            use_container_width=True,
        ):
            st.session_state.app_navigation = (
                "Voice"
            )
            st.rerun()


def _render_messages(
    messages: list[dict[str, Any]],
) -> None:
    """Render conversation history."""

    for message in messages:
        role = message.get(
            "role"
        )

        if role not in {
            "user",
            "assistant",
        }:
            continue

        content = message.get(
            "content",
            "",
        )

        if not content:
            continue

        with st.chat_message(role):
            st.markdown(content)


def render_chat(
    agent,
) -> None:
    """Render the three-section Chat workspace."""

    messages = st.session_state.setdefault(
        "chat_messages",
        [],
    )

    current_sources = st.session_state.get(
        "current_sources",
        [],
    )

    current_contexts = st.session_state.get(
        "current_contexts",
        [],
    )

    _render_chat_header()

    st.markdown(
        '<div class="nlp-chat-workspace">',
        unsafe_allow_html=True,
    )

    chat_column, source_column = st.columns(
        [7, 3],
        gap="medium",
    )

    with chat_column:
        chat_history_container = st.container(
            height=500,
            border=False,
        )

        with chat_history_container:
            _render_messages(
                messages
            )

        prompt = st.chat_input(
            "Ask anything...",
            key="nlp_lens_chat_input",
        )

        if not prompt:
            prompt = st.session_state.pop(
                "pending_chat_question",
                None,
            )

        if prompt:
            prompt = prompt.strip()

        if prompt:
            messages.append(
                {
                    "role": "user",
                    "content": prompt,
                }
            )

            with chat_history_container:
                with st.chat_message("user"):
                    st.markdown(prompt)

            prior_history = [
                {
                    "role": message["role"],
                    "content": message["content"],
                }
                for message in messages[:-1]
                if (
                    message.get("role")
                    in {
                        "user",
                        "assistant",
                    }
                    and message.get("content")
                )
            ]

            with chat_history_container:
                with st.chat_message(
                    "assistant"
                ):
                    with st.spinner(
                        "Thinking..."
                    ):
                        try:
                            try:
                                result = agent.invoke(
                                    prompt,
                                    chat_history=prior_history,
                                )

                            except TypeError:
                                result = agent.invoke(
                                    prompt
                                )

                            (
                                answer,
                                citations,
                                contexts,
                            ) = _answer_payload(
                                result
                            )

                            st.markdown(
                                answer
                            )

                            messages.append(
                                {
                                    "role": "assistant",
                                    "content": answer,
                                    "citations": citations,
                                }
                            )

                            st.session_state.current_sources = (
                                citations
                            )

                            st.session_state.current_contexts = (
                                contexts
                            )

                            current_sources = citations
                            current_contexts = contexts

                            try:
                                _store_last_interaction(
                                    question=prompt,
                                    answer=answer,
                                    contexts=contexts,
                                )

                            except Exception as evaluation_error:
                                st.session_state.evaluation_error = (
                                    str(
                                        evaluation_error
                                    )
                                )

                        except Exception as exc:
                            error_message = (
                                "I couldn't complete "
                                f"that request: {exc}"
                            )

                            st.error(
                                error_message
                            )

                            messages.append(
                                {
                                    "role": "assistant",
                                    "content": error_message,
                                    "citations": [],
                                }
                            )

                            st.session_state.current_sources = []
                            st.session_state.current_contexts = []

                            current_sources = []
                            current_contexts = []

    with source_column:
        render_source_panel(
            current_sources,
            current_contexts,
        )

    st.markdown(
        "</div>",
        unsafe_allow_html=True,
    )