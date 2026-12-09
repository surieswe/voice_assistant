
"""NLP Lens voice interface using Whisper, Agentic RAG, and Piper."""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from config.settings import settings
from frontend.components import render_citations
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech
from voice.voice_pipeline import VoicePipeline

PIPER_MODEL_PATH = Path(
    "models/tts/en_US-lessac-medium.onnx"
)


# =========================================================
# VOICE PIPELINE
# =========================================================

@st.cache_resource(show_spinner=False)
def get_voice_pipeline(
    _agent,
    knowledge_base_version: int,
) -> VoicePipeline:
    """Cache local voice models for the current knowledge-base version."""

    del knowledge_base_version

    speech_to_text = SpeechToText()

    if settings.tts_enabled:
        text_to_speech = TextToSpeech(
            model_path=PIPER_MODEL_PATH
        )
    else:
        text_to_speech = None

    return VoicePipeline(
        agent=_agent,
        speech_to_text=speech_to_text,
        text_to_speech=text_to_speech,
    )


# =========================================================
# HEADER
# =========================================================

def _render_voice_header() -> None:
    """Render the shared Chat / Voice workspace header."""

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
        if st.button(
            "💬 Chat",
            key="nlp_lens_chat_mode_from_voice",
            use_container_width=True,
        ):
            st.session_state.app_navigation = "Chat"
            st.rerun()

    with voice_col:
        st.markdown(
            """
            <div class="nlp-mode-button nlp-mode-active">
                🎙 Voice
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# VOICE HISTORY
# =========================================================

def _render_voice_history(
    history: list[dict],
) -> None:
    """Render previous voice conversations."""

    if not history:
        return

    st.markdown(
        """
        <div class="nlp-voice-history-title">
            Recent conversations
        </div>
        """,
        unsafe_allow_html=True,
    )

    for item in reversed(history[-5:]):

        question = item.get(
            "question",
            "",
        )

        answer = item.get(
            "answer",
            "",
        )

        citations = item.get(
            "citations",
            [],
        )

        if question:
            with st.chat_message("user"):
                st.markdown(question)

        if answer:
            with st.chat_message("assistant"):
                st.markdown(answer)

                render_citations(
                    citations
                )


# =========================================================
# MAIN VOICE INTERFACE
# =========================================================

def render_audio_ui(
    agent,
    knowledge_base_version: int = 0,
) -> None:
    """Capture browser audio and return a grounded spoken answer."""

    history = st.session_state.setdefault(
        "voice_messages",
        [],
    )

    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

    _render_voice_header()

    # -----------------------------------------------------
    # AUDIO INPUT
    # -----------------------------------------------------

    audio_file = st.audio_input(
        "Record your question",
        key="voice_audio_input",
    )

    if audio_file is None:
        st.caption(
            "Use the microphone control to start recording."
        )

    else:

        st.audio(
            audio_file
        )

        if st.button(
            "Transcribe and ask",
            type="primary",
            use_container_width=True,
            key="process_voice_question",
        ):

            pipeline = get_voice_pipeline(
                agent,
                knowledge_base_version,
            )

            audio_directory = Path(
                "data/audio"
            )

            audio_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            token = uuid.uuid4().hex

            input_path = (
                audio_directory
                / f"voice_input_{token}.wav"
            )

            output_path = (
                audio_directory
                / f"voice_response_{token}.wav"
            )

            input_path.write_bytes(
                audio_file.getvalue()
            )

            try:

                with st.spinner(
                    "Listening, retrieving, and preparing your response..."
                ):

                    result = pipeline.process_audio(
                        input_path,
                        output_path,
                    )

                question = result["question"]
                answer = result["answer"]
                citations = result.get(
                    "citations",
                    [],
                )

                # -----------------------------------------
                # SAVE VOICE CONVERSATION
                # -----------------------------------------

                history.append(
                    {
                        "question": question,
                        "answer": answer,
                        "citations": citations,
                    }
                )

                # -----------------------------------------
                # USER MESSAGE
                # -----------------------------------------

                with st.chat_message("user"):
                    st.markdown(
                        question
                    )

                # -----------------------------------------
                # ASSISTANT MESSAGE
                # -----------------------------------------

                with st.chat_message("assistant"):

                    st.markdown(
                        answer
                    )

                    render_citations(
                        citations
                    )

                # -----------------------------------------
                # SPOKEN RESPONSE
                # -----------------------------------------

                response_audio = result.get(
                    "response_audio"
                )

                if (
                    response_audio
                    and Path(
                        response_audio
                    ).is_file()
                ):

                    st.audio(
                        str(response_audio)
                    )

            except Exception as exc:

                st.error(
                    f"Voice processing failed: {exc}"
                )

            finally:

                try:
                    input_path.unlink(
                        missing_ok=True
                    )

                except OSError:
                    pass

    # -----------------------------------------------------
    # VOICE HISTORY
    # -----------------------------------------------------

    _render_voice_history(
        history
    )
