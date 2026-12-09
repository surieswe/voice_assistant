"""End-to-end voice pipeline for the Agentic RAG assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.agentic_rag import AgenticRAG
from voice.audio_recorder import AudioRecorder
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech


class VoicePipeline:
    """Connect microphone input, speech recognition, RAG, and speech output."""

    def __init__(
        self,
        agent: AgenticRAG,
        speech_to_text: SpeechToText,
        text_to_speech: TextToSpeech | None,
        audio_recorder: AudioRecorder | None = None,
    ) -> None:
        self.agent = agent
        self.speech_to_text = speech_to_text
        self.text_to_speech = text_to_speech
        self.audio_recorder = (
            audio_recorder if audio_recorder is not None else AudioRecorder()
        )

    def transcribe(self, audio_path: str | Path) -> dict[str, Any]:
        """Transcribe an audio file."""
        return self.speech_to_text.transcribe(audio_path)

    def ask(self, question: str) -> dict[str, Any]:
        """Send a text question to the Agentic RAG assistant."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        result = self.agent.invoke(question.strip())
        answer = result.get("answer", "")
        if not isinstance(answer, str) or not answer.strip():
            error = result.get("error")
            if error:
                raise RuntimeError(f"Agentic RAG failed: {error}")
            raise RuntimeError("Agentic RAG returned an empty answer.")
        return {
            "question": result.get("question", question.strip()),
            "answer": answer.strip(),
            "citations": result.get("citations", []) or [],
            "retrieved_chunks": result.get("retrieved_chunks", []) or [],
        }

    def synthesize(
        self,
        answer: str,
        output_path: str | Path,
    ) -> Path | None:
        """Convert an answer into speech when TTS is enabled."""
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Answer cannot be empty.")
        if self.text_to_speech is None:
            return None
        return self.text_to_speech.synthesize(answer.strip(), output_path)

    def process_audio(
        self,
        audio_path: str | Path,
        output_path: str | Path,
    ) -> dict[str, Any]:
        """Transcribe, answer with RAG, and optionally synthesize speech."""
        transcription = self.transcribe(audio_path)
        question = str(transcription.get("text", "")).strip()
        if not question:
            raise RuntimeError("Speech transcription produced no text.")
        response = self.ask(question)
        response_audio = self.synthesize(response["answer"], output_path)
        return {
            "transcription": transcription,
            "question": response["question"],
            "answer": response["answer"],
            "citations": response["citations"],
            "retrieved_chunks": response["retrieved_chunks"],
            "response_audio": response_audio,
        }

    def record_and_process(
        self,
        recording_path: str | Path,
        response_path: str | Path,
        duration: float = 5.0,
    ) -> dict[str, Any]:
        """Record microphone audio and process it end to end."""
        recorded_audio = self.audio_recorder.record(
            duration=duration,
            output_path=recording_path,
        )
        result = self.process_audio(recorded_audio, response_path)
        result["recorded_audio"] = recorded_audio
        return result
