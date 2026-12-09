"""Local speech-to-text transcription using Faster-Whisper."""

from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel


class SpeechToText:
    """Convert audio files into text using a local Whisper model."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
    ) -> None:
        """Initialize the Whisper speech recognition model."""

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language

        self.model: Any = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(
        self,
        audio_path: str | Path,
    ) -> dict[str, Any]:
        """Transcribe an audio file and return text and metadata."""

        path = Path(audio_path)

        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if not path.is_file():
            raise ValueError("Audio path must point to a file.")

        if path.stat().st_size == 0:
            raise ValueError("Audio file cannot be empty.")

        try:
            segments, info = self.model.transcribe(
                str(path),
                language=self.language,
                beam_size=5,
                vad_filter=True,
            )

            segment_list = list(segments)

        except Exception as exc:
            raise RuntimeError(f"Audio transcription failed: {exc}") from exc

        text = " ".join(
            segment.text.strip()
            for segment in segment_list
            if segment.text.strip()
        ).strip()

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
        }
