"""Local text-to-speech generation using Piper."""

import wave
from pathlib import Path

from piper import PiperVoice


class TextToSpeech:
    """Convert text into speech using a local Piper voice model."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = (
            Path(config_path) if config_path is not None else None
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Piper model not found: {self.model_path}"
            )

        if not self.model_path.is_file():
            raise ValueError("Model path must point to a file.")

        if self.config_path is not None:
            if not self.config_path.exists():
                raise FileNotFoundError(
                    f"Piper config not found: {self.config_path}"
                )

        try:
            self.voice = PiperVoice.load(
                str(self.model_path),
                config_path=(
                    str(self.config_path)
                    if self.config_path is not None
                    else None
                ),
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Piper voice model: {exc}"
            ) from exc

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
    ) -> Path:
        """Generate speech and save it as a WAV file."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty.")

        output_file = Path(output_path)
        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            with wave.open(str(output_file), "wb") as wav_file:
                self.voice.synthesize_wav(
                    text.strip(),
                    wav_file,
                )
        except Exception as exc:
            raise RuntimeError(f"Speech synthesis failed: {exc}") from exc

        if not output_file.exists() or output_file.stat().st_size <= 44:
            raise RuntimeError("Piper did not generate a valid audio file.")

        return output_file
