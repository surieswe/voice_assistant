"""Microphone audio recording utilities."""

from pathlib import Path

import numpy as np

try:
    import sounddevice as sd

    _SOUNDDEVICE_ERROR = None
except OSError as exc:
    sd = None
    _SOUNDDEVICE_ERROR = exc

from voice.audio_utils import save_audio


class AudioRecorder:
    """Record microphone audio and save it as a WAV file."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "float32",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be greater than zero.")

        if channels <= 0:
            raise ValueError("Number of channels must be greater than zero.")

        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype

    def record(
        self,
        duration: float,
        output_path: str | Path,
    ) -> Path:
        """Record microphone audio for a fixed duration."""

        if duration <= 0:
            raise ValueError("Recording duration must be greater than zero.")

        if sd is None:
            raise RuntimeError(
                "Microphone recording is unavailable because "
                "PortAudio is not installed. Use browser-based "
                "audio recording or provide an audio file."
            ) from _SOUNDDEVICE_ERROR

        output_file = Path(output_path)
        frames = int(self.sample_rate * duration)

        try:
            recording = sd.rec(
                frames,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
            )
            sd.wait()
        except Exception as exc:
            raise RuntimeError(f"Audio recording failed: {exc}") from exc

        audio = np.asarray(recording)

        if audio.size == 0:
            raise RuntimeError("Audio recording produced no samples.")

        return save_audio(
            audio,
            output_file,
            self.sample_rate,
        )
