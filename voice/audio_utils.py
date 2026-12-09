"""Audio loading, validation, normalization, and saving utilities."""

from pathlib import Path

import numpy as np
import soundfile as sf


def validate_audio_file(audio_path: str | Path) -> Path:
    """Validate an audio file path."""

    path = Path(audio_path)

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if not path.is_file():
        raise ValueError("Audio path must point to a file.")

    if path.stat().st_size == 0:
        raise ValueError("Audio file cannot be empty.")

    return path


def load_audio(
    audio_path: str | Path,
) -> tuple[np.ndarray, int]:
    """Load an audio file and return its samples and sample rate."""

    path = validate_audio_file(audio_path)

    try:
        audio, sample_rate = sf.read(
            str(path),
            dtype="float32",
            always_2d=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file: {exc}") from exc

    if audio.size == 0:
        raise ValueError("Audio contains no samples.")

    return audio, int(sample_rate)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio samples to the range [-1, 1]."""

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.size == 0:
        raise ValueError("Audio array cannot be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    peak = float(np.max(np.abs(audio)))

    if peak == 0:
        return audio.astype(np.float32, copy=True)

    normalized = audio.astype(np.float32) / peak

    return np.clip(normalized, -1.0, 1.0)


def save_audio(
    audio: np.ndarray,
    output_path: str | Path,
    sample_rate: int,
) -> Path:
    """Save audio samples to a file."""

    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a NumPy array.")

    if audio.size == 0:
        raise ValueError("Audio array cannot be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        sf.write(
            str(path),
            audio,
            sample_rate,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to save audio file: {exc}") from exc

    return path
