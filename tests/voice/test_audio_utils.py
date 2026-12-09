"""Unit tests for audio utility functions."""

import numpy as np
import pytest
import soundfile as sf

from voice.audio_utils import (
    load_audio,
    normalize_audio,
    save_audio,
    validate_audio_file,
)


def test_validate_audio_file_success(tmp_path):
    """Test validation of an existing audio file."""

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"audio data")

    result = validate_audio_file(audio_file)

    assert result == audio_file


def test_validate_audio_file_missing(tmp_path):
    """Test validation rejects missing files."""

    with pytest.raises(FileNotFoundError):
        validate_audio_file(tmp_path / "missing.wav")


def test_validate_audio_file_empty(tmp_path):
    """Test validation rejects empty files."""

    audio_file = tmp_path / "empty.wav"
    audio_file.touch()

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_audio_file(audio_file)


def test_validate_audio_file_directory(tmp_path):
    """Test validation rejects directories."""

    with pytest.raises(ValueError, match="must point to a file"):
        validate_audio_file(tmp_path)


def test_load_audio_success(tmp_path):
    """Test loading an audio file."""

    audio_file = tmp_path / "sample.wav"
    samples = np.array([0.1, 0.2, -0.2, 0.1], dtype=np.float32)

    sf.write(str(audio_file), samples, 16000)

    audio, sample_rate = load_audio(audio_file)

    assert audio.shape == samples.shape
    assert sample_rate == 16000
    assert audio.dtype == np.float32


def test_load_audio_invalid_file(tmp_path):
    """Test loading an invalid audio file."""

    audio_file = tmp_path / "invalid.wav"
    audio_file.write_text("not an audio file")

    with pytest.raises(RuntimeError, match="Failed to load audio"):
        load_audio(audio_file)


def test_normalize_audio():
    """Test audio normalization."""

    audio = np.array([0.5, -1.0, 0.25], dtype=np.float32)

    result = normalize_audio(audio)

    assert np.max(np.abs(result)) == pytest.approx(1.0)
    assert np.all(result >= -1.0)
    assert np.all(result <= 1.0)


def test_normalize_silent_audio():
    """Test normalization of silent audio."""

    audio = np.zeros(100, dtype=np.float32)

    result = normalize_audio(audio)

    assert np.array_equal(result, audio)


def test_normalize_rejects_empty_audio():
    """Test normalization rejects empty arrays."""

    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_audio(np.array([]))


def test_normalize_rejects_invalid_values():
    """Test normalization rejects NaN values."""

    audio = np.array([0.1, np.nan], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid values"):
        normalize_audio(audio)


def test_normalize_rejects_non_numpy_input():
    """Test normalization rejects non-NumPy inputs."""

    with pytest.raises(TypeError, match="NumPy array"):
        normalize_audio([0.1, 0.2])


def test_save_audio_success(tmp_path):
    """Test saving an audio file."""

    output_file = tmp_path / "output" / "sample.wav"
    audio = np.array([0.1, -0.1, 0.2], dtype=np.float32)

    result = save_audio(audio, output_file, 16000)

    assert result == output_file
    assert output_file.exists()

    loaded_audio, sample_rate = sf.read(
        str(output_file),
        dtype="float32",
    )

    assert sample_rate == 16000
    assert loaded_audio.shape == audio.shape


def test_save_audio_rejects_empty_array(tmp_path):
    """Test saving rejects empty audio."""

    with pytest.raises(ValueError, match="cannot be empty"):
        save_audio(
            np.array([]),
            tmp_path / "empty.wav",
            16000,
        )


def test_save_audio_rejects_invalid_sample_rate(tmp_path):
    """Test saving rejects invalid sample rates."""

    with pytest.raises(ValueError, match="Sample rate"):
        save_audio(
            np.array([0.1], dtype=np.float32),
            tmp_path / "sample.wav",
            0,
        )


def test_save_audio_rejects_invalid_values(tmp_path):
    """Test saving rejects NaN values."""

    audio = np.array([0.1, np.nan], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid values"):
        save_audio(
            audio,
            tmp_path / "sample.wav",
            16000,
        )
