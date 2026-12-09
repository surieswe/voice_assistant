"""Unit tests for the SpeechToText class."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from voice.speech_to_text import SpeechToText


@pytest.fixture
def speech_to_text():
    """Create a SpeechToText instance without loading Whisper."""

    instance = SpeechToText.__new__(SpeechToText)
    instance.model_size = "base"
    instance.device = "cpu"
    instance.compute_type = "int8"
    instance.language = None
    instance.model = Mock()

    return instance


def test_transcribe_returns_text_and_metadata(
    speech_to_text,
    tmp_path,
):
    """Test successful audio transcription."""

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"audio data")

    speech_to_text.model.transcribe.return_value = (
        iter(
            [
                SimpleNamespace(text=" Hello"),
                SimpleNamespace(text=" world! "),
            ]
        ),
        SimpleNamespace(
            language="en",
            language_probability=0.99,
            duration=2.5,
        ),
    )

    result = speech_to_text.transcribe(audio_file)

    assert result["text"] == "Hello world!"
    assert result["language"] == "en"
    assert result["language_probability"] == 0.99
    assert result["duration"] == 2.5

    speech_to_text.model.transcribe.assert_called_once()


def test_transcribe_rejects_missing_file(
    speech_to_text,
    tmp_path,
):
    """Test that missing audio files are rejected."""

    audio_file = tmp_path / "missing.wav"

    with pytest.raises(FileNotFoundError):
        speech_to_text.transcribe(audio_file)


def test_transcribe_rejects_empty_file(
    speech_to_text,
    tmp_path,
):
    """Test that empty audio files are rejected."""

    audio_file = tmp_path / "empty.wav"
    audio_file.touch()

    with pytest.raises(ValueError, match="cannot be empty"):
        speech_to_text.transcribe(audio_file)


def test_transcribe_rejects_directory(
    speech_to_text,
    tmp_path,
):
    """Test that directory paths are rejected."""

    with pytest.raises(ValueError, match="must point to a file"):
        speech_to_text.transcribe(tmp_path)


def test_transcribe_handles_model_error(
    speech_to_text,
    tmp_path,
):
    """Test that Whisper errors are wrapped."""

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"audio data")

    speech_to_text.model.transcribe.side_effect = RuntimeError("Model failure")

    with pytest.raises(
        RuntimeError,
        match="Audio transcription failed",
    ):
        speech_to_text.transcribe(audio_file)


def test_transcribe_handles_empty_transcription(
    speech_to_text,
    tmp_path,
):
    """Test transcription when no speech is detected."""

    audio_file = tmp_path / "silent.wav"
    audio_file.write_bytes(b"audio data")

    speech_to_text.model.transcribe.return_value = (
        iter([]),
        SimpleNamespace(
            language="en",
            language_probability=0.5,
            duration=1.0,
        ),
    )

    result = speech_to_text.transcribe(audio_file)

    assert result["text"] == ""
    assert result["language"] == "en"
