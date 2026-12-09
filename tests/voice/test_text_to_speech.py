"""Tests for local Piper text-to-speech generation."""

import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from voice import text_to_speech


@pytest.fixture
def model_files(tmp_path: Path) -> tuple[Path, Path]:
    """Create temporary model and configuration files."""

    model_path = tmp_path / "voice.onnx"
    config_path = tmp_path / "voice.onnx.json"

    model_path.write_bytes(b"mock model")
    config_path.write_text("{}", encoding="utf-8")

    return model_path, config_path


@pytest.fixture
def mock_voice(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Mock Piper voice loading."""

    voice = Mock()

    def fake_synthesize_wav(
        text: str,
        wav_file: wave.Wave_write,
    ) -> None:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 100)

    voice.synthesize_wav.side_effect = fake_synthesize_wav

    monkeypatch.setattr(
        text_to_speech.PiperVoice,
        "load",
        Mock(return_value=voice),
    )

    return voice


def test_init_loads_voice(
    model_files: tuple[Path, Path],
    mock_voice: Mock,
) -> None:
    model_path, config_path = model_files

    tts = text_to_speech.TextToSpeech(
        model_path=model_path,
        config_path=config_path,
    )

    assert tts.voice is mock_voice


def test_init_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        text_to_speech.TextToSpeech(
            model_path=tmp_path / "missing.onnx",
        )


def test_init_missing_config(
    model_files: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    model_path, _ = model_files

    with pytest.raises(FileNotFoundError):
        text_to_speech.TextToSpeech(
            model_path=model_path,
            config_path=tmp_path / "missing.json",
        )


def test_init_model_load_error(
    model_files: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path, _ = model_files

    monkeypatch.setattr(
        text_to_speech.PiperVoice,
        "load",
        Mock(side_effect=ValueError("Invalid model")),
    )

    with pytest.raises(RuntimeError, match="Failed to load"):
        text_to_speech.TextToSpeech(model_path=model_path)


def test_synthesize_creates_wav_file(
    model_files: tuple[Path, Path],
    mock_voice: Mock,
    tmp_path: Path,
) -> None:
    model_path, config_path = model_files

    tts = text_to_speech.TextToSpeech(
        model_path=model_path,
        config_path=config_path,
    )

    output_path = tmp_path / "audio" / "speech.wav"

    result = tts.synthesize(
        "Hello, this is a test.",
        output_path,
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 44

    with wave.open(str(output_path), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 22050
        assert audio.getnframes() == 100

    mock_voice.synthesize_wav.assert_called_once()


def test_synthesize_rejects_empty_text(
    model_files: tuple[Path, Path],
    mock_voice: Mock,
    tmp_path: Path,
) -> None:
    model_path, _ = model_files
    tts = text_to_speech.TextToSpeech(model_path=model_path)

    with pytest.raises(ValueError, match="Text cannot be empty"):
        tts.synthesize("   ", tmp_path / "empty.wav")

    mock_voice.synthesize_wav.assert_not_called()


def test_synthesize_wraps_generation_error(
    model_files: tuple[Path, Path],
    mock_voice: Mock,
    tmp_path: Path,
) -> None:
    model_path, _ = model_files
    mock_voice.synthesize_wav.side_effect = ValueError("Synthesis failed")

    tts = text_to_speech.TextToSpeech(model_path=model_path)

    with pytest.raises(RuntimeError, match="Speech synthesis failed"):
        tts.synthesize(
            "Hello",
            tmp_path / "failed.wav",
        )
