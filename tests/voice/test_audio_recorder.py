"""Tests for microphone audio recording."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from voice.audio_recorder import AudioRecorder


@pytest.fixture
def mock_sounddevice(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Mock sounddevice recording functions."""

    mock_rec = Mock(
        return_value=np.zeros(
            (16000, 1),
            dtype=np.float32,
        )
    )
    mock_wait = Mock()

    monkeypatch.setattr(
        "voice.audio_recorder.sd.rec",
        mock_rec,
    )
    monkeypatch.setattr(
        "voice.audio_recorder.sd.wait",
        mock_wait,
    )

    return Mock(
        rec=mock_rec,
        wait=mock_wait,
    )


def test_init_defaults() -> None:
    recorder = AudioRecorder()

    assert recorder.sample_rate == 16000
    assert recorder.channels == 1
    assert recorder.dtype == "float32"


@pytest.mark.parametrize(
    "sample_rate",
    [0, -1],
)
def test_init_rejects_invalid_sample_rate(
    sample_rate: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Sample rate must be greater than zero",
    ):
        AudioRecorder(sample_rate=sample_rate)


@pytest.mark.parametrize(
    "channels",
    [0, -1],
)
def test_init_rejects_invalid_channels(
    channels: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Number of channels must be greater than zero",
    ):
        AudioRecorder(channels=channels)


@pytest.mark.parametrize(
    "duration",
    [0, -1, -0.5],
)
def test_record_rejects_invalid_duration(
    duration: float,
    tmp_path: Path,
) -> None:
    recorder = AudioRecorder()

    with pytest.raises(
        ValueError,
        match="Recording duration must be greater than zero",
    ):
        recorder.record(
            duration,
            tmp_path / "recording.wav",
        )


def test_record_saves_audio(
    mock_sounddevice: Mock,
    tmp_path: Path,
) -> None:
    recorder = AudioRecorder()

    output_path = tmp_path / "recording.wav"

    result = recorder.record(
        duration=1.0,
        output_path=output_path,
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 44

    mock_sounddevice.rec.assert_called_once_with(
        16000,
        samplerate=16000,
        channels=1,
        dtype="float32",
    )
    mock_sounddevice.wait.assert_called_once()


def test_record_wraps_sounddevice_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "voice.audio_recorder.sd.rec",
        Mock(side_effect=RuntimeError("Microphone unavailable")),
    )

    recorder = AudioRecorder()

    with pytest.raises(
        RuntimeError,
        match="Audio recording failed",
    ):
        recorder.record(
            duration=1.0,
            output_path=tmp_path / "failed.wav",
        )


def test_record_rejects_empty_recording(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "voice.audio_recorder.sd.rec",
        Mock(return_value=np.array([], dtype=np.float32)),
    )

    monkeypatch.setattr(
        "voice.audio_recorder.sd.wait",
        Mock(),
    )

    recorder = AudioRecorder()

    with pytest.raises(
        RuntimeError,
        match="Audio recording produced no samples",
    ):
        recorder.record(
            duration=1.0,
            output_path=tmp_path / "empty.wav",
        )
