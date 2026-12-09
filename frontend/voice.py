"""Voice transcription (Whisper) and spoken answer synthesis (Edge TTS)."""

from __future__ import annotations

import asyncio
import io
import re
import threading
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import streamlit as st

from config.settings import settings
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech

AUDIO_OUTPUT_DIR = Path("data/audio")
PIPER_MODEL_PATH = Path("models/tts/en_US-lessac-medium.onnx")
DEFAULT_EDGE_VOICE = "en-US-AriaNeural"
SILENCE_RMS_THRESHOLD = 0.002


@st.cache_resource(show_spinner="Loading Whisper speech recognition...")
def get_whisper_model() -> SpeechToText:
    """Cache and return the local Whisper SpeechToText instance."""
    return SpeechToText(model_size=settings.whisper_model)


def _audio_rms_and_duration(audio_bytes: bytes) -> tuple[float, float]:
    """Measure normalized RMS amplitude and duration in seconds."""
    try:
        samples, sample_rate = sf.read(
            io.BytesIO(audio_bytes), dtype="float32"
        )
        if samples.size == 0 or sample_rate <= 0:
            return 0.0, 0.0
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        rms = float(np.sqrt(np.mean(np.square(samples))))
        duration = float(len(samples) / sample_rate)
        return rms, duration
    except Exception:
        pass

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            n_frames = wav_file.getnframes()
            framerate = wav_file.getframerate() or 16000
            sampwidth = wav_file.getsampwidth()
            raw_frames = wav_file.readframes(n_frames)
        if not raw_frames or sampwidth != 2:
            return 0.05, float(n_frames / framerate) if n_frames else 0.0
        arr = (
            np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
            / 32768.0
        )
        if arr.size == 0:
            return 0.0, 0.0
        rms = float(np.sqrt(np.mean(np.square(arr))))
        return rms, float(n_frames / framerate)
    except Exception:
        return 0.05, 0.0


def transcribe_audio_bytes(
    audio_bytes: bytes,
    whisper_model: SpeechToText | None = None,
) -> dict[str, Any]:
    """Validate recorded audio and transcribe it using cached Whisper."""
    if not audio_bytes or len(audio_bytes) <= 44:
        raise ValueError(
            "No audio was captured. Check microphone permissions "
            "and record again."
        )

    rms, measured_duration = _audio_rms_and_duration(audio_bytes)
    if measured_duration > 0 and measured_duration < 0.25:
        raise ValueError(
            "Recording was too short. Speak for at least half a second."
        )
    if rms < SILENCE_RMS_THRESHOLD:
        raise ValueError(
            "The recording appears silent. Check your microphone "
            "and try again."
        )

    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = AUDIO_OUTPUT_DIR / f"voice_input_{uuid.uuid4().hex}.wav"
    temp_path.write_bytes(audio_bytes)

    try:
        stt = (
            whisper_model if whisper_model is not None else get_whisper_model()
        )
        result = stt.transcribe(temp_path)
    except Exception as exc:
        raise RuntimeError(f"Speech transcription failed: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)

    text = str(result.get("text", "")).strip()
    if not text:
        raise ValueError(
            "Could not detect clear speech in the recording. Try again."
        )

    duration = result.get("duration") or measured_duration or 0.0
    return {
        "text": text,
        "duration": float(duration),
        "language": result.get("language"),
    }


def _clean_text_for_speech(text: str) -> str:
    """Strip markdown syntax and citation markers before TTS synthesis."""
    cleaned = re.sub(r"\[source:[^\]]+\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[*_#>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _run_async(coro: Any) -> Any:
    """Execute an async coroutine safely inside Streamlit's runtime."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    errors: list[BaseException] = []

    def _runner() -> None:
        try:
            asyncio.run(coro)
        except (
            BaseException
        ) as exc:  # pragma: no cover - defensive thread guard
            errors.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join(timeout=30)
    if errors:
        raise errors[0]
    return None


async def _edge_tts_save(text: str, output_path: Path, voice: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_path))


def synthesize_speech(
    text: str,
    voice: str = DEFAULT_EDGE_VOICE,
) -> Path | None:
    """Generate spoken audio with Edge TTS (Piper offline fallback)."""
    if not settings.tts_enabled:
        return None

    speech_text = _clean_text_for_speech(text)
    if not speech_text:
        return None

    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mp3_path = AUDIO_OUTPUT_DIR / f"voice_reply_{uuid.uuid4().hex}.mp3"

    try:
        _run_async(_edge_tts_save(speech_text, mp3_path, voice))
        if mp3_path.is_file() and mp3_path.stat().st_size > 0:
            return mp3_path
    except Exception:
        mp3_path.unlink(missing_ok=True)

    # Offline fallback to local Piper TTS when available
    if PIPER_MODEL_PATH.is_file():
        wav_path = AUDIO_OUTPUT_DIR / f"voice_reply_{uuid.uuid4().hex}.wav"
        try:
            tts = TextToSpeech(model_path=PIPER_MODEL_PATH)
            return tts.synthesize(speech_text, wav_path)
        except Exception:
            wav_path.unlink(missing_ok=True)

    return None
