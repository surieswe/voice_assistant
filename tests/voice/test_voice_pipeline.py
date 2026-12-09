from unittest.mock import Mock

import pytest

from voice.audio_recorder import AudioRecorder
from voice.voice_pipeline import VoicePipeline


def create_pipeline():
    agent = Mock()
    speech_to_text = Mock()
    text_to_speech = Mock()
    audio_recorder = Mock()

    pipeline = VoicePipeline(
        agent=agent,
        speech_to_text=speech_to_text,
        text_to_speech=text_to_speech,
        audio_recorder=audio_recorder,
    )

    return (
        pipeline,
        agent,
        speech_to_text,
        text_to_speech,
        audio_recorder,
    )


def test_constructor_uses_default_recorder():
    agent = Mock()
    speech_to_text = Mock()
    text_to_speech = Mock()

    pipeline = VoicePipeline(
        agent=agent,
        speech_to_text=speech_to_text,
        text_to_speech=text_to_speech,
    )

    assert isinstance(pipeline.audio_recorder, AudioRecorder)


def test_constructor_uses_custom_recorder():
    (
        pipeline,
        _,
        _,
        _,
        audio_recorder,
    ) = create_pipeline()

    assert pipeline.audio_recorder is audio_recorder


def test_transcribe_delegates_to_speech_to_text(tmp_path):
    (
        pipeline,
        _,
        speech_to_text,
        _,
        _,
    ) = create_pipeline()

    audio_path = tmp_path / "input.wav"
    expected = {
        "text": "hello",
        "language": "en",
    }
    speech_to_text.transcribe.return_value = expected

    result = pipeline.transcribe(audio_path)

    speech_to_text.transcribe.assert_called_once_with(audio_path)
    assert result == expected


def test_ask_rejects_empty_question():
    pipeline, _, _, _, _ = create_pipeline()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.ask("   ")


def test_ask_invokes_agent_and_returns_response():
    (
        pipeline,
        agent,
        _,
        _,
        _,
    ) = create_pipeline()

    agent.invoke.return_value = {
        "question": "What is RAG?",
        "answer": "RAG combines retrieval with generation.",
        "citations": [],
        "retrieved_chunks": [],
        "error": None,
    }

    result = pipeline.ask("  What is RAG?  ")

    agent.invoke.assert_called_once_with("What is RAG?")
    assert result["question"] == "What is RAG?"
    assert result["answer"] == ("RAG combines retrieval with generation.")
    assert result["citations"] == []
    assert result["retrieved_chunks"] == []


def test_ask_raises_when_agent_returns_error():
    (
        pipeline,
        agent,
        _,
        _,
        _,
    ) = create_pipeline()

    agent.invoke.return_value = {
        "answer": "",
        "error": "Retrieval failed.",
    }

    with pytest.raises(
        RuntimeError,
        match="Agentic RAG failed: Retrieval failed.",
    ):
        pipeline.ask("What is RAG?")


def test_ask_raises_when_agent_returns_empty_answer():
    (
        pipeline,
        agent,
        _,
        _,
        _,
    ) = create_pipeline()

    agent.invoke.return_value = {
        "answer": "   ",
        "error": None,
    }

    with pytest.raises(
        RuntimeError,
        match="Agentic RAG returned an empty answer",
    ):
        pipeline.ask("What is RAG?")


def test_synthesize_rejects_empty_answer():
    pipeline, _, _, _, _ = create_pipeline()

    with pytest.raises(ValueError, match="Answer cannot be empty"):
        pipeline.synthesize(
            "   ",
            "output.wav",
        )


def test_synthesize_delegates_to_tts(tmp_path):
    (
        pipeline,
        _,
        _,
        text_to_speech,
        _,
    ) = create_pipeline()

    output_path = tmp_path / "response.wav"
    text_to_speech.synthesize.return_value = output_path

    result = pipeline.synthesize(
        "  Hello there.  ",
        output_path,
    )

    text_to_speech.synthesize.assert_called_once_with(
        "Hello there.",
        output_path,
    )
    assert result == output_path


def test_process_audio_runs_full_pipeline(tmp_path):
    (
        pipeline,
        agent,
        speech_to_text,
        text_to_speech,
        _,
    ) = create_pipeline()

    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "output.wav"

    speech_to_text.transcribe.return_value = {
        "text": "What is RAG?",
        "language": "en",
    }

    agent.invoke.return_value = {
        "question": "What is RAG?",
        "answer": "RAG retrieves relevant context.",
        "citations": [],
        "retrieved_chunks": [],
        "error": None,
    }

    text_to_speech.synthesize.return_value = output_path

    result = pipeline.process_audio(
        input_path,
        output_path,
    )

    speech_to_text.transcribe.assert_called_once_with(input_path)
    agent.invoke.assert_called_once_with("What is RAG?")
    text_to_speech.synthesize.assert_called_once_with(
        "RAG retrieves relevant context.",
        output_path,
    )

    assert result["question"] == "What is RAG?"
    assert result["answer"] == "RAG retrieves relevant context."
    assert result["citations"] == []
    assert result["retrieved_chunks"] == []
    assert result["response_audio"] == output_path


def test_process_audio_rejects_empty_transcription(tmp_path):
    (
        pipeline,
        _,
        speech_to_text,
        _,
        _,
    ) = create_pipeline()

    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "output.wav"

    speech_to_text.transcribe.return_value = {
        "text": "   ",
        "language": "en",
    }

    with pytest.raises(
        RuntimeError,
        match="Speech transcription produced no text",
    ):
        pipeline.process_audio(
            input_path,
            output_path,
        )


def test_record_and_process_runs_recording_and_pipeline(
    tmp_path,
):
    (
        pipeline,
        _,
        speech_to_text,
        text_to_speech,
        audio_recorder,
    ) = create_pipeline()

    recording_path = tmp_path / "recording.wav"
    response_path = tmp_path / "response.wav"

    audio_recorder.record.return_value = recording_path

    speech_to_text.transcribe.return_value = {
        "text": "What is RAG?",
        "language": "en",
    }

    pipeline.agent.invoke.return_value = {
        "question": "What is RAG?",
        "answer": "RAG uses retrieved context.",
        "citations": [],
        "retrieved_chunks": [],
        "error": None,
    }

    text_to_speech.synthesize.return_value = response_path

    result = pipeline.record_and_process(
        recording_path=recording_path,
        response_path=response_path,
        duration=3.0,
    )

    audio_recorder.record.assert_called_once_with(
        duration=3.0,
        output_path=recording_path,
    )

    assert result["recorded_audio"] == recording_path
    assert result["response_audio"] == response_path
    assert result["question"] == "What is RAG?"
    assert result["answer"] == "RAG uses retrieved context."
