import os
import subprocess
import sys

import numpy as np
import pytest

from dosbox_voice.configuration import TranscriptionConfig
from dosbox_voice.speech_worker import SpeechWorker
from dosbox_voice.transcription import TranscriptionError


FAKE_WORKER = """
import os, socket, sys
from pathlib import Path
from dosbox_voice.speech_worker import _send, serve
from dosbox_voice import transcription

def prepare(config, output):
    output("Preparing explicitly")
    output("Verified local model")
    return transcription.PreparedModel(config.model, Path.cwd(), Path.cwd(), False)

transcription.prepare_configured_model = prepare

class Model:
    warnings = ("test runtime",)
    raw_transcript = "raw words"
    def __init__(self, config, sample_rate):
        self.fail = config.context == "fail"
    def load(self):
        self.weights = bytearray(8 * 1024**2)
        if self.fail:
            raise RuntimeError("model load failed")
    def warm(self):
        pass
    def transcribe(self, audio, sample_rate):
        assert audio.tolist() == [0.25, 0.5]
        assert sample_rate == 48000
        return "corrected words"
    def reload_corrections(self):
        self.warnings = ("corrections refreshed",)
    def close(self):
        Path(os.environ["SPEECH_TEST_CLEANUP"]).write_text("closed")
        self.weights = None

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as connection:
    with connection.makefile("rwb") as stream:
        _send(stream, {"token": os.environ.pop("DOSBOX_VOICE_SPEECH_TOKEN")})
        raise SystemExit(serve(stream, Model))
"""


@pytest.fixture
def worker(monkeypatch, tmp_path):
    from dosbox_voice import speech_worker

    popen = subprocess.Popen
    marker = tmp_path / "cleanup.txt"
    monkeypatch.setenv("SPEECH_TEST_CLEANUP", str(marker))

    def start(command, **kwargs):
        return popen([sys.executable, "-c", FAKE_WORKER, command[-1]], **kwargs)

    monkeypatch.setattr(speech_worker.subprocess, "Popen", start)
    instance = SpeechWorker(TranscriptionConfig(), sample_rate=48000)
    try:
        yield instance, marker
    finally:
        instance.close()


def test_speech_process_transports_audio_raw_text_warnings_and_exits(worker):
    instance, marker = worker
    assert instance.process is None
    instance.load()
    process = instance.process
    assert process is not None and process.pid != os.getpid()
    assert process.poll() is None
    assert instance.warnings == ("test runtime",)
    instance.warm()
    assert instance.transcribe(np.array([0.25, 0.5], dtype=np.float32)) == "corrected words"
    assert instance.raw_transcript == "raw words"
    instance.reload_corrections()
    assert instance.warnings == ("corrections refreshed",)
    instance.close()
    assert process.poll() == 0
    assert marker.read_text() == "closed"
    assert instance.process is None and not instance.loaded
    instance.load()
    assert instance.process.pid != process.pid
    assert instance.process.poll() is None


def test_speech_model_failure_is_visible_and_reaps_worker(worker):
    instance, marker = worker
    instance.config = TranscriptionConfig(context="fail")
    with pytest.raises(TranscriptionError, match="model load failed"):
        instance.load()
    assert instance.process is None and not instance.loaded
    assert marker.read_text() == "closed"


def test_speech_worker_crash_is_reported_without_restarting_or_leaking_process(worker):
    instance, _ = worker
    instance.load()
    process = instance.process
    process.terminate()
    process.wait(timeout=5)
    with pytest.raises(TranscriptionError, match="speech worker failed"):
        instance.warm()
    assert instance.process is None and not instance.loaded


def test_idle_worker_crash_is_detected_before_another_recording(worker):
    instance, _ = worker
    instance.load()
    process = instance.process
    process.terminate()
    process.wait(timeout=5)
    with pytest.raises(TranscriptionError, match="exited unexpectedly"):
        instance.check_alive()
    assert instance.process is None and not instance.loaded


def test_frozen_worker_uses_the_portable_executable_without_module_argument(worker, monkeypatch):
    from dosbox_voice import speech_worker

    start = speech_worker.subprocess.Popen
    commands = []

    def capture(command, **kwargs):
        commands.append(command)
        return start(command, **kwargs)

    monkeypatch.setattr(speech_worker.sys, "frozen", True, raising=False)
    monkeypatch.setattr(speech_worker.subprocess, "Popen", capture)
    instance, _ = worker
    instance.load()
    assert commands[0][:-1] == [sys.executable, "--speech-worker"]


def test_invalid_audio_never_starts_a_worker(worker):
    instance, _ = worker
    with pytest.raises(TranscriptionError, match="finite mono"):
        instance.transcribe(np.array([float("nan")], dtype=np.float32))
    assert instance.process is None


def test_explicit_preparation_streams_progress_and_exits_worker(worker):
    instance, _ = worker
    messages = []
    prepared = instance.prepare(messages.append)
    assert messages == ["Preparing explicitly", "Verified local model"]
    assert prepared.model == "tiny.en" and not prepared.downloaded_or_repaired
    assert instance.process is None


def test_real_speech_entrypoint_reports_unprepared_model_without_download(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    instance = SpeechWorker(TranscriptionConfig(model="unprepared-test-model"))
    with pytest.raises(TranscriptionError, match="not prepared"):
        instance.load()
    assert instance.process is None
