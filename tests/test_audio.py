import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dosbox_voice import audio
from dosbox_voice.audio import AudioError, AudioRecorder
from dosbox_voice.configuration import AudioConfig


@pytest.mark.parametrize("result", [0, 1, -2147417850])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_audio_thread_balances_its_com_initialization(monkeypatch, result, capture_fails):
    ole32 = SimpleNamespace(
        CoInitializeEx=Mock(return_value=result), CoUninitialize=Mock(),
    )
    monkeypatch.setattr(audio, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(audio.ctypes, "WinDLL", Mock(return_value=ole32), raising=False)
    error = RuntimeError("capture failed")
    try:
        with audio.audio_thread():
            ole32.CoInitializeEx.assert_called_once_with(None, 0)
            ole32.CoUninitialize.assert_not_called()
            if capture_fails:
                raise error
    except RuntimeError as exc:
        assert capture_fails and exc is error
    assert ole32.CoUninitialize.call_count == (1 if result >= 0 else 0)


def test_audio_thread_reports_com_failure_before_capture(monkeypatch):
    ole32 = SimpleNamespace(
        CoInitializeEx=Mock(return_value=-2147467259), CoUninitialize=Mock(),
    )
    monkeypatch.setattr(audio, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(audio.ctypes, "WinDLL", Mock(return_value=ole32), raising=False)
    with pytest.raises(AudioError, match="HRESULT 0x80004005"):
        with audio.audio_thread():
            pytest.fail("Capture must not start after COM initialization fails")
    ole32.CoUninitialize.assert_not_called()


def test_audio_thread_does_not_load_windows_libraries_on_other_platforms(monkeypatch):
    loader = Mock()
    monkeypatch.setattr(audio, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(audio.ctypes, "WinDLL", loader, raising=False)
    with audio.audio_thread():
        pass
    loader.assert_not_called()


@pytest.fixture
def microphone(monkeypatch):
    streams = []

    class Stream:
        def __init__(self, **options):
            self.options = options
            self.started = self.stopped = self.closed = self.aborted = False
            streams.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

        def abort(self):
            self.aborted = True

        def feed(self, samples, status=None):
            data = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
            self.options["callback"](data, len(data), None, status)

    sd = SimpleNamespace(
        InputStream=Stream, WasapiSettings=lambda **options: options,
        query_hostapis=lambda: [
            {"name": "MME", "default_input_device": 0},
            {"name": "Windows WASAPI", "default_input_device": 1},
        ],
        query_devices=lambda: [
            {"name": "Test microphone", "hostapi": 0, "max_input_channels": 1},
            {"name": "Test microphone", "hostapi": 1, "max_input_channels": 1},
        ],
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(audio, "sys", SimpleNamespace(platform="win32"))
    return streams, sd


def test_pre_record_keeps_exact_tail_and_prepends_it_without_reopening(microphone):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig(sample_rate=8000, pre_record_enabled=True, pre_record_ms=50))
    recorder.set_buffering(True)
    stream = streams[0]
    stream.feed(np.arange(300))
    stream.feed(np.arange(300, 700))
    assert not recorder.recording
    assert len(recorder.snapshot()) == 0
    recorder.start()
    stream.feed(np.arange(700, 800))
    clip = recorder.stop()
    np.testing.assert_array_equal(clip.samples, np.arange(300, 800))
    assert clip.duration_seconds == 500 / 8000
    assert recorder.buffering and not recorder.recording
    assert len(streams) == 1 and not stream.stopped and not stream.closed
    stream.feed(np.arange(1000, 1500))
    recorder.start()
    stream.feed(np.arange(1500, 1540))
    np.testing.assert_array_equal(recorder.stop().samples, np.arange(1100, 1540))
    recorder.cancel()
    assert stream.aborted and stream.closed


def test_disabled_buffer_preserves_press_to_open_and_release_to_close(microphone):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig())
    recorder.set_buffering(False)
    assert streams == []
    recorder.start()
    recorder.set_buffering(False)
    assert recorder.recording
    streams[0].feed(np.arange(100))
    np.testing.assert_array_equal(recorder.stop().samples, np.arange(100))
    assert streams[0].stopped and streams[0].closed and not recorder.buffering
    with pytest.raises(AudioError, match="disabled"):
        recorder.set_buffering(True)


def test_disarming_discards_background_audio_and_releases_device(microphone):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig(pre_record_enabled=True))
    recorder.set_buffering(True)
    streams[0].feed(np.ones(8000))
    recorder.set_buffering(False)
    assert streams[0].closed and streams[0].aborted and not recorder.buffering
    recorder.set_buffering(True)
    recorder.start()
    streams[1].feed(np.full(100, 2))
    np.testing.assert_array_equal(recorder.stop().samples, np.full(100, 2))
    recorder.cancel()


@pytest.mark.parametrize("device", [None, 1, "Test microphone"])
def test_pre_record_explicitly_uses_wasapi_shared_mode(microphone, device):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig(device=device, pre_record_enabled=True))
    recorder.set_buffering(True)
    assert streams[0].options["device"] == 1
    assert streams[0].options["extra_settings"] == {"exclusive": False, "auto_convert": True}
    recorder.cancel()


@pytest.mark.parametrize("device", [0, "Missing microphone"])
def test_pre_record_rejects_non_wasapi_devices_without_fallback(microphone, device):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig(device=device, pre_record_enabled=True))
    with pytest.raises(AudioError, match="WASAPI"):
        recorder.set_buffering(True)
    assert streams == [] and not recorder.buffering


def test_idle_buffer_capture_errors_are_reported(microphone):
    streams, _ = microphone
    recorder = AudioRecorder(AudioConfig(pre_record_enabled=True))
    recorder.set_buffering(True)
    streams[0].feed(np.ones(100), status="input overflow")
    with pytest.raises(AudioError, match="input overflow"):
        recorder.set_buffering(True)
    recorder.cancel()
    assert streams[0].closed
