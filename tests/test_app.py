import pytest

from dosbox_voice.app import VoiceApp
from dosbox_voice.configuration import AppConfig, InjectionConfig
from dosbox_voice.transcription import TranscriptionError


class FakeRecorder:
    recording = False

    def cancel(self) -> None:
        pass


class FakeTranscriber:
    def __init__(self, calls: list[str], *, fail_load: bool = False) -> None:
        self.calls = calls
        self.fail_load = fail_load

    def load(self) -> None:
        self.calls.append("load")
        if self.fail_load:
            raise TranscriptionError("model missing")

    def warm(self) -> None:
        self.calls.append("warm")

    def close(self) -> None:
        self.calls.append("close")


class FakeHotkey:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def install(self) -> None:
        self.calls.append("install")

    def get(self, timeout: float):
        raise KeyboardInterrupt

    def close(self) -> None:
        self.calls.append("hotkey-close")


def test_model_load_and_warm_finish_before_hotkey_install() -> None:
    calls: list[str] = []
    output: list[str] = []
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        output=output.append,
        recorder=FakeRecorder(),
        transcriber=FakeTranscriber(calls),
        hotkey=FakeHotkey(calls),
    )

    app.run()

    assert calls[:3] == ["load", "warm", "install"]
    assert next(i for i, line in enumerate(output) if "Loading local model" in line) < next(
        i for i, line in enumerate(output) if "ready" in line
    )


def test_model_load_failure_never_installs_hook_or_creates_injector() -> None:
    calls: list[str] = []
    injector_created = False

    def injector_factory():
        nonlocal injector_created
        injector_created = True
        raise AssertionError("injector must not be created")

    app = VoiceApp(
        AppConfig(),
        output=lambda _: None,
        recorder=FakeRecorder(),
        transcriber=FakeTranscriber(calls, fail_load=True),
        hotkey=FakeHotkey(calls),
        injector_factory=injector_factory,
    )

    with pytest.raises(TranscriptionError, match="model missing"):
        app.run()

    assert "install" not in calls
    assert injector_created is False
