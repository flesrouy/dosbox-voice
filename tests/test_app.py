import pytest
from threading import Event
from types import SimpleNamespace

from dosbox_voice.app import PreviewCommand, VoiceApp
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


def test_stop_during_model_load_never_installs_hotkey() -> None:
    stop = Event()
    calls = []

    class StoppingTranscriber(FakeTranscriber):
        def load(self):
            super().load()
            stop.set()

    app = VoiceApp(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        recorder=FakeRecorder(), transcriber=StoppingTranscriber(calls),
        hotkey=FakeHotkey(calls), stop_event=stop, output=lambda _: None,
    )
    app.run()
    assert "install" not in calls
    assert "close" in calls


def test_pause_discards_active_recording() -> None:
    stop = Event()
    pause = Event()
    cancelled = []

    class RecordingRecorder:
        recording = True

        def cancel(self):
            cancelled.append(True)
            self.recording = False

    class PausingHotkey(FakeHotkey):
        def set_enabled(self, enabled):
            self.calls.append(f"enabled={enabled}")

        def get(self, timeout):
            assert not recorder.recording
            stop.set()
            return None

    calls = []
    recorder = RecordingRecorder()
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        recorder=recorder, transcriber=FakeTranscriber(calls),
        hotkey=PausingHotkey(calls), stop_event=stop, pause_event=pause,
        on_ready=pause.set, output=lambda _: None,
    )
    app.run()
    assert cancelled
    assert "enabled=False" in calls


@pytest.mark.parametrize("control", ["pause", "stop"])
def test_pause_or_stop_during_transcription_never_injects(control) -> None:
    stop = Event()
    pause = Event()
    output = []
    enabled = []

    class Recorder:
        recording = True

        def stop(self):
            self.recording = False
            return SimpleNamespace(duration_seconds=1, samples=[])

    class Transcriber:
        def transcribe(self, samples):
            (pause if control == "pause" else stop).set()
            return "hello"

    class Hotkey:
        def set_enabled(self, value):
            enabled.append(value)

    class Guard:
        def require_allowed(self):
            raise AssertionError("input path must not be reached")

    app = VoiceApp(
        AppConfig(), recorder=Recorder(), transcriber=Transcriber(),
        hotkey=Hotkey(), guard=Guard(), stop_event=stop, pause_event=pause,
        output=output.append,
    )
    app._finish_recording()
    assert any("discarded" in message for message in output)
    assert enabled[-1] is False


@pytest.fixture
def preview_app():
    from pathlib import Path
    from dosbox_voice.configuration import TargetConfig
    from dosbox_voice.foreground import ForegroundProcess, TargetGuard

    def build(*, dry_run=False, foreground="notepad.exe", allowed=("notepad.exe",), transcript="look around"):
        mode = Event()
        mode.set()
        events, sent = [], []

        class Recorder:
            recording = False

            def start(self):
                self.recording = True

            def stop(self):
                self.recording = False
                return SimpleNamespace(duration_seconds=1.25, samples=[])

            def cancel(self):
                self.recording = False

        class Inspector:
            before_inspect = lambda self: None

            def current(self):
                self.before_inspect()
                return ForegroundProcess(42, foreground, Path(foreground), "Test window")

        class Injector:
            def inject(self, actions, delay):
                sent.append((actions, delay))

        class Hotkey:
            def set_enabled(self, enabled):
                pass

        class Transcriber:
            before_transcribe = lambda self: None

            def transcribe(self, samples):
                self.before_transcribe()
                return transcript

        inspector = Inspector()
        clock = iter((10.0, 10.125))
        app = VoiceApp(
            AppConfig(
                injection=InjectionConfig(dry_run=dry_run),
                target=TargetConfig(allowed), phrases={"look around": "look<ENTER>"},
            ),
            output=lambda _: None, recorder=Recorder(), transcriber=Transcriber(),
            hotkey=Hotkey(), guard=TargetGuard(allowed, inspector),
            preview_mode=mode, on_preview=events.append, clock=lambda: next(clock),
        )
        app._injector = Injector()
        return app, events, sent, mode, inspector

    return build


def record_preview(app, events):
    app._handle_preview_command(PreviewCommand("start"))
    app._handle_preview_command(PreviewCommand("stop"))
    return next(event.preview for event in events if event.state == "result")


def test_speech_preview_reports_mapping_and_timing_without_typing(preview_app):
    app, events, sent, _, _ = preview_app()
    preview = record_preview(app, events)
    assert preview.text == "look around"
    assert preview.matched_phrase == "look around"
    assert preview.recording_seconds == 1.25
    assert preview.transcription_seconds == 0.125
    assert preview.actions[-1].key == "ENTER"
    assert sent == []


def test_explicit_preview_send_uses_existing_injector_and_saved_delay(preview_app):
    app, events, sent, _, _ = preview_app()
    preview = record_preview(app, events)
    app._handle_preview_command(PreviewCommand("send", preview))
    assert sent == [(preview.actions, 12)]
    assert events[-1].state == "sent"


@pytest.mark.parametrize(
    ("foreground", "allowed"),
    [("dosbox.exe", ("dosbox.exe", "notepad.exe")), ("notepad.exe", ("dosbox.exe",))],
)
def test_explicit_send_requires_both_foreground_notepad_and_allowlist(preview_app, foreground, allowed):
    app, events, sent, _, _ = preview_app(foreground=foreground, allowed=allowed)
    preview = record_preview(app, events)
    app._handle_preview_command(PreviewCommand("send", preview))
    assert sent == []
    assert events[-1].state == "error"


def test_explicit_notepad_send_never_overrides_dry_run(preview_app):
    app, events, sent, _, _ = preview_app(dry_run=True)
    preview = record_preview(app, events)
    app._handle_preview_command(PreviewCommand("send", preview))
    assert sent == []
    assert "dry-run" in events[-1].message


@pytest.mark.parametrize("when", ["before", "during_foreground_check"])
def test_cancelled_notepad_send_does_not_inject(preview_app, when):
    app, events, sent, _, inspector = preview_app()
    preview = record_preview(app, events)
    cancelled = Event()
    if when == "before":
        cancelled.set()
    else:
        inspector.before_inspect = cancelled.set
    app._handle_preview_command(PreviewCommand("send", preview, cancelled))
    assert sent == []
    assert events[-1].state == "error"


def test_cleared_preview_cannot_be_sent_after_reopening_test(preview_app):
    app, events, sent, mode, _ = preview_app()
    preview = record_preview(app, events)
    mode.clear()
    app._handle_preview_command(PreviewCommand("cancel"))
    mode.set()
    app._handle_preview_command(PreviewCommand("send", preview))
    assert sent == []
    assert "stale" in events[-1].message


def test_leaving_test_during_transcription_never_turns_preview_into_live_input(preview_app):
    app, events, sent, mode, _ = preview_app()
    app._transcriber.before_transcribe = mode.clear
    preview = record_preview(app, events)
    assert preview.text == "look around"
    assert sent == []


def test_empty_speech_preview_has_no_enter_or_other_input(preview_app):
    app, events, sent, _, _ = preview_app(transcript="")
    preview = record_preview(app, events)
    assert preview.actions == ()
    app._handle_preview_command(PreviewCommand("send", preview))
    assert sent == []
    assert events[-1].state == "error"


def test_pause_during_test_transcription_allows_a_fresh_test_after_resume(preview_app):
    app, events, sent, _, _ = preview_app()
    app._transcriber.before_transcribe = app._pause_event.set
    app._handle_preview_command(PreviewCommand("start"))
    app._handle_preview_command(PreviewCommand("stop"))
    assert events[-1].state == "idle"
    assert app._latest_preview is None
    assert sent == []
