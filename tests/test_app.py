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


def test_flag_last_utterance_retains_raw_audio_and_deduplicates(tmp_path, monkeypatch):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecordingStore

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    samples = np.full(16000, 0.15, dtype=np.float32)

    class Recorder:
        recording = True

        def stop(self):
            self.recording = False
            return AudioClip(samples, 16000, 1)

    output, flagged, typed = [], [], []
    decoder = SimpleNamespace(transcribe=lambda audio: "open the damaged gate", raw_transcript="open the damage gate")
    app = VoiceApp(
        AppConfig(), recorder=Recorder(), transcriber=decoder,
        hotkey=SimpleNamespace(set_enabled=lambda _: None),
        guard=SimpleNamespace(require_allowed=lambda: SimpleNamespace(executable="notepad.exe", pid=1)),
        output=output.append, on_flagged=flagged.append,
    )
    app._injector = SimpleNamespace(inject=lambda *args: typed.append(args))
    app._finish_recording()
    assert len(typed) == 1
    app._recorder.recording = True
    app._flag_last_recording()
    app._flag_last_recording()
    store = FailureRecordingStore()
    assert len(store.keys()) == 1 and len(typed) == 1 and app._recorder.recording
    recording = store.load(store.keys()[0])
    assert recording.transcript == "open the damage gate" and recording.needs_review
    assert recording.reference == "" and flagged[-1].key == recording.key
    assert np.allclose(recording.clip.samples, samples, atol=1 / 32768)


def test_confirmation_pause_waits_for_capture_and_processing_and_rearms_hotkey():
    enabled = []
    recorder = SimpleNamespace(recording=True, start=lambda: pytest.fail("Confirmation must block new capture"))
    app = VoiceApp(AppConfig(), recorder=recorder, transcriber=SimpleNamespace(),
                   hotkey=SimpleNamespace(set_enabled=enabled.append))
    assert not app.pause_for_review()
    recorder.recording = False
    app._processing = True
    assert not app.pause_for_review()
    app._processing = False
    assert app.pause_for_review()
    app._start_recording()
    assert app._review_pause.is_set() and enabled == [False]
    app.resume_after_review()
    assert not app._review_pause.is_set() and enabled[-1] is True
    assert app.pause_for_review()
    app._pause_event.set()
    app.resume_after_review()
    assert enabled[-1] is False


@pytest.mark.parametrize("blocked", ["empty", "paused", "calibration", "foreground", "disk"])
def test_flagging_failures_are_visible_without_typing(tmp_path, monkeypatch, blocked):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.foreground import ForegroundError

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    output = []
    app = VoiceApp(
        AppConfig(), recorder=FakeRecorder(), transcriber=SimpleNamespace(),
        hotkey=SimpleNamespace(), output=output.append,
        guard=SimpleNamespace(require_allowed=lambda: None),
    )
    if blocked != "empty":
        app._last_recording = FailureRecording(AudioClip(np.full(16000, 0.1), 16000, 1), "text", AppConfig().transcription)
    if blocked == "paused":
        app._pause_event.set()
    elif blocked == "calibration":
        app._automatic_recording.set()
    elif blocked == "foreground":
        def reject():
            raise ForegroundError("Not allowed")
        app._guard.require_allowed = reject
    elif blocked == "disk":
        from dosbox_voice.failure_recordings import FailureRecordingError
        def reject_save(*args, **kwargs):
            raise FailureRecordingError("Disk full")
        monkeypatch.setattr(FailureRecordingStore, "save", reject_save)
    app._flag_last_recording()
    assert output[-1].startswith("ERROR: Could not flag")
    assert not FailureRecordingStore().keys()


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


@pytest.mark.parametrize(("model", "precision"), [("rumble", "float32"), ("moonshine-small", "int8")])
def test_gameplay_uses_selected_alternative_before_installing_hotkey(tmp_path, monkeypatch, model, precision):
    from dosbox_voice import benchmark_models
    from dosbox_voice.configuration import AudioConfig, TranscriptionConfig

    calls = []

    class Adapter:
        model_path = tmp_path

        def check_ready(self):
            calls.append("check")

        def load(self):
            calls.append("load")

        def transcribe(self, audio):
            assert len(audio) == 4000
            calls.append("warm")
            return ""

        def close(self):
            calls.append("close")

    def factory(key):
        assert key == model
        return Adapter()

    monkeypatch.setattr(benchmark_models, "create_adapter", factory)
    app = VoiceApp(
        AppConfig(
            transcription=TranscriptionConfig(model=model, compute_type=precision),
            audio=AudioConfig(sample_rate=48000), injection=InjectionConfig(dry_run=True),
        ),
        output=lambda text: None, recorder=FakeRecorder(), hotkey=FakeHotkey(calls),
    )
    app.run()
    assert calls[:4] == ["check", "load", "warm", "install"]
    assert calls[-1] == "close"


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


def test_failed_transcription_preserves_unmodified_audio_for_explicit_review():
    import numpy as np
    from dosbox_voice.audio import AudioClip

    samples = np.full(16000, 0.25, dtype=np.float32)
    captured = []

    class Recorder:
        recording = True

        def stop(self):
            self.recording = False
            return AudioClip(samples, 16000, 1)

    class Decoder:
        def transcribe(self, audio):
            audio[:] = 0
            raise TranscriptionError("ASR failed")

    app = VoiceApp(
        AppConfig(), recorder=Recorder(), transcriber=Decoder(),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None),
        on_recording=lambda *args: captured.append(args), output=lambda message: None,
    )
    app._finish_recording()
    clip, text, error = captured[0]
    assert np.all(clip.samples == 0.25)
    assert text == "" and error == "ASR failed"


@pytest.mark.parametrize("cancelled", [False, True])
def test_saved_replay_never_injects_and_honors_cancellation(cancelled):
    import numpy as np
    from dosbox_voice.audio import AudioClip

    mode, token = Event(), Event()
    mode.set()
    if cancelled:
        token.set()
    calls, events = [], []
    decoder = SimpleNamespace(transcribe=lambda audio, **kwargs: calls.append(kwargs) or "look north")
    app = VoiceApp(
        AppConfig(), transcriber=decoder, recorder=FakeRecorder(),
        hotkey=SimpleNamespace(set_enabled=lambda value: None),
        preview_mode=mode, on_preview=events.append,
        guard=SimpleNamespace(require_allowed=lambda: pytest.fail("Replay must not inspect a typing target")),
    )
    app._injector = SimpleNamespace(inject=lambda *args: pytest.fail("Replay must never type"))
    app._handle_preview_command(PreviewCommand(
        "replay", cancelled=token, clip=AudioClip(np.zeros(16000, dtype=np.float32), 16000, 1),
        tag="example",
    ))
    if cancelled:
        assert calls == [] and events == []
    else:
        assert calls == [{"sample_rate": 16000}]
        assert events[-1].tag == "example"
        assert events[-1].preview.text == "look north"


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
    assert sent == [(preview.actions, 25)]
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
