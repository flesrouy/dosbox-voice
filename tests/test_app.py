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


@pytest.mark.parametrize("testing", [False, True])
def test_spoken_punctuation_changes_keyboard_output_but_not_raw_recordings(testing):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.mapping import TextAction

    raw = "Why do you come here, question mark?"
    typed, events = [], []
    recorder = SimpleNamespace(recording=True)
    def stop():
        recorder.recording = False
        return AudioClip(np.ones(8000), 16000, 0.5)
    recorder.stop = stop
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(press_enter=False, spoken_punctuation=True)),
        recorder=recorder, transcriber=SimpleNamespace(transcribe=lambda samples: raw, raw_transcript=raw),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None),
        guard=SimpleNamespace(require_allowed=lambda: SimpleNamespace(executable="notepad.exe", pid=1)),
        output=lambda text: None, on_preview=events.append,
    )
    app._injector = SimpleNamespace(inject=lambda actions, delay: typed.append(actions))
    if testing:
        app._preview_mode.set()
    app._finish_recording()
    expected = (TextAction("Why do you come here?"),)
    if testing:
        assert events[-1].preview.actions == expected
        assert events[-1].preview.raw_text == raw and events[-1].preview.text == raw
        assert typed == []
    else:
        assert typed == [expected]
    assert app._last_recording.transcript == raw


@pytest.mark.parametrize("press_enter", [False, True])
@pytest.mark.parametrize("keep_final_period", [False, True])
@pytest.mark.parametrize("testing", [False, True])
def test_final_period_and_enter_are_independent_output_options(press_enter, keep_final_period, testing):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.mapping import TextAction, KeyAction

    raw = "A short phrase."
    typed, events = [], []
    recorder = SimpleNamespace(recording=True)
    def stop():
        recorder.recording = False
        return AudioClip(np.ones(8000), 16000, 0.5)
    recorder.stop = stop
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(press_enter=press_enter, keep_final_period=keep_final_period)),
        recorder=recorder, transcriber=SimpleNamespace(transcribe=lambda samples: raw, raw_transcript=raw),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None),
        guard=SimpleNamespace(require_allowed=lambda: SimpleNamespace(executable="notepad.exe", pid=1)),
        output=lambda text: None, on_preview=events.append,
    )
    app._injector = SimpleNamespace(inject=lambda actions, delay: typed.append(actions))
    if testing:
        app._preview_mode.set()
    app._finish_recording()
    expected = (TextAction(raw if keep_final_period else raw[:-1]),)
    if press_enter:
        expected += (KeyAction("ENTER"),)
    assert (events[-1].preview.actions if testing else typed[0]) == expected
    assert app._last_recording.transcript == raw


def test_spoken_punctuation_replay_preserves_recognition_and_formats_proposed_input():
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.mapping import TextAction

    raw = "games forward slash saves."
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(press_enter=False, spoken_punctuation=True, keep_final_period=False)),
        recorder=FakeRecorder(),
        transcriber=SimpleNamespace(transcribe=lambda samples, **kwargs: raw, raw_transcript=raw),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None), output=lambda text: None,
    )
    app._preview_mode.set()
    app._replay_recording(PreviewCommand("replay", clip=AudioClip(np.ones(8000), 16000, 0.5)))
    assert app._latest_preview.text == raw and app._latest_preview.raw_text == raw
    assert app._latest_preview.actions == (TextAction("games/saves"),)


@pytest.mark.parametrize("explicit_submit", [False, True])
def test_omitted_period_does_not_submit_empty_dictation_but_preserves_empty_shortcut(explicit_submit):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.mapping import KeyAction

    raw = "submit." if explicit_submit else "."
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(keep_final_period=False),
                  phrases={"submit": ""} if explicit_submit else {}),
        recorder=FakeRecorder(),
        transcriber=SimpleNamespace(transcribe=lambda samples, **kwargs: raw, raw_transcript=raw),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None), output=lambda text: None,
    )
    app._preview_mode.set()
    app._replay_recording(PreviewCommand("replay", clip=AudioClip(np.ones(8000), 16000, 0.5)))
    assert app._latest_preview.actions == ((KeyAction("ENTER"),) if explicit_submit else ())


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


@pytest.mark.parametrize("fail_load", [False, True])
def test_runtime_keeps_audio_thread_initialized_until_capture_cleanup(monkeypatch, fail_load):
    from contextlib import contextmanager

    calls = []

    @contextmanager
    def audio_thread():
        calls.append("audio-init")
        try:
            yield
        finally:
            calls.append("audio-uninit")

    monkeypatch.setattr("dosbox_voice.app.audio_thread", audio_thread)
    app = VoiceApp(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        output=lambda _: None,
        recorder=SimpleNamespace(cancel=lambda: calls.append("capture-close")),
        transcriber=FakeTranscriber(calls, fail_load=fail_load),
        hotkey=FakeHotkey(calls),
    )
    if fail_load:
        with pytest.raises(TranscriptionError, match="model missing"):
            app.run()
    else:
        app.run()
    assert calls[0] == "audio-init"
    assert calls[-3:] == ["capture-close", "close", "audio-uninit"]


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


def test_idle_speech_worker_failure_reaches_controller_and_cleans_up_hotkey():
    calls = []

    class CrashedWorker(FakeTranscriber):
        def check_alive(self):
            raise TranscriptionError("speech worker exited unexpectedly")

    app = VoiceApp(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        output=lambda text: None, recorder=FakeRecorder(),
        transcriber=CrashedWorker(calls), hotkey=FakeHotkey(calls),
    )
    with pytest.raises(TranscriptionError, match="worker exited unexpectedly"):
        app.run()
    assert calls[-2:] == ["hotkey-close", "close"]


def test_pre_record_lifecycle_releases_microphone_when_not_armed():
    from dosbox_voice.configuration import AudioConfig

    calls = []
    recorder = SimpleNamespace(recording=False, buffering=False)

    def buffering(enabled):
        if recorder.buffering != enabled:
            calls.append("buffer-on" if enabled else "buffer-off")
        recorder.buffering = enabled

    recorder.set_buffering = buffering
    recorder.cancel = lambda: buffering(False)
    phases = iter([
        ("_pause_event", True, True), ("_pause_event", False, False),
        ("_review_pause", True, True), ("_review_pause", False, False),
        ("_automatic_recording", True, True), ("_automatic_recording", False, False),
        ("_stop_event", True, True),
    ])

    def next_event(timeout):
        attribute, value, expected_buffering = next(phases)
        assert recorder.buffering == expected_buffering
        event = getattr(app, attribute)
        event.set() if value else event.clear()
        return None

    app = VoiceApp(
        AppConfig(audio=AudioConfig(pre_record_enabled=True), injection=InjectionConfig(dry_run=True)),
        recorder=recorder, transcriber=FakeTranscriber(calls),
        hotkey=SimpleNamespace(
            install=lambda: calls.append("install"), get=next_event,
            set_enabled=lambda enabled: None, close=lambda: None,
        ),
        output=lambda text: None,
    )
    app.run()
    assert calls[:4] == ["load", "warm", "buffer-on", "install"]
    assert not recorder.buffering


def test_pre_record_stops_during_transcription_and_does_not_rearm_if_paused():
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.configuration import AudioConfig

    recorder = SimpleNamespace(recording=True, buffering=True)
    def stop():
        recorder.recording = False
        return AudioClip(np.ones(4000), 16000, 0.25)
    recorder.stop = stop
    recorder.set_buffering = lambda enabled: setattr(recorder, "buffering", enabled)

    def transcribe(samples):
        assert not recorder.buffering
        app._pause_event.set()
        return "hello"

    app = VoiceApp(
        AppConfig(audio=AudioConfig(pre_record_enabled=True), injection=InjectionConfig(dry_run=True)),
        recorder=recorder, transcriber=SimpleNamespace(transcribe=transcribe),
        hotkey=SimpleNamespace(set_enabled=lambda enabled: None),
        output=lambda text: None,
    )
    app._finish_recording()
    assert not recorder.buffering
    app._pause_event.clear()
    app._sync_buffering()
    assert recorder.buffering


def test_pre_record_rearms_hotkey_only_after_resumed_capture_is_open():
    from dosbox_voice.configuration import AudioConfig

    enabled = []
    recorder = SimpleNamespace(recording=False, buffering=False)

    def open_buffer(active):
        if active:
            assert not enabled[-1]
        recorder.buffering = active

    recorder.set_buffering = open_buffer
    app = VoiceApp(
        AppConfig(audio=AudioConfig(pre_record_enabled=True)),
        recorder=recorder, transcriber=SimpleNamespace(),
        hotkey=SimpleNamespace(set_enabled=enabled.append), output=lambda text: None,
    )
    assert app.pause_for_review()
    app.resume_after_review()
    assert enabled[-1] is False
    app._sync_buffering()
    assert recorder.buffering and enabled[-1] is True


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
    assert sent == [(preview.actions, 30)]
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
