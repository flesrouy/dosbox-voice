from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Literal

from dosbox_voice.audio import AudioClip, AudioError, AudioRecorder, audio_thread
from dosbox_voice.configuration import AppConfig
from dosbox_voice.foreground import ForegroundError, TargetGuard
from dosbox_voice.hotkey import GlobalPushToTalk, HotkeyError, HotkeyEventKind
from dosbox_voice.injection import InjectionError, KeyboardInjector
from dosbox_voice.mapping import (
    CommandMapper,
    InputAction,
    SequenceParseError,
    append_enter_if_missing,
    describe_actions,
)
from dosbox_voice.transcription import TranscriptionError, create_transcriber

if TYPE_CHECKING:
    from dosbox_voice.failure_recordings import FailureRecording


class PreviewError(RuntimeError):
    """Raised when an explicit test action cannot safely run."""


@dataclass(frozen=True)
class SpeechPreview:
    text: str
    matched_phrase: str | None
    actions: tuple[InputAction, ...]
    recording_seconds: float
    transcription_seconds: float
    raw_text: str | None = None


@dataclass(frozen=True)
class PreviewEvent:
    state: Literal["idle", "recording", "transcribing", "result", "error", "sent"]
    message: str
    preview: SpeechPreview | None = None
    tag: str | None = None


@dataclass(frozen=True)
class PreviewCommand:
    kind: Literal["start", "stop", "cancel", "send", "replay", "refresh"]
    preview: SpeechPreview | None = None
    cancelled: Event | None = None
    clip: AudioClip | None = None
    tag: str | None = None


class VoiceApp:
    def __init__(
        self,
        config: AppConfig,
        *,
        output: Callable[[str], None] = print,
        recorder: Any = None,
        transcriber: Any = None,
        guard: Any = None,
        injector_factory: Callable[[], KeyboardInjector] = KeyboardInjector,
        hotkey: Any = None,
        stop_event: Event | None = None,
        pause_event: Event | None = None,
        on_ready: Callable[[], None] = lambda: None,
        preview_mode: Event | None = None,
        preview_commands: Queue[PreviewCommand] | None = None,
        on_preview: Callable[[PreviewEvent], None] = lambda event: None,
        on_recording: Callable[[AudioClip, str, str], None] = lambda clip, text, error: None,
        automatic_recording: Event | None = None,
        on_flagged: Callable[[FailureRecording], None] = lambda recording: None,
        review_pause: Event | None = None,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self._config = config
        self._output = output
        self._stop_event = stop_event or Event()
        self._pause_event = pause_event or Event()
        self._on_ready = on_ready
        self._preview_mode = preview_mode or Event()
        self._preview_commands = preview_commands or Queue()
        self._on_preview = on_preview
        self._on_recording = on_recording
        self._on_flagged = on_flagged
        self._last_recording: FailureRecording | None = None
        self._review_pause = review_pause or Event()
        self._capture_lock = Lock()
        self._processing = False
        self._automatic_recording = automatic_recording or Event()
        self._clock = clock
        self._recording_preview = False
        self._latest_preview: SpeechPreview | None = None
        self._recorder = recorder or AudioRecorder(config.audio)
        self._transcriber = transcriber or create_transcriber(
            config.transcription, sample_rate=config.audio.sample_rate,
        )
        self._mapper = CommandMapper(
            config.phrases, spoken_punctuation=config.injection.spoken_punctuation,
            keep_final_period=config.injection.keep_final_period,
        )
        self._guard = guard or TargetGuard(config.target.allowed_executables)
        self._injector_factory = injector_factory
        self._injector: KeyboardInjector | None = None
        self._hotkey = hotkey or GlobalPushToTalk(
            config.hotkey.combination,
            suppress=config.hotkey.suppress,
            flag_miss=config.hotkey.flag_miss,
        )

    def run(self) -> None:
        with audio_thread():
            self._run()

    def _run(self) -> None:
        try:
            self._prepare_runtime()
            if self._stop_event.is_set():
                return
            mode = (
                "DRY RUN (no keyboard input)"
                if self._config.injection.dry_run
                else "LIVE"
            )
            self._output(f"DOSBox Voice ready - {mode}")
            self._output(
                f"Hold {self._config.hotkey.combination!r} to record; "
                "release to transcribe. Press Ctrl+C to exit."
            )
            self._on_ready()
            if self._config.hotkey.flag_miss:
                self._output(f"Press {self._config.hotkey.flag_miss!r} after a miss to save the last utterance for review.")
            paused = False
            automated = False
            while not self._stop_event.is_set():
                check_alive = getattr(self._transcriber, "check_alive", None)
                if check_alive is not None:
                    check_alive()
                requested_automatic = self._automatic_recording.is_set()
                if automated != requested_automatic:
                    automated = requested_automatic
                    self._hotkey.set_enabled(self._hotkey_allowed())
                requested_pause = self._pause_event.is_set()
                if requested_pause != paused:
                    paused = requested_pause
                    self._hotkey.set_enabled(self._hotkey_allowed())
                    if paused and self._recorder.recording:
                        try:
                            self._recorder.cancel()
                            if self._recording_preview:
                                self._on_preview(PreviewEvent("idle", "Recording cancelled: runtime paused."))
                        except AudioError as exc:
                            self._output(f"ERROR: {exc}")
                    self._output("Paused." if paused else "Resumed.")
                self._sync_buffering()
                try:
                    command = self._preview_commands.get_nowait()
                except Empty:
                    pass
                else:
                    self._handle_preview_command(command)
                event = self._hotkey.get(timeout=0.25)
                if event is None:
                    continue
                if event.kind is HotkeyEventKind.ERROR:
                    self._output(f"ERROR: Global hotkey monitor failed: {event.message}")
                elif self._review_pause.is_set():
                    continue
                elif event.kind is HotkeyEventKind.FLAG_MISS:
                    self._flag_last_recording()
                elif paused or automated or self._input_blocked():
                    continue
                elif event.kind is HotkeyEventKind.PRESSED:
                    self._start_recording()
                elif event.kind is HotkeyEventKind.RELEASED:
                    self._finish_recording()
        except KeyboardInterrupt:
            self._output("\nShutting down...")
        finally:
            try:
                self._hotkey.close()
            except HotkeyError as exc:
                self._output(f"ERROR: {exc}")
            try:
                self._recorder.cancel()
            except AudioError as exc:
                self._output(f"ERROR: {exc}")
            if self._injector is not None:
                try:
                    self._injector.release_pressed_modifiers()
                except InjectionError as exc:
                    self._output(f"ERROR: Could not release injected modifiers: {exc}")
            self._transcriber.close()
            self._output("Stopped.")

    def _prepare_runtime(self) -> None:
        self._output(
            f"Loading local model {self._config.transcription.model!r} "
            "(offline cache only)..."
        )
        self._transcriber.load()
        for warning in getattr(self._transcriber, "warnings", ()):
            self._output(warning)
        self._output("Warming speech recognizer...")
        self._transcriber.warm()
        if self._stop_event.is_set():
            return
        if not self._config.injection.dry_run:
            self._injector = self._injector_factory()
        if self._input_blocked():
            self._hotkey.set_enabled(False)
        self._sync_buffering()
        self._hotkey.install()

    @property
    def buffering(self) -> bool:
        return self._config.audio.pre_record_enabled and self._recorder.buffering

    @property
    def busy(self) -> bool:
        return self._recorder.recording or self._processing

    def _sync_buffering(self, enabled: bool | None = None) -> None:
        if not self._config.audio.pre_record_enabled:
            return
        with self._capture_lock:
            if enabled is None:
                enabled = not self._input_blocked() and not self._automatic_recording.is_set() and not self._processing
            if enabled and self._recorder.recording:
                return
            previous = self._recorder.buffering
            self._recorder.set_buffering(enabled)
            if previous != self._recorder.buffering:
                self._hotkey.set_enabled(self._hotkey_allowed())
                self._output(
                    f"Microphone pre-recording buffer active: {self._config.audio.pre_record_ms} ms in RAM; "
                    "Windows microphone in use, WASAPI shared mode."
                    if self._recorder.buffering else
                    "Microphone pre-recording buffer off; background audio discarded."
                )

    def _start_recording(self) -> None:
        with self._capture_lock:
            if self._recorder.recording or self._input_blocked():
                return
            try:
                self._recording_preview = self._preview_mode.is_set()
                if self._recording_preview:
                    self._latest_preview = None
                self._recorder.start()
                self._output("Recording...")
                if self._recording_preview:
                    self._on_preview(PreviewEvent("recording", "Recording. Speak, then stop or release the hotkey."))
            except AudioError as exc:
                self._output(f"ERROR: {exc}")
                if self._recording_preview:
                    self._on_preview(PreviewEvent("error", str(exc)))

    def pause_for_review(self) -> bool:
        if not self._capture_lock.acquire(blocking=False):
            return False
        try:
            if self._recorder.recording or self._processing:
                return False
            self._review_pause.set()
            self._hotkey.set_enabled(False)
            return True
        finally:
            self._capture_lock.release()

    def resume_after_review(self) -> None:
        with self._capture_lock:
            self._review_pause.clear()
            self._hotkey.set_enabled(self._hotkey_allowed())

    def _flag_last_recording(self) -> None:
        from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore

        try:
            if self._input_blocked() or self._automatic_recording.is_set():
                raise PreviewError("Pause/calibration is active; finish it before flagging a dictation miss.")
            self._guard.require_allowed()
            recording = self._last_recording
            if recording is None:
                raise PreviewError("No completed utterance to flag. Dictate first.")
            store = FailureRecordingStore()
            key = recording.key or store.save(recording, "", needs_review=True)
            self._last_recording = store.load(key)
            self._on_flagged(self._last_recording)
            self._output("MISS FLAGGED: Audio saved locally. Enter what you said in Speech model > Test > Review failures.")
        except (PreviewError, ForegroundError, FailureRecordingError) as exc:
            self._output(f"ERROR: Could not flag the last utterance: {exc}")

    def _finish_recording(self) -> None:
        with self._capture_lock:
            if not self._recorder.recording:
                return
            self._processing = True
        self._hotkey.set_enabled(False)
        review_clip, raw_transcript, review_error = None, "", ""
        try:
            clip = self._recorder.stop()
            self._sync_buffering(False)
            import numpy as np

            review_clip = AudioClip(
                np.array(clip.samples, dtype=np.float32, copy=True),
                self._config.audio.sample_rate, clip.duration_seconds,
            )
            if clip.duration_seconds < self._config.audio.minimum_seconds:
                message = f"Recording was too short ({clip.duration_seconds:.2f}s); nothing sent."
                review_error = message
                self._output(f"ERROR: {message}")
                if self._recording_preview or self._preview_mode.is_set():
                    self._on_preview(PreviewEvent("error", message))
                return
            self._output(f"Transcribing {clip.duration_seconds:.1f}s of audio...")
            if self._recording_preview or self._preview_mode.is_set():
                self._on_preview(PreviewEvent("transcribing", "Transcribing locally. Nothing will be typed automatically."))
            started = self._clock()
            transcript = self._transcriber.transcribe(clip.samples)
            raw_transcript = getattr(self._transcriber, "raw_transcript", transcript)
            transcription_seconds = self._clock() - started
            if self._input_blocked():
                review_clip = None
                self._output("Recording discarded: runtime paused or stopping; nothing sent.")
                if self._recording_preview or self._preview_mode.is_set():
                    self._latest_preview = None
                    self._on_preview(PreviewEvent("idle", "Recording discarded: runtime paused or stopping."))
                return
            testing = self._recording_preview or self._preview_mode.is_set()
            if not transcript and not testing:
                self._output("Result: no speech recognized; nothing sent.")
                return
            self._output(f"Result: {transcript}")

            result = self._mapper.resolve(transcript)
            actions = result.actions if transcript else ()
            if transcript and self._config.injection.press_enter and (actions or result.matched_phrase is not None):
                actions = append_enter_if_missing(actions)
            if result.matched_phrase is not None:
                self._output(f"Phrase mapping: {result.matched_phrase!r}")

            if testing or self._preview_mode.is_set():
                preview = SpeechPreview(
                    transcript, result.matched_phrase, actions,
                    clip.duration_seconds, transcription_seconds,
                    raw_transcript,
                )
                self._latest_preview = preview
                self._on_preview(PreviewEvent(
                    "result",
                    "Preview ready. No keys sent." if transcript else "No speech recognized. No keys sent.",
                    preview,
                ))
                self._output(f"TEST PREVIEW - would inject: {describe_actions(actions)}")
                return

            if self._config.injection.dry_run:
                self._report_dry_run(actions)
                return

            process = self._guard.require_allowed()
            self._output(f"Target allowed: {process.executable} (PID {process.pid})")
            if self._injector is None:
                raise InjectionError("Live injector was not initialized")
            if self._input_blocked() or self._preview_mode.is_set():
                self._output("Input cancelled: runtime paused, stopping, or previewing; nothing sent.")
                return
            self._injector.inject(actions, self._config.injection.character_delay_ms)
            self._output(f"Injected: {describe_actions(actions)}")
        except (AudioError, TranscriptionError, ForegroundError, InjectionError) as exc:
            if isinstance(exc, (AudioError, TranscriptionError)):
                review_error = str(exc)
            self._output(f"ERROR: {exc}")
            if self._recording_preview or self._preview_mode.is_set():
                self._latest_preview = None
                self._on_preview(PreviewEvent("error", str(exc)))
        finally:
            with self._capture_lock:
                self._processing = False
            if review_clip is not None:
                from dosbox_voice.failure_recordings import FailureRecording

                self._last_recording = FailureRecording(review_clip, raw_transcript, self._config.transcription, review_error)
                self._on_recording(review_clip, raw_transcript, review_error)
            self._hotkey.set_enabled(self._hotkey_allowed())
            self._sync_buffering()

    def recording_snapshot(self) -> AudioClip:
        samples = self._recorder.snapshot()
        rate = self._config.audio.sample_rate
        return AudioClip(samples, rate, len(samples) / rate)

    def _replay_recording(self, command: PreviewCommand) -> None:
        if command.clip is None or self._recorder.recording:
            raise PreviewError("Choose a recording and finish microphone capture before replay.")
        if command.cancelled is not None and command.cancelled.is_set():
            return
        self._hotkey.set_enabled(False)
        try:
            self._sync_buffering(False)
            self._latest_preview = None
            self._on_preview(PreviewEvent("transcribing", "Replaying locally; no keys sent.", tag=command.tag))
            started = self._clock()
            text = self._transcriber.transcribe(command.clip.samples, sample_rate=command.clip.sample_rate)
            elapsed = self._clock() - started
            if self._input_blocked() or not self._preview_mode.is_set() or (
                command.cancelled is not None and command.cancelled.is_set()
            ):
                return
            result = self._mapper.resolve(text)
            actions = result.actions if text else ()
            if text and self._config.injection.press_enter and (actions or result.matched_phrase is not None):
                actions = append_enter_if_missing(actions)
            preview = SpeechPreview(
                text, result.matched_phrase, actions, command.clip.duration_seconds, elapsed,
                getattr(self._transcriber, "raw_transcript", text),
            )
            self._latest_preview = preview
            self._on_preview(PreviewEvent("result", "Replay ready. No keys sent.", preview, command.tag))
        except TranscriptionError as exc:
            self._output(f"ERROR: {exc}")
            if self._preview_mode.is_set() and not self._input_blocked() and (
                command.cancelled is None or not command.cancelled.is_set()
            ):
                self._on_preview(PreviewEvent("error", str(exc), tag=command.tag))
        finally:
            self._hotkey.set_enabled(self._hotkey_allowed())
            self._sync_buffering()

    def _input_blocked(self) -> bool:
        return self._stop_event.is_set() or self._pause_event.is_set() or self._review_pause.is_set()

    def _hotkey_allowed(self) -> bool:
        return (
            not self._input_blocked() and not self._automatic_recording.is_set()
            and (not self._config.audio.pre_record_enabled or self._recorder.buffering)
        )

    def _handle_preview_command(self, command: PreviewCommand) -> None:
        try:
            if command.kind == "replay" and command.cancelled is not None and command.cancelled.is_set():
                return
            if command.kind == "cancel":
                self._hotkey.set_enabled(False)
                try:
                    if self._recorder.recording:
                        self._recorder.cancel()
                    self._latest_preview = None
                    self._recording_preview = False
                    self._on_preview(PreviewEvent("idle", "Test cleared. No keys sent."))
                finally:
                    self._hotkey.set_enabled(self._hotkey_allowed())
                return
            if not self._preview_mode.is_set():
                raise PreviewError("Open the Test page before running a test.")
            if self._input_blocked():
                raise PreviewError("Resume voice input before running a test.")
            if command.kind == "start":
                self._start_recording()
            elif command.kind == "stop":
                self._finish_recording()
            elif command.kind == "replay":
                self._replay_recording(command)
            elif command.kind == "refresh":
                refresh = getattr(self._transcriber, "reload_corrections", None)
                if refresh is not None:
                    refresh()
                    for warning in getattr(self._transcriber, "warnings", ()):
                        self._output(warning)
                self._on_preview(PreviewEvent("idle", "Calibration corrections refreshed. No keys sent."))
            else:
                self._send_preview_to_notepad(command.preview, command.cancelled)
        except (PreviewError, AudioError, ForegroundError, InjectionError, TranscriptionError) as exc:
            self._output(f"ERROR: {exc}")
            self._on_preview(PreviewEvent("error", str(exc), tag=command.tag))

    def _send_preview_to_notepad(self, preview: SpeechPreview | None, cancelled: Event | None = None) -> None:
        if cancelled is not None and cancelled.is_set():
            raise PreviewError("Scheduled Notepad send was cancelled. No keys sent.")
        if self._config.injection.dry_run:
            raise PreviewError("Keyboard injection is disabled in dry-run mode.")
        if preview is None or preview is not self._latest_preview or not preview.actions:
            raise PreviewError("Record a new preview before sending; the previous test is stale or empty.")
        if self._recorder.recording:
            raise PreviewError("Stop recording before sending a preview.")
        if self._injector is None:
            raise InjectionError("Live injector was not initialized")
        self._hotkey.set_enabled(False)
        try:
            process = self._guard.require_allowed()
            if process.executable.casefold() != "notepad.exe":
                raise PreviewError("Notepad must be the foreground application. No keys sent.")
            if self._input_blocked() or not self._preview_mode.is_set() or (cancelled is not None and cancelled.is_set()):
                raise PreviewError("Test cancelled: runtime paused, stopping, or Test page closed.")
            self._injector.inject(preview.actions, self._config.injection.character_delay_ms)
            self._output(f"TEST - injected into Notepad: {describe_actions(preview.actions)}")
            self._on_preview(PreviewEvent("sent", "Sent to foreground Notepad.", preview))
        finally:
            self._hotkey.set_enabled(self._hotkey_allowed())

    def _report_dry_run(self, actions: tuple[InputAction, ...]) -> None:
        self._output(f"DRY RUN - would inject: {describe_actions(actions)}")
        try:
            process = self._guard.inspect()
            allowed = process.executable.casefold() in {
                name.casefold() for name in self._config.target.allowed_executables
            }
            status = "allowed" if allowed else "not allowed"
            self._output(
                f"DRY RUN - foreground: {process.executable} (PID {process.pid}, {status})"
            )
        except ForegroundError as exc:
            self._output(f"DRY RUN - foreground inspection error: {exc}")


def validate_configured_mappings(config: AppConfig) -> None:
    try:
        CommandMapper(
            config.phrases, spoken_punctuation=config.injection.spoken_punctuation,
            keep_final_period=config.injection.keep_final_period,
        )
    except SequenceParseError:
        raise
