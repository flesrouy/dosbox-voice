from __future__ import annotations

from typing import Any, Callable

from dosbox_voice.audio import AudioError, AudioRecorder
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
from dosbox_voice.transcription import TranscriptionError, WhisperTranscriber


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
    ) -> None:
        self._config = config
        self._output = output
        self._recorder = recorder or AudioRecorder(config.audio)
        self._transcriber = transcriber or WhisperTranscriber(config.transcription)
        self._mapper = CommandMapper(config.phrases)
        self._guard = guard or TargetGuard(config.target.allowed_executables)
        self._injector_factory = injector_factory
        self._injector: KeyboardInjector | None = None
        self._hotkey = hotkey or GlobalPushToTalk(
            config.hotkey.combination,
            suppress=config.hotkey.suppress,
        )

    def run(self) -> None:
        try:
            self._prepare_runtime()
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
            while True:
                event = self._hotkey.get(timeout=0.25)
                if event is None:
                    continue
                if event.kind is HotkeyEventKind.ERROR:
                    self._output(f"ERROR: Global hotkey monitor failed: {event.message}")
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
        self._output("Warming speech recognizer...")
        self._transcriber.warm()
        if not self._config.injection.dry_run:
            self._injector = self._injector_factory()
        self._hotkey.install()

    def _start_recording(self) -> None:
        if self._recorder.recording:
            return
        try:
            self._recorder.start()
            self._output("Recording...")
        except AudioError as exc:
            self._output(f"ERROR: {exc}")

    def _finish_recording(self) -> None:
        if not self._recorder.recording:
            return
        self._hotkey.set_enabled(False)
        try:
            clip = self._recorder.stop()
            if clip.duration_seconds < self._config.audio.minimum_seconds:
                self._output(
                    f"ERROR: Recording was too short ({clip.duration_seconds:.2f}s); nothing sent."
                )
                return
            self._output(f"Transcribing {clip.duration_seconds:.1f}s of audio...")
            transcript = self._transcriber.transcribe(clip.samples)
            if not transcript:
                self._output("Result: no speech recognized; nothing sent.")
                return
            self._output(f"Result: {transcript}")

            result = self._mapper.resolve(transcript)
            actions = result.actions
            if self._config.injection.press_enter:
                actions = append_enter_if_missing(actions)
            if result.matched_phrase is not None:
                self._output(f"Phrase mapping: {result.matched_phrase!r}")

            if self._config.injection.dry_run:
                self._report_dry_run(actions)
                return

            process = self._guard.require_allowed()
            self._output(f"Target allowed: {process.executable} (PID {process.pid})")
            if self._injector is None:
                raise InjectionError("Live injector was not initialized")
            self._injector.inject(actions, self._config.injection.character_delay_ms)
            self._output(f"Injected: {describe_actions(actions)}")
        except (AudioError, TranscriptionError, ForegroundError, InjectionError) as exc:
            self._output(f"ERROR: {exc}")
        finally:
            self._hotkey.set_enabled(True)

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
        CommandMapper(config.phrases)
    except SequenceParseError:
        raise
