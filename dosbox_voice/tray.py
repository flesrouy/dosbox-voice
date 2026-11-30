from __future__ import annotations

import logging
import queue
import sys
import threading
import traceback
from math import ceil
from time import monotonic
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from dosbox_voice.app import PreviewCommand, PreviewError, PreviewEvent, SpeechPreview
from dosbox_voice.configuration import AppConfig, ConfigError, parse_config_text
from dosbox_voice.foreground import ForegroundError, dosbox_running
from dosbox_voice.hotkey import HotkeyError
from dosbox_voice.mapping import SequenceParseError
from dosbox_voice.settings import build_settings_text, save_settings
from dosbox_voice.transcription import TranscriptionError, create_model_manager
from dosbox_voice.rumble_training import TrainingError
from dosbox_voice.benchmark import BenchmarkError, export_report
from dosbox_voice.benchmark_controller import BenchmarkController
from dosbox_voice.speech_worker import create_tray_app, prepare_tray_model


class TrayError(RuntimeError):
    """Raised when the desktop UI cannot start."""


def _notification_text(message: str) -> str:
    encoded = message.encode("utf-16-le")
    if len(encoded) <= 510:
        return message
    # NOTIFYICONDATAW allows 255 UTF-16 units plus the terminating null.
    return encoded[:504].decode("utf-16-le", errors="ignore") + "..."


class RuntimeController:
    """Owns one runtime worker; all control methods run on the UI thread."""

    def __init__(
        self,
        config: AppConfig,
        *,
        app_factory: Callable[..., Any] = create_tray_app,
        prepare: Callable[..., Any] = prepare_tray_model,
        clock: Callable[[], float] = monotonic,
        process_probe: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.status = "Stopped"
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.preview_mode = threading.Event()
        self.automatic_recording = threading.Event()
        self.preview_commands: queue.Queue[PreviewCommand] = queue.Queue()
        self.preview_events: queue.Queue[PreviewEvent] = queue.Queue()
        self.latest_preview: SpeechPreview | None = None
        self.last_recording: Any = None
        self.recording_events: queue.Queue[Any] = queue.Queue()
        self.flagged_keys: queue.Queue[str] = queue.Queue()
        self.review_pause_event = threading.Event()
        self.recording_revision = 0
        self.recording_started_revision = 0
        self.current_app: Any = None
        self.replay_results: dict[str, tuple[PreviewEvent, Any]] = {}
        self._replay_token: threading.Event | None = None
        self._replay_remaining: set[str] = set()
        self._replay_profile = config.transcription
        self.test_state = "idle"
        self.test_message = "Record a test using the buttons or your push-to-talk hotkey."
        self._pending_send: tuple[float, SpeechPreview, threading.Event] | None = None
        self._send_token: threading.Event | None = None
        self._clock = clock
        self._process_probe = process_probe
        self._next_probe = 0.0
        self._game_running = False
        self._probe_error: str | None = None
        self._absent_since: float | None = None
        self._runtime_requested = False
        self.keep_loaded = False
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._app_factory = app_factory
        self._prepare = prepare
        self._pending: str | None = None
        self._operation: str | None = None
        self._failed = False
        self._preparation_required = False
        self.quitting = False
        self.benchmark_active = False
        self._benchmark_restore = False
        self._benchmark_status = "Stopped"

    def suspend_for_benchmark(self) -> None:
        if self.preparing or self.quitting or self.benchmark_active:
            raise TrayError("Wait for preparation/shutdown before starting a benchmark.")
        self._benchmark_restore = self._pending == "run" or (
            self.worker is not None and self._operation == "run" and not self._failed
        )
        self._benchmark_status = self.status
        self.benchmark_active = True
        self._pending = None
        self.stop_event.set()
        self._clear_preview()
        self.preview_mode.clear()
        self.status = "Stopping" if self.worker is not None else "Benchmark mode"

    def resume_after_benchmark(self) -> None:
        self.benchmark_active = False
        if not self.quitting:
            if self._benchmark_restore:
                self._pending = "run"
            else:
                self.status = self._benchmark_status

    @property
    def preparing(self) -> bool:
        return self._pending == "prepare" or self._operation == "prepare"

    def restart(self, config: AppConfig, *, prepare: bool = False) -> None:
        if self.benchmark_active:
            raise TrayError("Leave Benchmark and wait for cleanup before restarting.")
        self.config = config
        self._runtime_requested = True
        self._failed = False
        self._preparation_required = False
        self._pending = "prepare" if prepare else "run"
        self.stop_event.set()
        self._clear_preview()
        self.status = "Stopping" if self.worker is not None else "Stopped"

    def wait_for_preparation(self, config: AppConfig) -> None:
        self.config = config
        self._runtime_requested = False
        self._pending = None
        self._preparation_required = True
        self.stop_event.set()
        self._clear_preview()
        self.status = "Stopping" if self.worker is not None else "Model preparation required"

    def reject_model(self, config: AppConfig, message: str) -> None:
        self.config = config
        self._runtime_requested = False
        self._pending = None
        self._preparation_required = False
        self._failed = True
        self.stop_event.set()
        self._clear_preview()
        self.status = "Error"
        self.events.put(("error", f"ERROR: {message}"))

    def toggle_pause(self) -> None:
        self.cancel_replay()
        self.cancel_send()
        if self.pause_event.is_set():
            self.pause_event.clear()
        else:
            self.pause_event.set()
        if self.status in ("Ready", "Paused"):
            self.status = "Paused" if self.pause_event.is_set() else "Ready"

    def quit(self) -> None:
        self.quitting = True
        self._runtime_requested = False
        self._pending = None
        self.stop_event.set()
        self._clear_preview()
        self.status = "Stopping"

    def poll(self) -> list[str]:
        messages = []
        while True:
            try:
                kind, text = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "ready" and not self.stop_event.is_set():
                self.status = "Paused" if self.pause_event.is_set() else "Ready"
            elif kind == "error":
                self._failed = True
                self.status = "Error"
                messages.append(text)
            elif kind == "log":
                messages.append(text)
        if self.worker is not None and not self.worker.is_alive():
            self.worker.join()
            self.worker = None
            if self._operation == "prepare" and not self._failed and not self.quitting:
                self._pending = "run"
            self._operation = None
            self.status = (
                "Model preparation required" if self._preparation_required
                else "Error" if self._failed else "Stopped"
            )
        needed = self._sync_demand()
        if self.worker is None and self._pending is not None and not self.quitting and (
            self._pending == "prepare" or needed
        ):
            self._start(self._pending)
        if self.benchmark_active and self.worker is None and not self.quitting:
            self.status = "Benchmark mode"
        while not self.recording_events.empty():
            self.last_recording = self.recording_events.get_nowait()
            self.recording_revision += 1
        self._poll_preview()
        return messages

    def _lifecycle_message(self, message: str) -> None:
        logging.getLogger(__name__).info(message)
        self.events.put(("log", message))

    def _sync_demand(self) -> bool:
        if self._process_probe is None or self.quitting:
            return True
        now = self._clock()
        if now >= self._next_probe:
            self._next_probe = now + 2.0
            try:
                self._game_running = self._process_probe()
            except (ForegroundError, OSError) as exc:
                message = f"ERROR: DOSBox process monitoring failed: {exc}. Keeping voice input loaded."
                if message != self._probe_error:
                    self._lifecycle_message(message)
                self._probe_error = message
            else:
                if self._probe_error is not None:
                    self._lifecycle_message("DOSBox process monitoring recovered.")
                self._probe_error = None
        needed = (
            self._game_running or self._probe_error is not None or self.keep_loaded
            or self.preview_mode.is_set() or self.automatic_recording.is_set()
            or self.review_pause_event.is_set()
        )
        if needed:
            self._absent_since = None
        elif self._absent_since is None:
            self._absent_since = now
        if (
            not self._runtime_requested or self.quitting or self.benchmark_active
            or self.preparing or self._failed
        ):
            return needed
        if needed:
            if self.worker is None:
                self._pending = "run"
        elif self.worker is None:
            if self.status != "Waiting for DOSBox (model unloaded)":
                self._lifecycle_message(
                    "Speech model unloaded. Waiting for DOSBox, Test/Calibration, or Keep voice input loaded."
                )
            self.status = "Waiting for DOSBox (model unloaded)"
        elif (
            self._operation == "run" and not self.stop_event.is_set()
            and self._absent_since is not None and now - self._absent_since >= 30.0
            and not getattr(self.current_app, "busy", False)
        ):
            self.stop_event.set()
            self._clear_preview()
            self.status = "Unloading speech model"
            self._lifecycle_message("No DOSBox process for 30 seconds; unloading the speech worker.")
        return needed

    def receive_flagged(self, recording: Any) -> None:
        if recording.key is None:
            raise PreviewError("Flagged audio must be saved before confirmation.")
        self.recording_events.put(recording)
        if recording.needs_review:
            self.flagged_keys.put(recording.key)

    def set_test_mode(self, active: bool) -> None:
        if active == self.preview_mode.is_set():
            return
        self._clear_preview()
        if active:
            self.preview_mode.set()
        else:
            self.preview_mode.clear()
        self.preview_commands.put(PreviewCommand("cancel"))

    def _clear_preview(self) -> None:
        self.cancel_replay()
        self.cancel_send()
        self._pending_send = None
        self.latest_preview = None
        self.test_state = "idle"
        self.test_message = "Record a new test. Only saved settings are used."

    def cancel_test(self) -> None:
        self._clear_preview()
        self.preview_commands.put(PreviewCommand("cancel"))

    def cancel_replay(self) -> None:
        if self._replay_token is not None:
            self._replay_token.set()
            self._replay_token = None
        self._replay_remaining.clear()

    def replay_recordings(self, recordings: list[tuple[str, Any]]) -> None:
        self._require_test_ready()
        if self.test_state in ("recording", "transcribing", "countdown", "sending"):
            raise PreviewError("Finish the current test before replaying recordings.")
        if not recordings or len(recordings) > 500:
            raise PreviewError("Select between 1 and 500 saved recordings.")
        if sum(clip.samples.nbytes for _, clip in recordings) > 64 * 1024 * 1024:
            raise PreviewError("Replay batch exceeds 64 MB; replay a smaller selection.")
        self._clear_preview()
        self.replay_results = {}
        self._replay_token = threading.Event()
        self._replay_profile = self.config.transcription
        self._replay_remaining = {tag for tag, _ in recordings}
        self.test_state = "transcribing"
        for tag, clip in recordings:
            self.preview_commands.put(PreviewCommand("replay", cancelled=self._replay_token, clip=clip, tag=tag))

    def refresh_corrections(self) -> None:
        self._require_test_ready()
        self.preview_commands.put(PreviewCommand("refresh"))

    def record_test(self) -> None:
        self._require_test_ready()
        if self.test_state in ("recording", "transcribing", "countdown", "sending"):
            raise PreviewError("Finish or cancel the current test action first.")
        self._clear_preview()
        self.test_state = "recording"
        self.test_message = "Starting microphone capture..."
        self.preview_commands.put(PreviewCommand("start"))

    def stop_test(self) -> None:
        self._require_test_ready()
        if self.test_state != "recording":
            raise PreviewError("There is no active test recording to stop.")
        self.test_state = "transcribing"
        self.test_message = "Stopping capture and transcribing locally..."
        self.preview_commands.put(PreviewCommand("stop"))

    def _require_test_ready(self) -> None:
        if not self.preview_mode.is_set() or self.status != "Ready" or self.pause_event.is_set():
            raise PreviewError("Open the Test or Calibration tab under Speech model and wait for the voice runtime to be ready and unpaused.")

    def schedule_notepad_send(self) -> None:
        self._require_test_ready()
        if self.config.injection.dry_run:
            raise PreviewError("Disable Preview without typing in Typing, save, and relaunch without --dry-run.")
        if self.latest_preview is None or not self.latest_preview.actions:
            raise PreviewError("Record a non-empty speech preview before sending.")
        if self.test_state not in ("result", "sent", "error"):
            raise PreviewError("Wait for the current test to finish before sending.")
        self._send_token = threading.Event()
        self._pending_send = (self._clock() + 3, self.latest_preview, self._send_token)
        self.test_state = "countdown"
        self.test_message = "Switch to Notepad. Sending in 3 seconds..."

    def cancel_send(self) -> None:
        if self._send_token is not None:
            self._send_token.set()
            self._send_token = None
        if self._pending_send is not None:
            self._pending_send = None
            self.test_state = "result"
            self.test_message = "Send cancelled. No keys sent."

    @property
    def send_pending(self) -> bool:
        return self._pending_send is not None

    def _poll_preview(self) -> None:
        while True:
            try:
                event = self.preview_events.get_nowait()
            except queue.Empty:
                break
            if not self.preview_mode.is_set() or self.stop_event.is_set():
                continue
            if event.tag is not None and event.state in ("result", "error"):
                if self._replay_token is None or self._replay_token.is_set():
                    continue
                self.replay_results[event.tag] = (event, self._replay_profile)
                self._replay_remaining.discard(event.tag)
            self.test_state, self.test_message = event.state, event.message
            if self._replay_remaining:
                self.test_state = "transcribing"
                self.test_message = f"Replaying saved examples: {len(self._replay_remaining)} remaining. No keys sent."
            if event.state in ("idle", "recording"):
                self.latest_preview = None
                if event.state == "recording":
                    self.recording_started_revision += 1
            elif event.preview is not None:
                self.latest_preview = event.preview
            if event.state in ("idle", "recording", "error", "sent"):
                if self._send_token is not None:
                    self._send_token.set()
                    self._send_token = None
                self._pending_send = None
        if self._pending_send is None:
            return
        deadline, preview, token = self._pending_send
        if self.status != "Ready" or self.pause_event.is_set() or not self.preview_mode.is_set() or preview is not self.latest_preview:
            self.cancel_send()
            return
        remaining = ceil(deadline - self._clock())
        if remaining > 0:
            self.test_message = f"Switch to Notepad. Sending in {remaining} seconds..."
        else:
            self._pending_send = None
            self.test_state = "sending"
            self.test_message = "Checking foreground Notepad and sending..."
            self.preview_commands.put(PreviewCommand("send", preview, token))

    def _start(self, operation: str) -> None:
        self._pending = None
        self._operation = operation
        self._failed = False
        self.stop_event.clear()
        self.preview_commands = queue.Queue()
        self.preview_events = queue.Queue()
        self._clear_preview()
        self.status = "Preparing model" if operation == "prepare" else "Starting"
        config = self.config

        def output(text: str) -> None:
            logging.getLogger(__name__).info(text)
            self.events.put(("log", text))

        def work() -> None:
            try:
                if operation == "prepare":
                    prepared = self._prepare(config.transcription, output=output)
                    output(f"Model prepared and verified: {prepared.model!r}")
                else:
                    from dosbox_voice.failure_recordings import FailureRecording

                    self.current_app = self._app_factory(
                        config, output=output,
                        stop_event=self.stop_event, pause_event=self.pause_event,
                        on_ready=lambda: self.events.put(("ready", "")),
                        preview_mode=self.preview_mode,
                        preview_commands=self.preview_commands,
                        on_preview=self.preview_events.put,
                        automatic_recording=self.automatic_recording,
                        on_recording=lambda clip, text, error: self.recording_events.put(
                            FailureRecording(clip, text, config.transcription, error),
                        ),
                        on_flagged=self.receive_flagged,
                        review_pause=self.review_pause_event,
                    )
                    self.current_app.run()
            except Exception as exc:
                # A worker exception must reach the desktop, not disappear in a thread.
                output(traceback.format_exc())
                self.events.put(("error", f"ERROR: {exc}"))
            finally:
                self.current_app = None

        self.worker = threading.Thread(target=work, name="dosbox-voice-runtime")
        self.worker.start()


def run_tray(config: AppConfig, path: Path, *, force_dry_run: bool = False) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox

        import pystray
        import tomlkit
        from PIL import Image, ImageDraw
        from dosbox_voice.settings_ui import SettingsView
    except ImportError as exc:
        raise TrayError(
            f"Tray dependencies are unavailable: {exc}. "
            "Reinstall the portable application or source dependencies, or use --console."
        ) from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise TrayError(f"Could not open the settings window: {exc}") from exc
    root.withdraw()
    root.title("DOSBox Voice settings")
    controller = RuntimeController(config, process_probe=dosbox_running)
    benchmark = BenchmarkController(controller)
    from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore
    from dosbox_voice.recording_audit import CorrectionTrainingMonitor
    from dosbox_voice.automatic_training import AutomaticTraining

    correction_monitor = CorrectionTrainingMonitor(FailureRecordingStore(), repeat=True)
    automatic_training = AutomaticTraining(controller, correction_monitor.store)
    review_view: Any = None
    calibration_view: Any = None
    calibration: Any = None
    review_store: Any = None
    last_speech_tab: str | None = None
    commands: queue.Queue[str] = queue.Queue()
    original = ""
    persisted = config
    view = SettingsView(root, config, path, force_dry_run=force_dry_run)
    phrases, log = view.phrases, view.log
    status = view.status

    def effective_config(value: AppConfig) -> AppConfig:
        if force_dry_run:
            return replace(value, injection=replace(value.injection, dry_run=True))
        return value

    def reload_settings() -> bool:
        nonlocal original, persisted
        if benchmark.active:
            messagebox.showerror("Benchmark active", "Leave Benchmark before reloading settings.", parent=root)
            return False
        if view.dirty and not messagebox.askokcancel(
            "Discard unsaved changes?",
            "Reloading replaces your edits with the settings on disk.", parent=root,
        ):
            return False
        try:
            text = path.read_text(encoding="utf-8")
            loaded_config = parse_config_text(text)
            document = tomlkit.parse(text)
        except (OSError, ConfigError, ValueError) as exc:
            messagebox.showerror("Could not reload settings", str(exc), parent=root)
            return False
        original = text
        persisted = loaded_config
        for section, key in view.controls:
            value = getattr(getattr(persisted, section), key)
            view.set_value(section, key, value)
        phrases.delete("1.0", "end")
        phrases.insert("1.0", tomlkit.dumps(document.get("phrases", {})))
        view.mark_saved()
        return True

    def show_settings() -> None:
        root.deiconify()
        root.lift()
        root.focus_force()
        controller.set_test_mode(not controller.benchmark_active and not controller.quitting and view.testing)

    def test_action(action: Callable[[], None]) -> None:
        try:
            action()
        except PreviewError as exc:
            messagebox.showerror("Test could not run", str(exc), parent=root)

    def send_test() -> None:
        if messagebox.askokcancel(
            "Send preview to Notepad?",
            "The displayed sequence, including any mapped shortcuts, will be sent.\n\n"
            "After confirming, you have 3 seconds to focus a Notepad editing area. "
            "Other foreground applications are rejected.", parent=root,
        ):
            test_action(controller.schedule_notepad_send)

    def test_selection(event: Any = None) -> None:
        nonlocal last_speech_tab
        if last_speech_tab != view.speech_tab and last_speech_tab in ("test", "calibration"):
            controller.cancel_test()
        last_speech_tab = view.speech_tab
        if view.notebook.select() != str(view.pages["benchmark"]):
            view.benchmark.models_window.withdraw()
            if benchmark.active:
                benchmark.leave()
        controller.set_test_mode(
            not controller.benchmark_active and not controller.quitting
            and root.state() in ("normal", "zoomed") and view.testing,
        )
        if not view.testing:
            if review_view is not None:
                review_view.close()
        if view.speech_tab != "calibration":
            if calibration_view is not None:
                calibration_view.close()
        else:
            if calibration is None or not calibration.active:
                open_review(True)

    def window_hidden(event: Any) -> None:
        if event.widget is root:
            controller.set_test_mode(False)
            view.benchmark.models_window.withdraw()
            benchmark.leave()
            if review_view is not None:
                review_view.close()
            if calibration_view is not None:
                calibration_view.close()

    def window_shown(event: Any) -> None:
        if event.widget is root and not controller.quitting:
            test_selection()

    def correction_saved() -> None:
        correction_monitor.request(controller.config.transcription)

    def fine_tune_corrections() -> None:
        if controller.config.transcription.model != "rumble":
            raise PreviewError("Local voice fine-tuning is available for Rumble only.")
        if controller.preparing or controller.quitting or benchmark.active or controller.review_pause_event.is_set():
            raise PreviewError("Finish the current operation before preparing fine-tuning.")
        if open_review(True):
            if review_view is not None:
                review_view.close()
            view.select("calibration")
            show_settings()
            calibration_view.analyze_saved()

    def open_review(training: bool = False) -> bool:
        nonlocal review_store, review_view, calibration_view, calibration
        from dosbox_voice.calibration import CalibrationController
        from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore
        from dosbox_voice.review_ui import CalibrationWindow, FailureReviewWindow

        try:
            if calibration is not None and calibration.active:
                raise PreviewError("Stop the active calibration before opening another review.")
            if review_store is None:
                review_store = FailureRecordingStore()
            if training:
                if calibration_view is None:
                    calibration = CalibrationController(controller, review_store)
                    calibration_view = CalibrationWindow(
                        root, calibration, parent=view.speech_bodies["calibration"],
                        activate=lambda adapter_id: activate_trained(adapter_id),
                    )
                calibration.profile = controller.config.transcription
                calibration_view.open()
            else:
                if review_view is None:
                    review_view = FailureReviewWindow(
                        root, controller, review_store,
                        on_saved=correction_saved, on_train=fine_tune_corrections,
                    )
                review_view.open()
            return True
        except (FailureRecordingError, PreviewError) as exc:
            logging.getLogger(__name__).exception("Could not open recording review")
            messagebox.showerror("Recording review", str(exc), parent=root)
            return False

    view.notebook.bind("<<NotebookTabChanged>>", test_selection, add="+")
    view.speech_notebook.bind("<<NotebookTabChanged>>", test_selection, add="+")
    root.bind("<Unmap>", window_hidden, add="+")
    root.bind("<Map>", window_shown, add="+")
    view.record_test_button.configure(command=lambda: test_action(controller.record_test))
    view.stop_test_button.configure(command=lambda: test_action(controller.stop_test))
    view.send_test_button.configure(command=send_test)
    view.cancel_send_button.configure(command=controller.cancel_send)
    view.review_button.configure(command=open_review)

    def benchmark_action(action: Callable[[], None]) -> None:
        try:
            action()
        except (BenchmarkError, TrayError) as exc:
            messagebox.showerror("Benchmark could not run", str(exc), parent=root)

    def start_benchmark() -> None:
        if messagebox.askokcancel(
            "Start local benchmark",
            f"Gameplay voice input will stop. Recordings will stay on this PC beneath:\n"
            f"{benchmark.root}\n\nUse Delete recordings to remove an opened set. "
            "No keys will be sent and no models will be downloaded by starting. Continue?",
            parent=root,
        ):
            benchmark_action(benchmark.enter)

    def read_benchmark_automatically() -> None:
        if not benchmark.active and not messagebox.askokcancel(
            "Read benchmark prompts automatically",
            f"Gameplay voice input will stop. After a countdown, read each displayed prompt "
            "and pause for 1.5 seconds. Recording, saving, and advancement are automatic.\n\n"
            f"Recordings stay on this PC beneath:\n{benchmark.root}\n\n"
            "Pause reading discards an unfinished clip. No keys are sent or models downloaded. Continue?",
            parent=root,
        ):
            return
        benchmark_action(benchmark.begin_wizard)

    def open_benchmark() -> None:
        directory = filedialog.askdirectory(
            title="Open a saved benchmark corpus", initialdir=str(benchmark.root), parent=root,
        )
        if directory:
            benchmark_action(lambda: benchmark.open_corpus(Path(directory)))

    def delete_benchmark() -> None:
        if benchmark.corpus is not None and messagebox.askokcancel(
            "Delete benchmark recordings",
            f"Permanently delete the recordings and manifest in:\n{benchmark.corpus.directory}\n\n"
            "Model caches and reports exported elsewhere will not be deleted.",
            parent=root,
        ):
            benchmark_action(benchmark.delete_corpus)

    def prepare_benchmark() -> None:
        from dosbox_voice.benchmark_models import profile_for
        keys = view.benchmark.keys()
        names = "\n".join(profile_for(key).label for key in keys)
        if keys and messagebox.askokcancel(
            "Prepare benchmark models",
            f"Explicitly download/verify these benchmark profiles?\n\n{names}\n\n"
            "New models may require optional benchmark dependencies and substantial downloads. "
            "Gameplay configuration and its preparation marker will not change.",
            parent=root,
        ):
            benchmark_action(lambda: benchmark.prepare(keys))

    def compare_benchmark() -> None:
        from dosbox_voice.benchmark_models import profile_for
        profiles = [profile_for(key) for key in view.benchmark.keys()]
        benchmark_action(lambda: benchmark.compare(
            profiles, quick=view.benchmark.mode.get() == "Quick: 1 pass",
        ))

    def export_benchmark() -> None:
        if benchmark.report is None:
            return
        filename = filedialog.asksaveasfilename(
            title="Export benchmark report", defaultextension=".json",
            filetypes=(("JSON report", "*.json"), ("CSV details", "*.csv")), parent=root,
        )
        if filename:
            benchmark_action(lambda: export_report(Path(filename), benchmark.report))

    for key, action in {
        "start": start_benchmark, "new": lambda: benchmark_action(benchmark.new_corpus),
        "wizard": read_benchmark_automatically, "pause_wizard": benchmark.pause_wizard,
        "open": open_benchmark, "delete": delete_benchmark,
        "previous": lambda: benchmark_action(lambda: benchmark.select_prompt(benchmark.index - 1)),
        "next": lambda: benchmark_action(lambda: benchmark.select_prompt(benchmark.index + 1)),
        "record": lambda: benchmark_action(benchmark.record),
        "stop": lambda: benchmark_action(benchmark.stop),
        "play": lambda: benchmark_action(benchmark.playback),
        "accept": lambda: benchmark_action(lambda: benchmark.accept(view.benchmark.reference.get())),
        "prepare": prepare_benchmark, "compare": compare_benchmark, "cancel": benchmark.cancel,
        "refresh": lambda: benchmark_action(view.benchmark.refresh), "export": export_benchmark,
    }.items():
        for button in view.benchmark.action_buttons[key]:
            button.configure(command=action)

    def save() -> None:
        nonlocal original, persisted
        if controller.quitting:
            return
        if controller.preparing or benchmark.active or automatic_training.active or (calibration is not None and calibration.training is not None):
            messagebox.showerror(
                "Model preparation in progress",
                "Wait for model preparation or leave Benchmark before changing settings.", parent=root,
            )
            return
        try:
            values: dict[str, dict[str, Any]] = {}
            for section, key in view.controls:
                value = view.get_value(section, key)
                old_value = getattr(getattr(persisted, section), key)
                if section == "audio" and key == "device":
                    value = str(value).strip()
                    if value.lstrip("-").isdigit():
                        value = int(value)
                elif isinstance(old_value, tuple):
                    value = [item.strip() for item in value.splitlines() if item.strip()]
                elif isinstance(old_value, bool):
                    value = bool(value)
                elif isinstance(old_value, int):
                    value = int(value)
                elif isinstance(old_value, float):
                    value = float(value)
                values.setdefault(section, {})[key] = value
            text, updated = build_settings_text(original, values, phrases.get("1.0", "end-1c"))
            if updated.transcription.rumble_adapter:
                create_model_manager(updated.transcription).has_preparation_marker()
            save_settings(path, original, text)
        except (ConfigError, HotkeyError, SequenceParseError, ValueError, tk.TclError, TrainingError, TranscriptionError, BenchmarkError) as exc:
            view.save_failed()
            messagebox.showerror("Settings not saved", str(exc), parent=root)
            return
        original = text
        persisted = updated
        view.mark_saved()
        restart_saved_runtime()

    def activate_trained(adapter_id: str) -> None:
        if view.dirty:
            raise ConfigError("Resolve unsaved settings before activating a trained Rumble version.")
        if persisted.transcription.model != "rumble":
            raise ConfigError("Select and save Rumble before activating its trained version.")
        view.set_value("transcription", "rumble_adapter", adapter_id)
        save()

    def activate_automatically(adapter_id: str) -> None:
        nonlocal original, persisted
        if view.dirty or persisted.transcription != automatic_training.report.profile:
            raise ConfigError("Saved speech settings changed during automatic fine-tuning.")
        text, updated = build_settings_text(
            original, {"transcription": {"rumble_adapter": adapter_id}}, phrases.get("1.0", "end-1c"),
        )
        if not create_model_manager(updated.transcription).has_preparation_marker():
            raise ConfigError("The trained model is not locally prepared; no settings were changed.")
        save_settings(path, original, text)
        original, persisted = text, updated
        view.set_value("transcription", "rumble_adapter", adapter_id)
        view.mark_saved()
        controller.restart(effective_config(updated))
        correction_monitor.request(updated.transcription)

    def prepare_model() -> None:
        if controller.preparing or benchmark.active:
            return
        if messagebox.askokcancel(
            "Prepare saved model",
            f"Prepare {persisted.transcription.model!r} "
            f"({persisted.transcription.device} / {persisted.transcription.compute_type})?\n\n"
            "This stops voice input and downloads/verifies the model from your last saved "
            "settings. Unsaved edits are not used. Continue?", parent=root,
        ):
            controller.restart(effective_config(persisted), prepare=True)
            if not view.dirty:
                view.feedback.set("Saved. Preparing model before restarting voice input...")

    gpu_thread = None
    gpu_cancel = threading.Event()
    gpu_events: queue.Queue[tuple[str, str]] = queue.Queue()

    def download_gpu() -> None:
        nonlocal gpu_thread
        if gpu_thread is not None and gpu_thread.is_alive():
            gpu_cancel.set()
            view.gpu_status.set("Cancelling GPU setup after current network/extraction operation...")
            return
        if controller.preparing or benchmark.active or controller.quitting:
            return
        if not messagebox.askokcancel(
            "Download optional NVIDIA GPU support",
            "Download approximately 3.5 GiB from official PyTorch/PyPI servers?\n\n"
            "Requires Windows x64 Python 3.12, at least 12 GiB free disk space, "
            "and a compatible NVIDIA GPU/driver. Files are SHA-256 verified and "
            "stored under LocalAppData, not in the portable folder. No model weights "
            "are downloaded. Older GPUs may not be supported.\n\n"
            "Whisper and Rumble can use supported GPUs; Moonshine stays CPU-only. "
            "After setup, select auto / auto, Save changes and Prepare saved model. "
            "Saved CPU choices are not overwritten. Continue?", parent=root,
        ):
            return
        gpu_cancel.clear()

        def work() -> None:
            from dosbox_voice.gpu_runtime import GpuError, install

            try:
                install(lambda text: gpu_events.put(("progress", text)), cancelled=gpu_cancel.is_set)
            except (GpuError, OSError) as exc:
                gpu_events.put(("error", str(exc)))
            else:
                gpu_events.put(("done", "GPU libraries installed. Select auto / auto, Save changes, then Prepare saved model."))

        gpu_thread = threading.Thread(target=work, name="gpu-setup", daemon=True)
        gpu_thread.start()
        view.gpu_button.configure(text="Cancel GPU download")

    def restart_saved_runtime() -> None:
        if benchmark.active:
            messagebox.showerror("Benchmark active", "Leave Benchmark before restarting voice input.", parent=root)
            return
        try:
            prepared = create_model_manager(persisted.transcription).has_preparation_marker()
        except (TrainingError, TranscriptionError, BenchmarkError) as exc:
            controller.reject_model(effective_config(persisted), str(exc))
            view.select("transcription")
            return
        if prepared:
            controller.restart(effective_config(persisted))
            correction_monitor.request(persisted.transcription, force=True)
            if not view.dirty:
                view.feedback.set("Saved. Restarting voice input...")
        else:
            controller.wait_for_preparation(effective_config(persisted))
            if not view.dirty:
                view.feedback.set("Saved. Voice input stopped. Prepare saved model to continue.")
            view.select("transcription")
            prepare_model()

    def quit_app() -> None:
        gpu_cancel.set()
        correction_monitor.close()
        automatic_training.close()
        if calibration is not None:
            calibration.cancel()
        benchmark.leave()
        controller.quit()
        show_settings()
        status.set("Stopping - waiting for current model work/input to finish...")

    view.save_button.configure(command=save)
    view.reload_button.configure(command=reload_settings)
    view.prepare_button.configure(command=prepare_model)
    view.gpu_button.configure(command=download_gpu)
    view.pause_button.configure(command=controller.toggle_pause)
    root.bind("<Control-s>", lambda event: save())
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    miss_confirmation = None
    pending_misses: list[str] = []

    def finish_miss_confirmation() -> None:
        nonlocal miss_confirmation
        miss_confirmation = None
        controller.review_pause_event.clear()
        if controller.current_app is not None:
            controller.current_app.resume_after_review()

    def confirm_flagged_miss() -> None:
        nonlocal miss_confirmation
        from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore
        from dosbox_voice.review_ui import MissConfirmationWindow

        while not controller.flagged_keys.empty():
            key = controller.flagged_keys.get_nowait()
            if key not in pending_misses and (miss_confirmation is None or key != miss_confirmation.key):
                pending_misses.append(key)
        if (
            miss_confirmation is not None or not pending_misses or controller.status != "Ready"
            or controller.pause_event.is_set() or controller.send_pending
            or controller.test_state in ("recording", "transcribing", "countdown", "sending")
            or benchmark.active or calibration is not None and calibration.active
        ):
            return
        if controller.current_app is not None and not controller.current_app.pause_for_review():
            return
        controller.review_pause_event.set()
        key = pending_misses.pop(0)
        try:
            store = FailureRecordingStore()
            if not store.load(key).needs_review:
                finish_miss_confirmation()
                return
            miss_confirmation = MissConfirmationWindow(
                root, store, key, finish_miss_confirmation,
                spoken_punctuation=controller.config.injection.spoken_punctuation,
                on_saved=correction_saved,
            )
        except (FailureRecordingError, tk.TclError) as exc:
            finish_miss_confirmation()
            logging.getLogger(__name__).exception("Could not open miss confirmation")
            messagebox.showerror("Miss confirmation", f"Could not open confirmation: {exc}\nReview saved failures later.", parent=root)

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((20, 6, 44, 40), radius=12, fill="#3478c4")
    draw.arc((12, 20, 52, 50), 0, 180, fill="#3478c4", width=5)
    draw.line((32, 49, 32, 57), fill="#3478c4", width=5)
    draw.line((22, 58, 42, 58), fill="#3478c4", width=5)

    def enqueue(command: str) -> Callable[..., None]:
        return lambda *args: commands.put(command)

    icon = pystray.Icon(
        "dosbox-voice", image, "DOSBox Voice - Starting",
        pystray.Menu(
            pystray.MenuItem("Settings...", enqueue("settings"), default=True),
            pystray.MenuItem(
                lambda item: "Resume" if controller.pause_event.is_set() else "Pause",
                enqueue("pause"),
            ),
            pystray.MenuItem("Restart voice input", enqueue("restart")),
            pystray.MenuItem(
                "Keep voice input loaded", enqueue("keep-loaded"),
                checked=lambda item: controller.keep_loaded,
            ),
            pystray.MenuItem("Quit", enqueue("quit")),
        ),
    )
    last_status: tuple[str, bool, bool] | None = None
    tray_ready = threading.Event()
    tray_errors: queue.Queue[str] = queue.Queue()
    tray_failure: str | None = None
    callback_failure: str | None = None
    startup_pending = True

    def callback_failed(exception_type: Any, exception: Exception, tb: Any) -> None:
        nonlocal callback_failure
        callback_failure = f"Settings UI failed: {exception}"
        traceback.print_exception(exception_type, exception, tb, file=sys.stderr)
        controller.quit()
        try:
            show_settings()
            messagebox.showerror("DOSBox Voice", callback_failure, parent=root)
        finally:
            root.quit()

    root.report_callback_exception = callback_failed

    def setup_icon(tray_icon: Any) -> None:
        try:
            tray_icon.visible = True
            tray_ready.set()
        except Exception as exc:
            tray_errors.put(f"Could not show the system tray icon: {exc}")

    def tick() -> None:
        nonlocal last_status, tray_failure, startup_pending
        try:
            tray_failure = tray_errors.get_nowait()
        except queue.Empty:
            pass
        else:
            show_settings()
            messagebox.showerror("DOSBox Voice", tray_failure, parent=root)
            quit_app()
        if startup_pending and tray_ready.is_set() and not controller.quitting:
            startup_pending = False
            restart_saved_runtime()
        while True:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                break
            if controller.quitting:
                continue
            if command == "settings":
                show_settings()
            elif command == "pause" and not controller.benchmark_active:
                controller.toggle_pause()
            elif command == "restart" and not controller.preparing and not controller.benchmark_active:
                restart_saved_runtime()
            elif command == "keep-loaded":
                controller.keep_loaded = not controller.keep_loaded
                icon.update_menu()
            elif command == "quit":
                quit_app()
        messages = controller.poll() if tray_ready.is_set() else []
        if not controller.quitting and not benchmark.active and not (calibration is not None and calibration.active):
            try:
                report = correction_monitor.poll(controller.config.transcription)
                if report is not None:
                    if controller.config.learning.automatic_fine_tuning:
                        automatic_training.offer(report)
                    else:
                        message = (
                            f"FINE-TUNING READY: {report.stats['training']} training and "
                            f"{report.stats['development']} development clips from confirmed recordings. "
                            "Open Speech model > Test > Review misses > Fine-tune from my corrections. "
                            "Manual training and activation require your approval."
                        )
                        logging.getLogger(__name__).info(message)
                        messages.append(message)
            except (FailureRecordingError, OSError, ValueError, RuntimeError) as exc:
                logging.getLogger(__name__).exception("Could not check correction training readiness")
                messages.append(f"ERROR: Could not check correction training readiness: {exc}")
        if not controller.quitting:
            was_automatic_training = automatic_training.active
            messages.extend(automatic_training.poll(
                controller.config.transcription,
                enabled=controller.config.learning.automatic_fine_tuning,
                idle=(
                    tray_ready.is_set() and not startup_pending and not controller._game_running
                    and controller._probe_error is None and not controller.preparing
                    and not benchmark.active and not (calibration is not None and calibration.active)
                    and not controller.review_pause_event.is_set() and not controller.preview_mode.is_set()
                    and not controller.keep_loaded and not controller.pause_event.is_set()
                    and root.state() == "withdrawn" and not view.dirty
                ),
                activate=activate_automatically,
            ))
            if was_automatic_training and not automatic_training.active:
                controller.set_test_mode(root.state() in ("normal", "zoomed") and view.testing)
        was_benchmark_active = benchmark.active
        messages.extend(benchmark.poll())
        if was_benchmark_active and not benchmark.active and not controller.quitting:
            controller.set_test_mode(
                root.state() in ("normal", "zoomed") and view.testing,
            )
        if messages:
            log.configure(state="normal")
            log.insert("end", "\n".join(messages) + "\n")
            lines = int(log.index("end-1c").split(".")[0])
            if lines > 1000:
                log.delete("1.0", f"{lines - 1000}.0")
            log.see("end")
            log.configure(state="disabled")
            for message in messages:
                if message.startswith((
                    "MISS FLAGGED:", "FINE-TUNING READY:", "VOICE LEARNING: Automatically fine-tuning",
                    "VOICE LEARNING: Improved", "VOICE LEARNING: Current",
                )):
                    try:
                        icon.notify(_notification_text(message), "DOSBox Voice")
                    except (OSError, NotImplementedError) as exc:
                        logging.getLogger(__name__).exception("Could not show recording notification")
                        messagebox.showerror("Recording notification failed", str(exc), parent=root)
                if message.startswith("ERROR:"):
                    show_settings()
                    view.select(
                        "benchmark" if benchmark.active else
                        "test" if controller.preview_mode.is_set() else "activity",
                    )
                    messagebox.showerror("DOSBox Voice", message, parent=root)
        current_status = controller.status
        if not tray_ready.is_set():
            current_status = "Starting tray"
        if controller.quitting:
            current_status = "Stopping - waiting for current model work/input to finish..."
        if force_dry_run:
            current_status += " (--dry-run override active)"
        previewing = controller.preview_mode.is_set() or controller.benchmark_active or view.testing
        buffering_ms = controller.config.audio.pre_record_ms if getattr(controller.current_app, "buffering", False) else 0
        status_key = (current_status, controller.pause_event.is_set(), previewing, buffering_ms)
        if status_key != last_status:
            view.update_runtime(
                controller.status if not controller.quitting else "Stopping",
                paused=controller.pause_event.is_set(),
                dry_run=controller.config.injection.dry_run, forced=force_dry_run,
                testing=previewing,
                buffering_ms=buffering_ms,
            )
            if controller.quitting:
                status.set(current_status)
            icon.title = f"DOSBox Voice - {current_status}" + (f" - Microphone buffer on ({buffering_ms} ms)" if buffering_ms else "")
            if tray_ready.is_set():
                icon.update_menu()
            last_status = status_key
            if not view.dirty:
                if controller.status in ("Ready", "Paused"):
                    view.feedback.set("All changes saved")
                elif controller.status == "Error":
                    view.feedback.set("Settings saved. Voice input failed. Review the error in Activity.")
                elif controller.status == "Model preparation required":
                    view.feedback.set("Saved. Voice input stopped. Prepare saved model to continue.")
        if calibration is not None:
            calibration.poll()
            calibration_view.update()
        if review_view is not None and review_view.window.winfo_viewable():
            from dosbox_voice.review_ui import review_action

            review_action(review_view.window, review_view.update)
        calibrating = calibration is not None and calibration.active
        busy = controller.preparing or controller.quitting or benchmark.active or calibrating or controller.review_pause_event.is_set()
        view.save_button.state(["disabled"] if busy else ["!disabled"])
        view.prepare_button.state(["disabled"] if busy else ["!disabled"])
        while not gpu_events.empty():
            kind, text = gpu_events.get_nowait()
            view.gpu_status.set(text)
            controller.events.put(("log", text))
            if kind in ("done", "error"):
                view.gpu_button.configure(text="Download GPU support...")
            if kind == "error" and not controller.quitting:
                messagebox.showerror("GPU setup failed", text, parent=root)
        view.gpu_button.state(["disabled"] if busy and not (
            gpu_thread is not None and gpu_thread.is_alive()
        ) else ["!disabled"])
        view.reload_button.state(["disabled"] if busy else ["!disabled"])
        view.pause_button.state(["disabled"] if controller.quitting or controller.benchmark_active or calibrating else ["!disabled"])
        view.benchmark.update(
            benchmark, startup_ready=tray_ready.is_set() and not startup_pending
            and not controller.preparing and not controller.quitting and not calibrating,
        )
        view.update_test(
            controller.config, state=controller.test_state, message=controller.test_message,
            preview=controller.latest_preview,
            ready=controller.status == "Ready" and not controller.pause_event.is_set() and not calibrating,
            pending_send=controller.send_pending,
        )
        for button in (view.review_button,):
            button.state(["disabled"] if calibrating or controller.quitting or benchmark.active else ["!disabled"])
        confirm_flagged_miss()
        if controller.quitting and controller.worker is None and not benchmark.active and not (
            gpu_thread is not None and gpu_thread.is_alive()
        ):
            if miss_confirmation is not None:
                miss_confirmation.close()
            root.quit()
            return
        root.after(100, tick)

    try:
        if not reload_settings():
            raise TrayError("Could not load settings; voice input was not started.")
        correction_monitor.request(controller.config.transcription)
        icon.run_detached(setup=setup_icon)
        root.after(100, tick)
        root.mainloop()
        if callback_failure is not None:
            raise TrayError(callback_failure)
        if tray_failure is not None:
            raise TrayError(tray_failure)
    except KeyboardInterrupt:
        pass
    except (tk.TclError, OSError, RuntimeError) as exc:
        raise TrayError(f"Tray UI failed: {exc}") from exc
    finally:
        correction_monitor.close()
        automatic_training.close()
        controller.quit()
        if controller.worker is not None:
            controller.worker.join()
        icon.stop()
        root.destroy()
