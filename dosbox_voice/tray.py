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

from dosbox_voice.app import PreviewCommand, PreviewError, PreviewEvent, SpeechPreview, VoiceApp
from dosbox_voice.configuration import AppConfig, ConfigError, parse_config_text
from dosbox_voice.hotkey import HotkeyError
from dosbox_voice.mapping import SequenceParseError
from dosbox_voice.settings import build_settings_text, save_settings
from dosbox_voice.transcription import WhisperModelManager, prepare_configured_model


class TrayError(RuntimeError):
    """Raised when the desktop UI cannot start."""


class RuntimeController:
    """Owns one runtime worker; all control methods run on the UI thread."""

    def __init__(
        self,
        config: AppConfig,
        *,
        app_factory: Callable[..., Any] = VoiceApp,
        prepare: Callable[..., Any] = prepare_configured_model,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.config = config
        self.status = "Stopped"
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.preview_mode = threading.Event()
        self.preview_commands: queue.Queue[PreviewCommand] = queue.Queue()
        self.preview_events: queue.Queue[PreviewEvent] = queue.Queue()
        self.latest_preview: SpeechPreview | None = None
        self.test_state = "idle"
        self.test_message = "Record a test using the buttons or your push-to-talk hotkey."
        self._pending_send: tuple[float, SpeechPreview, threading.Event] | None = None
        self._send_token: threading.Event | None = None
        self._clock = clock
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._app_factory = app_factory
        self._prepare = prepare
        self._pending: str | None = None
        self._operation: str | None = None
        self._failed = False
        self._preparation_required = False
        self.quitting = False

    @property
    def preparing(self) -> bool:
        return self._pending == "prepare" or self._operation == "prepare"

    def restart(self, config: AppConfig, *, prepare: bool = False) -> None:
        self.config = config
        self._preparation_required = False
        self._pending = "prepare" if prepare else "run"
        self.stop_event.set()
        self._clear_preview()
        self.status = "Stopping" if self.worker is not None else "Stopped"

    def wait_for_preparation(self, config: AppConfig) -> None:
        self.config = config
        self._pending = None
        self._preparation_required = True
        self.stop_event.set()
        self._clear_preview()
        self.status = "Stopping" if self.worker is not None else "Model preparation required"

    def toggle_pause(self) -> None:
        self.cancel_send()
        if self.pause_event.is_set():
            self.pause_event.clear()
        else:
            self.pause_event.set()
        if self.status in ("Ready", "Paused"):
            self.status = "Paused" if self.pause_event.is_set() else "Ready"

    def quit(self) -> None:
        self.quitting = True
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
        if self.worker is None and self._pending is not None and not self.quitting:
            self._start(self._pending)
        self._poll_preview()
        return messages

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
        self.cancel_send()
        self._pending_send = None
        self.latest_preview = None
        self.test_state = "idle"
        self.test_message = "Record a new test. Only saved settings are used."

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
            raise PreviewError("Open Test and wait for the voice runtime to be ready and unpaused.")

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
            self.test_state, self.test_message = event.state, event.message
            if event.state in ("idle", "recording"):
                self.latest_preview = None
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
                    self._app_factory(
                        config, output=output,
                        stop_event=self.stop_event, pause_event=self.pause_event,
                        on_ready=lambda: self.events.put(("ready", "")),
                        preview_mode=self.preview_mode,
                        preview_commands=self.preview_commands,
                        on_preview=self.preview_events.put,
                    ).run()
            except Exception as exc:
                # A worker exception must reach the desktop, not disappear in a thread.
                output(traceback.format_exc())
                self.events.put(("error", f"ERROR: {exc}"))

        self.worker = threading.Thread(target=work, name="dosbox-voice-runtime")
        self.worker.start()


def run_tray(config: AppConfig, path: Path, *, force_dry_run: bool = False) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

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
    controller = RuntimeController(config)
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
        controller.set_test_mode(view.notebook.select() == str(view.pages["test"]))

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
        controller.set_test_mode(view.notebook.select() == str(view.pages["test"]))

    def window_hidden(event: Any) -> None:
        if event.widget is root:
            controller.set_test_mode(False)

    view.notebook.bind("<<NotebookTabChanged>>", test_selection, add="+")
    root.bind("<Unmap>", window_hidden, add="+")
    view.record_test_button.configure(command=lambda: test_action(controller.record_test))
    view.stop_test_button.configure(command=lambda: test_action(controller.stop_test))
    view.send_test_button.configure(command=send_test)
    view.cancel_send_button.configure(command=controller.cancel_send)

    def save() -> None:
        nonlocal original, persisted
        if controller.quitting:
            return
        if controller.preparing:
            messagebox.showerror(
                "Model preparation in progress",
                "Wait for model preparation to finish before changing settings.", parent=root,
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
            save_settings(path, original, text)
        except (ConfigError, HotkeyError, SequenceParseError, ValueError, tk.TclError) as exc:
            view.save_failed()
            messagebox.showerror("Settings not saved", str(exc), parent=root)
            return
        original = text
        persisted = updated
        view.mark_saved()
        restart_saved_runtime()

    def prepare_model() -> None:
        if controller.preparing:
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

    def restart_saved_runtime() -> None:
        if WhisperModelManager(persisted.transcription).has_preparation_marker():
            controller.restart(effective_config(persisted))
            if not view.dirty:
                view.feedback.set("Saved. Restarting voice input...")
        else:
            controller.wait_for_preparation(effective_config(persisted))
            if not view.dirty:
                view.feedback.set("Saved. Voice input stopped. Prepare saved model to continue.")
            view.select("transcription")
            prepare_model()

    def quit_app() -> None:
        controller.quit()
        show_settings()
        status.set("Stopping - waiting for current model work/input to finish...")

    view.save_button.configure(command=save)
    view.reload_button.configure(command=reload_settings)
    view.prepare_button.configure(command=prepare_model)
    view.pause_button.configure(command=controller.toggle_pause)
    root.bind("<Control-s>", lambda event: save())
    root.protocol("WM_DELETE_WINDOW", root.withdraw)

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
            elif command == "pause":
                controller.toggle_pause()
            elif command == "restart" and not controller.preparing:
                restart_saved_runtime()
            elif command == "quit":
                quit_app()
        messages = controller.poll() if tray_ready.is_set() else []
        if messages:
            log.configure(state="normal")
            log.insert("end", "\n".join(messages) + "\n")
            lines = int(log.index("end-1c").split(".")[0])
            if lines > 1000:
                log.delete("1.0", f"{lines - 1000}.0")
            log.see("end")
            log.configure(state="disabled")
            for message in messages:
                if message.startswith("ERROR:"):
                    show_settings()
                    view.select("test" if controller.preview_mode.is_set() else "activity")
                    messagebox.showerror("DOSBox Voice", message, parent=root)
        current_status = controller.status
        if not tray_ready.is_set():
            current_status = "Starting tray"
        if controller.quitting:
            current_status = "Stopping - waiting for current model work/input to finish..."
        if force_dry_run:
            current_status += " (--dry-run override active)"
        status_key = (current_status, controller.pause_event.is_set(), controller.preview_mode.is_set())
        if status_key != last_status:
            view.update_runtime(
                controller.status if not controller.quitting else "Stopping",
                paused=controller.pause_event.is_set(),
                dry_run=controller.config.injection.dry_run, forced=force_dry_run,
                testing=controller.preview_mode.is_set(),
            )
            if controller.quitting:
                status.set(current_status)
            icon.title = f"DOSBox Voice - {current_status}"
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
        busy = controller.preparing or controller.quitting
        view.save_button.state(["disabled"] if busy else ["!disabled"])
        view.prepare_button.state(["disabled"] if busy else ["!disabled"])
        view.pause_button.state(["disabled"] if controller.quitting else ["!disabled"])
        view.update_test(
            controller.config, state=controller.test_state, message=controller.test_message,
            preview=controller.latest_preview,
            ready=controller.status == "Ready" and not controller.pause_event.is_set(),
            pending_send=controller.send_pending,
        )
        if controller.quitting and controller.worker is None:
            root.quit()
            return
        root.after(100, tick)

    try:
        if not reload_settings():
            raise TrayError("Could not load settings; voice input was not started.")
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
        controller.quit()
        if controller.worker is not None:
            controller.worker.join()
        icon.stop()
        root.destroy()
