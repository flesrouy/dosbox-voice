from __future__ import annotations

import logging
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable

from dosbox_voice.app import PreviewError
from dosbox_voice.guided_ui import SummaryCard, layout_actions, set_grid_visible
from dosbox_voice.calibration import GAME_PROMPTS, CalibrationController, command_words
from dosbox_voice.calibration_analysis import alignment, spelling_note
from dosbox_voice.rumble_training import TrainingError
from dosbox_voice.mapping import SequenceParseError, apply_spoken_punctuation, restore_spoken_punctuation
from dosbox_voice.failure_recordings import (
    FailureRecordingError, FailureRecordingStore, recording_diagnostics, word_error_label,
)


def review_action(parent: tk.Misc, action: Callable[[], Any]) -> Any:
    try:
        return action()
    except (FailureRecordingError, PreviewError, TrainingError, SequenceParseError) as exc:
        logging.getLogger(__name__).exception("Recording review failed")
        messagebox.showerror("Recording review", str(exc), parent=parent)
        return None


def play_recording(recording: Any) -> None:
    try:
        import sounddevice as sd

        sd.play(recording.clip.samples, recording.clip.sample_rate)
    except Exception as exc:
        raise FailureRecordingError(f"Could not play recording: {exc}") from exc


def stop_recording_playback() -> None:
    try:
        import sounddevice as sd

        sd.stop()
    except Exception as exc:
        raise FailureRecordingError(f"Could not stop recording playback: {exc}") from exc


def wrap_review_labels(window: tk.Misc) -> None:
    def wrap_labels(event: tk.Event) -> None:
        if event.widget is not window:
            return
        pending = list(window.winfo_children())
        while pending:
            widget = pending.pop()
            if isinstance(widget, SummaryCard):
                continue
            pending.extend(widget.winfo_children())
            if isinstance(widget, ttk.Label):
                width = max(200, event.width - 48)
                if int(widget.cget("wraplength") or 0) != width:
                    widget.configure(wraplength=width)

    window.bind("<Configure>", wrap_labels, add="+")


def review_window(root: tk.Tk, title: str) -> tk.Toplevel:
    from dosbox_voice.settings_ui import desktop_work_area

    window = tk.Toplevel(root)
    window.withdraw()
    window.title(title)
    window.transient(root)
    _, _, width, height = desktop_work_area(root)
    window.geometry(f"{min(920, width - 48)}x{min(640, height - 96)}")
    window.minsize(min(720, width - 48), min(520, height - 96))
    window.columnconfigure(0, weight=1)

    wrap_review_labels(window)
    return window


def _activate_windows_dialog(window: tk.Toplevel) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = ()
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
    user32.AttachThreadInput.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.argtypes = ()
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    hwnd = int(window.wm_frame(), 16)
    if user32.SetForegroundWindow(hwnd):
        return

    current_thread = kernel32.GetCurrentThreadId()
    foreground_thread = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
    if not foreground_thread or foreground_thread == current_thread:
        raise tk.TclError("Windows did not bring the correction dialog to the foreground.")
    # Share the foreground input queue only during activation; never send keys.
    if not user32.AttachThreadInput(current_thread, foreground_thread, True):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        activated = user32.SetForegroundWindow(hwnd)
    finally:
        if not user32.AttachThreadInput(current_thread, foreground_thread, False):
            raise ctypes.WinError(ctypes.get_last_error())
    if not activated:
        raise tk.TclError("Windows did not bring the correction dialog to the foreground.")


class CorrectionReference:
    def __init__(self, source: str, *, spoken_punctuation: bool) -> None:
        self.source = source
        self.show_words = not spoken_punctuation

    def display(self) -> str:
        return self.source if self.show_words else apply_spoken_punctuation(self.source)

    def read(self, edited: str) -> str:
        return edited if self.show_words else restore_spoken_punctuation(self.source, edited)

    def change_mode(self, edited: str, show_words: bool) -> str:
        self.source = self.read(edited)
        self.show_words = show_words
        return self.display()


class MissConfirmationWindow:
    def __init__(
        self, root: tk.Tk, store: FailureRecordingStore, key: str, on_close: Callable[[], None],
        *, spoken_punctuation: bool = False, on_saved: Callable[[], None] = lambda: None,
    ) -> None:
        from dosbox_voice.guided_ui import configure_guided_styles
        configure_guided_styles(root)
        self.store, self.key, self.on_close = store, key, on_close
        self.on_saved = on_saved
        self.recording = store.load(key)
        self.presentation = CorrectionReference(self.recording.transcript, spoken_punctuation=spoken_punctuation)
        self.show_words = tk.BooleanVar(value=self.presentation.show_words)
        self.playing = False
        self.closed = False
        self.window = tk.Toplevel(root)
        self.window.title("Confirm speech miss")
        if root.state() in ("normal", "zoomed"):
            self.window.transient(root)
        self.window.columnconfigure(0, weight=1)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(self.window, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="What did you actually say?", font=("Segoe UI", 13)).grid(row=0, column=0, sticky="w")
        guidance = (
            "Correct the words below. Spoken punctuation is shown as symbols; "
            "use Show spoken words to edit commands. Audio is saved; voice input is paused."
            if spoken_punctuation else
            "Correct the raw recognition below. Audio is saved; voice input is paused."
        )
        ttk.Label(body, text=guidance,
                  wraplength=480).grid(row=1, column=0, sticky="w", pady=(6, 10))
        self.reference = tk.Text(body, width=48, height=4, wrap="word", font=("Segoe UI", 11), undo=True)
        self.reference.insert("1.0", self.presentation.display())
        self.reference.grid(row=2, column=0, sticky="ew")
        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        ttk.Button(buttons, text="Listen", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, self.listen)).grid(row=0, column=0)
        ttk.Button(buttons, text="Save correction", style="Guide.Primary.TButton", command=lambda: review_action(self.window, self.save)).grid(row=0, column=1, padx=8)
        ttk.Button(buttons, text="Review later", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, self.close)).grid(row=0, column=2)
        ttk.Label(body, text="Saving keeps your voice and confirmed words. For Rumble, the app offers local fine-tuning "
                  "when usable data supports it; saving alone does not change model weights.",
                  wraplength=480).grid(row=4, column=0, sticky="w", pady=(10, 0))
        if spoken_punctuation:
            ttk.Checkbutton(body, text="Show spoken words", variable=self.show_words,
                            command=self.toggle_spoken_words).grid(row=5, column=0, sticky="w", pady=(6, 0))
        self.window.bind("<Escape>", lambda event: review_action(self.window, self.close))
        self.reference.bind("<Control-Return>", self.save_shortcut)
        self.window.update_idletasks()
        self.window.grab_set()
        self._activation_id: str | None = self.window.after_idle(self._activate)

    def _activate(self) -> None:
        self._activation_id = None
        if self.closed:
            return
        try:
            self.window.lift()
            if sys.platform == "win32":
                _activate_windows_dialog(self.window)
            self.reference.focus_force()
        except (tk.TclError, OSError) as exc:
            logging.getLogger(__name__).exception("Could not activate miss confirmation")
            messagebox.showerror(
                "Miss confirmation", f"Could not bring the correction dialog to the foreground: {exc}",
                parent=self.window,
            )

    def listen(self) -> None:
        play_recording(self.recording)
        self.playing = True

    def save(self) -> None:
        reference = self.presentation.read(self.reference.get("1.0", "end-1c"))
        self.store.save(self.store.load(self.key), reference)
        self.on_saved()
        self.close()

    def toggle_spoken_words(self) -> None:
        text = review_action(self.window, lambda: self.presentation.change_mode(
            self.reference.get("1.0", "end-1c"), self.show_words.get(),
        ))
        if text is None:
            self.show_words.set(self.presentation.show_words)
            return
        self.reference.delete("1.0", "end")
        self.reference.insert("1.0", text)
        self.reference.edit_reset()

    def save_shortcut(self, event: tk.Event) -> str:
        review_action(self.window, self.save)
        return "break"

    def close(self) -> None:
        if self.closed:
            return
        if self.playing:
            review_action(self.window, stop_recording_playback)
        self.closed = True
        if self._activation_id is not None:
            self.window.after_cancel(self._activation_id)
            self._activation_id = None
        self.window.destroy()
        self.on_close()


class FailureReviewWindow:
    def __init__(
        self, root: tk.Tk, runtime: Any, store: FailureRecordingStore, *,
        on_saved: Callable[[], None] = lambda: None,
        on_train: Callable[[], None] | None = None,
    ) -> None:
        self.runtime, self.store = runtime, store
        self.on_saved, self.on_train = on_saved, on_train
        self.spoken_punctuation = runtime.config.injection.spoken_punctuation
        self.presentation = CorrectionReference("", spoken_punctuation=self.spoken_punctuation)
        self.show_words = tk.BooleanVar(value=self.presentation.show_words)
        self.window = review_window(root, "Review speech failures")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.rowconfigure(1, weight=1, minsize=100)
        self.current: Any = None
        self._last: Any = None
        self._seen: set[int] = set()
        self._selected = ""
        self.status = tk.StringVar(value="Audio is kept in memory until you explicitly save an example.")
        ttk.Label(self.window, textvariable=self.status, wraplength=850, padding=(12, 4)).grid(row=0, column=0, sticky="ew")
        table_frame = ttk.Frame(self.window)
        table_frame.grid(row=1, column=0, sticky="nsew", padx=12)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(
            table_frame, columns=("example", "before", "after"), show="headings", height=4,
        )
        for key, label, width in (("example", "Expected words", 540), ("before", "Original WER", 110), ("after", "Latest raw WER", 130)):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=80, stretch=key == "example")
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table_frame, command=self.table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind("<<TreeviewSelect>>", self.select)
        form = ttk.Frame(self.window, padding=(12, 4))
        form.grid(row=2, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        ttk.Label(form, text="What you actually said").grid(row=0, column=0, sticky="w")
        self.reference = tk.StringVar()
        ttk.Entry(form, textvariable=self.reference).grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.spoken_words_control = ttk.Checkbutton(
            form, text="Show spoken words (use this to edit punctuation commands)",
            variable=self.show_words, command=self.toggle_spoken_words,
        )
        self.spoken_words_control.grid(row=2, column=0, sticky="w", pady=(0, 6))
        if not self.spoken_punctuation:
            self.spoken_words_control.grid_remove()
        self.diagnostics = tk.StringVar()
        self.details = tk.Text(self.window, height=3, wrap="word", state="disabled", font=("Segoe UI", 10))
        self.details.grid(row=3, column=0, sticky="ew", padx=12)
        toolbar = ttk.Frame(self.window, padding=(12, 4))
        toolbar.grid(row=4, column=0, sticky="ew")
        from dosbox_voice.action_toolbar import ActionToolbar

        self.toolbar = ActionToolbar(
            toolbar,
            ((("play", "Listen"), ("accept", "Save correction")),
             (("compare", "Replay selected"), ("wizard", "Replay saved set"), ("stop", "Cancel replay")),
             (("delete", "Delete example"),)),
            description="Listen, save or replay. No keys are sent.",
        )
        self.buttons = {}
        for key, icon, action in (
            ("listen", "play", self.listen), ("save", "accept", self.save),
            ("replay", "compare", self.replay), ("all", "wizard", self.replay_all),
            ("cancel", "stop", runtime.cancel_test), ("delete", "delete", self.delete),
        ):
            button = self.toolbar.buttons[icon]
            button.configure(command=lambda callback=action: review_action(self.window, callback))
            self.buttons[key] = button
        self.train_button = ttk.Button(
            self.window, text="Fine-tune from my corrections", style="Guide.Primary.TButton",
            command=lambda: review_action(self.window, self.train),
        )
        if on_train is not None:
            self.train_button.grid(row=6, column=0, sticky="w", padx=12, pady=(0, 8))
        if runtime.config.transcription.model != "rumble":
            self.train_button.state(["disabled"])
        ttk.Label(
            self.window, text="WER: lower is better; raw scores exclude text corrections. "
            "Saved audio and confirmed words feed automatic Rumble learning when enabled, "
            "after DOSBox and settings close.",
            wraplength=850, padding=(12, 4), font=("Segoe UI", 9),
        ).grid(row=5, column=0, sticky="ew")

    def open(self) -> None:
        enabled = self.runtime.config.injection.spoken_punctuation
        if enabled != self.spoken_punctuation:
            self.spoken_punctuation = enabled
            self.show_words.set(not enabled)
            if enabled:
                self.spoken_words_control.grid()
            else:
                self.spoken_words_control.grid_remove()
        self._last = self.runtime.last_recording
        if self._last is not None and self._last.key is not None:
            self._last = self.store.load(self._last.key) if self._last.key in self.store.keys() else None
        self.refresh()
        if self._last is not None:
            self.table.selection_set("last")
            self.select()
        elif self.table.get_children():
            self.table.selection_set(self.table.get_children()[0])
            self.select()
        self.window.deiconify()
        self.window.lift()

    def refresh(self) -> None:
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        if self._last is not None:
            self.table.insert("", "end", iid="last", values=(
                "Last flagged clip - enter what you said" if self._last.needs_review else "Last captured clip", "", "",
            ))
        for key in self.store.keys():
            data = self.store.metadata(key)
            latest = data["results"][-1] if data["results"] else None
            self.table.insert("", "end", iid=key, values=(
                "FLAGGED - enter what you said" if data.get("needs_review", False) else
                (apply_spoken_punctuation(data["reference"]) if self.spoken_punctuation else data["reference"])[:90],
                "Not reviewed" if data.get("needs_review", False) else word_error_label(data["reference"], data["transcript"], data["error"]),
                "Not reviewed" if data.get("needs_review", False) else word_error_label(data["reference"], latest["transcript"], latest["error"]) if latest else "",
            ))
        if selected and self.table.exists(selected[0]):
            self.table.selection_set(selected[0])

    def select(self, event: tk.Event | None = None) -> None:
        selected = self.table.selection()
        if not selected:
            return
        key = selected[0]
        recording = self._last if key == "last" else review_action(self.window, lambda: self.store.load(key))
        if recording is None:
            return
        self.current, self._selected = recording, key
        source = recording.reference or (recording.transcript if self.spoken_punctuation else "")
        self.presentation = CorrectionReference(source, spoken_punctuation=self.spoken_punctuation)
        self.presentation.show_words = self.show_words.get()
        self.reference.set(self.presentation.display())
        self.diagnostics.set(recording_diagnostics(recording.clip))
        self.show_details()

    def show_details(self) -> None:
        if self.current is None:
            return
        text = f"Original raw ({self.current.profile.model}): {self.current.transcript or '(No recognized words)'}\n"
        if self.current.needs_review:
            text += "Flagged miss: listen and enter what you said, then Save correction. Not used for scores or training yet.\n"
        if self.current.error:
            text += f"Original failure: {self.current.error}\n"
        if self.current.key is not None:
            data = self.store.metadata(self.current.key)
            if data["results"]:
                latest = data["results"][-1]
                text += f"Latest raw ({latest['profile']['model']}): {latest['transcript']}\n"
                text += f"Assisted output: {latest.get('assisted_transcript', latest['transcript'])}\n"
                text += f"Hints: {latest['profile'].get('context', '') or '(none)'}\n"
                if latest["error"]:
                    text += f"Replay failed: {latest['error']}\n"
        text += "\n" + self.diagnostics.get()
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    def train(self) -> None:
        if self.runtime.config.transcription.model != "rumble":
            raise PreviewError("Local voice fine-tuning is available for Rumble only.")
        if self.runtime.test_state in ("recording", "transcribing", "countdown", "sending"):
            raise PreviewError("Finish the current recording or replay before preparing fine-tuning.")
        if self.on_train is None:
            raise PreviewError("Open recording review through the app to prepare fine-tuning.")
        self.on_train()

    def save(self) -> None:
        if self.current is None:
            raise PreviewError("Choose a captured or saved recording first.")
        key = self.store.save(self.current, self.presentation.read(self.reference.get()))
        self.current = self.store.load(key)
        self.refresh()
        self.table.selection_set(key)
        self.select()
        self.on_saved()
        self.status.set(
            "Voice and correction saved for local fine-tuning. Training readiness is checked in the background; no weights changed."
            if self.runtime.config.transcription.model == "rumble" else
            "Voice and correction saved locally. Local weight training is available for Rumble only; no weights changed."
        )

    def toggle_spoken_words(self) -> None:
        text = review_action(self.window, lambda: self.presentation.change_mode(
            self.reference.get(), self.show_words.get(),
        ))
        if text is None:
            self.show_words.set(self.presentation.show_words)
            return
        self.reference.set(text)

    def listen(self) -> None:
        if self.current is None:
            raise PreviewError("Choose a recording first.")
        if self.runtime.test_state in ("recording", "transcribing"):
            raise PreviewError("Finish recording/replay before listening.")
        play_recording(self.current)

    def replay(self) -> None:
        if self.current is None:
            raise PreviewError("Choose a recording first.")
        self._seen.clear()
        self.runtime.replay_recordings([(self._selected, self.current.clip)])

    def replay_all(self) -> None:
        recordings = []
        size = 0
        for key in self.store.keys():
            recording = self.store.load(key)
            size += recording.clip.samples.nbytes
            if size > 64 * 1024 * 1024:
                raise PreviewError("Saved set exceeds 64 MB; replay individual examples.")
            recordings.append((key, recording.clip))
        self._seen.clear()
        self.runtime.replay_recordings(recordings)

    def delete(self) -> None:
        if self.current is None or self.current.key is None:
            raise PreviewError("Choose a saved example to delete.")
        if messagebox.askokcancel("Delete example?", "Delete this recording, correction and replay history?", parent=self.window):
            self.store.delete(self.current.key)
            self.current = None
            self.refresh()

    def update(self) -> None:
        for key, (event, profile) in self.runtime.replay_results.items():
            if id(event) in self._seen:
                continue
            self._seen.add(id(event))
            preview = event.preview
            raw = (preview.raw_text if preview.raw_text is not None else preview.text) if preview else ""
            if key != "last":
                self.store.add_result(
                    key, raw, profile, preview.transcription_seconds if preview else 0,
                    event.message if event.state == "error" else "", preview.text if preview else "",
                )
            elif preview:
                self.status.set(f"Last clip raw replay: {raw}; assisted: {preview.text}. No keys sent.")
            self.refresh()
            self.show_details()
        busy = self.runtime.test_state in ("recording", "transcribing", "countdown", "sending")
        for key in ("listen", "save", "replay", "all", "delete"):
            self.buttons[key].state(["disabled"] if busy else ["!disabled"])
        self.train_button.state(
            ["disabled"] if busy or self.runtime.config.transcription.model != "rumble" else ["!disabled"],
        )

    def close(self) -> None:
        self.runtime.cancel_test()
        self.window.withdraw()


class CalibrationWindow:
    def __init__(
        self, root: tk.Tk, controller: CalibrationController, *, parent: ttk.Frame | None = None,
        activate: Callable[[str], None] | None = None, training_enabled: bool = True,
    ) -> None:
        self.controller = controller
        self.activate = activate
        self.training_enabled = training_enabled
        self.embedded = parent is not None
        self._playing = False
        from dosbox_voice.guided_ui import SummaryCard, configure_guided_styles

        configure_guided_styles(root)
        self.dialog = review_window(root, "Game-command calibration") if parent is None else None
        self.window = self.dialog if self.dialog is not None else parent
        assert self.window is not None
        if self.dialog is not None:
            self.dialog.protocol("WM_DELETE_WINDOW", self.close)
        else:
            self.window.columnconfigure(0, weight=1)
            wrap_review_labels(self.window)
        self.window.rowconfigure(4, weight=1, minsize=60)
        self.window.bind("<Configure>", lambda event: self.sync_panels() if event.widget is self.window else None, add="+")
        padding = (0, 0) if parent is not None else (12, 4)
        self.game = tk.StringVar(value=controller.game)
        self.goal = tk.StringVar(value=controller.goal)
        selectors = ttk.Frame(self.window, padding=padding, style="Guide.Plain.TFrame")
        self.selectors = selectors
        selectors.grid(row=0, column=0, sticky="ew")
        selectors.columnconfigure((0, 1), weight=1)
        ttk.Combobox(selectors, textvariable=self.game, values=tuple(GAME_PROMPTS), state="readonly", width=20).grid(row=0, column=0, sticky="ew")
        ttk.Combobox(selectors, textvariable=self.goal, values=("Raw recognition", "Assisted commands"), state="readonly", width=20).grid(row=0, column=1, sticky="ew", padx=(12, 0))
        actions = ttk.Frame(self.window, padding=padding, style="Guide.Plain.TFrame")
        self.actions = actions
        actions.grid(row=1, column=0, sticky="ew", pady=(12, 12))
        self.start_button = ttk.Button(actions, text="New recordings", style="Guide.Secondary.TButton", command=self.start)
        self.resume_button = ttk.Button(actions, text="Resume recordings", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, self.resume))
        self.top_stop_button = ttk.Button(actions, text="Pause", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, lambda: self.perform(controller.cancel)))
        self.audit_button = ttk.Button(actions, text="Analyze recordings", style="Guide.Primary.TButton", command=lambda: review_action(self.window, self.analyze_saved))
        for button, column in ((self.audit_button, 0), (self.start_button, 1), (self.resume_button, 2),
                               (self.top_stop_button, 3)):
            button.grid(row=0, column=column, sticky="w")
        self._action_order = [self.audit_button, self.start_button, self.resume_button, self.top_stop_button]
        actions.bind("<Configure>", lambda event: layout_actions(actions, self._action_order))
        self.status, self.prompt, self.progress = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.progress_label = ttk.Label(self.window, textvariable=self.progress, padding=padding,
                                        style="Guide.Body.TLabel")
        self.progress_label.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        card = ttk.Frame(self.window, padding=padding, style="Guide.Plain.TFrame")
        self.prompt_card = card
        card.grid(row=3, column=0, sticky="ew")
        card.columnconfigure(0, weight=1)
        self.cue = tk.StringVar()
        self.cue_label = ttk.Label(card, textvariable=self.cue, style="Guide.Cue.TLabel", wraplength=850)
        self.cue_label.grid(row=0, column=0, sticky="ew")
        self.prompt_label = ttk.Label(card, textvariable=self.prompt, font=("Segoe UI", 11 if parent is not None else 16), wraplength=850)
        self.prompt_label.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.surface = ttk.Frame(self.window, style="Guide.Plain.TFrame")
        self.surface.grid(row=4, column=0, sticky="nsew", padx=0 if parent is not None else 12)
        self.surface.columnconfigure(0, weight=1)
        self.surface.rowconfigure(0, weight=1)
        self.audit_page = SummaryCard(self.surface, framed=parent is None)
        self.audit_output = self.audit_page.details
        self.recommended_button = ttk.Button(
            self.audit_page.actions, text="Start recommended round", style="Guide.Primary.TButton",
            command=lambda: review_action(self.window, self.follow_recommendation),
        )
        self.recommended_button.grid(row=0, column=0, sticky="w")
        self.recommended_button.grid_remove()
        self.round_button = ttk.Button(
            self.audit_page.actions, text="Back to round", style="Guide.Quiet.TButton",
            command=lambda: review_action(self.window, self.show_round),
        )
        self.round_button.grid(row=1, column=0, sticky="w", pady=(3, 0))
        self.round_button.grid_remove()
        self.tempo_button = ttk.Button(
            self.audit_page.actions, text="Check speaking tempo", style="Guide.Secondary.TButton",
            command=lambda: review_action(self.window, lambda: self.analyze_saved(tempo=True)),
        )
        self.tempo_button.grid(row=1, column=1, sticky="w", pady=(3, 0))
        self.audit_page.set_action_order(self.recommended_button, self.tempo_button, self.round_button)
        self.round_view = False
        self.analysis_page = SummaryCard(self.surface, framed=parent is None)
        self.analysis_output = self.analysis_page.details
        self.continue_button = ttk.Button(self.analysis_page.actions, text="Next prompts", style="Guide.Primary.TButton",
                                         command=lambda: review_action(self.window, self.continue_round))
        self.continue_button.grid(row=0, column=0)
        self.extend_button = self.continue_button
        self.train_button = ttk.Button(self.analysis_page.actions, text="Prepare fine-tuning", style="Guide.Secondary.TButton",
                                      command=lambda: review_action(self.window, self.train))
        if training_enabled:
            self.train_button.grid(row=0, column=2)
        self.analysis_page.set_action_order(self.continue_button, self.train_button)
        self.recognition_page = ttk.Frame(self.surface, style="Guide.Plain.TFrame")
        self.recognition_page.columnconfigure(0, weight=1)
        self.recognition_page.rowconfigure(0, weight=1, minsize=60)
        self.output = tk.Text(self.recognition_page, height=3, width=40, wrap="word", state="disabled",
                              background="#f4f7fb", foreground="#25364c", borderwidth=0, font=("Segoe UI", 10), padx=12, pady=10)
        self.output.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self.recognition_page, command=self.output.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.output.configure(yscrollcommand=scrollbar.set)
        self.recording_expanded = False
        self.visible_page: ttk.Frame | None = None
        form = ttk.Frame(self.window, padding=padding, style="Guide.Plain.TFrame")
        self.form = form
        form.grid(row=5, column=0, sticky="ew")
        self.reference = tk.StringVar()
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="You said:", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.reference_entry = ttk.Entry(form, textvariable=self.reference)
        self.reference_entry.grid(row=0, column=1, sticky="ew", pady=2)
        self.listen_button = ttk.Button(form, text="Listen", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, self.listen))
        self.listen_button.grid(row=0, column=2, padx=(12, 0))
        toolbar = ttk.Frame(self.window, padding=padding, style="Guide.Plain.TFrame")
        self.toolbar = toolbar
        toolbar.grid(row=6, column=0, sticky="ew")
        self.accept_button = ttk.Button(toolbar, text="Save & next" if parent is not None else "Save correction & next", style="Guide.Primary.TButton", command=lambda: review_action(self.window, lambda: self.perform(lambda: controller.accept(self.reference.get()))))
        self.retry_button = ttk.Button(toolbar, text="Rerecord", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, lambda: self.perform(controller.rerecord)))
        self.stop_button = ttk.Button(toolbar, text="Pause", style="Guide.Secondary.TButton", command=lambda: review_action(self.window, self.pause_capture))
        self.recording_details_button = ttk.Button(toolbar, text="Show details", style="Guide.Quiet.TButton",
                                                  command=self.toggle_recording_details)
        self._capture_actions = [self.accept_button, self.retry_button, self.stop_button, self.recording_details_button]
        for index, button in enumerate(self._capture_actions):
            button.grid(row=0, column=index, sticky="w")
        toolbar.bind("<Configure>", lambda event: layout_actions(toolbar, self._capture_actions))
        self._signature: Any = None
        self._display_signature: Any = None
        self._resume_signature: Any = None
        self._resume_available = False
        self._saved_count: int | None = None
        self._count_attempted = False

    def sync_panels(self) -> None:
        if self.controller.training is not None:
            return
        if self.visible_page is not self.recognition_page:
            for panel in (self.form, self.toolbar, self.prompt_card):
                set_grid_visible(panel, False)
        else:
            set_grid_visible(self.prompt_card, True)
            set_grid_visible(self.form, self.controller.state == "review")
            set_grid_visible(self.toolbar, True)
        collecting = self.visible_page is self.recognition_page and self.controller.state in (
            "starting", "countdown", "recording", "transcribing", "review", "error",
        )
        set_grid_visible(self.selectors, not collecting and not self.controller.auditing and (
            not self.controller.active or self.controller.state in ("between", "done")
        ))
        set_grid_visible(self.actions, not collecting)
        set_grid_visible(self.progress_label, self.visible_page is not self.audit_page and (
            not self.embedded or self.window.winfo_height() >= 320 or self.visible_page is self.analysis_page
        ))
        for summary in (self.audit_page, self.analysis_page):
            summary.set_compact(self.embedded and self.window.winfo_height() < 320)

    def show_page(self, page: ttk.Frame) -> None:
        self.visible_page = page
        for child in self.surface.winfo_children():
            if child is page:
                sticky = "new" if isinstance(child, SummaryCard) and not child.expanded else "nsew"
                if child.grid_info().get("sticky") != sticky:
                    child.grid(row=0, column=0, sticky=sticky)
            else:
                set_grid_visible(child, False)
        self.sync_panels()

    def toggle_recording_details(self) -> None:
        self.recording_expanded = not self.recording_expanded
        self.recording_details_button.configure(text="Hide details" if self.recording_expanded else "Show details")
        self._signature = None
        self.update()

    def open(self) -> None:
        if self.dialog is not None:
            self.dialog.deiconify()
            self.dialog.lift()
        self.update()

    def start(self) -> None:
        review_action(self.window, self._start)

    def listen(self) -> None:
        if self.controller.state != "review" or self.controller.recording is None:
            raise PreviewError("Wait for a failed recording before listening.")
        play_recording(self.controller.recording)
        self._playing = True

    def stop_playback(self) -> None:
        if self._playing:
            stop_recording_playback()
            self._playing = False

    def perform(self, action: Callable[[], Any]) -> None:
        self.stop_playback()
        action()
        self.update()

    def pause_capture(self) -> None:
        self.perform(self.controller.cancel)
        if self.controller.state == "error":
            self.show_page(self.audit_page)

    def _start(self) -> None:
        saved = self.controller.saved_session(self.game.get(), self.goal.get())
        if messagebox.askokcancel(
            "Start new calibration?",
            ("This replaces saved calibration progress for this profile, but keeps all recordings.\n\n" if saved else "")
            + f"Audio and confirmed text will be saved locally in:\n{self.controller.store.root}\n\n"
            "The baseline measures existing commands. Follow-up rounds introduce new vocabulary and at most two missed-command retests.\n\n"
            "Step 1 collects examples; your active weights stay unchanged here. Prepare fine-tuning continues to evaluation and actual local training.\n\n"
            "Read when RECORDING appears above the prompt, then pause. No keys are sent.",
            parent=self.window,
        ):
            self.perform(lambda: self.controller.start(self.game.get(), self.goal.get(), resume=False))

    def resume(self) -> None:
        if self.controller.saved_session(self.game.get(), self.goal.get()) is None:
            raise PreviewError("No saved calibration is available for this profile. Choose New recordings to begin a baseline.")
        self.perform(lambda: self.controller.start(self.game.get(), self.goal.get(), resume=True))

    def continue_round(self) -> None:
        if self.controller.state == "done":
            self.perform(self.controller.extend)
        else:
            self.perform(self.controller.next_round)

    def analyze_saved(self, *, tempo: bool = False) -> None:
        self.round_view = False
        self.perform(lambda: self.controller.analyze_saved(self.game.get(), self.goal.get(), tempo=tempo))
        self.show_page(self.audit_page)

    def show_round(self) -> None:
        if self.controller.state not in ("between", "done") or not self.controller.analysis_text:
            raise PreviewError("No completed round is available to review.")
        self.round_view = True
        self._signature = None
        self.update()

    def follow_recommendation(self) -> None:
        report = self.controller.audit_report
        if report is None or self.controller.auditing:
            raise PreviewError("Finish analyzing saved recordings first.")
        if report.recommendation == "diagnostic":
            if messagebox.askokcancel(
                "Start recommended diagnostic round?",
                (f"Record {len(report.prompts)} clips: three new phrases at natural, faster and varied pace. "
                 "Follow the pace cue; keep loudness and mic distance similar, and use comfortable speech with brief pauses.\n\n"
                 if report.diagnostic_kind == "tempo" else
                 f"Record {len(report.prompts)} targeted prompts naturally, without emphasizing endings.\n\n") +
                "This adds a diagnostic round without restarting the baseline or changing completed scores. "
                "An unstarted follow-up queue may be replaced; an attempted round or pending correction is preserved.\n\n"
                f"Audio and confirmed text are saved locally in:\n{self.controller.store.root}\n\n"
                "No model weights change. The round ends for another audit rather than queuing more practice.",
                parent=self.window,
            ):
                self.perform(lambda: self.controller.start_recommended_round(report, self.game.get()))
                self.goal.set("Raw recognition")
        elif report.recommendation == "tuning":
            self.controller.prepare_recommended_training(report, self.game.get())
            self.goal.set("Raw recognition")
            self.train()
        else:
            raise PreviewError("The audit does not recommend recording or training. Review its explanation.")

    def train(self) -> None:
        from dosbox_voice.training_ui import TrainingWindow
        if self.activate is None:
            raise PreviewError("Training activation is available through the app's Calibration tab.")
        self.stop_playback()
        TrainingWindow(self.window.winfo_toplevel(), self.controller, self.activate, parent=self.window, use_saved_evaluation=True)

    def update(self) -> None:
        controller = self.controller
        if controller.training is not None:
            return
        analysis = controller.analysis_text
        report = controller.audit_report
        if report is not None and report.profile != controller.runtime.config.transcription:
            controller.audit_report = report = None
            controller.audit_error = "The saved speech profile changed. Analyze recordings again."
        if not self._count_attempted:
            self._count_attempted = True
            keys = review_action(self.window, controller.store.keys)
            self._saved_count = len(keys) if keys is not None else None
        signature = (controller.state, controller.round, controller.index, controller.attempts, controller.raw_text, controller.recognized, controller.prompt, analysis, id(report), controller.auditing, controller.audit_error)
        display = (
            signature, controller.message, controller.active, controller.completed,
            controller.profile, controller.runtime.config.transcription, controller.collection_kind,
            controller.raw_correct, controller.assisted_correct, controller.focus, id(controller.recording),
            self.game.get(), self.goal.get(), self.round_view, self.recording_expanded,
        )
        if display == self._display_signature:
            return
        self._display_signature = display
        audit_text = (
            "Analyzing saved audio and raw transcripts locally. Microphone off; no recording, downloads or training. Please wait."
            if controller.auditing else controller.audit_error
            or (report.text if report is not None else
                "Already have recordings? Choose Analyze recordings. The audit is local and read-only; it recommends additional recordings only when they answer an unresolved question. No model needs to be loaded.")
        )
        if signature != self._signature:
            self._signature = signature
            self.reference.set(controller.prompt if controller.state == "review" else "")
            self.prompt.set("Next round: new vocabulary with limited retests" if controller.state == "between" else controller.prompt)
            raw = controller.raw_correct / controller.attempts if controller.attempts else 0
            assisted = controller.assisted_correct / controller.attempts if controller.attempts else 0
            self.progress.set(
                f"{controller.profile.model} | Round {controller.round}/{controller.round_limit} | {controller.index + 1}/{controller.prompt_count} | "
                f"Raw {controller.raw_correct}/{controller.attempts} | Assisted {controller.assisted_correct}/{controller.attempts}"
            )
            if controller.auditing or not self.round_view and (report is not None or controller.audit_error):
                self.prompt.set("Review saved recordings and the recommended next step.")
                if report is not None:
                    self.progress.set(f"{report.profile.model} | {report.stats['usable']} usable saved clips | Local read-only audit")
            text = f"Step 1: collecting speech examples; active model weights unchanged.\n{controller.focus}\nRaw: {raw:.1%}; assisted: {assisted:.1%}\nRaw recognition: {controller.raw_text or '(Waiting)'}\nAssisted output: {controller.recognized or '(Waiting)'}"
            if controller.state in ("review", "error", "done"):
                text += "\n" + controller.message
            if controller.state == "review" and controller.recording is not None and not controller.recording.error:
                for difference in alignment(controller.prompt, controller.raw_text, command_words):
                    text += f"\nDifference: {difference['expected'] or '(extra words)'} -> {difference['heard'] or '(omitted)'}"
                    note = spelling_note(difference["expected"], difference["heard"])
                    if note:
                        text += "\n" + note
            if controller.recording is not None:
                text += "\n\n" + recording_diagnostics(controller.recording.clip)
            detail_text = self.progress.get() + "\n\n" + text
            if not self.recording_expanded:
                text = f"Heard: {controller.raw_text or '(Waiting for your recording)'}"
                if controller.recognized and controller.recognized != controller.raw_text:
                    text += f"\nAssisted: {controller.recognized}"
                if controller.state in ("review", "error"):
                    text += "\n" + controller.message
                    if controller.state == "review":
                        for difference in alignment(controller.prompt, controller.raw_text, command_words):
                            note = spelling_note(difference["expected"], difference["heard"])
                            if note:
                                text += "\nSpelling ambiguity, not necessarily a speech error."
            else:
                text = detail_text
            self.output.configure(state="normal")
            self.output.delete("1.0", "end")
            self.output.insert("1.0", text)
            self.output.configure(state="disabled")
            self.analysis_page.set_details(analysis or controller.message)
            self.analysis_page.title.set("Review the next round" if controller.state == "between" else "Round complete")
            self.analysis_page.body.set(
                "Fresh vocabulary is ready. Start when you are ready; the microphone is off."
                if controller.state == "between" else
                "Analyze the updated recordings before deciding about more practice or training."
            )
            latest = controller.history[-1] if controller.history else {}
            novel = list(dict.fromkeys(item["focus"] for item in controller.prompts if item["reason"].startswith(("New word", "New coverage", "Diagnostic"))))
            tempo_round = any("tempo_condition" in item for item in controller.prompts)
            self.analysis_page.set_metrics((
                (str(controller.prompt_count), "Next prompts" if controller.state == "between" else "Round prompts"),
                (str(len(novel)), "New phrases" if tempo_round else "New words"),
                (f"{latest.get('raw_correct', controller.raw_correct)}/{latest.get('attempts', controller.attempts)}", "Last round matched"),
            ))
            self.analysis_page.note.set(", ".join(novel[:12]))
            self.audit_page.set_details(audit_text)
            self.audit_page.busy(controller.auditing)
            if controller.auditing:
                self.audit_page.title.set("Analyzing your saved recordings")
                self.audit_page.body.set("Checking audio, recognition and coverage. No recording or training starts here.")
                self.audit_page.set_metrics((
                    (str(self._saved_count) if self._saved_count is not None else "-", "Stored clips"),
                    ("-", "Checking"), ("Off", "Microphone"),
                ))
                self.audit_page.note.set("Read-only analysis")
            elif controller.audit_error:
                self.audit_page.title.set("Analysis could not finish")
                self.audit_page.body.set("Open details for the error. Your recordings and model are unchanged.")
                self.audit_page.note.set("")
            elif report is not None:
                titles = {
                    "diagnostic": "Check a pattern with new words",
                    "tuning": "A small tuning experiment is worth considering",
                    "vocabulary": "Correct spelling, not your speech",
                    "capture": "Review your recordings before training",
                    "none": "No extra calibration is justified",
                }
                descriptions = {
                    "diagnostic": f"Record {len(report.prompts)} new prompts, then review the results.",
                    "tuning": "Test a small model update; preparation checks readiness.",
                    "vocabulary": "Letter-count differences are not proof of mispronunciation. Review vocabulary or text corrections.",
                    "capture": "Some audio, labels or runtime results need attention. Details identify the affected clips.",
                    "none": "The saved results do not support collecting more practice automatically.",
                }
                self.audit_page.title.set(titles[report.recommendation])
                self.audit_page.body.set(descriptions[report.recommendation])
                if report.diagnostic_kind == "tempo":
                    summary = report.tempo_summary
                    if report.prompts:
                        title, body = "Compare pace and rhythm", "Three new phrases at three paces. Nine clips; no training."
                    elif not summary:
                        title, body = "No unused tempo phrase set", "Three fresh phrases are needed. Open details to see why no comparison was queued."
                    elif report.recommendation == "capture":
                        title, body = "Check capture before tuning", "Some misses overlap timing or level warnings. Listen to the flagged clips first."
                    elif summary and summary["complete"] < 3:
                        title, body = "Finish the tempo comparison", "Some conditions are missing. Resume unfinished clips or explicitly prepare a new check."
                    elif report.recommendation == "tuning":
                        title, body = "Optional tuning is worth testing", "Pace-linked misses support an optional tuning test."
                    elif summary.get("supported"):
                        title, body = "Pace-linked misses; data not ready", "Review eligible clips and dataset readiness before tuning. No automatic extra practice."
                    else:
                        title, body = "No clear pace pattern yet", "This small comparison does not justify more tempo practice automatically."
                    self.audit_page.title.set(title)
                    self.audit_page.body.set(body)
                if not report.stats["usable"] and not report.prompts:
                    self.audit_page.title.set("No usable recordings for this profile")
                    self.audit_page.body.set("Choose the saved profile used for your clips, or explicitly start new recordings. See details for exclusions.")
                if report.stats.get("unreviewed"):
                    self.audit_page.title.set("Review your flagged misses")
                    self.audit_page.body.set(f"{report.stats['unreviewed']} clips need labels. Open Test > Review failures.")
                self.audit_page.set_metrics((
                    (str(report.stats["usable"]), "Usable clips"),
                    (f"{report.stats['exact']}/{report.stats['usable']}" if report.stats["usable"] else "-", "Matched"),
                    (str(report.stats["contexts"]), "Contexts"),
                ))
                if report.diagnostic_kind == "tempo" and report.tempo_summary and not report.prompts:
                    self.audit_page.set_metrics(tuple(
                        (f"{values['matched']}/{values['clips']}" if values["clips"] else "-", f"{condition.title()} clean")
                        for condition, values in report.tempo_summary["conditions"].items()
                    ))
                self.audit_page.note.set("" if report.prompts else "Your active model stays unchanged.")
                if report.diagnostic_kind == "tempo" and report.tempo_summary and not report.prompts:
                    self.audit_page.note.set("Spelling-only differences excluded. Open details.")
            else:
                self.audit_page.title.set("Find your next useful step")
                self.audit_page.body.set("Start with an audit, or compare speech at different paces.")
                self.audit_page.set_metrics((
                    (str(self._saved_count) if self._saved_count is not None else "-", "Stored clips"),
                    ("Local", "Analysis"), ("Off", "Microphone"),
                ))
                self.audit_page.note.set("This audit starts no recording or training. Automatic voice learning waits until DOSBox and settings are closed.")
            audit_visible = (
                controller.auditing
                or not self.round_view and (report is not None or bool(controller.audit_error))
                or controller.state == "idle" and not controller.round
            )
            self.show_page(
                self.audit_page if audit_visible
                else self.analysis_page if analysis and controller.state in ("between", "done")
                else self.recognition_page
            )
        if controller.state == "idle" and not controller.round and not controller.auditing and report is None and not controller.audit_error:
            self.progress.set(f"{controller.runtime.config.transcription.model} | {self.goal.get()}")
        self.status.set(controller.message)
        cues = {
            "idle": "PAUSED - Resume recordings" if controller.round else "STEP 1 - COLLECT SPEECH EXAMPLES",
            "recording": "RECORDING - read aloud, then pause",
            "transcribing": "PROCESSING - microphone off",
            "review": "CHECK THE DIFFERENCE - microphone off",
            "between": "REVIEW ANALYSIS - microphone off",
            "done": "ROUND COMPLETE - microphone off",
            "error": "ERROR - see recording details",
            "training": "TRAINING - capture paused",
        }
        if controller.state == "countdown":
            cue = (
                "GET READY - " + controller.message if controller.message.startswith("Starts in")
                else "OPENING MICROPHONE - wait" if controller.message.startswith("Opening microphone")
                else "GET READY - wait for RECORDING"
            )
        else:
            cue = cues.get(controller.state, controller.message)
        self.cue.set(
            "ANALYZING SAVED RECORDINGS - microphone off" if controller.auditing
            else "ANALYSIS FAILED - open details" if controller.audit_error
            else "SAVED ANALYSIS - microphone off" if report is not None
            else cue
        )
        if controller.prompts and "tempo_condition" in controller.prompts[controller.index]:
            from dosbox_voice.tempo_diagnostics import INSTRUCTIONS
            if controller.state in ("countdown", "starting", "recording", "review", "idle"):
                self.cue.set(self.cue.get() + " | " + INSTRUCTIONS[controller.prompts[controller.index]["tempo_condition"]])
        self.cue_label.configure(style="Guide.Recording.TLabel" if controller.state == "recording" else "Guide.Wait.TLabel" if controller.state == "countdown" else "Guide.Cue.TLabel")
        resume_signature = (controller.runtime.config.transcription, self.game.get(), self.goal.get(), controller.state, controller.round, controller.index)
        if not controller.active and resume_signature != self._resume_signature:
            self._resume_signature = resume_signature
            saved = review_action(self.window, lambda: controller.saved_session(self.game.get(), self.goal.get()))
            self._resume_available = saved is not None and saved["phase"] != "complete"
        self.start_button.state(["disabled"] if controller.active or controller.auditing else ["!disabled"])
        self.resume_button.state(["!disabled"] if not controller.active and not controller.auditing and self._resume_available else ["disabled"])
        self.continue_button.configure(text="More recordings" if controller.state == "done" else "Next prompts",
                                       style="Guide.Secondary.TButton" if controller.state == "done" else "Guide.Primary.TButton")
        can_continue = controller.collection_kind != "diagnostic" and (
            controller.state == "between" or controller.state == "done" and controller.completed and self.training_enabled
        )
        quiescent = controller.state in ("idle", "between", "done", "error")
        for button, visible in (
            (self.audit_button, quiescent),
            (self.start_button, not controller.active and not controller.auditing),
            (self.resume_button, not can_continue and not controller.active and not controller.auditing and self._resume_available),
            (self.continue_button, can_continue and not controller.auditing),
            (self.top_stop_button, controller.active or controller.auditing),
        ):
            set_grid_visible(button, visible)
        self.continue_button.state(["!disabled"] if can_continue and not controller.auditing else ["disabled"])
        self.audit_button.state(["!disabled"] if not controller.auditing and controller.state in ("idle", "between", "done", "error") else ["disabled"])
        self.tempo_button.state(["!disabled"] if quiescent and not controller.auditing else ["disabled"])
        self.audit_button.configure(style="Guide.Secondary.TButton" if report is not None or controller.state == "between" else "Guide.Primary.TButton")
        self.stop_button.configure(text="Back to setup" if controller.state == "error" else "Pause")
        self.stop_button.state(["!disabled"] if controller.active or controller.auditing or controller.state == "error" else ["disabled"])
        self.top_stop_button.state(["!disabled"] if controller.active or controller.auditing else ["disabled"])
        self.train_button.state(["!disabled"] if controller.profile.model == "rumble" and controller.state in ("between", "done") else ["disabled"])
        set_grid_visible(self.round_button, bool(
            (report is not None or controller.audit_error) and controller.state in ("between", "done") and analysis
        ))
        recommended = report is not None and report.recommendation in ("diagnostic", "tuning") and not controller.auditing
        if recommended:
            self.recommended_button.configure(text=(
                f"Record {len(report.prompts)} clips" if report.diagnostic_kind == "tempo"
                else f"Record {len(report.prompts)} prompts"
            ) if report.recommendation == "diagnostic" else "Prepare fine-tuning")
        set_grid_visible(self.recommended_button, recommended)
        self.audit_page.layout_actions()
        self.analysis_page.layout_actions()
        layout_actions(self.actions, self._action_order)
        for button in (self.accept_button, self.retry_button):
            button.state(["!disabled"] if controller.state == "review" else ["disabled"])
            set_grid_visible(button, controller.state == "review")
        set_grid_visible(self.stop_button, controller.active or controller.state == "error")
        layout_actions(self.toolbar, self._capture_actions)
        self.reference_entry.state(["!disabled"] if controller.state == "review" else ["disabled"])
        self.listen_button.state(["!disabled"] if controller.state == "review" and controller.recording is not None else ["disabled"])
        self.sync_panels()

    def close(self) -> None:
        try:
            self.stop_playback()
        finally:
            self.controller.cancel()
            if self.dialog is not None:
                self.dialog.withdraw()
