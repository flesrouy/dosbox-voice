from __future__ import annotations

import logging
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable

from dosbox_voice.app import PreviewError
from dosbox_voice.calibration import GAME_PROMPTS, CalibrationController
from dosbox_voice.failure_recordings import (
    FailureRecordingError, FailureRecordingStore, recording_diagnostics, word_error_label,
)


def review_action(parent: tk.Misc, action: Callable[[], Any]) -> Any:
    try:
        return action()
    except (FailureRecordingError, PreviewError) as exc:
        logging.getLogger(__name__).exception("Recording review failed")
        messagebox.showerror("Recording review", str(exc), parent=parent)
        return None


def play_recording(recording: Any) -> None:
    try:
        import sounddevice as sd

        sd.play(recording.clip.samples, recording.clip.sample_rate)
    except Exception as exc:
        raise FailureRecordingError(f"Could not play recording: {exc}") from exc


def wrap_review_labels(window: tk.Misc) -> None:
    def wrap_labels(event: tk.Event) -> None:
        if event.widget is not window:
            return
        pending = list(window.winfo_children())
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if isinstance(widget, ttk.Label):
                width = max(200, event.width - 48)
                if widget.cget("wraplength") != width:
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


class FailureReviewWindow:
    def __init__(self, root: tk.Tk, runtime: Any, store: FailureRecordingStore) -> None:
        self.runtime, self.store = runtime, store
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
        ttk.Label(
            self.window, text="WER: lower is better. Change hints in Speech model, save, then replay. "
            "Raw scores exclude corrections; expected text is scoring only, never a model prompt. Local PCM16 WAVs, not weight training.",
            wraplength=850, padding=(12, 4), font=("Segoe UI", 9),
        ).grid(row=5, column=0, sticky="ew")

    def open(self) -> None:
        self._last = self.runtime.last_recording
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
            self.table.insert("", "end", iid="last", values=("Last captured clip (not saved)", "", ""))
        for key in self.store.keys():
            data = self.store.metadata(key)
            latest = data["results"][-1] if data["results"] else None
            self.table.insert("", "end", iid=key, values=(
                data["reference"][:90],
                word_error_label(data["reference"], data["transcript"], data["error"]),
                word_error_label(data["reference"], latest["transcript"], latest["error"]) if latest else "",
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
        self.reference.set(recording.reference)
        self.diagnostics.set(recording_diagnostics(recording.clip))
        self.show_details()

    def show_details(self) -> None:
        if self.current is None:
            return
        text = f"Original raw ({self.current.profile.model}): {self.current.transcript or '(No recognized words)'}\n"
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

    def save(self) -> None:
        if self.current is None:
            raise PreviewError("Choose a captured or saved recording first.")
        key = self.store.save(self.current, self.reference.get())
        self.current = self.store.load(key)
        self.refresh()
        self.table.selection_set(key)
        self.select()
        self.status.set("Correction saved locally. Original WAV is unchanged when editing its reference.")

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

    def close(self) -> None:
        self.runtime.cancel_test()
        self.window.withdraw()


class CalibrationWindow:
    def __init__(self, root: tk.Tk, controller: CalibrationController, *, parent: ttk.Frame | None = None) -> None:
        self.controller = controller
        self._playing = False
        self.dialog = review_window(root, "Game-command calibration") if parent is None else None
        self.window = self.dialog if self.dialog is not None else parent
        assert self.window is not None
        if self.dialog is not None:
            self.dialog.protocol("WM_DELETE_WINDOW", self.close)
        else:
            self.window.columnconfigure(0, weight=1)
            wrap_review_labels(self.window)
        self.window.rowconfigure(3, weight=1, minsize=60)
        padding = (12, 1 if parent is not None else 4)
        self.game = tk.StringVar(value=controller.game)
        self.goal = tk.StringVar(value=controller.goal)
        selectors = ttk.Frame(self.window, padding=padding)
        selectors.grid(row=0, column=0, sticky="ew")
        selectors.columnconfigure((0, 1), weight=1)
        ttk.Combobox(selectors, textvariable=self.game, values=tuple(GAME_PROMPTS), state="readonly", width=20).grid(row=0, column=0, sticky="ew")
        ttk.Combobox(selectors, textvariable=self.goal, values=("Raw recognition", "Assisted commands"), state="readonly", width=20).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.status, self.prompt, self.progress = tk.StringVar(), tk.StringVar(), tk.StringVar()
        ttk.Label(self.window, textvariable=self.progress, padding=padding, font=("Segoe UI", 9)).grid(row=1, column=0, sticky="ew")
        ttk.Label(self.window, textvariable=self.prompt, font=("Segoe UI", 12 if parent is not None else 16), wraplength=850, padding=padding).grid(row=2, column=0, sticky="ew")
        self.output = tk.Text(self.window, height=3, wrap="word", state="disabled", font=("Segoe UI", 10))
        self.output.grid(row=3, column=0, sticky="nsew", padx=12)
        form = ttk.Frame(self.window, padding=padding)
        form.grid(row=4, column=0, sticky="ew")
        self.reference = tk.StringVar()
        if parent is None:
            form.columnconfigure(0, weight=1)
            ttk.Label(form, text="Confirm what you said; scoring uses the prompt.", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
            ttk.Entry(form, textvariable=self.reference).grid(row=1, column=0, sticky="ew", pady=6)
        else:
            form.columnconfigure(1, weight=1)
            ttk.Label(form, text="Correction:", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", padx=(0, 8))
            ttk.Entry(form, textvariable=self.reference).grid(row=0, column=1, sticky="ew", pady=2)
        self.listen_button = ttk.Button(form, text="Listen", command=lambda: review_action(self.window, self.listen))
        self.listen_button.grid(row=1 if parent is None else 0, column=1 if parent is None else 2, padx=(8, 0))
        toolbar = ttk.Frame(self.window, padding=padding)
        toolbar.grid(row=5, column=0, sticky="ew")
        self.start_button = ttk.Button(toolbar, text="Start" if parent is not None else "Start automatic", command=self.start)
        self.accept_button = ttk.Button(toolbar, text="Save & next" if parent is not None else "Save correction & next", command=lambda: review_action(self.window, lambda: self.perform(lambda: controller.accept(self.reference.get()))))
        self.retry_button = ttk.Button(toolbar, text="Rerecord", command=lambda: review_action(self.window, lambda: self.perform(controller.rerecord)))
        self.stop_button = ttk.Button(toolbar, text="Stop", command=lambda: review_action(self.window, lambda: self.perform(controller.cancel)))
        for index, button in enumerate((self.start_button, self.accept_button, self.retry_button, self.stop_button)):
            button.grid(row=0, column=index, sticky="w", padx=(0, 8), pady=4)
        ttk.Label(self.window, textvariable=self.status, wraplength=850, padding=padding, font=("Segoe UI", 9)).grid(row=6, column=0, sticky="ew")
        if parent is None:
            ttk.Label(
                self.window, text="Baseline: 12 commands/game, 36 combined. Later rounds: up to 12 new variations focused on misses. "
                "Progress saves after each result; Start can resume. Max 5 rounds. Recognition practice, not weight training.",
                wraplength=850, padding=(12, 4), font=("Segoe UI", 9),
            ).grid(row=7, column=0, sticky="ew")
        self._signature: Any = None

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
            try:
                import sounddevice as sd

                sd.stop()
            except Exception as exc:
                raise FailureRecordingError(f"Could not stop recording playback: {exc}") from exc
            self._playing = False

    def perform(self, action: Callable[[], Any]) -> None:
        self.stop_playback()
        action()

    def _start(self) -> None:
        saved = self.controller.saved_session(self.game.get(), self.goal.get())
        resume = False
        if saved is not None and saved["phase"] != "complete":
            choice = messagebox.askyesnocancel(
                "Resume calibration?",
                f"Saved round {saved['round']}/5, prompt {saved['index'] + 1}/{len(saved['prompts'])}.\n\n"
                "Yes: resume saved scores and pending correction.\nNo: begin a new baseline.\nCancel: leave progress unchanged.",
                parent=self.window,
            )
            if choice is None:
                return
            resume = choice
        if messagebox.askokcancel(
            "Start calibration?",
            f"Recordings, intended text and per-model results will be saved locally in:\n{self.controller.store.root}\n\n"
            "Later rounds use shorter, varied prompts focused on confirmed misses. Progress saves after each result.\n\n"
            "Read after Recording appears, then pause. No keys are sent or model weights downloaded/trained. Continue?",
            parent=self.window,
        ):
            self.controller.start(self.game.get(), self.goal.get(), resume=resume)

    def update(self) -> None:
        controller = self.controller
        signature = (controller.state, controller.round, controller.index, controller.attempts, controller.raw_text, controller.recognized, controller.prompt)
        if signature != self._signature:
            self._signature = signature
            self.reference.set(controller.prompt)
            self.prompt.set(controller.prompt)
            raw = controller.raw_correct / controller.attempts if controller.attempts else 0
            assisted = controller.assisted_correct / controller.attempts if controller.attempts else 0
            self.progress.set(
                f"Saved model: {controller.profile.model} / round {controller.round}/5 / prompt {controller.index + 1}/{controller.prompt_count}\n"
                f"Raw ASR: {controller.raw_correct}/{controller.attempts} ({raw:.1%})  |  "
                f"Assisted: {controller.assisted_correct}/{controller.attempts} ({assisted:.1%})  |  Goal: {controller.goal}"
            )
            text = f"{controller.focus}\nRaw recognition: {controller.raw_text or '(Waiting)'}\nAssisted output: {controller.recognized or '(Waiting)'}"
            if controller.recording is not None:
                text += "\n\n" + recording_diagnostics(controller.recording.clip)
            self.output.configure(state="normal")
            self.output.delete("1.0", "end")
            self.output.insert("1.0", text)
            self.output.configure(state="disabled")
        self.status.set(controller.message)
        self.start_button.state(["disabled"] if controller.active else ["!disabled"])
        for button in (self.accept_button, self.retry_button):
            button.state(["!disabled"] if controller.state == "review" else ["disabled"])
        self.listen_button.state(["!disabled"] if controller.state == "review" and controller.recording is not None else ["disabled"])

    def close(self) -> None:
        try:
            self.stop_playback()
        finally:
            self.controller.cancel()
            if self.dialog is not None:
                self.dialog.withdraw()
