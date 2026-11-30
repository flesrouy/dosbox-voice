from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable
from uuid import uuid4

from dosbox_voice.app import PreviewError
from dosbox_voice.calibration import CalibrationController, command_words
from dosbox_voice.calibration_analysis import FAMILIES, alignment, new_word_prompts, spelling_note
from dosbox_voice.failure_recordings import FailureRecordingStore
from dosbox_voice.rumble_training import (
    TrainingError, adapter_root, atomic_json, read_json, split_collection, training_dependencies,
)


class FinalCapture(CalibrationController):
    def __init__(self, runtime: Any, store: FailureRecordingStore, prompts: list[dict[str, str]], game: str) -> None:
        super().__init__(runtime, store)
        self.reserved = prompts
        self.game = game

    def start(self, game: str, goal: str, *, resume: bool = True) -> None:
        saved = self.saved_session(self.game, "Raw recognition") if resume else None
        if saved is not None and saved["phase"] == "complete":
            self.prompts, self.evidence = saved["prompts"], saved["evidence"]
            self.completed, self.active, self.state = True, False, "done"
            return
        super().start(self.game, "Raw recognition", resume=resume)
        if saved is None:
            self.prompts = self.reserved
            self._checkpoint()

    def accept(self, reference: str) -> None:
        if self.recording is not None and (
            self.recording.error or command_words(reference) != command_words(self.prompt)
        ):
            raise PreviewError("For the reserved test, rerecord deviations/runtime failures; confirm only the words actually spoken.")
        super().accept(reference)

    def _advance(self) -> None:
        if self.index + 1 < len(self.prompts):
            super()._advance()
            return
        self.history = [{"round": self.round}]
        self.completed = True
        self.cancel()
        self.state, self.message = "done", "Eight reserved recordings complete. Review the dataset before starting training."

    def _record_evidence(self, key: str, reference: str) -> None:
        if self.recording.clip.duration_seconds > 12:
            raise PreviewError("Evaluation clips must be at most 12 seconds. Resume evaluation to rerecord this prompt.")
        super()._record_evidence(key, reference)

    def extend(self) -> None:
        raise PreviewError("Reserved evaluation is exactly eight recordings; it never expands into practice.")


class TrainingWindow:
    """Owned final capture and subprocess; ordinary runtime resumes only after cleanup."""

    def __init__(
        self, root: tk.Misc, collection: CalibrationController, activate: Callable[[str], None],
        *, parent: tk.Misc | None = None, use_saved_evaluation: bool = False,
    ) -> None:
        from dosbox_voice.review_ui import review_action, review_window, wrap_review_labels
        from dosbox_voice.guided_ui import SummaryCard, configure_guided_styles

        configure_guided_styles(root)

        if collection.profile.model != "rumble" or collection.state not in ("between", "done"):
            raise TrainingError("Finish a Rumble round before training.")
        self.collection, self.activate = collection, activate
        self.root = root
        self.previous_state, self.previous_completed = collection.state if collection.round else "idle", collection.completed
        self.id = uuid4().hex
        self.run = adapter_root().parent / "training-runs" / self.id
        self.request: dict[str, Any] = {}
        self.final: FinalCapture | None = None
        self.saved_evaluation = use_saved_evaluation
        self.problem = ""
        self.reserved = False
        self.tempo_evaluation = any(item.get("tempo") for item in collection.evidence)
        try:
            training_dependencies()
            dataset = split_collection(collection.store, collection.evidence, reserve_evaluation=use_saved_evaluation)
            target, broad = [], []
            if not use_saved_evaluation:
                used = set(collection.seen) | {item["text"] for item in collection.prompts}
                used_words = {word for text in used for word in command_words(text)}
                focused = collection.analysis.get("families", [])
                target = new_word_prompts({"families": focused}, used_words, used, 4)
                broad_words = used_words | {word for name in focused for word in FAMILIES[name][1]}
                broad = new_word_prompts({"families": [name for name in FAMILIES if name not in focused]}, broad_words, used, 4)
                if len(target + broad) != 8:
                    raise TrainingError("Not enough unused words remain for an independent evaluation.")
            if self.tempo_evaluation:
                for index, prompt in enumerate(target + broad):
                    prompt["tempo_run"] = self.id
                    prompt["tempo_condition"] = ("faster", "varied")[index % 2] if index < 4 else "natural"
            self.request = {"schema": 1, "id": self.id, "parent": collection.profile.rumble_adapter, "dataset": dataset}
            if use_saved_evaluation:
                self.request["saved_evaluation"] = True
            if self.tempo_evaluation:
                self.request["tempo_evaluation"] = True
            atomic_json(self.run / "review.json", {
                **self.request, "final_prompts": target + broad,
                "collection_profile": asdict(collection.profile),
            })
            if not use_saved_evaluation:
                self.final = FinalCapture(
                    collection.runtime, FailureRecordingStore(self.run / "final-recordings"), target + broad, collection.game,
                )
        except TrainingError as exc:
            self.problem = f"Fine-tuning is not ready: {exc}"
        self.process: subprocess.Popen[Any] | None = None
        self.log: Any = None
        self.suspended = False
        self.restore_preview = False
        self.active = True
        self._playing = False
        self.dialog = review_window(root, "Fine-tune Rumble") if parent is None else None
        self.covered = []
        if parent is not None:
            self.covered = [widget for widget in parent.winfo_children() if widget.winfo_manager() == "grid"]
            for widget in self.covered:
                widget.grid_remove()
            self.window = ttk.Frame(parent)
            self.window.grid(row=0, column=0, rowspan=7, sticky="nsew")
            wrap_review_labels(self.window)
        else:
            self.window = self.dialog
        assert self.window is not None
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(2, weight=1, minsize=96)
        self.message = tk.StringVar(value=self.problem or (
            "Saved recordings are ready. No new recording is needed; no weights have changed."
            if use_saved_evaluation else "Ready to record eight evaluation clips; no weights have changed."
        ))
        self.step = tk.StringVar(value="STEP 2 OF 4 - prepare independent evaluation")
        version = collection.profile.rumble_adapter[:8] or "original Rumble"
        ttk.Label(self.window, text=f"Rumble fine-tuning | Active: {version}", font=("Segoe UI", 10, "bold"), padding=(12, 2)).grid(row=0, column=0, sticky="ew")
        ttk.Label(self.window, textvariable=self.step, font=("Segoe UI", 9), padding=(12, 2)).grid(row=1, column=0, sticky="ew")
        self.surface = ttk.Frame(self.window)
        self.surface.grid(row=2, column=0, sticky="nsew", padx=12, pady=3)
        self.surface.columnconfigure(0, weight=1)
        self.surface.rowconfigure(0, weight=1)
        self.plan_page = SummaryCard(self.surface)
        self.plan = self.plan_page.details
        self.capture_page = ttk.Frame(self.surface, style="Guide.Card.TFrame", padding=8)
        self.visible_page: ttk.Frame | None = None
        self.plan_text = (
            "WHAT CHANGES THE MODEL?\n"
            "Saving voice recordings and corrections has not changed model weights. This workflow trains on your confirmed audio/text pairs to create a Rumble adapter with actual audio/decoder weight updates.\n\n"
            "2. RECORD EVALUATION AUDIO\n"
            "Read eight new prompts. These clips are NEVER used to train weights; they test whether learning generalizes. Recording them does not change the model.\n\n"
            "3. FINE-TUNE & EVALUATE\n"
            "After evaluation capture, explicitly start up to two epochs of local LoRA training on your earlier confirmed recordings. Development clips select the checkpoint. GPU is preferred when supported, otherwise CPU. The eight evaluation clips then compare the candidate against original and current Rumble.\n\n"
            "4. USE IMPROVED MODEL\n"
            "Only a candidate that passes evaluation can be activated, and only with your approval. Until then the active model stays unchanged. Original weights remain available for rollback in Model.\n\n"
            "No uploads or model downloads. Back to recordings cancels this run, not your saved practice recordings.\n\n"
        )
        if use_saved_evaluation:
            self.plan_text = (
                "TRAIN FROM SAVED AUDIO AND CORRECTIONS\n"
                "Confirmed audio/text pairs update actual local Rumble audio/decoder LoRA weights. "
                "No new recordings are needed. Separate saved command contexts are held out for "
                "development and final evaluation; evaluation audio is NEVER used to train weights.\n\n"
                "Development loss selects the checkpoint. Eight evaluation clips, including four "
                "broad-coverage clips, compare original/current/candidate raw recognition without "
                "hints or text replacements. Existing pace labels are retained, never invented. "
                "A passing candidate must not regress in any measured pace or broad-coverage check.\n\n"
                "Manual mode: choose Fine-tune & evaluate, then optionally activate a passing improvement. "
                "Automatic voice learning is on by default in Speech model > Model; it waits until "
                "DOSBox and settings are closed and needs neither this wizard nor further confirmation.\n\n"
            )
        if not self.problem:
            self.plan_text += (
                f"DATA READY: {len(dataset['train'])} clips for weight updates; "
                f"{len(dataset['development'])} for checkpoint selection; "
                f"8 {'saved' if use_saved_evaluation else 'new'} clips for evaluation only.\n\n"
            )
            for name, rows in dataset.items():
                self.plan_text += name.upper() + "\n" + "\n".join(row["reference"] for row in rows) + "\n\n"
            if self.final is not None:
                self.plan_text += "EVALUATION ONLY - NEVER TRAINED\n" + "\n".join(item["text"] for item in self.final.reserved)
        self._plan_signature = ""
        self._capture_signature: Any = None
        self.capture_page.columnconfigure(0, weight=1)
        self.capture_page.rowconfigure(2, weight=1, minsize=44)
        self.cue, self.prompt, self.reference = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.cue_label = ttk.Label(self.capture_page, textvariable=self.cue, style="Guide.Cue.TLabel", wraplength=700)
        self.cue_label.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(self.capture_page, textvariable=self.prompt, style="Guide.Title.TLabel", wraplength=700).grid(row=1, column=0, columnspan=2, sticky="ew", pady=2)
        self.capture_output = tk.Text(self.capture_page, height=2, width=40, wrap="word", state="disabled", font=("Segoe UI", 9),
                                      background="#ffffff", foreground="#25364c", borderwidth=0, padx=4, pady=4)
        self.capture_output.grid(row=2, column=0, sticky="nsew")
        capture_scroll = ttk.Scrollbar(self.capture_page, command=self.capture_output.yview)
        capture_scroll.grid(row=2, column=1, sticky="ns")
        self.capture_output.configure(yscrollcommand=capture_scroll.set)
        form = ttk.Frame(self.capture_page, style="Guide.Plain.TFrame")
        self.capture_form = form
        form.grid(row=3, column=0, columnspan=2, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="You said:", style="Guide.Body.TLabel").grid(row=0, column=0, padx=(0, 4))
        self.reference_entry = ttk.Entry(form, textvariable=self.reference)
        self.reference_entry.grid(row=0, column=1, sticky="ew")
        self.listen_button = ttk.Button(form, text="Listen", command=lambda: review_action(root, self.listen))
        self.listen_button.grid(row=0, column=2, padx=(4, 0))
        corrections = ttk.Frame(self.capture_page, style="Guide.Plain.TFrame")
        self.capture_corrections = corrections
        corrections.grid(row=4, column=0, columnspan=2, sticky="ew")
        self.accept_button = ttk.Button(corrections, text="Confirm & next", style="Guide.Primary.TButton", command=lambda: review_action(root, self.confirm))
        self.retry_button = ttk.Button(corrections, text="Rerecord", style="Guide.Secondary.TButton", command=lambda: review_action(root, self.rerecord))
        self.accept_button.grid(row=0, column=0, padx=(0, 4))
        self.retry_button.grid(row=0, column=1)
        toolbar = ttk.Frame(self.window, padding=(12, 2))
        toolbar.grid(row=3, column=0, sticky="ew")
        self.record_button = ttk.Button(toolbar, text="Record 8 evaluation clips", style="Guide.Primary.TButton", command=lambda: review_action(root, self.record))
        self.train_button = ttk.Button(toolbar, text="Fine-tune & evaluate", style="Guide.Primary.TButton", command=lambda: review_action(root, self.train))
        self.activate_button = ttk.Button(toolbar, text="Use improved model", style="Guide.Primary.TButton", command=lambda: review_action(root, self.use_candidate))
        for button in (self.record_button, self.train_button, self.activate_button):
            button.grid(row=0, column=0, sticky="w")
            button.grid_remove()
        self.back_button = ttk.Button(toolbar, text="Back to recordings", style="Guide.Secondary.TButton", command=lambda: review_action(root, self.close))
        self.back_button.grid(row=0, column=1, padx=(8, 0), sticky="w")
        if self.dialog is not None:
            self.dialog.protocol("WM_DELETE_WINDOW", self.close)
        claimed = False
        try:
            collection.cancel()
            claimed = True
        finally:
            if not claimed:
                self.active = False
                self.restore_view()
        collection.training = self
        collection.active, collection.state = True, "training"
        collection.runtime.automatic_recording.set()
        self.refresh()
        if self.dialog is not None:
            self.dialog.deiconify()
            self.dialog.lift()

    def reserve_prompts(self) -> None:
        if self.reserved or self.final is None:
            return
        previous_seen, state = self.collection.seen.copy(), self.collection.state
        saved = False
        try:
            self.collection.seen.update(item["text"] for item in self.final.reserved)
            self.collection.state = self.previous_state
            self.collection._checkpoint()
            saved = True
        finally:
            self.collection.state = state
            if not saved:
                self.collection.seen = previous_seen
        self.reserved = True

    def record(self) -> None:
        if self.final is None or self.process is not None or self.suspended:
            raise TrainingError(self.problem or "Evaluation capture is not available while training.")
        if self.final.active:
            self.capture_action(self.final.cancel)
        else:
            self.reserve_prompts()
            self.capture_action(lambda: self.final.start(self.collection.game, "Raw recognition"))
        self.show_page(self.capture_page)

    def show_page(self, page: ttk.Frame) -> None:
        from dosbox_voice.guided_ui import SummaryCard
        self.visible_page = page
        for child in self.surface.winfo_children():
            if child is page:
                child.grid(row=0, column=0, sticky="new" if isinstance(child, SummaryCard) and not child.expanded else "nsew")
            else:
                child.grid_remove()

    def capture_action(self, action: Callable[[], Any]) -> None:
        self.stop_playback()
        action()
        self.refresh()

    def confirm(self) -> None:
        final = self.final
        if final is None:
            raise TrainingError("Evaluation capture is not ready.")
        self.capture_action(lambda: final.accept(self.reference.get()))

    def rerecord(self) -> None:
        if self.final is None:
            raise TrainingError("Evaluation capture is not ready.")
        self.capture_action(self.final.rerecord)

    def listen(self) -> None:
        from dosbox_voice.review_ui import play_recording
        if self.final is None or self.final.state != "review" or self.final.recording is None:
            raise PreviewError("Wait for an evaluation recording that needs confirmation.")
        play_recording(self.final.recording)
        self._playing = True

    def stop_playback(self) -> None:
        from dosbox_voice.review_ui import stop_recording_playback
        if self._playing:
            stop_recording_playback()
            self._playing = False

    def restore_view(self) -> None:
        self.window.destroy()
        for widget in self.covered:
            if widget.winfo_exists():
                widget.grid()

    @property
    def evaluation_ready(self) -> bool:
        return bool(self.request.get("dataset", {}).get("final")) or self.final is not None and self.final.completed

    def train(self) -> None:
        if not self.evaluation_ready or self.process is not None or self.suspended:
            raise TrainingError("Eight independent evaluation recordings must be available before starting training.")
        self.stop_playback()
        self.reserve_prompts()
        final_rows = self.request["dataset"].get("final", []).copy()
        for index, item in enumerate(self.final.evidence if self.final is not None and not final_rows else []):
            recording = self.final.store.load(item["key"])
            final_rows.append({
                "key": item["key"], "store": str(self.final.store.root),
                "sha256": self.final.store.metadata(item["key"])["sha256"],
                "reference": recording.reference, "profile": asdict(recording.profile), "broad": index >= 4,
                **({"tempo_condition": recording.tempo.condition} if recording.tempo is not None else {}),
            })
        if len(final_rows) != 8:
            raise TrainingError("Reserved evaluation requires exactly eight accepted examples.")
        self.request["dataset"]["final"] = final_rows
        if not messagebox.askokcancel(
            "Start actual Rumble fine-tuning?",
            f"Use {len(self.request['dataset']['train'])} verified training clips and "
            f"{len(self.request['dataset']['development'])} development clips; the eight "
            f"{'saved' if self.saved_evaluation else 'new'} clips are evaluation only.\n\n"
            "Update local audio/decoder LoRA weights for at most two epochs, then evaluate. Prefer supported GPU; otherwise CPU. "
            "Your active model stays unchanged until you approve a passing candidate. Start?",
            parent=self.window,
        ):
            return
        request_path = self.run / "request.json"
        atomic_json(request_path, self.request)
        self.restore_preview = self.collection.runtime.preview_mode.is_set()
        self.collection.runtime.suspend_for_benchmark()
        self.suspended = True
        self.message.set("Waiting for voice input/model resources to exit before local training...")
        self.show_page(self.plan_page)
        self.refresh()

    def poll(self) -> None:
        if not self.active:
            return
        if self.collection.runtime.quitting:
            self.close()
            return
        if not self.suspended:
            if self.final is not None and self.process is None:
                if self.final.active or self.final.completed:
                    self.reserve_prompts()
                self.final.poll()
            self.collection.runtime.automatic_recording.set()
        elif self.process is None and self.collection.runtime.worker is None:
            command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "dosbox_voice"]
            self.log = (self.run / "worker.log").open("w", encoding="utf-8")
            self.process = subprocess.Popen(
                command + ["--training-worker", str(self.run / "request.json")],
                stdout=self.log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if self.process is not None:
            status_path = self.run / "status.json"
            data = None
            if status_path.exists():
                data = read_json(status_path)
                self.message.set(data["message"])
            if self.process.poll() is not None and self.suspended:
                self.log.close()
                self.suspended = False
                self.resume_runtime()
                if data is None or data["state"] not in ("validated", "rejected", "error"):
                    self.message.set(f"Training worker failed (exit {self.process.returncode}). See {self.run / 'worker.log'}.")
        self.refresh()

    def refresh(self) -> None:
        finished = self.process is not None and self.process.poll() is not None
        result = ""
        if finished and (self.run / "status.json").exists():
            result = read_json(self.run / "status.json")["state"]
        if result == "validated":
            stage = "STEP 4 OF 4 - candidate passed; activation is optional"
        elif finished:
            stage = "RESULT - active model unchanged; review details below"
        elif self.suspended or self.process is not None:
            stage = "STEP 3 OF 4 - updating/evaluating local adapter weights"
        elif self.evaluation_ready:
            stage = "STEP 3 OF 4 - ready to start actual weight updates"
        else:
            stage = "STEP 2 OF 4 - evaluation audio only; no weight updates"
        self.step.set("NOT READY - see the explanation below" if self.problem else stage)
        plan_text = self.message.get() + "\n\n" + self.plan_text
        if plan_text != self._plan_signature:
            self._plan_signature = plan_text
            self.plan_page.set_details(plan_text)
        if self.problem:
            title, body = "Fine-tuning is not ready", "Open details for the missing requirements. Your saved recordings and active model are unchanged."
        elif result == "validated":
            title, body = "Candidate passed evaluation", "You decide whether to use it. Your original model remains available for rollback."
        elif result == "rejected":
            title, body = "Candidate did not improve enough", "Keep your current model. The independent check did not pass, so activation is unavailable."
        elif finished:
            title, body = "Training could not finish", "Your active model is unchanged. Open details for the error."
        elif self.process is not None:
            title, body = "Training and testing the candidate", "Local training and evaluation are in progress. Activation still requires your approval."
        elif self.suspended:
            title, body = "Preparing local training", "Waiting for the current model to release its resources. Your active model remains unchanged."
        elif self.evaluation_ready:
            title, body = "Ready for actual weight updates", "Use the saved training clips to fine-tune, then compare on the eight independent recordings."
        else:
            title, body = "Record an independent check", "Eight new clips will test the trained model. They are kept out of weight training."
            if self.tempo_evaluation:
                body = "Four natural, two faster and two varied-pace clips test transfer to new words. None train weights."
        self.plan_page.title.set(title)
        self.plan_page.body.set(body)
        dataset = self.request.get("dataset", {})
        self.plan_page.set_metrics((
            (str(len(dataset.get("train", []))), "Training clips"),
            (str(len(dataset.get("development", []))), "Development"),
            (f"{len(self.request.get('dataset', {}).get('final', [])) if self.saved_evaluation else len(self.final.evidence) if self.final is not None else 0}/8", "Evaluation saved"),
        ))
        self.plan_page.note.set(
            self.message.get() if self.suspended or result in ("validated", "rejected")
            else "No candidate was activated." if finished
            else "No weights update until you choose Fine-tune & evaluate."
        )
        self.plan_page.busy(self.suspended)
        if self.final is None or self.final.completed or self.process is not None or self.suspended or self.visible_page is None:
            self.show_page(self.plan_page)
        can_capture = self.final is not None and self.process is None and not self.suspended and not self.final.completed
        for button in (self.record_button, self.train_button, self.activate_button):
            button.grid_remove()
            button.state(["disabled"])
        if result == "validated":
            self.activate_button.grid()
            self.activate_button.state(["!disabled"])
        elif self.evaluation_ready:
            self.train_button.grid()
            self.train_button.state(["!disabled"] if self.process is None and not self.suspended else ["disabled"])
        else:
            if not self.problem:
                self.record_button.grid()
            self.record_button.configure(text=(
                "Pause evaluation" if self.final is not None and self.final.active
                else "Resume evaluation" if self.final is not None and self.final.round
                else "Record 8 evaluation clips"
            ))
            self.record_button.state(["!disabled"] if can_capture else ["disabled"])
        self.back_button.configure(text="Cancel fine-tuning" if self.suspended else "Back to recordings")
        reviewing = can_capture and self.final is not None and self.final.state == "review"
        self.record_button.configure(style="Guide.Secondary.TButton" if reviewing else "Guide.Primary.TButton")
        for panel in (self.capture_form, self.capture_corrections):
            if reviewing:
                panel.grid()
            else:
                panel.grid_remove()
        for button in (self.accept_button, self.retry_button, self.listen_button, self.reference_entry):
            button.state(["!disabled"] if reviewing else ["disabled"])
        if self.final is not None:
            final = self.final
            count = len(final.evidence)
            if final.completed:
                self.cue.set("EVALUATION COMPLETE - 8/8 saved")
            elif final.state == "recording":
                self.cue.set(f"EVAL {final.index + 1}/8 - RECORDING")
            elif final.state == "countdown":
                self.cue.set(f"EVAL {final.index + 1}/8 - " + (
                    final.message if final.message.startswith("Starts in") else "wait for RECORDING"
                ))
            elif final.state == "transcribing":
                self.cue.set(f"EVAL {final.index + 1}/8 - PROCESSING")
            elif final.state == "review":
                self.cue.set(f"EVAL {final.index + 1}/8 - CONFIRM WORDS")
            else:
                self.cue.set(f"EVALUATION ONLY - {count}/8 saved")
            if not final.completed and self.tempo_evaluation:
                from dosbox_voice.tempo_diagnostics import INSTRUCTIONS
                current = final.prompts[final.index] if final.round else final.reserved[0]
                self.cue.set(self.cue.get() + " | " + INSTRUCTIONS[current["tempo_condition"]])
            prompt = final.prompt if final.round else final.reserved[0]["text"]
            self.prompt.set(prompt)
            signature = (final.state, final.index, final.raw_text, final.message)
            if signature != self._capture_signature:
                self._capture_signature = signature
                self.reference.set(prompt if reviewing else "")
                text = f"Heard: {final.raw_text or '(Waiting for your recording)'}"
                if final.state == "review" or final.state == "error":
                    text += "\n" + final.message
                if final.state == "review" and final.recording is not None and not final.recording.error:
                    for difference in alignment(prompt, final.raw_text, command_words):
                        text += f"\nDifference: {difference['expected'] or '(extra words)'} -> {difference['heard'] or '(omitted)'}"
                        note = spelling_note(difference["expected"], difference["heard"])
                        if note:
                            text += "\n" + note
                self.capture_output.configure(state="normal")
                self.capture_output.delete("1.0", "end")
                self.capture_output.insert("1.0", text)
                self.capture_output.configure(state="disabled")
            self.cue_label.configure(style="Guide.Recording.TLabel" if final.state == "recording" else "Guide.Wait.TLabel" if final.state == "countdown" else "Guide.Cue.TLabel")

    def resume_runtime(self) -> None:
        self.collection.runtime.resume_after_benchmark()
        if not self.collection.runtime.quitting:
            self.collection.runtime.set_test_mode(self.restore_preview and self.root.state() in ("normal", "zoomed"))

    def use_candidate(self) -> None:
        if self.process is None or self.process.poll() is None:
            raise TrainingError("Wait for training and evaluation to finish.")
        data = read_json(self.run / "status.json")
        if data["state"] != "validated":
            raise TrainingError("The candidate did not pass raw evaluation.")
        if messagebox.askokcancel(
            "Activate trained Rumble?",
            "Save the validated LoRA version and restart local recognition? Original weights remain intact. "
            "Blank the Trained Rumble version field in Model to roll back. Unsaved model settings must be resolved first.",
            parent=self.window,
        ):
            self.close()
            self.activate(self.id)

    def close(self) -> None:
        if not self.active:
            return
        try:
            self.stop_playback()
            if self.final is not None:
                self.final.cancel()
        finally:
            if self.process is not None and self.process.poll() is None:
                (self.run / "cancel").touch()
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            if self.log is not None and not self.log.closed:
                self.log.close()
            if self.suspended:
                self.resume_runtime()
                self.suspended = False
            self.active = False
            self.collection.runtime.automatic_recording.clear()
            self.collection.training = None
            self.collection.active = False
            self.collection.state, self.collection.completed = self.previous_state, self.previous_completed
            self.collection.message = "Fine-tuning closed. Practice recordings/progress are retained; active model unchanged unless you chose activation."
            self.restore_view()
