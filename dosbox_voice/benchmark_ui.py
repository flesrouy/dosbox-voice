from __future__ import annotations

import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from tkinter import messagebox, ttk
from typing import Any

from dosbox_voice.benchmark import PROMPTS
from dosbox_voice.benchmark_models import PROFILES, Readiness, readiness
from dosbox_voice.action_toolbar import ActionToolbar


class BenchmarkView:
    def __init__(self, page: ttk.Frame) -> None:
        frame = ttk.Frame(page, style="Card.TFrame")
        frame.pack(fill="both", expand=True)
        self.message = tk.StringVar()
        self.location = tk.StringVar()
        self.recording_set = tk.StringVar(value="No recording set open")
        self.prompt = tk.StringVar()
        self.reference = tk.StringVar()
        self._readiness = {
            profile.key: Readiness(False, False, "Checking local model availability...")
            for profile in PROFILES
        }
        self._availability_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-availability")
        self._availability_future: Future[dict[str, Readiness]] | None = None
        self._initial_availability = True
        self._availability_poll: str | None = None
        self._availability_closed = False
        self.frame = frame
        self.selected = {
            profile.key: tk.BooleanVar(
                value=False,
            ) for profile in PROFILES
        }
        self.mode = tk.StringVar(value="Quick: 1 pass")
        self.comparison_hint = tk.StringVar()
        self.buttons: dict[str, ttk.Button] = {}
        self.action_buttons: dict[str, list[ttk.Button]] = {}
        self.toolbars: list[ActionToolbar] = []
        self._revision: tuple[Any, ...] | None = None
        self._report: Any = None
        self._statuses: dict[str, tk.StringVar] = {}
        self._wizard_visible = False
        self._last_state: str | None = None

        def toolbar(
            parent: ttk.Frame,
            groups: tuple[tuple[tuple[str, str], ...], ...],
            description: str, primary: str | None = None,
        ) -> ActionToolbar:
            control = ActionToolbar(parent, groups, description=description, primary=primary)
            self.toolbars.append(control)
            for key, button in control.buttons.items():
                self.buttons.setdefault(key, button)
                self.action_buttons.setdefault(key, []).append(button)
            return control

        self.status = tk.Text(
            frame, height=2, wrap="word", font=("Segoe UI", 9),
            background="#ffffff", foreground="#526174", borderwidth=0, state="disabled",
        )
        self.status.pack(fill="x", padx=8, pady=(4, 0))
        self.tabs = ttk.Notebook(frame, style="Benchmark.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        self.recordings_page = ttk.Frame(self.tabs, padding=(8, 0), style="Card.TFrame")
        self.comparison_page = ttk.Frame(self.tabs, padding=(8, 0), style="Card.TFrame")
        self.tabs.add(self.recordings_page, text="Recordings")
        self.tabs.add(self.comparison_page, text="Comparison")

        capture = ttk.Frame(self.recordings_page, style="Card.TFrame")
        capture.pack(side="bottom", fill="x")
        self.recording_toolbar = toolbar(
            capture,
            ((("start", "Start session"), ("new", "New recordings"),
              ("open", "Open recordings"), ("delete", "Delete recordings")),
             (("previous", "Previous prompt"), ("next", "Next prompt")),
             (("record", "Record / rerecord"), ("stop", "Stop"),
              ("play", "Listen"), ("accept", "Accept & next"))),
            "Recording sets | Prompt navigation | Capture",
        )
        toolbar(
            self.recordings_page,
            ((("wizard", "Read prompts automatically"),),
             (("pause_wizard", "Pause reading"), ("cancel", "Cancel & release resources"))),
            "Read after the countdown, then pause for 1.5 seconds.", "wizard",
        )
        self.prompt_label = ttk.Label(
            self.recordings_page, textvariable=self.prompt, style="Field.TLabel", wraplength=480,
        )
        self.prompt_label.pack(anchor="w", fill="x", pady=(2, 4))
        ttk.Label(self.recordings_page, text="Reference (edit only if you read different words)",
                  style="Help.TLabel").pack(anchor="w")
        self.reference_entry = ttk.Entry(self.recordings_page, textvariable=self.reference)
        self.reference_entry.pack(fill="x", pady=4)

        set_bar = ttk.Frame(self.comparison_page, style="Card.TFrame")
        set_bar.pack(fill="x", pady=(4, 0))
        ttk.Label(set_bar, textvariable=self.recording_set, style="Help.TLabel").pack(
            side="left", fill="x", expand=True,
        )
        ttk.Button(
            set_bar, text="Recording info", style="Path.TButton",
            command=lambda: messagebox.showinfo(
                "Local recordings", self.location.get()
                + "\n\nRecordings stay on this PC until deleted. No benchmark sends keys.",
                parent=page.winfo_toplevel(),
            ),
        ).pack(side="right", padx=(8, 0))
        toolbar(
            self.comparison_page,
            ((("open", "Open recordings"),),
             (("compare", "Compare recordings"), ("export", "Export JSON / CSV"),
              ("cancel", "Cancel & release resources"))),
            "Choose models, then compare. Gameplay input stops automatically before replay.", "compare",
        )
        options = ttk.Frame(self.comparison_page, style="Card.TFrame")
        options.pack(fill="x", pady=(0, 4))
        self.models_button = ttk.Button(
            options, style="Secondary.TButton", command=self._show_models,
        )
        self.models_button.pack(side="left")
        self.prepare_button = ttk.Button(
            options, text="Prepare models", style="Secondary.TButton",
        )
        self.buttons.setdefault("prepare", self.prepare_button)
        self.action_buttons.setdefault("prepare", []).append(self.prepare_button)
        self.mode_choice = ttk.Combobox(
            options, textvariable=self.mode, state="readonly", width=14,
            values=("Quick: 1 pass", "Full: 3 passes"),
        )
        self.mode_choice.pack(side="left", padx=8)
        self.details_button = ttk.Button(
            options, text="Show details", style="Secondary.TButton", command=self._toggle_details,
        )
        self.details_button.pack(side="right")
        self._model_count()
        self.comparison_note = ttk.Label(
            self.comparison_page, textvariable=self.comparison_hint,
            style="Help.TLabel", wraplength=480,
        )
        self.comparison_note.pack(fill="x", pady=(0, 4))

        self.models_window = tk.Toplevel(page)
        self.models_window.withdraw()
        self.models_window.title("Benchmark models")
        self.models_window.transient(page.winfo_toplevel())
        self.models_window.geometry("560x480")
        self.models_window.minsize(420, 300)
        self.models_window.protocol("WM_DELETE_WINDOW", self.models_window.withdraw)
        model_actions = ttk.Frame(self.models_window, padding=8, style="Card.TFrame")
        model_actions.pack(side="bottom", fill="x")
        toolbar(
            model_actions,
            ((("refresh", "Check model availability"), ("prepare", "Prepare selected models")),),
            "Select models, then prepare. Downloads require confirmation.", "prepare",
        )
        models = ttk.Frame(self.models_window, style="Card.TFrame")
        models.pack(fill="both", expand=True)
        model_canvas = tk.Canvas(models, background="#ffffff", highlightthickness=0)
        model_scroll = ttk.Scrollbar(models, orient="vertical", command=model_canvas.yview)
        model_scroll.pack(side="right", fill="y")
        model_canvas.pack(side="left", fill="both", expand=True)
        model_canvas.configure(yscrollcommand=model_scroll.set)
        model_list = ttk.Frame(model_canvas, padding=8, style="Card.TFrame")
        window = model_canvas.create_window((0, 0), window=model_list, anchor="nw")
        model_list.bind("<Configure>", lambda event: model_canvas.configure(
            scrollregion=model_canvas.bbox("all"),
        ))
        model_canvas.bind("<Configure>", lambda event: model_canvas.itemconfigure(
            window, width=event.width,
        ))
        self.models_window.bind("<MouseWheel>", lambda event: (
            model_canvas.yview_scroll(-int(event.delta / 120), "units")
            if str(event.widget).startswith(str(model_canvas)) else None
        ))
        self.checks = []
        for profile in PROFILES:
            check = ttk.Checkbutton(
                model_list, text=profile.label, variable=self.selected[profile.key],
                style="Card.TCheckbutton", command=self._model_count,
            )
            check.pack(anchor="w")
            self.checks.append(check)
            status = tk.StringVar(value=self._readiness[profile.key].message)
            self._statuses[profile.key] = status
            ttk.Label(model_list, textvariable=status, style="Help.TLabel", wraplength=480).pack(
                anchor="w", fill="x", padx=24, pady=(0, 4),
            )
        results_area = ttk.Frame(self.comparison_page, style="Card.TFrame")
        results_area.pack(fill="both", expand=True)
        results_area.columnconfigure(0, weight=1)
        results_area.rowconfigure(0, weight=1)
        results_area.rowconfigure(1, weight=0)
        table = ttk.Frame(results_area, style="Card.TFrame")
        table.grid(row=0, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.results = ttk.Treeview(
            table, columns=("wer", "exact", "median", "p95", "target"),
            displaycolumns=("wer", "exact"), height=len(PROFILES),
        )
        scale = float(page.tk.call("tk", "scaling")) / (96 / 72)
        self.results.heading("#0", text="Model / status")
        self.results.column("#0", width=round(280 * scale), minwidth=round(180 * scale))
        for key, title, width in (
            ("wer", "Word errors", 100), ("exact", "Commands matched", 140),
            ("median", "Median", 75), ("p95", "p95", 75), ("target", "Under 2s", 80),
        ):
            self.results.heading(key, text=title)
            self.results.column(
                key, width=round(width * scale), minwidth=round(width * scale),
                anchor="e", stretch=False,
            )
        self.results.grid(row=0, column=0, sticky="nsew")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.results.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical = ttk.Scrollbar(table, orient="vertical", command=self.results.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        self.results.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.results.bind("<Configure>", self._fit_model_column)
        self.details_frame = ttk.Frame(results_area, style="Card.TFrame")
        self.details_frame.grid(row=1, column=0, sticky="nsew")
        self.details_frame.grid_remove()
        self.details = tk.Text(
            self.details_frame, height=3, wrap="word", font=("Segoe UI", 10),
            background="#eef1f5", state="disabled",
        )
        details_scroll = ttk.Scrollbar(
            self.details_frame, orient="vertical", command=self.details.yview,
        )
        details_scroll.pack(side="right", fill="y")
        self.details.pack(side="left", fill="both", expand=True)
        self.details.configure(yscrollcommand=details_scroll.set)
        self.results.bind("<<TreeviewSelect>>", self._details)

        self.recordings_page.bind("<Configure>", lambda event: self.prompt_label.configure(
            wraplength=max(160, event.width - 16),
        ))
        self.comparison_page.bind("<Configure>", lambda event: self.comparison_note.configure(
            wraplength=max(160, event.width - 16),
        ))
        frame.bind("<Destroy>", self._close_availability, add="+")
        for check in self.checks:
            check.state(["disabled"])
        for button in (*self.action_buttons["prepare"], self.buttons["compare"]):
            button.state(["disabled"])
        self.refresh()

    def _model_count(self) -> None:
        self.models_button.configure(text=f"Models ({len(self.keys())} selected)...")

    def _fit_model_column(self, event: Any = None) -> None:
        numeric_width = sum(
            self.results.column(key, "width") for key in self.results["displaycolumns"]
        )
        width = max(
            self.results.column("#0", "minwidth"),
            self.results.winfo_width() - numeric_width - 4,
        )
        if self.results.column("#0", "width") != width:
            self.results.column("#0", width=width)

    def _close_availability(self, event: tk.Event) -> None:
        if event.widget is not self.frame:
            return
        self._availability_closed = True
        if self._availability_poll is not None:
            self.frame.after_cancel(self._availability_poll)
            self._availability_poll = None
        self._availability_worker.shutdown(wait=False, cancel_futures=True)

    def _poll_availability(self) -> None:
        self._availability_poll = None
        future = self._availability_future
        if self._availability_closed or future is None:
            return
        if not future.done():
            self._availability_poll = self.frame.after(50, self._poll_availability)
            return
        self._availability_future = None
        self._readiness = future.result()
        for profile in PROFILES:
            self._statuses[profile.key].set(self._readiness[profile.key].message)
            if self._initial_availability:
                self.selected[profile.key].set(profile.beam != 5 and self._readiness[profile.key].can_compare)
        self._initial_availability = False
        self._model_count()

    def _show_models(self) -> None:
        self.models_window.deiconify()
        self.models_window.lift()

    def _toggle_details(self) -> None:
        if self.details_frame.winfo_manager():
            self.details_frame.grid_remove()
            self.details_frame.master.rowconfigure(1, weight=0)
            self.details_button.configure(text="Show details")
        else:
            self.details_frame.grid()
            self.details_frame.master.rowconfigure(1, weight=1)
            self.details_button.configure(text="Hide details")

    def keys(self) -> list[str]:
        return [profile.key for profile in PROFILES if self.selected[profile.key].get()]

    def refresh(self) -> None:
        if self._availability_closed or self._availability_future is not None:
            return
        self._availability_future = self._availability_worker.submit(
            lambda: {profile.key: readiness(profile.key) for profile in PROFILES},
        )
        for status in self._statuses.values():
            status.set("Checking local model availability...")
        self._availability_poll = self.frame.after(50, self._poll_availability)

    def _details(self, event: Any = None) -> None:
        selected = self.results.selection()
        text = ""
        if selected and self._report is not None:
            model = self._report["models"][int(selected[0])]
            warmup = (
                f"{model['warmup_seconds']:.2f}s" if "warmup_seconds" in model
                else "not run (quick comparison)"
            )
            text = (
                f"{model['profile']}\nRuntime: {model.get('runtime', {})}\n"
                f"Corpus: {self._report['corpus_identity']}\n"
                f"Load: {model.get('load_seconds', 0):.2f}s; "
                f"warm-up: {warmup}\n"
                "Same audio; case/punctuation ignored, numbers zero-twenty normalized. "
                f"{self._report.get('latency', 'Warm replay timing; command target is 2s.')}\n"
            )
            if model["error"]:
                text += f"FAILED: {model['error']}\n"
            for row in model["rows"]:
                text += (
                    f"\n{row['prompt']} ({row['duration_seconds']:.2f}s audio)\n"
                    f"Reference: {row['reference']}\nHeard: {row['transcript']}\n"
                    f"WER: {row['wer']:.1%}; "
                    f"errors: {'; '.join(row['score']['errors']) or 'none'}\n"
                    f"Passes: {row['seconds']}\n"
                )
                if len(set(row["repeated_transcripts"])) > 1:
                    text += f"Variable outputs: {row['repeated_transcripts']}\n"
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", text)
        self.details.configure(state="disabled")

    def update(self, controller: Any, *, startup_ready: bool) -> None:
        if self._last_state == "preparing models" and controller.state in ("ready", "error"):
            self.refresh()
        self._last_state = controller.state
        self._model_count()
        if self.message.get() != controller.message:
            self.message.set(controller.message)
            self.status.configure(state="normal")
            self.status.delete("1.0", "end")
            self.status.insert("end", controller.message)
            self.status.configure(state="disabled")
        microphone = controller.runtime.config.audio.device
        self.location.set(
            f"Storage: {controller.corpus.directory if controller.corpus else controller.root}\n"
            f"Saved microphone: {microphone if microphone is not None else 'Windows default'}; mono 16 kHz"
        )
        count = len(controller.corpus.manifest["recordings"]) if controller.corpus else 0
        self.recording_set.set(
            f"Recordings: {count} / {len(PROMPTS)}" if controller.corpus
            else "No recording set open"
        )
        if controller.wizard and not self._wizard_visible:
            self.tabs.select(self.recordings_page)
        self._wizard_visible = controller.wizard
        revision = (controller.revision, controller.index)
        if revision != self._revision:
            prompt = PROMPTS[controller.index]
            self.prompt.set(f"{controller.index + 1} / {len(PROMPTS)}: {prompt.text}")
            entry = (
                controller.corpus.manifest["recordings"].get(prompt.key, {})
                if controller.corpus else {}
            )
            self.reference.set(entry.get("reference", prompt.text))
            self._revision = revision
        idle = (
            controller.active and not controller.leaving and not controller.wizard
            and controller.state in ("ready", "error") and not controller.busy
        )
        editable = idle or (
            not controller.active and not controller.leaving
            and not controller.busy and not controller.wizard
        )
        runnable = editable and startup_ready
        recorded = (
            controller.clip is not None or controller.corpus is not None
            and PROMPTS[controller.index].key in controller.corpus.manifest["recordings"]
        )
        enabled = {
            "wizard": (not controller.active and startup_ready) or idle,
            "pause_wizard": controller.wizard and not controller.leaving,
            "start": not controller.active and startup_ready,
            "new": idle,
            "open": editable,
            "delete": idle and controller.corpus is not None,
            "previous": idle and controller.index > 0,
            "next": idle and controller.index < len(PROMPTS) - 1,
            "record": idle and controller.corpus is not None,
            "stop": not controller.wizard and controller.state == "recording" and controller.worker is None and not controller.leaving,
            "play": idle and recorded,
            "accept": idle and controller.clip is not None,
            "prepare": runnable,
            "compare": runnable and controller.corpus is not None and controller.corpus.complete,
            "cancel": controller.active and not controller.leaving,
            "refresh": not controller.busy and not controller.wizard, "export": idle and controller.report is not None,
        }
        for key, buttons in self.action_buttons.items():
            for button in buttons:
                button.state(["!disabled"] if enabled[key] else ["disabled"])
        self.buttons["wizard"].configure(
            text="Resume automatic reading" if controller.wizard_paused else "Read prompts automatically",
        )
        checking = self._availability_future is not None
        for check in self.checks:
            check.state(["!disabled"] if editable and not checking else ["disabled"])
        if checking:
            self.buttons["refresh"].state(["disabled"])
        self.reference_entry.state(["!disabled"] if idle else ["disabled"])
        self.mode_choice.configure(state="readonly" if editable else "disabled")
        keys = self.keys()
        blocked = [key for key in keys if not self._readiness[key].can_compare]
        ready = bool(keys) and not blocked
        can_prepare = bool(keys) and all(self._readiness[key].can_prepare for key in keys)
        for button in self.action_buttons["prepare"]:
            button.state(["!disabled"] if runnable and can_prepare and not checking else ["disabled"])
        if blocked and can_prepare:
            if not self.prepare_button.winfo_manager():
                self.prepare_button.pack(side="left", padx=8, before=self.mode_choice)
        else:
            self.prepare_button.pack_forget()
        self.buttons["compare"].state(["!disabled"] if enabled["compare"] and ready and not checking else ["disabled"])
        if not editable:
            note = "Wait for the current benchmark work to finish, or cancel it."
        elif not startup_ready:
            note = "Wait for application startup or gameplay model preparation to finish."
        elif checking:
            note = "Checking local model availability; no model is loaded or downloaded."
        elif controller.corpus is None:
            note = "Open saved recordings or record the prompts before comparing."
        elif not controller.corpus.complete:
            note = f"Accept all {len(PROMPTS)} prompts before comparing ({count} recorded)."
        elif not keys:
            note = "Choose at least one model in Models."
        elif blocked:
            note = (
                "Selected runtimes are unavailable. Deselect them or use a runtime-enabled build."
                if any(not self._readiness[key].can_prepare for key in blocked) else
                "Selected models need weights. Choose Prepare models to confirm their download."
            )
        elif self.mode.get() == "Quick: 1 pass":
            note = "Quick: one replay per prompt; CPU models may run in parallel. GPU-enabled comparisons run sequentially. Accuracy only; latency is not scored."
        else:
            note = "Full: three warm replays per prompt, one model at a time for isolated latency scores."
        report = controller.report
        timing_valid = (
            report.get("timing_valid", report.get("evaluation_mode") != "quick")
            if report is not None else self.mode.get() == "Full: 3 passes"
        )
        displaycolumns = (
            ("wer", "exact", "median", "p95", "target") if timing_valid else ("wer", "exact")
        )
        if tuple(self.results["displaycolumns"]) != displaycolumns:
            self.results.configure(displaycolumns=displaycolumns)
            self._fit_model_column()
        if report is not None and editable and ready and not checking and enabled["compare"]:
            note = (
                "Word errors: lower is better. Commands matched: exact matches, higher is better. "
                + (
                    "Median = typical processing time; p95 = time covering 95% of replays. "
                    "Under 2s = short-command passes meeting the target."
                    if timing_valid else
                    "Quick results do not measure speed; use Full: 3 passes to check the 2-second target."
                )
            )
        self.comparison_hint.set(note)
        self.details_button.state(["!disabled"] if controller.report is not None else ["disabled"])
        if not editable or self._report is not controller.report:
            for toolbar in self.toolbars:
                toolbar._hide_tooltip()
        if self._report is not controller.report:
            self._report = controller.report
            if self._report is None and self.details_frame.winfo_manager():
                self._toggle_details()
            self.results.delete(*self.results.get_children())
            for index, model in enumerate(controller.report["models"] if controller.report else []):
                summary = model.get("summary")
                values: tuple[Any, ...] = ("FAILED", "", "", "", "")
                if summary and not model["error"]:
                    commands = [row for row in model["rows"] if row["command"]]
                    matched = sum(row["exact"] for row in commands)
                    values = (
                        f"{summary['wer']:.1%}",
                        f"{matched}/{len(commands)} ({summary['command_accuracy']:.0%})",
                        f"{summary['median_seconds']:.2f}s" if summary["median_seconds"] is not None else "n/a",
                        f"{summary['p95_seconds']:.2f}s" if summary["p95_seconds"] is not None else "n/a",
                        f"{summary['commands_within_two_seconds']:.0%}"
                        if summary["commands_within_two_seconds"] is not None else "n/a",
                    )
                self.results.insert("", "end", iid=str(index), text=model["profile"]["label"], values=values)
            self._details()
