from __future__ import annotations

import sys
import tkinter as tk
from dataclasses import fields
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from dosbox_voice.app import SpeechPreview
from dosbox_voice.configuration import ALTERNATIVE_MODELS, AppConfig, TranscriptionConfig
from dosbox_voice.mapping import describe_actions
from dosbox_voice.guided_ui import configure_guided_styles, layout_actions, set_grid_visible, wrap_label


PAGES = {
    "hotkey": ("Push to talk", "Your shortcut to voice input", "Hold a key to record. Release it to transcribe."),
    "audio": ("Microphone", "Make yourself heard", "Choose your input device and tune recording quality."),
    "transcription": ("Speech model", "Local speech recognition", "Balance accuracy and speed. Your audio stays on this device."),
    "target": ("Applications", "Choose where voice input goes", "Only explicitly allowed applications can receive keyboard input."),
    "injection": ("Typing", "Control the final keystrokes", "Fine-tune how recognized text reaches your application."),
    "phrases": ("Phrase shortcuts", "Say less. Do more.", "Map spoken phrases to text or keys."),
    "benchmark": ("Benchmark", "Compare voice models", "Read adventure-game prompts once. Compare identical recordings offline."),
    "activity": ("Activity", "See what is happening", "Recording, recognized speech, and runtime diagnostics in one place."),
}

FIELD_COPY = {
    ("hotkey", "combination"): ("Recording shortcut", "Use a key such as f1, or a combination such as ctrl+alt+space."),
    ("hotkey", "suppress"): ("Keep the shortcut out of the game", "Block the shortcut's normal key event. Supports a single key only."),
    ("hotkey", "flag_miss"): ("Flag last utterance as a miss", "Press f8 after a miss to save its audio for review. Confirm what you said to make it eligible for automatic local Rumble learning. Use a different single key, or leave blank to disable flagging."),
    ("audio", "device"): ("Input device", "Leave blank for the Windows default. Otherwise enter a device name or number. Pre-recording uses the WASAPI default when blank; an explicit device must be a WASAPI input."),
    ("audio", "sample_rate"): ("Sample rate (Hz)", "16,000 Hz is recommended for speech recognition."),
    ("audio", "minimum_seconds"): ("Minimum recording (seconds)", "Clips shorter than this are discarded. Default: 0.15."),
    ("audio", "pre_record_enabled"): ("Pre-recording buffer", "Optional: keep recent audio in RAM before pressing the shortcut. Windows shows the microphone in use while armed. Shared mode allows other apps to use it. Pausing releases the microphone. Save to apply."),
    ("audio", "pre_record_ms"): ("Pre-recording duration (ms)", "Keep the last 50–2000 milliseconds before the shortcut. Default: 300. Older background audio is discarded, never transcribed or saved."),
    ("transcription", "model"): ("Speech model", "Whisper: tiny.en/base.en/small.en. rumble: Rumble-2-Flash. moonshine-small: Moonshine English Small Streaming (CPU only). Whisper and Rumble support optional NVIDIA GPU setup."),
    ("transcription", "device"): ("Processing device", "cpu preserves CPU operation. auto selects supported installed GPU hardware, otherwise CPU. cuda requires a compatible NVIDIA GPU. GPU failures are reported, not silently retried."),
    ("transcription", "compute_type"): ("Compute precision", "auto chooses CPU int8/GPU int8_float16 for Whisper and CPU float32/GPU bf16 or fp16 for Rumble. Moonshine: native int8."),
    ("transcription", "language"): ("Recognition language", "Use a language code such as en. Leave blank to detect automatically."),
    ("transcription", "beam_size"): ("Decoding beam size", "Whisper only: 1 favors speed. Higher values explore more possible transcriptions."),
    ("transcription", "vad_filter"): ("Filter non-speech audio", "Whisper only. Usually unnecessary: push to talk already limits the recording."),
    ("transcription", "context"): ("Vocabulary hints", "Rumble only: game-specific names and words, not complete expected answers. Optional; at most 1000 characters."),
    ("transcription", "use_corrections"): ("Use learned command corrections", "Optional for every model. Exact learned misrecognitions are rewritten; free-form dictation can be affected. Ambiguous corrections are skipped. This does not train model weights."),
    ("transcription", "rumble_adapter"): ("Trained Rumble version", "Validated local LoRA identifier from Calibration. Blank restores original Rumble. Changing versions isolates calibration/corrections; save to restart."),
    ("learning", "automatic_fine_tuning"): ("Learn my voice automatically", "Rumble: saved audio and confirmed corrections automatically train a local adapter when enough independent data exists and DOSBox is closed. Passing improvements are applied automatically. No extra recordings or downloads. Disable for manual training only."),
    ("target", "allowed_executables"): ("Allowed executable filenames", "One executable filename per line. Exact filenames only; no wildcards or partial matches."),
    ("injection", "press_enter"): ("Submit after typing", "Append Enter (newline/submit) unless the command already ends with Enter. Disable for no automatic newline; explicit Enter in phrase shortcuts still runs."),
    ("injection", "keep_final_period"): ("Keep final period", "Keep a single final period from speech recognition in free-form typing. Disable to omit it. Other punctuation, ellipses and explicit phrase shortcuts are unchanged. Save to apply."),
    ("injection", "character_delay_ms"): ("Delay between characters (ms)", "Increase this if your emulator misses keystrokes. Default: 30."),
    ("injection", "dry_run"): ("Preview without typing", "Recognize speech and show the result without sending keyboard input."),
    ("injection", "spoken_punctuation"): ("Spoken punctuation", "Optional English commands inside a recording: question mark, forward slash, backslash, open/close parenthesis. Names become symbols, including literal mentions. Whole-recording phrase shortcuts take precedence. Save to apply."),
}

SUGGESTIONS = {
    ("audio", "pre_record_ms"): ("100", "250", "300", "500", "1000", "2000"),
    ("hotkey", "combination"): ("f1", "f9", "ctrl+alt+space"),
    ("transcription", "model"): ("tiny.en", "base.en", "small.en", "tiny", "base", "small", "rumble", "moonshine-small"),
    ("transcription", "device"): ("cpu", "cuda", "auto"),
    ("transcription", "compute_type"): ("auto", "int8", "float16", "bfloat16", "float32", "int8_float16"),
    ("transcription", "language"): ("en", "es", "fr", "de", ""),
}


def desktop_work_area(root: tk.Tk) -> tuple[int, int, int, int]:
    if sys.platform != "win32":
        return (0, 0, root.winfo_screenwidth(), root.winfo_screenheight())
    import ctypes
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("monitor", wintypes.RECT),
            ("work", wintypes.RECT), ("flags", wintypes.DWORD),
        ]

    user = ctypes.WinDLL("user32", use_last_error=True)
    user.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user.MonitorFromWindow.restype = wintypes.HANDLE
    user.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    user.GetMonitorInfoW.restype = wintypes.BOOL
    monitor = user.MonitorFromWindow(root.winfo_id(), 2)
    info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
    if not user.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    rect = info.work
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


class SettingsView:
    """Presentation only; runtime and persistence remain owned by the tray."""

    def __init__(self, root: tk.Tk, config: AppConfig, path: Path, *, force_dry_run: bool) -> None:
        self.root = root
        self.variables: dict[tuple[str, str], Any] = {}
        self.controls: dict[tuple[str, str], tk.Widget] = {}
        self.pages: dict[str, ttk.Frame] = {}
        self.navigation: dict[str, ttk.Button] = {}
        self._baseline: tuple[Any, ...] | None = None
        self._navigation_display: tuple[str, bool] | None = None
        self._scroll_refreshes: dict[tk.Canvas, str] = {}
        self._configure_style()
        configure_guided_styles(root)
        root.configure(background="#f4f6fa")
        left, top, available_width, available_height = desktop_work_area(root)
        width, height = min(820, available_width - 48), min(560, available_height - 96)
        root.geometry(
            f"{width}x{height}+{left + (available_width - width) // 2}"
            f"+{top + (available_height - height) // 2}"
        )
        root.minsize(min(700, width), min(480, height))
        self._normal_minimum = root.minsize()
        scale = float(root.tk.call("tk", "scaling")) / (96 / 72)
        self._benchmark_minimum = (
            min(round(1060 * scale), available_width - 48),
            min(round(640 * scale), available_height - 96),
        )
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)

        rail = ttk.Frame(root, style="Rail.TFrame", padding=(16, 14), width=180)
        rail.grid(row=0, column=0, rowspan=3, sticky="nsew")
        rail.pack_propagate(False)
        ttk.Label(rail, text="DOSBOX\nVOICE", style="Brand.TLabel").pack(anchor="w")
        ttk.Label(rail, text="Local voice. Native input.", style="RailMuted.TLabel").pack(
            anchor="w", pady=(6, 10),
        )
        nav = ttk.Frame(rail, style="Rail.TFrame")
        nav.pack(fill="x")
        ttk.Label(
            rail, text="LOCAL SPEECH ONLY\nNo cloud processing.",
            style="RailMuted.TLabel", justify="left", wraplength=148,
        ).pack(side="bottom", anchor="w", pady=(12, 0))

        header = ttk.Frame(root, padding=(20, 12), style="Surface.TFrame")
        header.grid(row=0, column=1, sticky="ew")
        header.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="Starting")
        self.status_label = ttk.Label(header, textvariable=self.status, style="Status.TLabel")
        self.status_label.grid(row=0, column=0, sticky="w")
        self.mode = ttk.Label(header, style="Muted.TLabel")
        self.mode.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))
        header.bind("<Configure>", lambda event: wrap_label(self.mode, max(180, event.width - 40)))
        self.pause_button = ttk.Button(header, text="Pause", name="pause", style="Secondary.TButton")
        self.pause_button.grid(row=0, column=1, padx=(12, 8))
        ttk.Button(
            header, text="Hide to tray", command=root.withdraw, style="Secondary.TButton",
        ).grid(row=0, column=2)

        self.notebook = ttk.Notebook(root, style="Pages.TNotebook", takefocus=False)
        self.notebook.grid(row=1, column=1, sticky="nsew")
        for section, (name, title, subtitle) in PAGES.items():
            page = ttk.Frame(self.notebook, style="Page.TFrame", padding=(20, 16))
            self.notebook.add(page, text=name)
            self.pages[section] = page
            button = ttk.Button(
                nav, text=name, style="Nav.TButton", command=lambda key=section: self.select(key),
            )
            button.pack(fill="x", pady=2)
            self.navigation[section] = button
            if section == "benchmark":
                page.configure(padding=(12, 0))
                continue
            if section == "transcription":
                page.configure(padding=(12, 0))
                self.speech_notebook = ttk.Notebook(page, style="Benchmark.TNotebook")
                self.speech_notebook.pack(fill="both", expand=True)
                self.speech_pages = {}
                self.speech_headers = {}
                self.speech_bodies = {}
                for key, label, title_text, subtitle_text in (
                    ("model", "Model", "Local speech recognition", "Balance accuracy and speed. Audio stays on this device."),
                    ("test", "Test", "Test your speech", "Preview recognition and keystrokes before sending."),
                    ("calibration", "Calibration", "Calibrate your speech", "Analyze saved speech. Voice learning runs while idle."),
                ):
                    tab = ttk.Frame(self.speech_notebook, style="Page.TFrame")
                    self.speech_notebook.add(tab, text=label)
                    self.speech_pages[key] = tab
                    tab.columnconfigure(0, weight=1)
                    tab.rowconfigure(1, weight=1)
                    heading = ttk.Frame(tab, style="Page.TFrame", padding=(12, 4))
                    heading.grid(row=0, column=0, sticky="ew")
                    title_label = ttk.Label(heading, text=title_text, style="Guide.PageTitle.TLabel", wraplength=500)
                    title_label.pack(anchor="w", fill="x")
                    subtitle_label = ttk.Label(heading, text=subtitle_text, style="Guide.PageSubtitle.TLabel", wraplength=500)
                    subtitle_label.pack(anchor="w", fill="x", pady=(4, 0))
                    heading.bind("<Configure>", lambda event, labels=(title_label, subtitle_label): [
                        wrap_label(label, max(180, event.width - 24)) for label in labels
                    ])
                    self.speech_headers[key] = heading
                    body = ttk.Frame(tab, style="Guide.Card.TFrame", padding=12)
                    body.grid(row=1, column=0, sticky="nsew", padx=12, pady=(4, 8))
                    self.speech_bodies[key] = body
                page = self.speech_bodies["model"]
            else:
                heading = ttk.Label(page, text=title, style="Title.TLabel", wraplength=560)
                heading.pack(anchor="w", fill="x")
                description = ttk.Label(page, text=subtitle, style="Subtitle.TLabel", wraplength=560)
                description.pack(anchor="w", fill="x", pady=(6, 14))
                page.bind("<Configure>", lambda event, labels=(heading, description): [
                    wrap_label(label, max(180, event.width - 40)) for label in labels
                ])
            if section in ("phrases", "activity", "test", "benchmark"):
                continue
            card = self._scrolling_card(page)
            section_config = getattr(config, section)
            for row, field in enumerate(fields(section_config)):
                self._field(card, section, field.name, getattr(section_config, field.name), row)
            if section == "transcription":
                self._field(card, "learning", "automatic_fine_tuning", config.learning.automatic_fine_tuning, len(fields(section_config)))
                preparation = ttk.Frame(card, style="Card.TFrame", padding=(20, 16))
                preparation.grid(row=len(fields(section_config)) + 1, column=0, sticky="ew")
                ttk.Label(preparation, text="Model setup", style="Field.TLabel").pack(anchor="w")
                preparation_help = ttk.Label(
                    preparation,
                    text="Save a changed profile first. Preparation downloads and verifies the "
                    "saved model, then restarts voice input. No automatic runtime downloads.",
                    style="Help.TLabel", wraplength=500,
                )
                preparation_help.pack(anchor="w", fill="x", pady=(6, 12))
                def wrap_preparation(event: tk.Event) -> None:
                    wrap_label(preparation_help, max(180, event.width - 40))
                    wrap_label(self.gpu_status_label, max(180, event.width - 40))
                    canvas = event.widget.master.master
                    if isinstance(canvas, tk.Canvas):
                        self._schedule_scrollregion(canvas)

                preparation.bind("<Configure>", wrap_preparation)
                self.prepare_button = ttk.Button(
                    preparation, text="Prepare saved model", name="prepare",
                    style="Secondary.TButton",
                )
                self.gpu_button = ttk.Button(
                    preparation, text="Download GPU support...", name="gpu",
                    style="Secondary.TButton",
                )
                self.gpu_button.pack(anchor="w", pady=(8, 0))
                self.gpu_status = tk.StringVar(value="Optional NVIDIA runtimes are downloaded only with your confirmation.")
                self.gpu_status_label = ttk.Label(
                    preparation, textvariable=self.gpu_status, style="Help.TLabel",
                    wraplength=430,
                )
                self.gpu_status_label.pack(anchor="w", fill="x", pady=(6, 0))
                self.prepare_button.pack(anchor="w", pady=(8, 0))

        phrase_page = self.pages["phrases"]
        syntax = ttk.Frame(phrase_page, style="Page.TFrame")
        syntax.pack(fill="x", pady=(0, 10))
        ttk.Label(
            syntax, text='"look" = "look<ENTER>"',
            style="Subtitle.TLabel",
        ).pack(side="left")
        ttk.Button(
            syntax, text="Syntax help", style="Secondary.TButton",
            command=lambda: messagebox.showinfo(
                "Phrase shortcut syntax",
                'Enter TOML entries such as:\n"look around" = "look<ENTER>"\n\n'
                "Supports literal text, <ENTER>, <CTRL+s>, and named keys.\n"
                "Speech without a matching phrase is typed normally.", parent=root,
            ),
        ).pack(side="right")
        self.phrases = self._text_editor(phrase_page, name="phrases", height=10)
        self.log = self._text_editor(self.pages["activity"], name="activity", height=10, read_only=True)

        self.test_card = self.speech_bodies["test"]
        self.test_cue = tk.StringVar(value="Waiting for voice input to be ready.")
        self.test_cue_label = ttk.Label(self.test_card, textvariable=self.test_cue, style="Guide.Cue.TLabel")
        self.test_cue_label.pack(fill="x")
        toolbar = ttk.Frame(self.test_card, style="Guide.Plain.TFrame")
        toolbar.pack(fill="x", pady=(12, 12))
        self.record_test_button = ttk.Button(toolbar, text="Record test", style="Guide.Primary.TButton")
        self.stop_test_button = ttk.Button(toolbar, text="Stop", style="Guide.Secondary.TButton")
        self.review_button = ttk.Button(toolbar, text="Review misses", style="Guide.Secondary.TButton")
        for index, button in enumerate((self.record_test_button, self.stop_test_button, self.review_button)):
            button.grid(row=0, column=index, sticky="w")
        self.test_actions = toolbar
        toolbar.bind("<Configure>", lambda event: layout_actions(
            toolbar, [self.record_test_button, self.stop_test_button, self.review_button],
        ))
        send_area = ttk.Frame(self.test_card, style="Guide.Plain.TFrame")
        send_area.pack(side="bottom", fill="x", pady=(12, 0))
        self.test_send_hint = tk.StringVar()
        hint = ttk.Label(send_area, textvariable=self.test_send_hint, style="Guide.Body.TLabel")
        hint.pack(fill="x", pady=(0, 8))
        send_actions = ttk.Frame(send_area, style="Guide.Plain.TFrame")
        send_actions.pack(fill="x")
        self.send_test_button = ttk.Button(send_actions, text="Send to Notepad", style="Guide.Secondary.TButton")
        self.cancel_send_button = ttk.Button(send_actions, text="Cancel send", style="Guide.Secondary.TButton")
        self.test_details_button = ttk.Button(
            send_actions, text="Show details", style="Guide.Quiet.TButton", command=self._toggle_test_details,
        )
        for index, button in enumerate((self.send_test_button, self.cancel_send_button, self.test_details_button)):
            button.grid(row=0, column=index, sticky="w")
        send_actions.bind("<Configure>", lambda event: layout_actions(
            send_actions, [self.send_test_button, self.cancel_send_button, self.test_details_button],
        ))
        self.test_card.bind("<Configure>", lambda event: [
            wrap_label(label, max(180, event.width - 28)) for label in (self.test_cue_label, hint)
        ])
        self.test_output = self._text_editor(
            self.test_card, name="test_preview", height=4, read_only=True, font=("Segoe UI", 10),
        )
        self.test_output.configure(background="#f4f7fb", highlightthickness=0)
        self.test_output.master.configure(padding=0)
        self.test_output.tag_configure("error", foreground="#a82a2a")
        self.test_output.tag_configure("success", foreground="#176244")
        self.test_output.tag_configure("heading", font=("Segoe UI", 10, "bold"))
        self._test_details_expanded = False
        self._test_summary_text = ""
        self._test_detail_text = ""
        self._test_message = ""
        self._test_state = ""
        self._test_display: tuple[Any, ...] | None = None
        from dosbox_voice.benchmark_ui import BenchmarkView
        self.benchmark = BenchmarkView(self.pages["benchmark"])

        footer = ttk.Frame(root, style="Surface.TFrame", padding=(20, 12))
        self.footer = footer
        footer.grid(row=2, column=1, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.feedback = tk.StringVar(value="All changes saved")
        self.feedback_label = ttk.Label(footer, textvariable=self.feedback, style="Muted.TLabel")
        self.feedback_label.grid(row=0, column=0, columnspan=3, sticky="w")
        self.reload_button = ttk.Button(
            footer, text="Reload settings", name="reload", style="Secondary.TButton",
        )
        self.reload_button.grid(row=1, column=1, sticky="se", padx=(12, 10), pady=(8, 0))
        self.save_button = ttk.Button(
            footer, text="Save changes", name="save", style="Primary.TButton",
        )
        self.save_button.grid(row=1, column=2, sticky="se", pady=(8, 0))
        path_button = ttk.Button(
            footer, text="Settings file...", style="Path.TButton",
            command=lambda: messagebox.showinfo("Settings file", str(path), parent=root),
        )
        path_button.grid(row=1, column=0, sticky="sw", pady=(8, 0))

        for variable in self.variables.values():
            variable.trace_add("write", self._update_dirty)
        self._whisper_options = {
            key: getattr(TranscriptionConfig(), key)
            for key in ("device", "compute_type", "language", "beam_size", "vad_filter")
        }
        self._alternate_selected = config.transcription.model in ALTERNATIVE_MODELS
        self._rumble_context = config.transcription.context if config.transcription.model == "rumble" else ""
        self._rumble_adapter = config.transcription.rumble_adapter
        self._previous_model = config.transcription.model
        self._configure_model_controls()
        self.variables[("transcription", "model")].trace_add("write", self._configure_model_controls)
        self._configure_buffer_controls()
        self.variables[("audio", "pre_record_enabled")].trace_add("write", self._configure_buffer_controls)
        self.phrases.bind("<<Modified>>", self._text_modified)
        self.notebook.bind("<<NotebookTabChanged>>", self._sync_navigation)
        self.speech_notebook.bind("<<NotebookTabChanged>>", self._sync_navigation)
        self.select("hotkey")
        self.update_runtime("Starting", paused=False, dry_run=config.injection.dry_run, forced=force_dry_run)
        self.update_test(config, state="idle", message="Waiting for voice input to be ready.",
                         preview=None, ready=False, pending_send=False)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("vista")
        # Keep branded actions and navigation, but use Windows elements for form controls.
        style.element_create("Accent.Button.border", "from", "clam", "Button.border")
        branded_button = [
            ("Accent.Button.border", {"sticky": "nswe", "border": "1", "children": [
                ("Button.focus", {"sticky": "nswe", "children": [
                    ("Button.padding", {"sticky": "nswe", "children": [
                        ("Button.label", {"sticky": "nswe"}),
                    ]}),
                ]}),
            ]}),
        ]
        for name in ("Primary.TButton", "Nav.TButton", "Path.TButton"):
            style.layout(name, branded_button)
        style.configure(".", font=("Segoe UI", 10), foreground="#182230", background="#f4f6fa")
        style.configure("Page.TFrame", background="#f4f6fa")
        style.configure("Surface.TFrame", background="#ffffff")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("Rail.TFrame", background="#172233")
        style.configure("Brand.TLabel", font=("Segoe UI", 15, "bold"), background="#172233", foreground="#ffffff")
        style.configure("RailMuted.TLabel", background="#172233", foreground="#b3bfd0", font=("Segoe UI", 9))
        style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"), background="#f4f6fa")
        style.configure("Subtitle.TLabel", foreground="#526174", background="#f4f6fa")
        style.configure("Field.TLabel", font=("Segoe UI", 10, "bold"), background="#ffffff")
        style.configure("Help.TLabel", background="#ffffff", foreground="#526174", font=("Segoe UI", 9))
        style.configure("Muted.TLabel", background="#ffffff", foreground="#526174")
        style.configure("Warning.TLabel", background="#ffffff", foreground="#825500")
        style.configure("Error.TLabel", background="#ffffff", foreground="#a82a2a")
        style.configure("LiveMode.TLabel", background="#ffffff", foreground="#176244")
        style.configure("PreviewMode.TLabel", background="#ffffff", foreground="#825500")
        style.configure("Path.TButton", background="#ffffff", foreground="#526174",
                        font=("Segoe UI", 8), padding=0, borderwidth=0)
        style.map("Path.TButton", background=[("active", "#ffffff")], foreground=[("active", "#2563eb")])
        style.configure("Status.TLabel", background="#eaf1fc", foreground="#2458a0", padding=(12, 6), font=("Segoe UI", 10, "bold"))
        for name, background, foreground in (
            ("Ready", "#e5f5ed", "#176244"), ("Paused", "#fff2d9", "#825500"),
            ("Error", "#fdeceb", "#a82a2a"),
        ):
            style.configure(f"{name}.Status.TLabel", background=background, foreground=foreground)
        style.configure("TEntry", padding=(8, 6), fieldbackground="#ffffff")
        style.configure("TCombobox", padding=(8, 6), fieldbackground="#ffffff")
        style.configure("Card.TCheckbutton", background="#ffffff", padding=(4, 4))
        style.configure("Primary.TButton", background="#2563eb", foreground="#ffffff",
                        padding=(14, 8), borderwidth=1, bordercolor="#2563eb")
        style.map("Primary.TButton", background=[("disabled", "#dce4f0"), ("pressed", "#1e40af"), ("active", "#1d4ed8")],
                  foreground=[("disabled", "#66758b")],
                  bordercolor=[("disabled", "#dce4f0"), ("focus", "#122e63")])
        style.configure("Secondary.TButton", padding=(12, 8))
        style.map("Secondary.TButton", foreground=[("disabled", "#66758b")])
        style.configure("Toolbar.TFrame", background="#eef2f7")
        style.configure("Toolbar.Toolbutton", padding=(6, 6))
        style.configure("Nav.TButton", background="#172233", foreground="#b3bfd0", anchor="w",
                        font=("Segoe UI", 9), padding=(8, 3), borderwidth=1, bordercolor="#172233")
        style.map("Nav.TButton", background=[("pressed", "#354f74"), ("active", "#26364d")],
                  foreground=[("active", "#ffffff")], bordercolor=[("focus", "#8cb4ed")])
        style.configure("Selected.Nav.TButton", background="#2b4161", foreground="#ffffff")
        style.map("Selected.Nav.TButton", background=[("active", "#354f74")],
                  foreground=[("active", "#ffffff")],
                  bordercolor=[("focus", "#8cb4ed"), ("!focus", "#2b4161")])
        style.layout("Pages.TNotebook.Tab", [])
        style.configure("Pages.TNotebook", borderwidth=0, background="#f4f6fa",
                        bordercolor="#f4f6fa", lightcolor="#f4f6fa", darkcolor="#f4f6fa")
        style.element_create("Benchmark.Notebook.client", "from", "clam", "Notebook.client")
        style.element_create("Benchmark.Notebook.tab", "from", "clam", "Notebook.tab")
        indicator_height = max(2, round(float(self.root.tk.call("tk", "scaling"))))
        self._tab_indicators = [
            tk.PhotoImage(master=self.root, width=1, height=indicator_height)
            for _ in range(2)
        ]
        self._tab_indicators[0].put("#ffffff", to=(0, 0, 1, indicator_height))
        self._tab_indicators[1].put("#2563eb", to=(0, 0, 1, indicator_height))
        style.element_create(
            "Benchmark.Notebook.indicator", "image", self._tab_indicators[0],
            ("selected", self._tab_indicators[1]), sticky="ew",
        )
        style.layout("Benchmark.TNotebook", [
            ("Benchmark.Notebook.client", {"sticky": "nswe"}),
        ])
        style.configure(
            "Benchmark.TNotebook", background="#ffffff", borderwidth=0,
            bordercolor="#ffffff", lightcolor="#ffffff", darkcolor="#ffffff",
            tabmargins=(8, 2, 8, 4),
        )
        style.layout("Benchmark.TNotebook.Tab", [
            ("Benchmark.Notebook.tab", {"sticky": "nswe", "children": [
                ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
                    ("Notebook.focus", {"sticky": "nswe", "children": [
                        ("Notebook.label", {"sticky": "nswe"}),
                    ]}),
                ]}),
                ("Benchmark.Notebook.indicator", {"side": "bottom", "sticky": "ew"}),
            ]}),
        ])
        style.configure(
            "Benchmark.TNotebook.Tab", font=("Segoe UI", 10),
            padding=(12, 4), background="#ffffff", foreground="#526174",
            borderwidth=0, bordercolor="#ffffff", lightcolor="#ffffff", darkcolor="#ffffff",
        )
        style.map(
            "Benchmark.TNotebook.Tab",
            foreground=[("selected", "#2563eb"), ("active", "#2458a0")],
        )
        style.configure("Card.TSeparator", background="#e8edf4")

    def _scrolling_card(self, page: ttk.Frame) -> ttk.Frame:
        container = ttk.Frame(page, style="Page.TFrame")
        container.pack(fill="both", expand=True)
        canvas = tk.Canvas(container, background="#f4f6fa", highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.pack(side="left", fill="both", expand=True)

        def update_scrollbar(first: str, last: str) -> None:
            scrollbar.set(first, last)
            visible = float(last) - float(first) < 1
            if not visible and scrollbar.winfo_manager():
                scrollbar.pack_forget()
            elif visible and not scrollbar.winfo_manager():
                scrollbar.pack(side="right", fill="y", before=canvas)

        canvas.configure(yscrollcommand=update_scrollbar)
        card = ttk.Frame(canvas, style="Card.TFrame")
        card.columnconfigure(0, weight=1)
        window = canvas.create_window((0, 0), window=card, anchor="nw")
        card.bind("<Configure>", lambda event: self._schedule_scrollregion(canvas))

        def resize(event: tk.Event) -> None:
            if int(float(canvas.itemcget(window, "width"))) != event.width:
                canvas.itemconfigure(window, width=event.width)

        def close(event: tk.Event) -> None:
            if event.widget is canvas:
                pending = self._scroll_refreshes.pop(canvas, None)
                if pending is not None:
                    canvas.after_cancel(pending)

        canvas.bind("<Configure>", resize)
        canvas.bind("<Destroy>", close)

        def scroll(event: tk.Event) -> str | None:
            if card.winfo_reqheight() > canvas.winfo_height():
                canvas.yview_scroll(-int(event.delta / 120), "units")
                return "break"
            return None

        # The toplevel binding receives wheel events from descendants; scope to this card.
        def scoped_scroll(event: tk.Event) -> str | None:
            if str(event.widget).startswith(str(canvas)):
                return scroll(event)
            return None

        self.root.bind("<MouseWheel>", scoped_scroll, add="+")
        return card

    def _schedule_scrollregion(self, canvas: tk.Canvas) -> None:
        if canvas in self._scroll_refreshes:
            return

        def refresh() -> None:
            self._scroll_refreshes.pop(canvas)
            canvas.configure(scrollregion=canvas.bbox("all"))

        self._scroll_refreshes[canvas] = canvas.after_idle(refresh)

    def _field(self, card: ttk.Frame, section: str, key: str, value: Any, row: int) -> None:
        item = ttk.Frame(card, style="Card.TFrame", padding=(16, 12))
        item.grid(row=row, column=0, sticky="ew")
        item.columnconfigure(0, weight=1)
        label, help_text = FIELD_COPY[(section, key)]
        title_label = ttk.Label(item, text=label, style="Field.TLabel")
        title_label.grid(row=0, column=0, sticky="w")
        title_width = title_label.winfo_reqwidth()
        help_label = ttk.Label(item, text=help_text, style="Help.TLabel", wraplength=310)
        help_label.grid(row=1, column=0, sticky="w", pady=(5, 0), padx=(0, 22))
        if isinstance(value, tuple):
            widget = self._text_editor(
                item, name=key, height=7, font=("Segoe UI", 10), wrap="none", grid_row=2,
            )
            widget.bind("<<Modified>>", self._text_modified)
        elif isinstance(value, bool):
            variable = tk.BooleanVar(value=value)
            widget = ttk.Checkbutton(item, text="Enabled", variable=variable, style="Card.TCheckbutton")
        else:
            variable = tk.StringVar(value="" if value is None else value)
            if (section, key) in SUGGESTIONS:
                widget = ttk.Combobox(item, textvariable=variable, values=SUGGESTIONS[(section, key)], width=23)
            else:
                widget = ttk.Entry(item, textvariable=variable, width=25)
        placement = widget.master if isinstance(widget, tk.Text) else widget
        if not isinstance(widget, tk.Text):
            placement.grid(row=0, column=1, rowspan=2, sticky="ew", padx=(8, 0))
        last_layout: tuple[bool, int] | None = None

        def arrange(event: tk.Event) -> None:
            nonlocal last_layout
            canvas = card.master
            if isinstance(canvas, tk.Canvas):
                # Unmapped pages have no constrained width; reflowing them can oscillate.
                if canvas.winfo_width() <= 1:
                    return
                self._schedule_scrollregion(canvas)
            stacked = isinstance(widget, tk.Text) or event.width < widget.winfo_reqwidth() + title_width + 64
            wrap = max(140, event.width - (32 if stacked else widget.winfo_reqwidth() + 64))
            if (stacked, wrap) == last_layout:
                return
            last_layout = (stacked, wrap)
            title_label.grid_configure(columnspan=2 if stacked else 1)
            help_label.grid_configure(columnspan=2 if stacked else 1, padx=(0, 0 if stacked else 22))
            placement.grid_configure(
                row=2 if stacked else 0, column=0 if stacked else 1,
                columnspan=2 if stacked else 1, rowspan=1 if stacked else 2,
                padx=(0, 0) if stacked else (8, 0), pady=(10, 0) if stacked else (0, 0),
            )
            wrap_label(title_label, wrap)
            wrap_label(help_label, wrap)
        item.bind("<Configure>", arrange)
        if not isinstance(widget, tk.Text):
            self.variables[(section, key)] = variable
        self.controls[(section, key)] = widget
        if isinstance(widget, tk.Text):
            self.set_value(section, key, value)
        if row:
            ttk.Separator(card, style="Card.TSeparator").grid(row=row, column=0, sticky="new", padx=20)

    def _text_editor(
        self, parent: ttk.Frame, *, name: str, height: int,
        read_only: bool = False, font: tuple[str, int] = ("Consolas", 10),
        wrap: str = "word", grid_row: int | None = None,
    ) -> tk.Text:
        frame = ttk.Frame(parent, style="Card.TFrame", padding=1)
        if grid_row is None:
            frame.pack(fill="both", expand=True)
        else:
            frame.grid(row=grid_row, column=0, columnspan=2, sticky="ew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        scrollbar = ttk.Scrollbar(frame)
        scrollbar.grid(row=0, column=1, sticky="ns")
        editor = tk.Text(
            frame, name=name, height=height, wrap=wrap, font=font,
            background="#f5f7fa" if read_only else "#ffffff",
            foreground="#25364c", insertbackground="#2563eb",
            selectbackground="#dbeafe", selectforeground="#182230", padx=12, pady=10,
            relief="flat", highlightthickness=1, highlightbackground="#c8d2df",
            highlightcolor="#2563eb", yscrollcommand=scrollbar.set, undo=not read_only,
            state="disabled" if read_only else "normal", cursor="arrow" if read_only else "xterm",
            takefocus=True,
        )
        scrollbar.configure(command=editor.yview)
        editor.grid(row=0, column=0, sticky="nsew")
        if wrap == "none":
            horizontal = ttk.Scrollbar(frame, orient="horizontal", command=editor.xview)
            horizontal.grid(row=1, column=0, sticky="ew")
            editor.configure(xscrollcommand=horizontal.set)
        return editor

    def get_value(self, section: str, key: str) -> Any:
        control = self.controls[(section, key)]
        if isinstance(control, tk.Text):
            return control.get("1.0", "end-1c")
        return self.variables[(section, key)].get()

    def set_value(self, section: str, key: str, value: Any) -> None:
        control = self.controls[(section, key)]
        if isinstance(control, tk.Text):
            control.delete("1.0", "end")
            control.insert("1.0", "\n".join(value))
            control.edit_modified(False)
            control.edit_reset()
        else:
            self.variables[(section, key)].set("" if value is None else value)

    def _configure_model_controls(self, *args: Any) -> None:
        model = self.get_value("transcription", "model")
        model_changed = model != self._previous_model
        if self._previous_model == "rumble" and model != "rumble":
            self._rumble_context = self.get_value("transcription", "context")
        if model != "rumble":
            self.set_value("transcription", "context", "")
        elif self._previous_model != "rumble":
            self.set_value("transcription", "context", self._rumble_context)
        self.controls[("transcription", "context")].state(["!disabled"] if model == "rumble" else ["disabled"])
        if self._previous_model == "rumble":
            self._rumble_adapter = self.get_value("transcription", "rumble_adapter")
        self.set_value("transcription", "rumble_adapter", self._rumble_adapter if model == "rumble" else "")
        self.controls[("transcription", "rumble_adapter")].state(["!disabled"] if model == "rumble" else ["disabled"])
        self._previous_model = model
        alternative = model in ALTERNATIVE_MODELS
        if alternative:
            if not self._alternate_selected:
                self._whisper_options = {
                    key: self.get_value("transcription", key) for key in self._whisper_options
                }
            options = {
                "device": "cpu", "compute_type": ALTERNATIVE_MODELS[model],
                "language": "en", "beam_size": 1, "vad_filter": False,
            }
            if model == "rumble" and not model_changed:
                options.pop("device")
                options.pop("compute_type")
            for key, value in options.items():
                self.set_value("transcription", key, value)
        elif self._alternate_selected:
            for key, value in self._whisper_options.items():
                self.set_value("transcription", key, value)
        for key in self._whisper_options:
            self.controls[("transcription", key)].state(
                ["disabled"] if alternative and not (
                    model == "rumble" and key in ("device", "compute_type")
                ) else ["!disabled"],
            )
        self._alternate_selected = alternative

    def _configure_buffer_controls(self, *args: Any) -> None:
        self.controls[("audio", "pre_record_ms")].state(
            ["!disabled"] if self.get_value("audio", "pre_record_enabled") else ["disabled"],
        )

    def select(self, section: str) -> None:
        if section in ("test", "calibration"):
            self.notebook.select(self.pages["transcription"])
            self.speech_notebook.select(self.speech_pages[section])
        else:
            self.notebook.select(self.pages[section])
        self._sync_navigation()

    @property
    def speech_tab(self) -> str | None:
        if self.notebook.select() != str(self.pages["transcription"]):
            return None
        return next(key for key, page in self.speech_pages.items() if self.speech_notebook.select() == str(page))

    @property
    def testing(self) -> bool:
        return self.speech_tab in ("test", "calibration")

    def _sync_navigation(self, event: tk.Event | None = None) -> None:
        signature = (self.notebook.select(), self.testing)
        if signature == self._navigation_display:
            return
        self._navigation_display = signature
        benchmark = self.notebook.select() == str(self.pages["benchmark"])
        if benchmark:
            left, top, width, height = desktop_work_area(self.root)
            self.root.minsize(
                min(self._benchmark_minimum[0], width - 48),
                min(self._benchmark_minimum[1], height - 96),
            )
            if self.root.state() != "zoomed":
                self.root.update_idletasks()
                x = max(left + 24, min(self.root.winfo_x(), left + width - self.root.winfo_width() - 24))
                y = max(top + 24, min(self.root.winfo_y(), top + height - self.root.winfo_height() - 48))
                if (x, y) != (self.root.winfo_x(), self.root.winfo_y()):
                    self.root.geometry(f"+{x}+{y}")
        else:
            self.root.minsize(*self._normal_minimum)
        set_grid_visible(self.footer, not self.testing)
        for key, button in self.navigation.items():
            button.configure(style=(
                "Selected.Nav.TButton" if self.notebook.select() == str(self.pages[key]) else "Nav.TButton"
            ))

    def _snapshot(self) -> tuple[Any, ...]:
        return tuple(self.get_value(*key) for key in self.controls) + (self.phrases.get("1.0", "end-1c"),)

    @property
    def dirty(self) -> bool:
        return self._baseline is not None and self._snapshot() != self._baseline

    def _update_dirty(self, *args: Any) -> None:
        self.feedback.set("Unsaved changes" if self.dirty else "All changes saved")
        self.feedback_label.configure(style="Warning.TLabel" if self.dirty else "Muted.TLabel")

    def _text_modified(self, event: tk.Event) -> None:
        editor = event.widget
        if isinstance(editor, tk.Text) and editor.edit_modified():
            editor.edit_modified(False)
            self._update_dirty()

    def mark_saved(self, *, applied: bool = False, message: str | None = None) -> None:
        self._baseline = self._snapshot()
        self.phrases.edit_modified(False)
        self.phrases.edit_reset()
        for control in self.controls.values():
            if isinstance(control, tk.Text):
                control.edit_modified(False)
                control.edit_reset()
        self.feedback.set(message if message is not None else (
            "Saved. Restarting voice input..." if applied else "All changes saved"
        ))
        self.feedback_label.configure(style="Muted.TLabel")

    def save_failed(self) -> None:
        self.feedback.set("Settings not saved. Review the error before saving.")
        self.feedback_label.configure(style="Error.TLabel")

    def update_test(
        self, config: AppConfig, *, state: str, message: str, preview: SpeechPreview | None,
        ready: bool, pending_send: bool,
    ) -> None:
        signature = (config, state, message, preview, ready, pending_send)
        if signature == self._test_display:
            return
        self._test_display = signature
        busy = state in ("recording", "transcribing", "countdown", "sending")
        self.record_test_button.state(["!disabled"] if ready and not busy else ["disabled"])
        self.stop_test_button.state(["!disabled"] if ready and state == "recording" else ["disabled"])
        can_send = ready and preview is not None and bool(preview.actions) and not config.injection.dry_run
        self.send_test_button.state(["!disabled"] if can_send and not busy else ["disabled"])
        self.cancel_send_button.state(["!disabled"] if pending_send else ["disabled"])
        self.test_cue.set(
            "Recording - speak naturally; choose Stop when finished." if state == "recording" else
            "Transcribing - microphone off." if state == "transcribing" else
            message if pending_send else
            "Sending the displayed sequence to Notepad." if state == "sending" else
            "Recognition failed - see the error below." if state == "error" else
            "Send completed; Notepad document text is not verified." if state == "sent" else
            "Check what was heard before sending." if preview is not None else
            f"Ready - hold {config.hotkey.combination} or choose Record test." if ready else
            "Voice input is not ready. Check Model or Activity."
        )
        self.test_cue_label.configure(style=(
            "Guide.Recording.TLabel" if state == "recording" else
            "Guide.Wait.TLabel" if pending_send or state in ("transcribing", "sending", "error") else
            "Guide.Cue.TLabel"
        ))
        self.test_send_hint.set(
            "Sending disabled in preview-only mode." if config.injection.dry_run else
            "Manual send: 3-second countdown; allowlisted Notepad only."
        )
        text = (
            f"Status: {message}\n\nSaved profile: {config.transcription.model} / {config.transcription.device} / "
            f"{config.transcription.compute_type}\n"
            f"Microphone: {config.audio.device if config.audio.device is not None else 'Windows default'}"
            f" / {config.audio.sample_rate} Hz  |  Hotkey: {config.hotkey.combination}\n"
        )
        text += (
            "Decoding: backend defaults / English / completed after recording stops\n\n"
            if config.transcription.model in ALTERNATIVE_MODELS else
            f"Decoding: beam {config.transcription.beam_size} / "
            f"VAD {'on' if config.transcription.vad_filter else 'off'} / "
            f"language {config.transcription.language or 'auto'}\n\n"
        )
        if config.transcription.context:
            text += f"Vocabulary hints: {config.transcription.context}\n\n"
        if config.transcription.use_corrections:
            text += "Learned corrections enabled; raw recognition is shown separately.\n\n"
        if config.injection.spoken_punctuation:
            text += "Spoken punctuation enabled: applied to proposed keyboard input only, not raw recognition or scores.\n\n"
        if not config.injection.keep_final_period:
            text += "Final period omitted from free-form keyboard input; raw recognition and scores are unchanged.\n\n"
        summary = "" if state == "result" else f"{message}\n\n"
        if preview is not None:
            raw = preview.raw_text if preview.raw_text is not None else preview.text
            summary += f"Heard (raw):\n{raw or '(No speech recognized)'}\n\n"
            if preview.raw_text is not None and preview.raw_text != preview.text:
                summary += f"Output after corrections:\n{preview.text or '(Nothing to send)'}\n\n"
            summary += (
                f"Proposed keyboard input:\n{describe_actions(preview.actions) if preview.actions else '(Nothing to send)'}\n\n"
                f"Recording: {preview.recording_seconds:.2f} s"
                f"  |  Transcription: {preview.transcription_seconds * 1000:.0f} ms\n"
            )
            text += f"Phrase mapping: {preview.matched_phrase or '(Free-form dictation)'}\n\n"
        else:
            summary += "Record a phrase to preview recognition and keystrokes.\nNo automatic keyboard input."
        text += "Use Record/Stop or hold the hotkey. Save settings changes before testing.\n\n"
        text += (
            "Notepad sending is disabled in dry-run mode. Disable Preview without typing "
            "in Typing, save, and launch without --dry-run to test injection."
            if config.injection.dry_run else
            "Send to Notepad gives you 3 seconds to focus its edit area. "
            "The displayed sequence (including shortcuts) is sent only if foreground "
            "Notepad is in the saved allowlist. You can cancel during the countdown."
        )
        self._test_summary_text, self._test_detail_text = summary, text
        self._test_message, self._test_state = message, state
        self._render_test_output()

    def _toggle_test_details(self) -> None:
        self._test_details_expanded = not self._test_details_expanded
        self.test_details_button.configure(text="Hide details" if self._test_details_expanded else "Show details")
        self._render_test_output()

    def _render_test_output(self) -> None:
        text = self._test_summary_text
        if self._test_details_expanded:
            text += "\n\n" + self._test_detail_text
        self.test_output.configure(state="normal")
        self.test_output.delete("1.0", "end")
        self.test_output.insert("1.0", text)
        if self._test_state in ("error", "sent"):
            self.test_output.tag_add(
                "error" if self._test_state == "error" else "success", "1.0", f"1.0 + {len(self._test_message)} chars",
            )
        for heading in ("Heard (raw):", "Output after corrections:", "Proposed keyboard input:", "Saved profile:"):
            index = self.test_output.search(heading, "1.0", "end")
            if index:
                self.test_output.tag_add("heading", index, f"{index} + {len(heading)} chars")
        self.test_output.configure(state="disabled")

    def update_runtime(self, status: str, *, paused: bool, dry_run: bool, forced: bool, testing: bool = False, buffering_ms: int = 0) -> None:
        self.status.set(status)
        self.status_label.configure(style=f"{status}.Status.TLabel" if status in ("Ready", "Paused", "Error") else "Status.TLabel")
        self.pause_button.configure(text="Resume" if paused else "Pause")
        mode = (
            "TEST  /  No automatic keyboard input" if testing else
            "DRY RUN  /  Keyboard input disabled for this launch" if forced else
            "DRY RUN  /  Preview only; no keyboard input" if dry_run else
            "LIVE  /  Keyboard input enabled for allowed applications"
        )
        if buffering_ms:
            mode += f"  /  MIC BUFFER ON: {buffering_ms} ms (Windows microphone in use)"
        self.mode.configure(style="PreviewMode.TLabel" if testing or dry_run else "LiveMode.TLabel", text=mode)
