from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def set_grid_visible(widget: tk.Widget, visible: bool) -> None:
    if bool(widget.grid_info()) != visible:
        if visible:
            widget.grid()
        else:
            widget.grid_remove()


def wrap_label(label: ttk.Label, width: int) -> None:
    if int(label.cget("wraplength") or 0) != width:
        label.configure(wraplength=width)


def layout_actions(frame: ttk.Frame, buttons: list[ttk.Button]) -> None:
    width = frame.winfo_width()
    if width <= 1:
        return
    row = column = used = 0
    for button in buttons:
        if not button.grid_info():
            continue
        needed = button.winfo_reqwidth()
        if used and used + 12 + needed > width:
            row, column, used = row + 1, 0, 0
        placement = {"row": row, "column": column, "columnspan": 1, "sticky": "w",
                     "padx": (12, 0) if column else 0, "pady": (8, 0) if row else 0}
        info = button.grid_info()
        if any(info.get(key) != value for key, value in placement.items()):
            button.grid_configure(**placement)
        used += (12 if column else 0) + needed
        column += 1


def configure_guided_styles(root: tk.Misc) -> None:
    from PIL import Image, ImageDraw, ImageTk

    style = ttk.Style(root)
    if "Guide.Primary.border" in style.element_names():
        return
    palettes = {
        "Primary": ("#2563eb", "#2563eb", "#ffffff", "#1d4ed8", "#1e40af"),
        "Secondary": ("#ffffff", "#b8c7d9", "#25364c", "#edf4ff", "#dceafe"),
        "Quiet": ("#f4f7fb", "#d7e0ec", "#526174", "#edf4ff", "#dceafe"),
    }
    for kind, (background, border, foreground, hover, pressed) in palettes.items():
        element = f"Guide.{kind}.border"
        if element not in style.element_names():
            radius = max(4, round(float(root.tk.call("tk", "scaling")) * 3))
            size = 2 * (radius + 2) + 2
            # ttk tiles image interiors; tiny slices make Windows repainting expensive.
            width, height = max(256, size), max(64, size)
            images = []
            for fill, outline in ((background, border), ("#f0f3f8", "#dce3ed"),
                                  (pressed, border), (background, "#1e40af"), (hover, "#7da5df")):
                image = Image.new("RGBA", (width * 3, height * 3))
                ImageDraw.Draw(image).rounded_rectangle(
                    (1, 1, width * 3 - 2, height * 3 - 2), radius=radius * 3,
                    fill=fill, outline=outline, width=3,
                )
                images.append(ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS), master=root))
            style.element_create(element, "image", images[0], ("disabled", images[1]),
                                 ("pressed", images[2]), ("focus", images[3]), ("active", images[4]),
                                 border=radius + 2, padding=0, width=0, height=0, sticky="nsew")
            # Tk styles do not keep Python image objects alive.
            if not hasattr(root, "_guide_button_images"):
                root._guide_button_images = []
            root._guide_button_images.extend(images)
        name = f"Guide.{kind}.TButton"
        style.layout(name, [(element, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]}),
        ]})])
        style.configure(name, foreground=foreground, padding=(12, 5),
                        font=("Segoe UI", 9, "bold" if kind == "Primary" else "normal"))
        style.map(name, foreground=[("disabled", "#8995a5")])
    style.configure("Guide.Card.TFrame", background="#ffffff", borderwidth=1, relief="solid",
                    bordercolor="#dce3ed", lightcolor="#dce3ed", darkcolor="#dce3ed")
    style.configure("Guide.Plain.TFrame", background="#ffffff")
    style.configure("Guide.PageTitle.TLabel", background="#f4f6fa", foreground="#182230", font=("Segoe UI", 14, "bold"))
    style.configure("Guide.PageSubtitle.TLabel", background="#f4f6fa", foreground="#526174", font=("Segoe UI", 9))
    style.configure("Guide.Metrics.TFrame", background="#f4f7fb")
    style.configure("Guide.MetricCaption.TLabel", background="#f4f7fb", foreground="#526174", font=("Segoe UI", 9))
    style.configure("Guide.Title.TLabel", background="#ffffff", foreground="#182230", font=("Segoe UI", 12, "bold"))
    style.configure("Guide.Body.TLabel", background="#ffffff", foreground="#526174", font=("Segoe UI", 9))
    style.configure("Guide.Value.TLabel", background="#f4f7fb", foreground="#25364c", font=("Segoe UI", 15, "bold"))
    style.configure("Guide.CompactValue.TLabel", background="#f4f7fb", foreground="#25364c", font=("Segoe UI", 10, "bold"))
    style.configure("Guide.CompactCaption.TLabel", background="#f4f7fb", foreground="#526174", font=("Segoe UI", 8))
    style.configure("Guide.Cue.TLabel", background="#eaf1fc", foreground="#2458a0", padding=(8, 4), font=("Segoe UI", 10, "bold"))
    style.configure("Guide.Recording.TLabel", background="#e7f6ee", foreground="#146c43", padding=(8, 4), font=("Segoe UI", 10, "bold"))
    style.configure("Guide.Wait.TLabel", background="#fff4db", foreground="#825500", padding=(8, 4), font=("Segoe UI", 10, "bold"))


class SummaryCard(ttk.Frame):
    def __init__(self, parent: tk.Misc, *, framed: bool = True) -> None:
        self._padding = 12 if framed else 0
        super().__init__(parent, style="Guide.Card.TFrame" if framed else "Guide.Plain.TFrame",
                         padding=self._padding)
        # Keep the three-metric layout's intrinsic width independent of text reflow.
        self.columnconfigure(0, weight=1, minsize=444)
        self.rowconfigure(5, weight=1)
        self._compact = False
        self.title, self.body, self.note = tk.StringVar(), tk.StringVar(), tk.StringVar()
        ttk.Label(self, textvariable=self.title, style="Guide.Title.TLabel", wraplength=500).grid(row=0, column=0, sticky="ew")
        self.body_label = ttk.Label(self, textvariable=self.body, style="Guide.Body.TLabel", wraplength=500)
        self.body_label.grid(row=1, column=0, sticky="ew", pady=(3, 6))
        self.actions = ttk.Frame(self, style="Guide.Plain.TFrame")
        self.actions.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        self.details_button = ttk.Button(self.actions, text="Show details", style="Guide.Quiet.TButton", command=self.toggle_details)
        self.details_button.grid(row=0, column=0, sticky="w")
        self._action_order = [self.details_button]
        self.actions.bind("<Configure>", lambda event: self.layout_actions())
        self.metrics = ttk.Frame(self, style="Guide.Metrics.TFrame", padding=(10, 4))
        self.metrics.grid(row=2, column=0, sticky="ew", pady=(4, 6))
        self.metrics.columnconfigure((0, 1, 2), weight=1, uniform="metrics")
        self.values, self.captions = [], []
        self.value_labels, self.caption_labels = [], []
        for column in range(3):
            cell = ttk.Frame(self.metrics, style="Guide.Metrics.TFrame")
            cell.grid(row=0, column=column, sticky="ew")
            value, caption = tk.StringVar(), tk.StringVar()
            value_label = ttk.Label(cell, textvariable=value, style="Guide.Value.TLabel")
            value_label.grid(row=0, column=0, sticky="w")
            caption_label = ttk.Label(cell, textvariable=caption, style="Guide.MetricCaption.TLabel")
            caption_label.grid(row=1, column=0, sticky="w")
            self.value_labels.append(value_label)
            self.caption_labels.append(caption_label)
            self.values.append(value)
            self.captions.append(caption)
        self.note_label = ttk.Label(self, textvariable=self.note, style="Guide.Body.TLabel", wraplength=500)
        self.note_label.grid(row=3, column=0, sticky="ew", pady=2)
        self.details_frame = ttk.Frame(self, style="Guide.Plain.TFrame")
        self.details_frame.grid(row=5, column=0, sticky="nsew")
        self.details_frame.columnconfigure(0, weight=1)
        self.details_frame.rowconfigure(0, weight=1)
        self.details = tk.Text(self.details_frame, height=3, width=36, wrap="word", state="disabled",
                               background="#ffffff", foreground="#25364c", borderwidth=0,
                               font=("Segoe UI", 9), padx=4, pady=4)
        self.details.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self.details_frame, command=self.details.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.details.configure(yscrollcommand=scroll.set)
        self.details_frame.grid_remove()
        self.expanded = False
        self.note.trace_add("write", lambda *_: set_grid_visible(
            self.note_label, bool(self.note.get()) and not self.expanded and not self._compact,
        ))
        self._text = ""
        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.grid(row=7, column=0, sticky="ew", pady=(4, 0))
        self.progress.grid_remove()
        self._busy = False
        self.bind("<Configure>", self._wrap)

    def _wrap(self, event: tk.Event) -> None:
        if event.widget is self:
            for label in self.winfo_children():
                if isinstance(label, ttk.Label):
                    wrap_label(label, max(180, self.winfo_width() - self._padding * 2 - 4))

    def set_details(self, text: str) -> None:
        if text == self._text:
            return
        self._text = text
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    def set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        set_grid_visible(self.body_label, not compact)
        set_grid_visible(self.note_label, bool(self.note.get()) and not compact and not self.expanded)
        self.metrics.configure(padding=(10, 0 if compact else 4))
        for value, caption in zip(self.value_labels, self.caption_labels):
            value.configure(style="Guide.CompactValue.TLabel" if compact else "Guide.Value.TLabel")
            caption.configure(style="Guide.CompactCaption.TLabel" if compact else "Guide.MetricCaption.TLabel")

    def set_metrics(self, items: tuple[tuple[str, str], tuple[str, str], tuple[str, str]]) -> None:
        for value, caption, (number, label) in zip(self.values, self.captions, items):
            value.set(number)
            caption.set(label)

    def set_action_order(self, *buttons: ttk.Button) -> None:
        self._action_order = [*buttons, self.details_button]
        self.layout_actions()

    def layout_actions(self) -> None:
        layout_actions(self.actions, self._action_order)

    def toggle_details(self) -> None:
        self.expanded = not self.expanded
        self.details_button.configure(text="Hide details" if self.expanded else "Show details")
        if self.winfo_manager() == "grid":
            self.grid_configure(sticky="nsew" if self.expanded else "new")
        if self.expanded:
            self.metrics.grid_remove()
            self.note_label.grid_remove()
            self.details_frame.grid()
        else:
            self.details_frame.grid_remove()
            self.metrics.grid()
            set_grid_visible(self.note_label, bool(self.note.get()) and not self._compact)

    def busy(self, active: bool) -> None:
        if active == self._busy:
            return
        self._busy = active
        if active:
            self.progress.grid()
            self.progress.start(20)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def destroy(self) -> None:
        self.progress.stop()
        super().destroy()
