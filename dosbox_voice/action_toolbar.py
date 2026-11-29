from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from PIL import Image, ImageDraw, ImageTk


def action_icon(key: str, size: int, color: str) -> Image.Image:
    image = Image.new("RGBA", (80, 80))
    draw = ImageDraw.Draw(image)

    def line(points: tuple[tuple[int, int], ...]) -> None:
        draw.line([(x * 4, y * 4) for x, y in points], fill=color, width=7, joint="curve")

    def rectangle(box: tuple[int, int, int, int], *, filled: bool = False) -> None:
        draw.rounded_rectangle(
            tuple(value * 4 for value in box), radius=4,
            fill=color if filled else None, outline=color, width=7,
        )

    if key == "wizard":
        draw.polygon([(28, 12), (68, 40), (28, 68)], fill=color)
    elif key == "pause_wizard":
        rectangle((5, 4, 8, 16), filled=True)
        rectangle((12, 4, 15, 16), filled=True)
    elif key == "start":
        rectangle((7, 2, 13, 12))
        draw.arc((16, 28, 64, 64), 0, 180, fill=color, width=7)
        line(((10, 16), (10, 19)))
        line(((6, 19), (14, 19)))
    elif key == "new":
        rectangle((4, 2, 14, 18))
        line(((8, 8), (16, 8)))
        line(((12, 4), (12, 12)))
    elif key == "open":
        line(((2, 16), (2, 5), (8, 5), (10, 8), (17, 8)))
        line(((2, 16), (5, 9), (18, 9), (15, 16), (2, 16)))
    elif key == "delete":
        rectangle((5, 6, 15, 18))
        line(((3, 5), (17, 5)))
        line(((7, 5), (7, 2), (13, 2), (13, 5)))
        line(((8, 9), (8, 15)))
        line(((12, 9), (12, 15)))
    elif key in ("previous", "next"):
        line(((12, 4), (6, 10), (12, 16)) if key == "previous" else ((8, 4), (14, 10), (8, 16)))
    elif key == "record":
        draw.ellipse((16, 16, 64, 64), fill=color)
    elif key == "stop":
        rectangle((5, 5, 15, 15), filled=True)
    elif key == "play":
        draw.arc((12, 12, 68, 68), 180, 360, fill=color, width=7)
        rectangle((3, 10, 6, 17), filled=True)
        rectangle((14, 10, 17, 17), filled=True)
    elif key == "accept":
        line(((3, 10), (8, 15), (17, 5)))
    elif key == "refresh":
        draw.arc((12, 12, 68, 68), 35, 300, fill=color, width=7)
        draw.polygon([(60, 8), (72, 32), (48, 28)], fill=color)
    elif key == "prepare":
        line(((10, 2), (10, 12)))
        line(((6, 8), (10, 12), (14, 8)))
        line(((3, 14), (3, 17), (17, 17), (17, 14)))
    elif key == "compare":
        rectangle((3, 12, 6, 17), filled=True)
        rectangle((9, 7, 12, 17), filled=True)
        rectangle((15, 2, 18, 17), filled=True)
    elif key == "cancel":
        line(((5, 5), (15, 15)))
        line(((5, 15), (15, 5)))
    elif key == "export":
        line(((3, 9), (3, 17), (17, 17), (17, 9)))
        line(((10, 13), (10, 2)))
        line(((6, 6), (10, 2), (14, 6)))
    else:
        raise ValueError(f"Unknown toolbar action: {key}")
    return image.resize((size, size), Image.Resampling.LANCZOS)


class ActionToolbar:
    def __init__(
        self, parent: ttk.Frame, groups: tuple[tuple[tuple[str, str], ...], ...],
        *, description: str, primary: str | None = None,
    ) -> None:
        self.frame = ttk.Frame(parent, style="Toolbar.TFrame", padding=(6, 4))
        self.frame.pack(fill="x", pady=(6, 2))
        self.description = description
        self.hint = tk.StringVar(value=description)
        ttk.Label(parent, textvariable=self.hint, style="Help.TLabel").pack(
            anchor="w", fill="x", pady=(0, 6),
        )
        self.buttons: dict[str, ttk.Button] = {}
        self.images: list[ImageTk.PhotoImage] = []
        self.groups = []
        self._tooltip: tk.Toplevel | None = None
        self._pending: str | None = None
        self._positions: tuple[tuple[int, int], ...] = ()
        scaling = float(parent.tk.call("tk", "scaling"))
        size = max(18, round(20 * scaling / (96 / 72)))
        for index, items in enumerate(groups):
            group = ttk.Frame(self.frame, style="Toolbar.TFrame")
            self.groups.append(group)
            column = 0
            if index:
                ttk.Separator(group, orient="vertical", style="Card.TSeparator").grid(
                    row=0, column=0, sticky="ns", padx=(2, 8), pady=5,
                )
                column = 1
            for key, label in items:
                color = (
                    "#ffffff" if key == primary else "#b42318" if key in ("delete", "record", "cancel")
                    else "#176244" if key == "accept" else "#334155"
                )
                normal = ImageTk.PhotoImage(action_icon(key, size, color), master=parent)
                disabled = ImageTk.PhotoImage(action_icon(key, size, "#a6afbd"), master=parent)
                self.images.extend((normal, disabled))
                button = ttk.Button(
                    group, text=label, image=(normal, "disabled", disabled), width=0,
                    compound="left" if key == primary else "none", takefocus=True,
                    style="Primary.TButton" if key == primary else "Toolbar.Toolbutton",
                )
                button.grid(row=0, column=column, padx=2)
                column += 1
                self.buttons[key] = button
                button.bind("<Enter>", lambda event, item=button: self._describe(item))
                button.bind("<FocusIn>", lambda event, item=button: self._describe(item))
                button.bind("<Leave>", self._clear)
                button.bind("<FocusOut>", self._clear)
                button.bind("<ButtonPress-1>", self._hide_tooltip, add="+")
        self.frame.bind("<Configure>", self._layout)
        self.frame.bind("<Unmap>", self._clear)
        self.frame.bind("<Destroy>", self._destroy)

    def _layout(self, event: tk.Event) -> None:
        row = column = used = 0
        positions = []
        for group in self.groups:
            width = group.winfo_reqwidth() + 6
            if used and used + width > event.width:
                row += 1
                column = used = 0
            positions.append((row, column))
            used += width
            column += 1
        if tuple(positions) == self._positions:
            return
        self._positions = tuple(positions)
        for group, (row, column) in zip(self.groups, positions):
            group.grid(row=row, column=column, sticky="w", padx=(0, 6), pady=2)

    def _describe(self, button: ttk.Button) -> None:
        self._hide_tooltip()
        self.hint.set(button.cget("text"))
        self._pending = self.frame.after(450, lambda: self._show_tooltip(button))

    def _show_tooltip(self, button: ttk.Button) -> None:
        self._pending = None
        if not button.winfo_viewable():
            return
        tooltip = tk.Toplevel(self.frame)
        tooltip.overrideredirect(True)
        tooltip.attributes("-topmost", True)
        ttk.Label(
            tooltip, text=button.cget("text"), style="Help.TLabel", padding=(8, 5),
        ).pack()
        tooltip.update_idletasks()
        x = min(button.winfo_rootx(), tooltip.winfo_screenwidth() - tooltip.winfo_reqwidth() - 8)
        y = min(
            button.winfo_rooty() + button.winfo_height() + 5,
            tooltip.winfo_screenheight() - tooltip.winfo_reqheight() - 8,
        )
        tooltip.geometry(f"+{max(0, x)}+{max(0, y)}")
        self._tooltip = tooltip

    def _hide_tooltip(self, event: Any = None) -> None:
        if self._pending is not None:
            self.frame.after_cancel(self._pending)
            self._pending = None
        if self._tooltip is not None:
            self._tooltip.destroy()
            self._tooltip = None

    def _clear(self, event: Any = None) -> None:
        self._hide_tooltip()
        self.hint.set(self.description)

    def _destroy(self, event: tk.Event) -> None:
        if event.widget is self.frame:
            self._hide_tooltip()
