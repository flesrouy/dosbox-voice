"""Opt-in Windows desktop smoke test; no microphone, model, or input injection."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dosbox_voice.configuration import AppConfig, AudioConfig, load_config


def run_isolated_desktop_case(node_id: str) -> None:
    # Tk and the native tray loop each get a fresh process and one desktop lifetime.
    environment = os.environ.copy()
    environment["DOSBOX_VOICE_UI_CASE"] = node_id
    selector = str(Path(__file__)) + "::" + node_id.rsplit("::", 1)[-1]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", selector, "--tb=short"],
        env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_real_tray_and_settings_window(tmp_path: Path, monkeypatch, request) -> None:
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import queue
    from tkinter import messagebox

    import pystray

    from dosbox_voice import settings_ui, tray
    from dosbox_voice.app import PreviewEvent, SpeechPreview
    from dosbox_voice.mapping import TextAction

    path = tmp_path / "config.toml"
    initial = load_config(path).config
    config = replace(initial, audio=AudioConfig(device=2))
    path.write_text(path.read_text(encoding="utf-8").replace('device = ""', "device = 2"))
    errors = []
    failures = []
    calls = []
    icons = []
    controllers = []
    views = []
    real_tk = tk.Tk
    real_icon = pystray.Icon
    real_controller = tray.RuntimeController
    real_view = settings_ui.SettingsView

    def create_view(*args, **kwargs):
        view = real_view(*args, **kwargs)
        views.append(view)
        return view

    class FakeApp:
        def __init__(self, config, *, output, stop_event, pause_event, on_ready, **kwargs):
            self.config = config
            self.stop = stop_event
            self.ready = on_ready
            self.commands = kwargs["preview_commands"]
            self.preview = kwargs["on_preview"]

        def run(self):
            calls.append(self.config)
            self.ready()
            while not self.stop.wait(.01):
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    continue
                if command.kind == "start":
                    self.preview(PreviewEvent("recording", "Recording test..."))
                elif command.kind == "stop":
                    result = SpeechPreview("hello", None, (TextAction("hello"),), 1.25, .125)
                    self.preview(PreviewEvent("result", "Preview ready. No keys sent.", result))
                elif command.kind == "cancel":
                    self.preview(PreviewEvent("idle", "Test cleared."))
                else:
                    failures.append(AssertionError("Dry-run UI must never queue injection"))

    def prepare(config, *, output):
        calls.append("prepare")
        return SimpleNamespace(model=config.model)

    def create_controller(config):
        controller = real_controller(config, app_factory=FakeApp, prepare=prepare)
        controllers.append(controller)
        return controller

    def create_icon(*args, **kwargs):
        icon = real_icon(*args, **kwargs)
        icons.append(icon)
        return icon

    def create_root():
        root = real_tk()

        def exercise():
            try:
                if not icons[0].visible or controllers[0].status != "Ready":
                    root.after(100, exercise)
                    return
                assert icons[0].visible
                assert controllers[0].status == "Ready"
                root.deiconify()
                view = views[0]
                assert not view.dirty
                assert view.save_button.cget("text") == "Save changes"
                allowlist = view.controls[("target", "allowed_executables")]
                assert isinstance(allowlist, tk.Text)
                assert allowlist.get("1.0", "end-1c").splitlines() == list(config.target.allowed_executables)
                allowlist.delete("1.0", "end")
                allowlist.insert("1.0", "  Notepad.EXE  \n\n dosbox.exe\n")
                assert view.dirty

                def set_entry(widget, value):
                    widget.delete(0, "end")
                    widget.insert(0, value)

                view.navigation["audio"].invoke()
                assert view.notebook.select() == str(view.pages["audio"])
                set_entry(view.controls[("audio", "device")], "")
                set_entry(view.controls[("transcription", "beam_size")], "0")
                assert view.dirty
                assert view.feedback.get() == "Unsaved changes"
                before = path.read_text(encoding="utf-8")
                view.save_button.invoke()
                assert errors
                assert path.read_text(encoding="utf-8") == before
                set_entry(view.controls[("transcription", "beam_size")], "2")
                dry_run = view.controls[("injection", "dry_run")]
                root.setvar(dry_run.cget("variable"), False)
                view.save_button.invoke()
                saved = load_config(path).config
                assert saved.audio.device is None
                assert saved.transcription.beam_size == 2
                assert saved.target.allowed_executables == ("notepad.exe", "dosbox.exe")
                assert saved.injection.dry_run is False
                assert controllers[0].config.injection.dry_run is True
                assert not view.dirty
                allowlist.delete("1.0", "end")
                allowlist.insert("1.0", " \n\n ")
                before = path.read_text(encoding="utf-8")
                error_count = len(errors)
                view.save_button.invoke()
                assert len(errors) == error_count + 1
                assert path.read_text(encoding="utf-8") == before
                assert view.dirty
                view.reload_button.invoke()
                assert not view.dirty
                assert allowlist.get("1.0", "end-1c") == "notepad.exe\ndosbox.exe"
                view.select("transcription")
                view.pause_button.invoke()
                assert controllers[0].pause_event.is_set()
                view.pause_button.invoke()
                view.phrases.insert("end", '\n"test phrase" = "test<ENTER>"')
                assert view.dirty
                view.reload_button.invoke()
                assert not view.dirty
                assert "test phrase" not in view.phrases.get("1.0", "end")
                view.prepare_button.invoke()
                root.after(500, open_test)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def open_test():
            try:
                assert "prepare" in calls
                assert controllers[0].status == "Ready"
                views[0].select("test")
                root.after(200, record_test)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def record_test():
            try:
                assert controllers[0].preview_mode.is_set()
                assert not views[0].record_test_button.instate(["disabled"])
                views[0].record_test_button.invoke()
                root.after(200, stop_test)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def stop_test():
            try:
                assert controllers[0].test_state == "recording"
                views[0].stop_test_button.invoke()
                root.after(200, check_test)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_test():
            try:
                assert controllers[0].latest_preview.text == "hello"
                content = views[0].test_output.get("1.0", "end")
                assert "hello" in content
                assert "125 ms" in content
                assert "No automatic keyboard input" in views[0].mode.cget("text")
                assert views[0].send_test_button.instate(["disabled"])
                views[0].select("audio")
                root.after(200, finish)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def finish():
            try:
                assert not controllers[0].preview_mode.is_set()
                assert controllers[0].latest_preview is None
                controllers[0].quit()
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def timeout():
            failures.append(AssertionError("Desktop smoke test timed out"))
            root.quit()

        root.after(500, exercise)
        root.after(8000, timeout)
        return root

    monkeypatch.setattr(tk, "Tk", create_root)
    monkeypatch.setattr(pystray, "Icon", create_icon)
    monkeypatch.setattr(tray, "RuntimeController", create_controller)
    monkeypatch.setattr(settings_ui, "SettingsView", create_view)
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))
    monkeypatch.setattr(messagebox, "askokcancel", lambda *args, **kwargs: True)

    tray.run_tray(config, path, force_dry_run=True)

    assert failures == []
    assert len([call for call in calls if isinstance(call, AppConfig)]) >= 2
    assert controllers[0].worker is None
    assert not icons[0]._running


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_settings_layout_at_small_window_and_scaled_fonts(tmp_path: Path, request, monkeypatch) -> None:
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from dataclasses import fields
    from tkinter import ttk

    from dosbox_voice import settings_ui
    from dosbox_voice.settings_ui import SettingsView

    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.8)
        style = ttk.Style(root)
        style.theme_use("vista")
        native_layouts = {
            name: style.layout(name) for name in ("TEntry", "TCombobox", "TCheckbutton", "Vertical.TScrollbar")
        }
        monkeypatch.setattr(settings_ui, "desktop_work_area", lambda root: (0, 0, 800, 600))
        config = AppConfig()
        view = SettingsView(root, config, tmp_path / "config.toml", force_dry_run=True)
        root.update()
        assert root.winfo_width() == 752
        assert root.winfo_height() == 504
        assert root.winfo_rootx() + root.winfo_width() <= 800
        assert root.winfo_rooty() + root.winfo_height() <= 600
        for control in view.controls.values():
            if isinstance(control, tk.Text):
                continue
            name = control.cget("style") or control.winfo_class()
            assert style.layout(name) == native_layouts[control.winfo_class()]
        assert style.layout("Vertical.TScrollbar") == native_layouts["Vertical.TScrollbar"]
        hotkey = view.controls[("hotkey", "combination")]
        hotkey.set("f11")
        assert view.variables[("hotkey", "combination")].get() == "f11"
        hotkey.set("f1")
        checkbox = view.controls[("hotkey", "suppress")]
        checkbox.invoke()
        assert not view.variables[("hotkey", "suppress")].get()
        checkbox.invoke()
        assert view.variables[("hotkey", "suppress")].get()
        original_log = view.log.get("1.0", "end")
        view.log.insert("end", "Read-only output must not accept edits")
        assert view.log.get("1.0", "end") == original_log
        for section in ("hotkey", "audio", "transcription", "target", "injection"):
            for field in fields(getattr(config, section)):
                assert (section, field.name) in view.controls
        for width, height in ((820, 560), (700, 480), (1060, 780)):
            root.geometry(f"{width}x{height}")
            root.update()
            for section, page in view.pages.items():
                view.navigation[section].invoke()
                root.update()
                assert view.notebook.select() == str(page)
                for widget in (view.save_button, view.reload_button, view.pause_button, view.navigation[section]):
                    assert widget.winfo_ismapped()
                    assert widget.winfo_rootx() >= root.winfo_rootx()
                    assert widget.winfo_rootx() + widget.winfo_width() <= root.winfo_rootx() + root.winfo_width()
                    assert widget.winfo_rooty() + widget.winfo_height() <= root.winfo_rooty() + root.winfo_height()
                for action in (view.save_button, view.reload_button):
                    bottom_gap = root.winfo_rooty() + root.winfo_height() - (
                        action.winfo_rooty() + action.winfo_height()
                    )
                    assert 8 <= bottom_gap <= 16
                if section in ("phrases", "activity"):
                    editor = view.phrases if section == "phrases" else view.log
                    assert editor.winfo_width() > 250
                    assert editor.winfo_height() > 60
                elif section == "test":
                    assert view.test_output.winfo_width() > 250
                    for button in (
                        view.record_test_button, view.stop_test_button,
                        view.send_test_button, view.cancel_send_button,
                    ):
                        assert button.winfo_rootx() + button.winfo_width() <= page.winfo_rootx() + page.winfo_width()
                        assert button.winfo_rooty() + button.winfo_height() <= page.winfo_rooty() + page.winfo_height()
                else:
                    for (key, _), control in view.controls.items():
                        if key != section:
                            continue
                        assert control.winfo_width() >= (80 if isinstance(control, ttk.Checkbutton) else 120)
                        assert control.winfo_rootx() + control.winfo_width() <= page.winfo_rootx() + page.winfo_width()
                        placement = control.master if isinstance(control, tk.Text) else control
                        title = placement.master.grid_slaves(row=0, column=0)[0]
                        if int(placement.grid_info()["row"]) == 2:
                            assert title.winfo_rooty() + title.winfo_height() < control.winfo_rooty()
                        else:
                            assert title.winfo_rootx() + title.winfo_width() < control.winfo_rootx()
                        if isinstance(control, tk.Text):
                            assert control.winfo_height() >= 100
                            assert control.yview() == (0.0, 1.0)
                    if section == "transcription":
                        canvas = view.prepare_button.master.master.master
                        canvas.yview_moveto(1)
                        root.update_idletasks()
                        assert view.prepare_button.winfo_rooty() >= canvas.winfo_rooty()
                        assert view.prepare_button.winfo_rooty() + view.prepare_button.winfo_height() <= canvas.winfo_rooty() + canvas.winfo_height()
            if width == 700:
                assert int(view.controls[("target", "allowed_executables")].master.grid_info()["row"]) == 2
        assert "disabled for this launch" in view.mode.cget("text")
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_icon_failure_is_visible_and_never_starts_voice_input(tmp_path: Path, monkeypatch, request) -> None:
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    from tkinter import messagebox

    import pystray

    from dosbox_voice import tray

    path = tmp_path / "config.toml"
    config = load_config(path).config
    errors = []
    stopped = []
    started = []
    real_controller = tray.RuntimeController

    def unexpected_app(*args, **kwargs):
        started.append(True)
        raise AssertionError("voice runtime must not start without a tray icon")

    class FailingIcon:
        def __init__(self, *args, **kwargs):
            self.title = ""

        @property
        def visible(self):
            return False

        @visible.setter
        def visible(self, value):
            raise OSError("notification area unavailable")

        def run_detached(self, *, setup):
            setup(self)

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(pystray, "Icon", FailingIcon)
    monkeypatch.setattr(
        tray, "RuntimeController",
        lambda config: real_controller(config, app_factory=unexpected_app),
    )
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))

    with pytest.raises(tray.TrayError, match="notification area unavailable"):
        tray.run_tray(config, path)

    assert any("notification area unavailable" in error for error in errors)
    assert stopped == [True]
    assert started == []
