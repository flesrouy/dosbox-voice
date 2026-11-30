"""Opt-in Windows desktop smoke test; no microphone, model, or input injection."""

import os
import subprocess
import sys
from dataclasses import asdict, replace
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


def wait_for_model_availability(root, benchmark):
    import time

    deadline = time.monotonic() + 5
    while benchmark._availability_future is not None and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert benchmark._availability_future is None


@pytest.mark.parametrize("activated", [True, False])
def test_windows_miss_activation_detaches_foreground_thread(monkeypatch, activated):
    import ctypes
    import tkinter as tk
    from unittest.mock import Mock, call
    from dosbox_voice.review_ui import _activate_windows_dialog

    user32 = SimpleNamespace(
        SetForegroundWindow=Mock(side_effect=[False, activated]),
        GetForegroundWindow=Mock(return_value=5678),
        GetWindowThreadProcessId=Mock(return_value=20),
        AttachThreadInput=Mock(return_value=True),
    )
    kernel32 = SimpleNamespace(GetCurrentThreadId=Mock(return_value=10))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(side_effect=[user32, kernel32]), raising=False)
    window = SimpleNamespace(wm_frame=lambda: "0x1234")
    if activated:
        _activate_windows_dialog(window)
    else:
        with pytest.raises(tk.TclError, match="did not bring"):
            _activate_windows_dialog(window)
    assert user32.AttachThreadInput.call_args_list == [call(10, 20, True), call(10, 20, False)]


def test_miss_activation_failure_is_reported_without_closing_dialog(monkeypatch, caplog):
    from unittest.mock import Mock
    from dosbox_voice import review_ui

    monkeypatch.setattr(review_ui, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(review_ui, "_activate_windows_dialog", Mock(side_effect=OSError("activation denied")))
    report = Mock()
    monkeypatch.setattr(review_ui.messagebox, "showerror", report)
    dialog = review_ui.MissConfirmationWindow.__new__(review_ui.MissConfirmationWindow)
    dialog.closed = False
    dialog.window = Mock()
    dialog.reference = Mock()
    dialog._activation_id = "pending"
    dialog._activate()
    assert not dialog.closed
    assert "Could not activate miss confirmation" in caplog.text
    assert "activation denied" in report.call_args.args[1]
    assert report.call_args.kwargs["parent"] is dialog.window
    dialog.reference.focus_force.assert_not_called()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_settings_render_while_model_availability_is_pending(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import threading
    import tkinter as tk
    from dosbox_voice import benchmark_ui
    from dosbox_voice.benchmark_models import Readiness
    from dosbox_voice.settings_ui import SettingsView

    gate, started = threading.Event(), threading.Event()
    ui_thread = threading.get_ident()

    def availability(key):
        assert threading.get_ident() != ui_thread
        started.set()
        assert gate.wait(5), "Availability worker was not released."
        return Readiness(True, True, "Local files ready")

    monkeypatch.setattr(benchmark_ui, "readiness", availability)
    root = tk.Tk()
    destroyed = False
    try:
        view = SettingsView(root, AppConfig(), tmp_path / "config.toml", force_dry_run=True)
        assert started.wait(1)
        rendered = []
        root.after_idle(lambda: rendered.append(True))
        root.update()
        assert rendered and view.benchmark._availability_future is not None
        assert view.benchmark.buttons["compare"].instate(["disabled"])
        assert all(check.instate(["disabled"]) for check in view.benchmark.checks)
        gate.set()
        wait_for_model_availability(root, view.benchmark)
        assert "rumble" in view.benchmark.keys() and "base.en-beam5" not in view.benchmark.keys()
        view.benchmark.selected["rumble"].set(False)
        view.benchmark.refresh()
        wait_for_model_availability(root, view.benchmark)
        assert "rumble" not in view.benchmark.keys()
        gate.clear()
        view.benchmark.refresh()
        root.destroy()
        destroyed = True
        assert view.benchmark._availability_closed
    finally:
        gate.set()
        if not destroyed:
            root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_guided_test_panel_preserves_raw_output_and_spacious_actions(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from dosbox_voice.app import SpeechPreview
    from dosbox_voice.mapping import TextAction
    from dosbox_voice import settings_ui
    from dosbox_voice.configuration import InjectionConfig

    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.8)
        monkeypatch.setattr(settings_ui, "desktop_work_area", lambda _: (0, 0, 800, 600))
        config = AppConfig(injection=InjectionConfig(dry_run=False))
        view = settings_ui.SettingsView(root, config, tmp_path / "config.toml", force_dry_run=False)
        view.select("test")
        preview = SpeechPreview("open the damaged gate", None, (TextAction("open the damaged gate"),),
                                1.25, 0.125, "open the damage gate")
        view.update_test(config, state="result", message="Preview ready", preview=preview,
                         ready=True, pending_send=False)
        root.update()
        content = view.test_output.get("1.0", "end")
        assert "Heard (raw):\nopen the damage gate" in content
        assert "Output after corrections:\nopen the damaged gate" in content
        assert "Proposed keyboard input:" in content and "125 ms" in content
        assert "Saved profile:" not in content and view.send_test_button.instate(["!disabled"])
        assert view.test_output.winfo_height() >= 60
        for buttons in (
            (view.record_test_button, view.stop_test_button, view.review_button),
            (view.send_test_button, view.cancel_send_button, view.test_details_button),
        ):
            for left, right in zip(buttons, buttons[1:]):
                assert right.winfo_rootx() - left.winfo_rootx() - left.winfo_width() >= 12
            for button in buttons:
                assert button.winfo_rootx() + button.winfo_width() <= view.test_card.winfo_rootx() + view.test_card.winfo_width()
                assert button.winfo_rooty() + button.winfo_height() <= view.test_card.winfo_rooty() + view.test_card.winfo_height()
        view.test_details_button.invoke()
        assert "Saved profile:" in view.test_output.get("1.0", "end")
        view.test_details_button.invoke()
        assert "Saved profile:" not in view.test_output.get("1.0", "end")
        view.update_test(config, state="countdown", message="Sending in 3 seconds", preview=preview,
                         ready=True, pending_send=True)
        assert view.record_test_button.instate(["disabled"]) and view.cancel_send_button.instate(["!disabled"])
        assert view.test_cue.get() == "Sending in 3 seconds"
        for state in ("recording", "transcribing", "sending", "sent"):
            view.update_test(config, state=state, message=state, preview=preview,
                             ready=True, pending_send=False)
            root.update()
            assert view.test_output.winfo_height() >= 60
            assert view.stop_test_button.instate(["!disabled"]) == (state == "recording")
        dry_run = replace(config, injection=replace(config.injection, dry_run=True))
        view.update_test(dry_run, state="result", message="Preview ready", preview=preview,
                         ready=True, pending_send=False)
        assert view.send_test_button.instate(["disabled"])
        view.update_test(config, state="error", message="Microphone could not open", preview=None,
                         ready=False, pending_send=False)
        assert "Microphone could not open" in view.test_output.get("1.0", "end")
        assert view.record_test_button.instate(["disabled"])
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_speech_pages_share_chrome_and_activate_without_slow_repainting(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import time
    import tkinter as tk
    from tkinter import ttk
    from dosbox_voice import benchmark_ui, settings_ui
    from dosbox_voice.benchmark_models import Readiness
    from dosbox_voice.calibration import CalibrationController
    from dosbox_voice.failure_recordings import FailureRecordingStore
    from dosbox_voice.guided_ui import configure_guided_styles
    from dosbox_voice.review_ui import CalibrationWindow
    from dosbox_voice.tray import RuntimeController

    monkeypatch.setattr(benchmark_ui, "readiness", lambda _: Readiness(False, False, "Not prepared"))
    monkeypatch.setattr(settings_ui, "desktop_work_area", lambda _: (0, 0, 800, 600))
    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.8)
        config = AppConfig()
        view = settings_ui.SettingsView(root, config, tmp_path / "config.toml", force_dry_run=True)
        panel = CalibrationWindow(root, CalibrationController(
            RuntimeController(config), FailureRecordingStore(tmp_path / "recordings"),
        ), parent=view.speech_bodies["calibration"])
        panel.open()
        view.select("transcription")
        root.update()
        wait_for_model_availability(root, view.benchmark)
        style = ttk.Style(root)
        chrome = []
        for key in ("model", "test", "calibration"):
            started = time.perf_counter()
            view.speech_notebook.select(view.speech_pages[key])
            root.update()
            assert time.perf_counter() - started < 1.0, f"{key} activation exceeded one second"
            header, body = view.speech_headers[key], view.speech_bodies[key]
            title, subtitle = header.winfo_children()
            assert title.winfo_ismapped() and subtitle.winfo_ismapped()
            assert body.winfo_ismapped() and view.mode.winfo_ismapped()
            chrome.append((
                header.winfo_rootx(), header.winfo_rooty(), header.winfo_width(), header.winfo_height(),
                title.winfo_x(), title.winfo_y(), style.lookup(title.cget("style"), "font"),
                style.lookup(title.cget("style"), "background"), body.cget("style"), str(body.cget("padding")),
            ))
        assert chrome[0] == chrome[1] == chrome[2]
        assert view.stop_test_button.winfo_reqheight() == panel.start_button.winfo_reqheight()
        for actions, first, second in (
            (view.test_actions, view.record_test_button, view.stop_test_button),
            (panel.actions, panel.audit_button, panel.start_button),
        ):
            assert second.winfo_x() - first.winfo_x() - first.winfo_width() == 12
            assert actions.winfo_manager()
        theme_changes = []
        root.bind("<<ThemeChanged>>", lambda _: theme_changes.append(True), add="+")
        configure_guided_styles(root)
        for status in ("Ready", "Paused", "Error", "Loading model"):
            view.update_runtime(status, paused=status == "Paused", dry_run=True, forced=True, testing=True)
            root.update()
        assert theme_changes == []
        assert panel.audit_page._compact
        cue_writes = []
        panel.cue.trace_add("write", lambda *_: cue_writes.append(True))
        for _ in range(2):
            panel.update()
            root.update()
        assert cue_writes == []
        assert not panel.audit_page.body_label.winfo_ismapped()
        for widget in panel.audit_page.winfo_children():
            if widget.winfo_ismapped():
                assert widget.winfo_y() + widget.winfo_height() <= panel.audit_page.winfo_height()
        before = [(widget.winfo_x(), widget.winfo_y(), widget.winfo_width(), widget.winfo_height())
                  for widget in (view.speech_headers["calibration"], panel.actions, panel.audit_page)]
        for _ in range(2):
            root.withdraw()
            root.update()
            started = time.perf_counter()
            root.deiconify()
            panel.open()
            root.update()
            assert time.perf_counter() - started < 1.0
        assert before == [(widget.winfo_x(), widget.winfo_y(), widget.winfo_width(), widget.winfo_height())
                          for widget in (view.speech_headers["calibration"], panel.actions, panel.audit_page)]
        assert theme_changes == []
        root.geometry("1000x760")
        root.update()
        assert not panel.audit_page._compact and panel.audit_page.body_label.winfo_ismapped()
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
@pytest.mark.parametrize("spoken_punctuation", [False, True])
def test_flagged_miss_review_confirms_reference_without_copying_audio(tmp_path, request, spoken_punctuation):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.configuration import InjectionConfig
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.review_ui import FailureReviewWindow
    from dosbox_voice.tray import RuntimeController

    store = FailureRecordingStore(tmp_path / "recordings")
    runtime = RuntimeController(AppConfig(injection=InjectionConfig(spoken_punctuation=spoken_punctuation)))
    key = store.save(FailureRecording(AudioClip(np.full(8000, 0.1), 16000, 0.5),
                                     "open damage gate", runtime.config.transcription), "", needs_review=True)
    runtime.last_recording = store.load(key)
    audio = (store.root / f"{key}.wav").read_bytes()
    root = tk.Tk()
    try:
        saved = []
        window = FailureReviewWindow(root, runtime, store, on_saved=lambda: saved.append(key))
        window.open()
        root.update()
        assert window.reference.get() == ("open damage gate" if spoken_punctuation else "")
        assert store.load(key).needs_review
        assert "FLAGGED" in window.table.item(key, "values")[0]
        window.reference.set("open the damaged gate")
        window.save()
        assert saved == [key]
        window.close()
        window.open()
        assert window.reference.get() == "open the damaged gate"
        assert not window.current.needs_review
        assert store.keys() == [key] and (store.root / f"{key}.wav").read_bytes() == audio
        window.close()
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
@pytest.mark.parametrize("edit_words", [False, True])
def test_correction_fields_show_punctuation_and_preserve_spoken_labels(tmp_path, request, edit_words):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.configuration import InjectionConfig
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.mapping import SequenceParseError
    from dosbox_voice.review_ui import FailureReviewWindow, MissConfirmationWindow
    from dosbox_voice.tray import RuntimeController

    raw = "Why have you come here to question Mark?"
    config = AppConfig(injection=InjectionConfig(spoken_punctuation=True))
    store = FailureRecordingStore(tmp_path / "recordings")
    key = store.save(
        FailureRecording(AudioClip(np.full(8000, 0.1), 16000, 0.5), raw, config.transcription),
        "", needs_review=True,
    )
    audio = (store.root / f"{key}.wav").read_bytes()
    root = tk.Tk()
    root.withdraw()
    try:
        dialog = MissConfirmationWindow(root, store, key, lambda: None, spoken_punctuation=True)
        root.update()
        assert dialog.reference.get("1.0", "end-1c") == "Why have you come here to?"
        if edit_words:
            dialog.reference.delete("1.0", "end")
            dialog.reference.insert("1.0", "Why have you come here to/")
            with pytest.raises(SequenceParseError, match="Show spoken words"):
                dialog.save()
            assert store.load(key).needs_review and not dialog.closed
            dialog.reference.delete("1.0", "end")
            dialog.reference.insert("1.0", "Why have they come here to?")
        dialog.save()
        recording = store.load(key)
        assert recording.transcript == raw
        assert recording.reference == ("Why have they come here to question Mark" if edit_words else raw)
        assert not recording.needs_review

        runtime = RuntimeController(config)
        runtime.last_recording = recording
        review = FailureReviewWindow(root, runtime, store)
        review.open()
        root.update()
        assert "question Mark" not in review.reference.get()
        assert review.reference.get().endswith("to?")
        review.show_words.set(True)
        review.toggle_spoken_words()
        assert "question Mark" in review.reference.get()
        review.reference.set(review.reference.get().replace("question Mark", "forward slash"))
        review.save()
        review.show_words.set(False)
        review.toggle_spoken_words()
        assert review.reference.get().endswith("to/")
        assert store.load(key).transcript == raw
        assert "forward slash" in store.load(key).reference
        assert (store.root / f"{key}.wav").read_bytes() == audio
        review.close()
        runtime.config = AppConfig(injection=InjectionConfig(spoken_punctuation=False))
        review.open()
        assert "forward slash" in review.reference.get()
        review.close()
        runtime.config = config
        review.open()
        assert review.reference.get().endswith("to/")
        review.close()
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
def test_miss_confirmation_prefills_raw_text_and_keeps_deferred_clips_unreviewed(tmp_path, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingError, FailureRecordingStore
    from dosbox_voice.review_ui import MissConfirmationWindow

    store = FailureRecordingStore(tmp_path / "recordings")
    clip = AudioClip(np.full(8000, 0.1), 16000, 0.5)
    key = store.save(FailureRecording(clip, "open the damage gate", AppConfig().transcription), "", needs_review=True)
    second = store.save(FailureRecording(clip, "different words", AppConfig().transcription), "", needs_review=True)
    original = (store.root / f"{key}.wav").read_bytes()
    closed = []
    root = tk.Tk()
    root.withdraw()
    callback_errors = []
    root.report_callback_exception = lambda kind, error, tb: callback_errors.append(error)
    try:
        root.tk.call("tk", "scaling", 1.8)
        dialog = MissConfirmationWindow(root, store, key, lambda: closed.append(key))
        root.update()
        assert dialog.window.winfo_viewable()
        assert dialog.window.winfo_width() <= 752 and dialog.window.winfo_height() <= 504
        assert dialog.reference.get("1.0", "end-1c") == "open the damage gate"
        assert store.load(key).reference == "" and store.load(key).needs_review
        dialog.reference.delete("1.0", "end")
        with pytest.raises(FailureRecordingError, match="actually said"):
            dialog.save()
        assert store.load(key).needs_review and not dialog.closed
        dialog.reference.insert("1.0", "open the damaged gate")
        dialog.save()
        assert closed == [key]
        assert store.load(key).reference == "open the damaged gate" and not store.load(key).needs_review
        assert (store.root / f"{key}.wav").read_bytes() == original
        assert store.load(second).needs_review
        deferred = MissConfirmationWindow(root, store, second, lambda: closed.append(second))
        deferred.close()
        root.update()
        assert callback_errors == []
        assert store.load(second).reference == "" and store.load(second).needs_review
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
@pytest.mark.parametrize("settings_visible", [False, True])
def test_miss_confirmation_activates_once_over_another_application(tmp_path, request, settings_visible):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import ctypes
    import time
    import tkinter as tk
    from ctypes import wintypes

    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.review_ui import MissConfirmationWindow

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.argtypes = ()
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.SetForegroundWindow.restype = wintypes.BOOL
    root = tk.Tk()
    if not settings_visible:
        root.withdraw()
    root.update()
    competitor = subprocess.Popen(
        [sys.executable, "-c",
         "import tkinter as tk; root = tk.Tk(); root.title('Correction focus test competitor'); "
         "root.update(); root.lift(); root.focus_force(); "
         "print(root.wm_frame(), flush=True); root.after(25000, root.destroy); root.mainloop()"],
        stdout=subprocess.PIPE, text=True,
    )
    dialog = None
    try:
        assert competitor.stdout is not None
        competitor_hwnd = int(competitor.stdout.readline().strip(), 16)

        def wait_for_foreground(hwnd):
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                root.update()
                if user32.GetForegroundWindow() == hwnd:
                    break
                time.sleep(0.01)
            assert user32.GetForegroundWindow() == hwnd, (
                user32.GetForegroundWindow(), hwnd, root.wm_frame(), root.focus_get(),
            )

        wait_for_foreground(competitor_hwnd)
        store = FailureRecordingStore(tmp_path / "recordings")
        clip = AudioClip(np.full(8000, 0.1), 16000, 0.5)
        key = store.save(
            FailureRecording(clip, "open the gate", AppConfig().transcription), "", needs_review=True,
        )
        dialog = MissConfirmationWindow(root, store, key, lambda: None)
        root.update()
        wait_for_foreground(int(dialog.window.wm_frame(), 16))
        assert dialog.window.focus_get() == dialog.reference
        assert not dialog.window.attributes("-topmost")
        assert root.state() == ("normal" if settings_visible else "withdrawn")
        assert user32.SetForegroundWindow(competitor_hwnd)
        wait_for_foreground(competitor_hwnd)
        for _ in range(10):
            root.update()
            time.sleep(0.01)
        assert user32.GetForegroundWindow() == competitor_hwnd
        assert not dialog.window.attributes("-topmost")
    finally:
        if dialog is not None:
            dialog.close()
        competitor.terminate()
        competitor.wait(timeout=5)
        if competitor.stdout is not None:
            competitor.stdout.close()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
def test_microphone_pre_record_controls_and_active_indicator(tmp_path, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from dosbox_voice.settings_ui import SettingsView

    root = tk.Tk()
    try:
        view = SettingsView(root, AppConfig(), tmp_path / "config.toml", force_dry_run=True)
        view.mark_saved()
        view.select("audio")
        root.update()
        duration = view.controls[("audio", "pre_record_ms")]
        assert not view.get_value("audio", "pre_record_enabled")
        assert duration.instate(["disabled"])
        view.set_value("audio", "pre_record_enabled", True)
        view.set_value("audio", "pre_record_ms", 500)
        assert duration.instate(["!disabled"]) and view.dirty
        view.set_value("audio", "pre_record_enabled", False)
        assert duration.instate(["disabled"])
        view.set_value("audio", "pre_record_enabled", True)
        assert str(view.get_value("audio", "pre_record_ms")) == "500"
        view.update_runtime("Ready", paused=False, dry_run=True, forced=True, buffering_ms=500)
        assert "MIC BUFFER ON: 500 ms" in view.mode.cget("text")
        view.update_runtime("Paused", paused=True, dry_run=True, forced=True)
        assert "MIC BUFFER ON" not in view.mode.cget("text")
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Opt-in Windows desktop test",
)
def test_spoken_punctuation_control_and_raw_preview(tmp_path, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from dosbox_voice.app import SpeechPreview
    from dosbox_voice.configuration import InjectionConfig
    from dosbox_voice.mapping import TextAction
    from dosbox_voice.settings_ui import SettingsView

    root = tk.Tk()
    try:
        view = SettingsView(root, AppConfig(), tmp_path / "config.toml", force_dry_run=False)
        view.mark_saved()
        view.select("injection")
        root.update()
        assert view.get_value("injection", "spoken_punctuation")
        control = view.controls[("injection", "spoken_punctuation")]
        assert control.master.grid_slaves(row=0, column=0)[0].cget("text") == "Spoken punctuation"
        control.invoke()
        assert view.dirty and not view.get_value("injection", "spoken_punctuation")
        control.invoke()
        assert view.get_value("injection", "spoken_punctuation")
        assert not view.get_value("injection", "keep_final_period")
        assert view.get_value("injection", "press_enter")
        assert str(view.get_value("injection", "character_delay_ms")) == "30"
        view.controls[("injection", "keep_final_period")].invoke()
        assert view.get_value("injection", "keep_final_period")
        view.controls[("injection", "keep_final_period")].invoke()
        view.controls[("injection", "press_enter")].invoke()
        assert not view.get_value("injection", "press_enter")
        config = AppConfig(injection=InjectionConfig(
            spoken_punctuation=True, keep_final_period=False, press_enter=False,
        ))
        raw = "Why do you come here, question mark?"
        preview = SpeechPreview(raw, None, (TextAction("Why do you come here?"),), 0.5, 0.1, raw)
        view.select("test")
        view.update_test(config, state="result", message="Preview ready", preview=preview,
                         ready=True, pending_send=False)
        root.update()
        content = view.test_output.get("1.0", "end")
        assert "Heard (raw):\n" + raw in content
        assert "Proposed keyboard input:\n'Why do you come here?'" in content
        view._toggle_test_details()
        assert "Spoken punctuation enabled:" in view.test_output.get("1.0", "end")
        raw = "A short phrase."
        preview = SpeechPreview(raw, None, (TextAction("A short phrase"),), 0.5, 0.1, raw)
        view.update_test(config, state="result", message="Preview ready", preview=preview,
                         ready=True, pending_send=False)
        content = view.test_output.get("1.0", "end")
        assert "Heard (raw):\nA short phrase." in content
        assert "Proposed keyboard input:\n'A short phrase'" in content
        assert "<ENTER>" not in content and "Final period omitted" in content
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
@pytest.mark.parametrize("interrupt,result,completed", [
    (False, "validated", False), (True, "validated", False),
    (False, "rejected", False), (True, "rejected", False),
    (False, "validated", True), (False, "rejected", True),
])
def test_tray_automatically_trains_saved_corrections_and_persists_passing_adapter(tmp_path, monkeypatch, request, interrupt, result, completed):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import time
    import tkinter as tk
    import pystray
    from tkinter import messagebox
    from dosbox_voice import automatic_training, tray
    from dosbox_voice.failure_recordings import FailureRecordingStore
    from dosbox_voice.rumble_training import atomic_json
    from pystray._util import win32

    _, collection = training_collection(tmp_path, monkeypatch, clips=40)
    store = collection.store
    for index, (reference, raw) in enumerate((
        ("follow the changed route", "follow the change route"),
        ("describe the arranged lanterns", "describe the arrange lanterns"),
    )):
        clip = store.load(collection.evidence[index]["key"])
        store.save(replace(clip, clip=replace(clip.clip, samples=clip.clip.samples[::-1].copy()), transcript=raw), reference)
    original_audio = {path.name: path.read_bytes() for path in store.root.iterdir()}
    monkeypatch.setattr("dosbox_voice.failure_recordings.FailureRecordingStore",
                        lambda root=None: FailureRecordingStore(root or store.root))
    monkeypatch.setattr(automatic_training, "training_dependencies", lambda: None)
    monkeypatch.setattr(tray, "dosbox_running", lambda: False)
    monkeypatch.setattr(tray, "create_model_manager", lambda _: SimpleNamespace(has_preparation_marker=lambda: True))
    launches, notifications, errors, failures = [], [], [], []
    result_message = "Raw evaluation details. " * 20 + "Full result retained in Activity."
    controllers, views = [], []
    real_controller = tray.RuntimeController
    from dosbox_voice.settings_ui import SettingsView

    def create_controller(config, **kwargs):
        def app_factory(config, **options):
            def run():
                options["on_ready"]()
                options["stop_event"].wait()
            return SimpleNamespace(run=run)
        controller = real_controller(config, app_factory=app_factory, **kwargs)
        controllers.append(controller)
        return controller

    def create_view(*args, **kwargs):
        view = SettingsView(*args, **kwargs)
        views.append(view)
        return view

    monkeypatch.setattr(tray, "RuntimeController", create_controller)
    monkeypatch.setattr("dosbox_voice.settings_ui.SettingsView", create_view)

    def launch(command, **kwargs):
        import json
        request_path = Path(command[-1])
        data = json.loads(request_path.read_text())
        assert data["saved_evaluation"] and len(data["dataset"]["final"]) == 8
        launches.append(data["id"])
        atomic_json(request_path.parent / "status.json", {"state": result, "message": result_message})
        process = SimpleNamespace(returncode=None if interrupt else 0)
        process.poll = lambda: process.returncode
        process.terminate = lambda: setattr(process, "returncode", -15)
        process.wait = lambda **kwargs: process.returncode
        return process

    monkeypatch.setattr(automatic_training, "subprocess", SimpleNamespace(
        Popen=launch, CREATE_NO_WINDOW=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        TimeoutExpired=subprocess.TimeoutExpired, STDOUT=subprocess.STDOUT,
    ))
    def notify(message, title):
        win32.NOTIFYICONDATAW(szInfo=message, szInfoTitle=title)
        notifications.append(message)

    icon = SimpleNamespace(visible=False, update_menu=lambda: None, stop=lambda: None, notify=notify)
    icon.run_detached = lambda setup: setup(icon)
    monkeypatch.setattr(pystray, "Icon", lambda *args, **kwargs: icon)
    monkeypatch.setattr(messagebox, "showerror", lambda *args, **kwargs: errors.append(args))
    monkeypatch.setattr(messagebox, "askokcancel", lambda *args, **kwargs: pytest.fail("No interaction is needed"))
    path = tmp_path / "config.toml"
    load_config(path)
    path.write_text(path.read_text().replace('model = "tiny.en"', 'model = "rumble"').replace('compute_type = "int8"', 'compute_type = "float32"'))
    previous_state = None
    if completed:
        from threading import Event
        from dosbox_voice.recording_audit import audit_recordings

        profile = load_config(path).config.transcription
        runtime = SimpleNamespace(worker=None, benchmark_active=False)
        runtime.suspend_for_benchmark = lambda: setattr(runtime, "benchmark_active", True)
        runtime.resume_after_benchmark = lambda: setattr(runtime, "benchmark_active", False)
        learner = automatic_training.AutomaticTraining(runtime, store)
        report = audit_recordings(store, profile, seen=set(), lineage=[], stop=Event(), reserve_evaluation=True)
        learner.offer(report)
        learner.poll(profile, enabled=True, idle=True, activate=lambda _: None)
        learner.poll(profile, enabled=True, idle=True, activate=lambda _: None)
        assert not learner.active
        previous_state = learner.state_path.read_text()
        learner.close()
        launches.clear()
    offered = []
    real_offer = automatic_training.AutomaticTraining.offer

    def observe_offer(learner, report):
        offered.append(learner)
        real_offer(learner, report)

    monkeypatch.setattr(automatic_training.AutomaticTraining, "offer", observe_offer)
    real_tk = tk.Tk

    def create_root():
        root = real_tk()
        deadline = time.monotonic() + 10
        opened = False

        def check():
            nonlocal opened
            try:
                saved = load_config(path).config
                if completed and offered and offered[-1].pending is None:
                    assert not launches and not notifications and not errors
                    assert not saved.transcription.rumble_adapter and not offered[-1].active
                    assert offered[-1].state_path.read_text() == previous_state
                    assert "FINE-TUNING READY:" not in views[0].log.get("1.0", "end")
                    root.quit()
                    return
                if interrupt and launches:
                    if not opened:
                        opened = True
                        views[0].select("test")
                        root.deiconify()
                    elif not controllers[0].benchmark_active:
                        assert controllers[0].preview_mode.is_set()
                        assert not saved.transcription.rumble_adapter and not errors
                        root.quit()
                        return
                if saved.transcription.rumble_adapter:
                    assert launches == [saved.transcription.rumble_adapter]
                    assert root.state() == "withdrawn" and not errors
                    assert any("applied automatically" in message for message in notifications)
                    assert saved.learning.automatic_fine_tuning
                    assert result_message in views[0].log.get("1.0", "end")
                    root.quit()
                    return
                if not interrupt and result == "rejected" and any(
                    message.startswith("VOICE LEARNING: Current model retained.") for message in notifications
                ):
                    assert not saved.transcription.rumble_adapter and launches and not errors
                    assert root.state() == "withdrawn" and not controllers[0].benchmark_active
                    assert result_message in views[0].log.get("1.0", "end")
                    root.quit()
                    return
                assert time.monotonic() < deadline, "Automatic correction training did not run"
                root.after(100, check)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        root.after(100, check)
        return root

    monkeypatch.setattr(tk, "Tk", create_root)
    tray.run_tray(load_config(path).config, path)
    assert not failures and not errors
    if not completed:
        assert any(message.startswith("VOICE LEARNING: Automatically fine-tuning") for message in notifications)
        assert not any(message.startswith("FINE-TUNING READY:") for message in notifications)
    assert {path.name: path.read_bytes() for path in store.root.iterdir()} == original_audio


def training_collection(tmp_path, monkeypatch, *, clips=28):
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.calibration import CalibrationController, GAME_PROMPTS, command_words
    from dosbox_voice.calibration_analysis import analyze
    from dosbox_voice.configuration import TranscriptionConfig
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.tray import RuntimeController
    from dosbox_voice import training_ui

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(training_ui, "training_dependencies", lambda: None)
    profile = TranscriptionConfig(model="rumble", compute_type="float32")
    runtime = RuntimeController(AppConfig(transcription=profile))
    runtime.status = "Ready"
    runtime.preview_mode.set()
    store = FailureRecordingStore(tmp_path / "recordings")
    collection = CalibrationController(runtime, store)
    collection.game, collection.round, collection.state, collection.active = "Space Quest", 2, "between", True
    collection.prompts = [{"text": text, "source": text, "reason": "Baseline", "focus": ""} for text in GAME_PROMPTS[collection.game]]
    collection.seen = set(GAME_PROMPTS[collection.game])
    collection.history = [{"round": 1}]
    for index in range(clips):
        text = f"examine object {index}"
        samples = np.sin(np.arange(8000, dtype=np.float32) * (0.01 + index * 0.001)) * 0.2
        samples[:800] = samples[-800:] = 0
        key = store.save(FailureRecording(AudioClip(samples, 16000, 0.5), text, profile), text)
        collection.evidence.append({
            "key": key, "reference": text, "transcript": text, "source": text,
            "eligible": True, "round": 1, "errors": [],
        })
    collection.analysis = analyze(collection.evidence, [], 1, command_words)
    return runtime, collection


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_tempo_diagnostic_resumes_pace_labels_and_prepares_balanced_independent_evaluation(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import time
    from tkinter import ttk
    from collections import Counter
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice.review_ui import CalibrationWindow
    from dosbox_voice.training_ui import TrainingWindow
    from dosbox_voice.app import SpeechPreview
    from dosbox_voice import review_ui

    runtime, controller = training_collection(tmp_path, monkeypatch)
    monkeypatch.setattr(review_ui.messagebox, "askokcancel", lambda *args, **kwargs: True)
    root = tk.Tk()
    try:
        root.geometry("540x376")
        root.tk.call("tk", "scaling", 1.8)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        parent = ttk.Frame(root)
        parent.grid(row=0, column=0, sticky="nsew")
        main = CalibrationWindow(root, controller, parent=parent, activate=lambda _: pytest.fail("No activation requested"))
        main.open()
        controller._checkpoint()
        main.analyze_saved(tempo=True)
        deadline = time.monotonic() + 5
        while controller.auditing and time.monotonic() < deadline:
            controller.poll()
            main.update()
            root.update()
            time.sleep(0.01)
        assert controller.audit_report.diagnostic_kind == "tempo"
        main.recommended_button.invoke()
        assert len(controller.prompts) == 9 and len({item["text"] for item in controller.prompts}) == 3
        run = controller.prompts[0]["tempo_run"]
        for index in range(9):
            prompt = controller.prompt
            transcript = "a different result" if index == 1 else prompt
            samples = np.sin(np.arange(8000, dtype=np.float32) * (0.1 + index * 0.002)) * 0.2
            samples[:1600] = samples[-1600:] = 0
            runtime.last_recording = FailureRecording(AudioClip(samples, 16000, 0.5), transcript, controller.profile)
            runtime.latest_preview = SpeechPreview(transcript, None, (), 0.5, 0.1, transcript)
            runtime.recording_revision += 1
            runtime.test_state = "result"
            controller.state = "transcribing"
            controller.poll()
            if index == 1:
                assert controller.state == "review"
                controller.cancel()
                controller.start(controller.game, "Raw recognition", resume=True)
                assert controller.recording.tempo.condition == "faster"
                assert controller.recording.tempo.run == run
                controller.accept(prompt)
            main.update()
            root.update()
            for widget in main.window.winfo_children():
                if widget.winfo_ismapped():
                    assert widget.winfo_y() + widget.winfo_height() <= main.window.winfo_height()
        assert controller.completed and not controller.active
        assert len(controller.evidence) == 37 and runtime.config.transcription.rumble_adapter == ""
        assert sum(item.get("tempo", {}).get("run") == run for item in controller.evidence) == 9
        from dosbox_voice.recording_audit import RecordingAudit
        controller.audit_report = RecordingAudit(
            controller.profile, (), "Synthetic supported-pace layout.", "tuning", [], [],
            {"usable": 37, "exact": 36, "contexts": 31}, "tempo",
            {"complete": 3, "supported": True, "capture": False,
             "conditions": {condition: {"matched": 3 if condition == "natural" else 1, "clips": 3}
                            for condition in ("natural", "faster", "varied")}},
        )
        main.update()
        root.update()
        for widget in main.audit_page.winfo_children():
            if widget.winfo_ismapped():
                assert widget.winfo_y() + widget.winfo_height() <= main.audit_page.winfo_height()
        flow = TrainingWindow(root, controller, lambda _: pytest.fail("No activation requested"), parent=parent)
        root.update()
        assert flow.tempo_evaluation and flow.process is None
        assert Counter(item["tempo_condition"] for item in flow.final.reserved) == {"natural": 4, "faster": 2, "varied": 2}
        flow.record_button.invoke()
        root.update()
        assert "Faster, steady pace" in flow.cue.get()
        for widget in flow.capture_page.winfo_children():
            if widget.winfo_ismapped():
                assert widget.winfo_y() + widget.winfo_height() <= flow.capture_page.winfo_height()
        flow.close()
    finally:
        controller.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_saved_audit_runs_without_a_model_and_starts_only_an_explicit_inline_diagnostic(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import time
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice.review_ui import CalibrationWindow
    from dosbox_voice import settings_ui, review_ui

    runtime, collection = training_collection(tmp_path, monkeypatch)
    profile = runtime.config.transcription
    for index in range(11):
        text = "look behind the damaged control panel"
        samples = np.zeros(8000, dtype=np.float32)
        samples[2000:6000] = np.sin(np.arange(4000, dtype=np.float32) * (0.08 + index * 0.001)) * 0.2
        collection.store.save(FailureRecording(AudioClip(samples, 16000, 0.5),
                                              text.replace("damaged", "damage") if index < 3 else text, profile), text)
    collection._checkpoint()
    collection.active, collection.state = False, "idle"
    runtime.status = "Model not loaded"
    consent = []
    monkeypatch.setattr(review_ui.messagebox, "askokcancel", lambda title, *args, **kwargs: consent.append(title) or True)
    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.8)
        monkeypatch.setattr(settings_ui, "desktop_work_area", lambda root: (0, 0, 800, 600))
        view = settings_ui.SettingsView(root, runtime.config, tmp_path / "config.toml", force_dry_run=True)
        main = CalibrationWindow(root, collection, parent=view.speech_bodies["calibration"])
        view.select("calibration")
        main.open()
        root.update()
        size = root.winfo_width(), root.winfo_height()
        progress = collection.store._progress_path(profile, collection.game, collection.goal).read_bytes()
        main.audit_button.invoke()
        assert collection.auditing and runtime.automatic_recording.is_set()
        deadline = time.monotonic() + 5
        while collection.auditing and time.monotonic() < deadline:
            collection.poll()
            main.update()
            root.update()
            time.sleep(0.01)
        assert not collection.auditing and collection.audit_report is not None
        assert collection.audit_report.recommendation == "diagnostic"
        assert not runtime.automatic_recording.is_set() and runtime.worker is None
        assert collection.store._progress_path(profile, collection.game, collection.goal).read_bytes() == progress
        assert consent == [] and main.visible_page is main.audit_page
        assert not main.audit_output.winfo_ismapped()
        assert main.audit_page.title.get() == "Check a pattern with new words"
        report = collection.audit_report
        assert main.audit_page.values[0].get() == str(report.stats["usable"])
        assert main.audit_page.values[1].get() == f"{report.stats['exact']}/{report.stats['usable']}"
        assert all(widget.winfo_class() != "TNotebook" for widget in main.window.winfo_children())
        assert main.recommended_button.winfo_ismapped()
        assert (root.winfo_width(), root.winfo_height()) == size
        for container in (main.window, main.audit_page, main.audit_button.master):
            for widget in container.winfo_children():
                if widget.winfo_ismapped():
                    assert widget.winfo_x() + widget.winfo_width() <= container.winfo_width()
                    assert widget.winfo_y() + widget.winfo_height() <= container.winfo_height()
        remapped = []
        main.recommended_button.bind("<Map>", lambda _: remapped.append("mapped"))
        main.recommended_button.bind("<Unmap>", lambda _: remapped.append("hidden"))
        for _ in range(2):
            main.update()
            root.update()
        assert remapped == []
        runtime.status = "Ready"
        main.recommended_button.invoke()
        root.update()
        assert consent == ["Start recommended diagnostic round?"]
        assert collection.collection_kind == "diagnostic" and collection.state == "countdown"
        assert len(collection.prompts) == 6 and collection.history == [{"round": 1}]
        assert main.visible_page is main.recognition_page
        assert not any(isinstance(widget, tk.Toplevel) for widget in root.winfo_children())
        main.close()
        assert not runtime.automatic_recording.is_set()
        assert collection.saved_session(collection.game, collection.goal)["collection_kind"] == "diagnostic"
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_audit_tuning_recommendation_opens_only_the_existing_inline_preparation(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from tkinter import ttk
    import numpy as np
    from threading import Event
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice.recording_audit import audit_recordings
    from dosbox_voice.review_ui import CalibrationWindow

    monkeypatch.setattr("dosbox_voice.review_ui.messagebox.showerror", lambda *args, **kwargs: pytest.fail(str(args)))
    runtime, collection = training_collection(tmp_path, monkeypatch, clips=36)
    for index, (reference, raw) in enumerate((
        ("follow the changed route", "follow the change route"),
        ("describe the arranged lanterns", "describe the arrange lanterns"),
    )):
        samples = np.zeros(8000, dtype=np.float32)
        samples[2000:6000] = np.sin(np.arange(4000, dtype=np.float32) * (0.08 + index * 0.001)) * 0.2
        collection.store.save(FailureRecording(AudioClip(samples, 16000, 0.5), raw, runtime.config.transcription), reference)
    collection._checkpoint()
    collection.active, collection.state = False, "idle"
    collection.audit_report = audit_recordings(
        collection.store, runtime.config.transcription, seen=collection.seen, lineage=collection.evidence, stop=Event(),
    )
    assert collection.audit_report.recommendation == "tuning"
    root = tk.Tk()
    try:
        root.geometry("820x560")
        parent = ttk.Frame(root)
        parent.pack(fill="both", expand=True)
        main = CalibrationWindow(root, collection, parent=parent, activate=lambda _: pytest.fail("No candidate exists"))
        main.open()
        root.update()
        main.recommended_button.invoke()
        flow = collection.training
        root.update()
        assert flow is not None and flow.dialog is None
        assert flow.window.master is parent and flow.process is None
        assert not runtime.benchmark_active and len(collection.evidence) == 38
        assert flow.final is None and flow.evaluation_ready
        assert flow.train_button.instate(["!disabled"]) and not flow.record_button.winfo_ismapped()
        assert flow.request["saved_evaluation"] and len(flow.request["dataset"]["final"]) == 8
        flow.close()
        main.update()
        root.update()
        assert main.visible_page is main.audit_page
        assert runtime.config.transcription.rumble_adapter == ""
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_gameplay_correction_review_leads_to_audited_weight_training(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import time
    import tkinter as tk
    from tkinter import ttk
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.calibration import CalibrationController
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice.review_ui import CalibrationWindow, FailureReviewWindow

    runtime, previous = training_collection(tmp_path, monkeypatch, clips=36)
    store = previous.store
    for index, (reference, raw) in enumerate((
        ("follow the changed route", "follow the change route"),
        ("describe the arranged lanterns", "describe the arrange lanterns"),
    )):
        samples = np.zeros(8000, dtype=np.float32)
        samples[2000:6000] = np.sin(np.arange(4000, dtype=np.float32) * (0.08 + index * 0.001)) * 0.2
        store.save(FailureRecording(AudioClip(samples, 16000, 0.5), raw, runtime.config.transcription), reference)
    collection = CalibrationController(runtime, store)
    root = tk.Tk()
    try:
        parent = ttk.Frame(root)
        parent.pack(fill="both", expand=True)
        main = CalibrationWindow(root, collection, parent=parent, activate=lambda _: pytest.fail("No candidate exists"))
        review = FailureReviewWindow(root, runtime, store, on_train=main.analyze_saved)
        review.open()
        root.update()
        runtime.test_state = "recording"
        review.update()
        assert review.train_button.instate(["disabled"])
        runtime.test_state = "idle"
        review.update()
        review.train_button.invoke()
        deadline = time.monotonic() + 5
        while collection.auditing and time.monotonic() < deadline:
            collection.poll()
            main.update()
            root.update()
            time.sleep(0.01)
        assert collection.audit_report.recommendation == "tuning"
        assert collection.round == 0 and not collection.history
        main.recommended_button.invoke()
        flow = collection.training
        assert flow is not None and flow.process is None
        assert len(flow.request["dataset"]["train"]) >= 20
        assert len(flow.request["dataset"]["development"]) >= 8
        assert flow.request["dataset"]["train"][0]["store"] == str(store.root)
        assert flow.final is None and len(flow.request["dataset"]["final"]) == 8
        assert "No new recordings" in flow.plan_text and flow.evaluation_ready
        assert runtime.config.transcription.rumble_adapter == ""
        flow.close()
        review.close()
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_calibration_and_review_fit_small_desktop(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import numpy as np
    import sounddevice as sd
    from dosbox_voice.audio import AudioClip
    from dosbox_voice import settings_ui
    from dosbox_voice.calibration import CalibrationController, GAME_PROMPTS
    from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
    from dosbox_voice.review_ui import CalibrationWindow, FailureReviewWindow
    from dosbox_voice.tray import RuntimeController

    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.8)
        monkeypatch.setattr(settings_ui, "desktop_work_area", lambda root: (0, 0, 800, 600))
        view = settings_ui.SettingsView(root, AppConfig(), tmp_path / "config.toml", force_dry_run=True)
        runtime = RuntimeController(AppConfig())
        store = FailureRecordingStore(tmp_path / "failures")
        calibration = CalibrationController(runtime, store)
        training = CalibrationWindow(root, calibration)
        review = FailureReviewWindow(root, runtime, store)
        for dialog in (training, review):
            dialog.open()
            root.update()
            assert dialog.window.winfo_width() <= 752
            assert dialog.window.winfo_height() <= 504
            for widget in dialog.window.winfo_children():
                assert widget.winfo_y() + widget.winfo_height() <= dialog.window.winfo_height()
        assert training.visible_page is training.audit_page
        assert not training.audit_output.winfo_ismapped()
        assert training.audit_page.metrics.winfo_ismapped()
        training.audit_page.details_button.invoke()
        root.update()
        assert training.audit_output.winfo_height() >= 60
        assert not training.audit_page.metrics.winfo_ismapped()
        training.audit_page.details_button.invoke()
        assert review.table.winfo_height() >= 100
        calibration.game = "Space Quest"
        calibration.index = max(range(len(GAME_PROMPTS["Space Quest"])), key=lambda i: len(GAME_PROMPTS["Space Quest"][i]))
        calibration.state = "review"
        calibration.message = "Check what you actually said, save the correction, or rerecord. Retakes count as additional attempts."
        training.update()
        root.update()
        assert training.output.winfo_height() >= 60
        assert training.stop_button.winfo_rooty() + training.stop_button.winfo_height() <= training.window.winfo_rooty() + training.window.winfo_height()
        assert "test" not in view.navigation
        assert tuple(view.speech_notebook.tab(tab, "text") for tab in view.speech_notebook.tabs()) == ("Model", "Test", "Calibration")
        view.select("calibration")
        calibration.recording = FailureRecording(
            AudioClip(np.full(16000, 0.2, dtype=np.float32), 16000, 1),
            "look behind the damage control panel", runtime.config.transcription,
        )
        embedded = CalibrationWindow(root, calibration, parent=view.speech_bodies["calibration"])
        embedded.open()
        root.update()
        assert view.testing
        assert view.notebook.select() == str(view.pages["transcription"])
        assert not view.footer.winfo_ismapped()
        assert embedded.output.winfo_height() >= 60
        for widget in embedded.window.winfo_children():
            assert widget.winfo_y() + widget.winfo_height() <= embedded.window.winfo_height()
        for state, message in (("countdown", "Opening microphone; wait for Recording before speaking."),
                               ("recording", "Recording: read the prompt, then pause for 1.5 seconds."),
                               ("error", "A runtime error with enough detail to require several lines in the recording pane.")):
            calibration.state, calibration.message = state, message
            embedded.update()
            root.update()
            assert embedded.output.winfo_height() >= 60
            for widget in embedded.window.winfo_children():
                assert widget.winfo_y() + widget.winfo_height() <= embedded.window.winfo_height()
        assert embedded.stop_button.cget("text") == "Back to setup"
        embedded.stop_button.invoke()
        root.update()
        assert embedded.visible_page is embedded.audit_page and embedded.selectors.winfo_ismapped()
        calibration.state = "review"
        embedded.update()
        playback = []
        monkeypatch.setattr(sd, "play", lambda *args: playback.append("play"))
        monkeypatch.setattr(sd, "stop", lambda: playback.append("stop"))
        embedded.listen_button.invoke()
        embedded.retry_button.invoke()
        assert playback == ["play", "stop"]
        embedded.close()
        assert embedded.window.winfo_ismapped()
        view.select("test")
        root.update()
        assert view.testing and view.test_output.winfo_ismapped()
        view.speech_notebook.select(view.speech_pages["model"])
        root.update()
        assert not view.testing and view.footer.winfo_ismapped()
    finally:
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_calibration_has_stable_size_explicit_resume_and_visible_analysis(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from threading import Event
    from dosbox_voice import settings_ui, review_ui
    from dosbox_voice.calibration import CalibrationController, GAME_PROMPTS, command_words
    from dosbox_voice.calibration_analysis import alignment
    from dosbox_voice.failure_recordings import FailureRecordingStore

    runtime = SimpleNamespace(
        config=AppConfig(), automatic_recording=Event(), test_state="idle",
        recording_revision=0, recording_started_revision=0, latest_preview=None,
        _require_test_ready=lambda: None, cancel_test=lambda: None, refresh_corrections=lambda: None,
    )
    root = tk.Tk()
    controller = CalibrationController(runtime, FailureRecordingStore(tmp_path / "recordings"))
    monkeypatch.setattr(settings_ui, "desktop_work_area", lambda root: (0, 0, 1200, 900))
    confirmations = []
    monkeypatch.setattr(review_ui.messagebox, "askokcancel", lambda *args, **kwargs: confirmations.append(args[0]) or True)
    monkeypatch.setattr(review_ui.messagebox, "askyesnocancel", lambda *args, **kwargs: pytest.fail("Resume must not ask Start/Yes/No"))
    try:
        view = settings_ui.SettingsView(root, runtime.config, tmp_path / "config.toml", force_dry_run=True)
        panel = review_ui.CalibrationWindow(root, controller, parent=view.speech_bodies["calibration"])
        root.update()
        original_size = (root.winfo_width(), root.winfo_height())
        original_minimum = root.minsize()
        view.select("calibration")
        panel.open()
        root.update()
        assert (root.winfo_width(), root.winfo_height()) == original_size
        assert root.minsize() == original_minimum
        assert panel.resume_button.instate(["disabled"])
        panel.start_button.invoke()
        assert controller.state == "countdown"
        controller.state = "recording"
        panel.update()
        root.update()
        assert panel.cue.get() == "RECORDING - read aloud, then pause"
        assert panel.cue_label.winfo_rooty() < panel.prompt_label.winfo_rooty()
        assert not panel.actions.winfo_ismapped()
        assert panel.stop_button.winfo_ismapped()
        panel.stop_button.invoke()
        assert controller.state == "idle" and panel.resume_button.instate(["!disabled"])
        panel.resume_button.invoke()
        assert controller.state == "countdown" and confirmations == ["Start new calibration?"]
        reference = "ask Larry Laffer about the theater tickets"
        transcript = "Ask Larry Lafer about the theater tickets."
        controller.history = [{"round": 1}]
        controller.seen = set(GAME_PROMPTS[controller.game])
        controller.failures = [{"source": reference, "focus": ["laffer"], "round": 1}]
        controller.evidence = [{
            "key": "a" * 32, "reference": reference, "transcript": transcript, "source": reference,
            "round": 1, "eligible": True, "errors": alignment(reference, transcript, command_words),
        }]
        controller._prepare_round()
        panel.update()
        root.update()
        assert panel.visible_page is panel.analysis_page
        assert not panel.analysis_output.winfo_ismapped()
        assert panel.analysis_page.values[1].get() == "11"
        panel.analysis_page.details_button.invoke()
        root.update()
        assert panel.analysis_output.winfo_ismapped()
        assert panel.reference.get() == ""
        text = panel.analysis_output.get("1.0", "end")
        assert "laffer -> lafer" in text and "11 new words" in text
        assert "may not be an audible pronunciation error" in text
        assert panel.continue_button.instate(["!disabled"])
        from dosbox_voice.recording_audit import RecordingAudit
        controller.audit_report = RecordingAudit(
            controller.profile, (), "No additional collection recommended.", "none", [], [],
            {"usable": 1, "exact": 1, "contexts": 1},
        )
        panel.update()
        root.update()
        assert panel.visible_page is panel.audit_page
        assert panel.round_button.winfo_ismapped()
        panel.round_button.invoke()
        root.update()
        assert panel.visible_page is panel.analysis_page
        assert panel.continue_button.winfo_ismapped() and panel.train_button.winfo_ismapped()
        assert controller.state == "between"
        assert (root.winfo_width(), root.winfo_height()) == original_size
        for widget in panel.window.winfo_children():
            assert widget.winfo_y() + widget.winfo_height() <= panel.window.winfo_height()
        panel.continue_button.invoke()
        assert controller.state == "countdown"
        assert panel.visible_page is panel.recognition_page
        panel.stop_button.invoke()
        before = (controller.round, controller.index, controller.history.copy())
        failures = []
        monkeypatch.setattr(controller, "saved_session", lambda *args: None)
        monkeypatch.setattr(review_ui.messagebox, "showerror", lambda *args, **kwargs: failures.append(args[1]))
        panel.resume_button.invoke()
        assert failures and "No saved calibration" in failures[0]
        assert not controller.active and (controller.round, controller.index, controller.history) == before
    finally:
        controller.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_training_capture_worker_ownership_and_cancel_restore(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    import numpy as np
    from dosbox_voice.app import SpeechPreview
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice.review_ui import CalibrationWindow
    from dosbox_voice import training_ui, settings_ui

    monkeypatch.setattr(training_ui.messagebox, "askokcancel", lambda *args, **kwargs: True)
    runtime, collection = training_collection(tmp_path, monkeypatch)
    profile = runtime.config.transcription
    root = tk.Tk()
    worker = SimpleNamespace(returncode=None, poll=lambda: worker.returncode)
    stopped = []

    def terminate():
        stopped.append("owned worker")
        worker.returncode = 1

    worker.terminate = terminate
    worker.wait = lambda timeout: worker.returncode
    monkeypatch.setattr(training_ui.subprocess, "Popen", lambda *args, **kwargs: worker)
    try:
        root.tk.call("tk", "scaling", 1.8)
        monkeypatch.setattr(settings_ui, "desktop_work_area", lambda root: (0, 0, 800, 600))
        view = settings_ui.SettingsView(root, runtime.config, tmp_path / "config.toml", force_dry_run=True)
        main = CalibrationWindow(root, collection, parent=view.speech_bodies["calibration"], activate=lambda _: None)
        view.select("calibration")
        main.open()
        root.update()
        size = (root.winfo_width(), root.winfo_height())
        seen = collection.seen.copy()
        main.train_button.invoke()
        flow = collection.training
        root.update()
        assert flow.dialog is None and flow.window.master is main.window
        assert not any(isinstance(widget, tk.Toplevel) for widget in root.winfo_children())
        assert (root.winfo_width(), root.winfo_height()) == size
        assert flow.window.winfo_viewable()
        assert collection.training is flow and collection.state == "training"
        assert runtime.automatic_recording.is_set()
        assert not runtime.benchmark_active
        assert collection.seen == seen and flow.process is None
        assert "actual audio/decoder weight updates" in flow.plan.get("1.0", "end")
        assert flow.visible_page is flow.plan_page
        assert not flow.plan.winfo_ismapped()
        assert flow.plan_page.title.get() == "Record an independent check"
        assert all(widget.winfo_class() != "TNotebook" for widget in flow.window.winfo_children())
        assert flow.train_button.instate(["disabled"])
        flow.record_button.invoke()
        assert flow.final.active and collection.seen != seen
        flow.record_button.invoke()
        assert not flow.final.active and "Resume evaluation" == flow.record_button.cget("text")
        flow.record_button.invoke()
        root.update()
        assert flow.visible_page is flow.capture_page
        assert not flow.capture_form.winfo_ismapped()
        for widget in flow.window.winfo_children():
            assert widget.winfo_y() + widget.winfo_height() <= flow.window.winfo_height()
        for widget in flow.capture_page.winfo_children():
            assert widget.winfo_y() + widget.winfo_height() <= flow.capture_page.winfo_height()
        for index in range(8):
            prompt = flow.final.prompt
            samples = np.sin(np.arange(8000, dtype=np.float32) * (0.05 + index * 0.001)) * 0.2
            runtime.last_recording = FailureRecording(AudioClip(samples, 16000, 0.5), prompt, profile)
            runtime.latest_preview = SpeechPreview(prompt, None, (), 0.5, 0.1, prompt)
            runtime.recording_revision += 1
            runtime.test_state = "result"
            flow.final.state = "transcribing"
            collection.poll()
        assert flow.final.completed
        assert len(collection.evidence) == 28  # Final evidence never enters practice analysis.
        assert "ready to start actual weight updates" in flow.step.get()
        assert flow.visible_page is flow.plan_page
        assert flow.plan_page.title.get() == "Ready for actual weight updates"
        assert flow.train_button.instate(["!disabled"]) and flow.process is None
        flow.train()
        assert runtime.benchmark_active and not runtime.preview_mode.is_set()
        flow.poll()
        assert flow.process is worker
        flow.close()
        assert stopped == ["owned worker"]
        assert not runtime.benchmark_active and runtime.preview_mode.is_set()
        assert not runtime.automatic_recording.is_set()
        assert collection.training is None and collection.state == "between"
        root.update()
        assert main.surface.winfo_ismapped() and runtime.config.transcription.rumble_adapter == ""
        collection.next_round()
        assert collection.active and collection.state == "countdown"
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_inline_training_explains_insufficient_data_and_returns_to_collection(tmp_path, monkeypatch, request):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from tkinter import ttk
    from dosbox_voice.training_ui import TrainingWindow
    from dosbox_voice.failure_recordings import FailureRecordingError

    runtime, collection = training_collection(tmp_path, monkeypatch, clips=0)
    root = tk.Tk()
    try:
        root.geometry("540x376")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        parent = ttk.Frame(root)
        parent.grid(row=0, column=0, sticky="nsew")
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(4, weight=1)
        original = ttk.Label(parent, text="Collection")
        original.grid(row=0, column=0)
        seen = collection.seen.copy()
        flow = TrainingWindow(root, collection, lambda _: pytest.fail("No candidate exists"), parent=parent)
        root.update()
        assert flow.dialog is None and flow.final is None
        assert "Fine-tuning is not ready" in flow.plan.get("1.0", "end")
        assert "NEVER used to train weights" in flow.plan.get("1.0", "end")
        assert flow.record_button.instate(["disabled"])
        assert flow.train_button.instate(["disabled"]) and flow.process is None
        assert flow.visible_page is flow.plan_page and not flow.capture_page.winfo_ismapped()
        assert not flow.plan.winfo_ismapped()
        assert flow.plan_page.title.get() == "Fine-tuning is not ready"
        flow.plan_page.details_button.invoke()
        root.update()
        assert flow.plan.winfo_ismapped() and flow.plan.winfo_height() >= 60
        assert collection.seen == seen and runtime.config.transcription.rumble_adapter == ""
        flow.close()
        root.update()
        assert original.winfo_ismapped() and collection.training is None
        assert collection.state == "between" and collection.seen == seen
        collection.active = True
        monkeypatch.setattr(collection.store, "save_calibration_session",
                            lambda *args: (_ for _ in ()).throw(FailureRecordingError("disk full")))
        with pytest.raises(FailureRecordingError, match="disk full"):
            TrainingWindow(root, collection, lambda _: None, parent=parent)
        root.update()
        assert original.winfo_ismapped() and collection.training is None
        assert not collection.active and not runtime.automatic_recording.is_set()
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
@pytest.mark.parametrize("result", ["rejected", "validated"])
def test_inline_training_requires_explicit_updates_and_optional_passing_activation(tmp_path, monkeypatch, request, result):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk
    from tkinter import ttk
    import numpy as np
    from dosbox_voice.audio import AudioClip
    from dosbox_voice.failure_recordings import FailureRecording
    from dosbox_voice import training_ui
    from dosbox_voice.rumble_training import TrainingError, atomic_json

    runtime, collection = training_collection(tmp_path, monkeypatch)
    root = tk.Tk()
    activated, consent = [], []
    worker = SimpleNamespace(returncode=None, poll=lambda: worker.returncode)
    monkeypatch.setattr(training_ui.subprocess, "Popen", lambda *args, **kwargs: worker)
    monkeypatch.setattr(training_ui.messagebox, "askokcancel", lambda title, *args, **kwargs: consent.append(title) or True)
    try:
        parent = ttk.Frame(root)
        parent.pack(fill="both", expand=True)
        flow = training_ui.TrainingWindow(root, collection, activated.append, parent=parent)
        for index, prompt in enumerate(flow.final.reserved):
            samples = np.sin(np.arange(8000, dtype=np.float32) * (0.05 + index * 0.001)) * 0.2
            key = flow.final.store.save(
                FailureRecording(AudioClip(samples, 16000, 0.5), prompt["text"], runtime.config.transcription),
                prompt["text"],
            )
            flow.final.evidence.append({"key": key})
        flow.final.completed, flow.final.state = True, "done"
        flow.refresh()
        assert flow.process is None and not runtime.benchmark_active and activated == []
        flow.train_button.invoke()
        assert consent == ["Start actual Rumble fine-tuning?"]
        assert runtime.benchmark_active and "STEP 3" in flow.step.get()
        flow.poll()
        assert flow.process is worker and activated == []
        atomic_json(flow.run / "status.json", {"state": result, "message": f"Candidate {result}; current model unchanged."})
        worker.returncode = 0
        flow.poll()
        assert not runtime.benchmark_active and activated == []
        assert runtime.config.transcription.rumble_adapter == ""
        if result == "rejected":
            assert flow.activate_button.instate(["disabled"])
            with pytest.raises(TrainingError, match="did not pass"):
                flow.use_candidate()
            flow.close()
        else:
            assert flow.activate_button.instate(["!disabled"])
            flow.activate_button.invoke()
            assert activated == [flow.id]
            assert consent[-1] == "Activate trained Rumble?"
        assert collection.training is None and len(collection.evidence) == 28
    finally:
        collection.cancel()
        root.destroy()


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
@pytest.mark.parametrize(("model", "precision"), [("rumble", "float32"), ("moonshine-small", "int8")])
def test_alternative_speech_selection_saves_and_restores_whisper_options(
    tmp_path, monkeypatch, request, model, precision,
):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import tkinter as tk

    from dosbox_voice.configuration import TranscriptionConfig
    from dosbox_voice.settings import build_settings_text, save_settings
    from dosbox_voice.settings_ui import SettingsView

    path = tmp_path / "config.toml"
    original = load_config(path).path.read_text(encoding="utf-8")
    whisper = TranscriptionConfig(
        model="base.en", device="cuda", compute_type="float16", language="fr",
        beam_size=5, vad_filter=True,
    )
    root = tk.Tk()
    try:
        view = SettingsView(root, AppConfig(transcription=whisper), path, force_dry_run=True)
        view.mark_saved()
        assert model in view.controls[("transcription", "model")]["values"]
        view.set_value("transcription", "model", model)
        root.update()
        assert view.dirty
        values = {
            key: view.get_value("transcription", key)
            for key in asdict(whisper)
        }
        values["beam_size"] = int(values["beam_size"])
        expected = TranscriptionConfig(model=model, compute_type=precision)
        assert values == asdict(expected)
        for key in asdict(whisper):
            disabled = key in ("device", "compute_type", "language", "beam_size", "vad_filter") or (
                key in ("context", "rumble_adapter") and model != "rumble"
            )
            if model == "rumble" and key in ("device", "compute_type"):
                disabled = False
            assert view.controls[("transcription", key)].instate(["disabled"]) is disabled
        text, config = build_settings_text(original, {"transcription": values}, "")
        save_settings(path, original, text)
        assert load_config(path).config.transcription == expected == config.transcription
        view.set_value("transcription", "model", "base.en")
        for key, value in asdict(whisper).items():
            actual = view.get_value("transcription", key)
            assert actual == (str(value) if isinstance(value, int) and not isinstance(value, bool) else value)
            assert view.controls[("transcription", key)].instate(["disabled"]) is (key in ("context", "rumble_adapter"))
        if model == "rumble":
            gpu = replace(whisper, model="rumble", device="auto", compute_type="auto", language="en", beam_size=1, vad_filter=False)
            monkeypatch.setattr(SettingsView, "_configure_style", lambda self: None)
            saved_view = SettingsView(tk.Toplevel(root), AppConfig(transcription=gpu), path, force_dry_run=True)
            assert saved_view.get_value("transcription", "device") == "auto"
            assert saved_view.get_value("transcription", "compute_type") == "auto"
    finally:
        root.destroy()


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
    from tkinter import filedialog, messagebox, ttk

    import pystray

    from dosbox_voice import settings_ui, tray
    from dosbox_voice.app import PreviewEvent, SpeechPreview
    from dosbox_voice.benchmark import PROMPTS, Corpus
    from dosbox_voice.mapping import TextAction
    from dosbox_voice.failure_recordings import FailureRecordingStore
    import numpy as np

    monkeypatch.setattr("dosbox_voice.failure_recordings.FailureRecordingStore",
                        lambda root=None: FailureRecordingStore(root or tmp_path / "failures"))
    path = tmp_path / "config.toml"
    initial = load_config(path).config
    config = replace(initial, audio=AudioConfig(device=2))
    path.write_text(path.read_text(encoding="utf-8").replace('device = ""', "device = 2"))
    errors = []
    download_confirmations = []
    failures = []
    calls = []
    icons = []
    controllers = []
    benchmarks = []
    benchmark_clock = [0.0]
    views = []
    real_tk = tk.Tk
    real_icon = pystray.Icon
    real_controller = tray.RuntimeController
    real_view = settings_ui.SettingsView
    real_benchmark = tray.BenchmarkController
    saved = Corpus.create(tmp_path / "benchmarks", None)
    for prompt in PROMPTS:
        saved.accept(prompt, np.full(3200, .2), prompt.text)
    saved_identity = saved.identity

    def create_benchmark(runtime):
        import numpy as np

        class Recorder:
            recording = False

            def __init__(self, config):
                self.config = config

            def start(self):
                self.recording = True

            def stop(self):
                self.recording = False
                return SimpleNamespace(samples=np.full(3200, .2), duration_seconds=.2)

            def cancel(self):
                self.recording = False

            def snapshot(self):
                return np.full(16000, .2, dtype=np.float32)

        class Adapter:
            def load(self):
                pass

            def transcribe(self, samples):
                return "look north"

            def close(self):
                pass

        benchmark = real_benchmark(
            runtime, root=tmp_path / "benchmarks", recorder_factory=Recorder,
            adapter_factory=lambda key: Adapter(),
            clock=lambda: benchmark_clock[0], endpoint_detector=lambda samples: (True, True),
        )
        benchmarks.append(benchmark)
        return benchmark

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
                elif command.kind == "refresh":
                    self.preview(PreviewEvent("idle", "Corrections refreshed; no keys sent."))
                else:
                    failures.append(AssertionError("Dry-run UI must never queue injection"))

    def prepare(config, *, output):
        calls.append("prepare")
        return SimpleNamespace(model=config.model)

    def create_controller(config, **kwargs):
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
                assert views[0].speech_tab == "test"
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
                views[0].select("calibration")
                root.after(200, check_calibration_tab)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_calibration_tab():
            try:
                assert controllers[0].preview_mode.is_set()
                root.iconify()
                root.after(200, restore_calibration)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def restore_calibration():
            try:
                assert not controllers[0].preview_mode.is_set()
                assert not controllers[0].automatic_recording.is_set()
                root.deiconify()
                root.after(200, start_restored_calibration)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def start_restored_calibration():
            try:
                view, controller = views[0], controllers[0]
                assert controller.preview_mode.is_set()
                assert controller.status == "Ready"
                panel = view.speech_bodies["calibration"]
                buttons = [child for frame in panel.winfo_children() for child in frame.winfo_children() if isinstance(child, ttk.Button)]
                next(button for button in buttons if button.cget("text") == "New recordings").invoke()
                assert controller.automatic_recording.is_set()
                root.withdraw()
                root.after(200, restore_interrupted_calibration)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def restore_interrupted_calibration():
            try:
                assert not controllers[0].preview_mode.is_set()
                assert not controllers[0].automatic_recording.is_set()
                root.deiconify()
                root.after(200, finish_restored_calibration)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def finish_restored_calibration():
            try:
                view, controller = views[0], controllers[0]
                assert controller.preview_mode.is_set()
                assert not controller.automatic_recording.is_set()
                monkeypatch.setattr(messagebox, "askyesnocancel", lambda *args, **kwargs: True)
                panel = view.speech_bodies["calibration"]
                buttons = [child for frame in panel.winfo_children() for child in frame.winfo_children() if isinstance(child, ttk.Button)]
                next(button for button in buttons if button.cget("text") == "Resume recordings").invoke()
                assert controller.automatic_recording.is_set()
                view.speech_notebook.select(view.speech_pages["model"])
                root.after(200, check_model_tab)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_model_tab():
            try:
                root.update_idletasks()
                assert not controllers[0].preview_mode.is_set()
                assert not controllers[0].automatic_recording.is_set()
                assert views[0].footer.winfo_ismapped(), (views[0].speech_tab, views[0].footer.grid_info(), root.geometry())
                views[0].select("benchmark")
                root.after(200, start_benchmark)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def start_benchmark():
            try:
                assert not benchmarks[0].active
                assert views[0].benchmark.recording_set.get() == "Recordings: 24 / 24"
                for button in views[0].benchmark.action_buttons["open"]:
                    assert button.instate(["!disabled"])
                for check in views[0].benchmark.checks:
                    assert check.instate(["!disabled"])
                assert str(views[0].benchmark.mode_choice.cget("state")) == "readonly"
                worker = controllers[0].worker
                views[0].benchmark.buttons["open"].invoke()
                assert controllers[0].worker is worker and not benchmarks[0].active
                assert benchmarks[0].corpus.identity == saved_identity
                views[0].benchmark.checks[3].invoke()
                assert "base.en-beam5" in views[0].benchmark.keys()
                from dosbox_voice.benchmark_models import Readiness

                for key, variable in views[0].benchmark.selected.items():
                    variable.set(key in ("rumble", "moonshine-small"))
                for key in ("rumble", "moonshine-small"):
                    views[0].benchmark._readiness[key] = Readiness(
                        False, True, "Missing model: prepare explicitly",
                    )
                views[0].benchmark.update(benchmarks[0], startup_ready=True)
                views[0].benchmark.prepare_button.invoke()
                assert len(download_confirmations) == 1
                assert "Rumble-2-Flash" in download_confirmations[0]
                assert "Moonshine" in download_confirmations[0]
                assert controllers[0].worker is worker and not benchmarks[0].active
                for index, variable in enumerate(views[0].benchmark.selected.values()):
                    variable.set(index == 0)
                views[0].benchmark.update(benchmarks[0], startup_ready=True)
                assert views[0].benchmark.buttons["compare"].instate(["!disabled"])
                views[0].benchmark.buttons["compare"].invoke()
                assert benchmarks[0].active
                root.after(500, check_direct_comparison)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_direct_comparison():
            try:
                assert benchmarks[0].report is not None
                views[0].benchmark.buttons["cancel"].invoke()
                root.after(300, start_manual_session)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def start_manual_session():
            try:
                if benchmarks[0].active or controllers[0].status != "Ready":
                    root.after(100, start_manual_session)
                    return
                views[0].benchmark.buttons["start"].invoke()
                root.after(200, record_benchmark)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def record_benchmark():
            try:
                assert benchmarks[0].active and controllers[0].worker is None
                assert views[0].save_button.instate(["disabled"])
                assert not controllers[0].preview_mode.is_set()
                views[0].benchmark.buttons["new"].invoke()
                root.after(150, lambda: views[0].benchmark.buttons["record"].invoke())
                root.after(350, stop_benchmark)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def stop_benchmark():
            try:
                assert benchmarks[0].state == "recording"
                views[0].benchmark.buttons["stop"].invoke()
                root.after(200, compare_benchmark)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def compare_benchmark():
            try:
                import numpy as np
                from dosbox_voice.benchmark import PROMPTS

                views[0].benchmark.buttons["accept"].invoke()
                assert benchmarks[0].index == 1
                for prompt in PROMPTS[1:]:
                    benchmarks[0].corpus.accept(prompt, np.full(3200, .2), prompt.text)
                for index, variable in enumerate(views[0].benchmark.selected.values()):
                    variable.set(index == 0)
                root.after(200, lambda: views[0].benchmark.buttons["compare"].invoke())
                root.after(500, check_benchmark)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_benchmark():
            try:
                assert benchmarks[0].report is not None
                assert benchmarks[0].report["repeats"] == 1
                assert benchmarks[0].report["timing_valid"] is False
                table = views[0].benchmark.results
                assert len(table.get_children()) == 1
                assert tuple(table.item("0", "values")[2:]) == ("n/a", "n/a", "n/a")
                table.selection_set("0")
                root.update()
                assert "look north" in views[0].benchmark.details.get("1.0", "end")
                assert "corpus_identity" not in path.read_text(encoding="utf-8")
                views[0].benchmark.buttons["wizard"].invoke()
                root.after(100, wizard_progress)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def wizard_progress():
            try:
                benchmark = benchmarks[0]
                if benchmark.wizard:
                    assert views[0].benchmark.reference_entry.instate(["disabled"])
                    assert views[0].benchmark.buttons["pause_wizard"].instate(["!disabled"])
                    if benchmark.worker is None:
                        if benchmark.state == "countdown":
                            benchmark_clock[0] += 3
                        elif benchmark.state == "recording":
                            benchmark_clock[0] += .5
                    root.after(100, wizard_progress)
                    return
                assert benchmark.corpus.complete, (benchmark.state, benchmark.message, errors)
                assert len(benchmark.corpus.manifest["recordings"]) == 24
                assert benchmark.index == 23
                assert "automatically" in benchmark.message
                views[0].select("audio")
                root.after(300, finish)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def finish():
            try:
                if benchmarks[0].active or controllers[0].status in ("Stopping", "Stopped", "Starting", "Benchmark mode"):
                    root.after(100, finish)
                    return
                assert not controllers[0].preview_mode.is_set()
                assert controllers[0].latest_preview is None
                assert not benchmarks[0].active
                assert controllers[0].status == "Ready"
                controllers[0].quit()
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def timeout():
            failures.append(AssertionError("Desktop smoke test timed out"))
            root.quit()

        root.after(500, exercise)
        root.after(25000, timeout)
        return root

    monkeypatch.setattr(tk, "Tk", create_root)
    monkeypatch.setattr(pystray, "Icon", create_icon)
    monkeypatch.setattr(tray, "RuntimeController", create_controller)
    monkeypatch.setattr(tray, "BenchmarkController", create_benchmark)
    monkeypatch.setattr(
        tray, "create_model_manager",
        lambda config: SimpleNamespace(has_preparation_marker=lambda: True),
    )
    monkeypatch.setattr(settings_ui, "SettingsView", create_view)
    monkeypatch.setattr(filedialog, "askdirectory", lambda **kwargs: str(saved.directory))
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))

    def confirm(title, text, **kwargs):
        if title == "Prepare benchmark models":
            download_confirmations.append(text)
            return False
        return True

    monkeypatch.setattr(messagebox, "askokcancel", confirm)

    tray.run_tray(config, path, force_dry_run=True)

    assert failures == []
    assert len([call for call in calls if isinstance(call, AppConfig)]) >= 2
    assert controllers[0].worker is None
    assert not icons[0]._running
    assert Corpus.load(saved.directory).identity == saved_identity


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
def test_compact_benchmark_toolbar(tmp_path, request, monkeypatch):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import ctypes
    import time
    import tkinter as tk

    from dosbox_voice.settings_ui import SettingsView

    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    root = tk.Tk()
    failures = []
    root.report_callback_exception = lambda kind, error, tb: failures.append(error)
    try:
        view = SettingsView(root, AppConfig(), tmp_path / "config.toml", force_dry_run=True)
        view.select("benchmark")
        state = SimpleNamespace(
            message="Ready", runtime=SimpleNamespace(config=AppConfig()),
            corpus=SimpleNamespace(directory=tmp_path, manifest={"recordings": {}}, complete=False),
            root=tmp_path, revision=0, index=0, wizard=False, active=True,
            leaving=False, wizard_paused=False, state="ready", busy=False,
            worker=None, clip=None, report=None,
        )
        view.benchmark.update(state, startup_ready=True)
        root.update()
        wait_for_model_availability(root, view.benchmark)
        toolbar = view.benchmark.recording_toolbar
        assert len({group.winfo_y() for group in toolbar.groups}) == 1
        assert toolbar.frame.winfo_height() < 70
        assert all(str(button.cget("compound")) == "none" for button in toolbar.buttons.values())
        assert str(view.benchmark.buttons["wizard"].cget("compound")) == "left"
        assert toolbar.buttons["record"].instate(["!disabled"])
        assert toolbar.buttons["stop"].instate(["disabled"])

        button = toolbar.buttons["open"]
        button.event_generate("<Enter>")
        root.update()
        assert toolbar.hint.get() == "Open recordings"
        time.sleep(.5)
        root.update()
        assert toolbar._tooltip is not None
        button.event_generate("<Leave>")
        root.update()
        assert toolbar._tooltip is None
        toolbar.buttons["record"].event_generate("<FocusIn>")
        root.update()
        assert toolbar.hint.get() == "Record / rerecord"
        toolbar.buttons["record"].event_generate("<FocusOut>")
        root.update()

        benchmark = view.benchmark

        def assert_visible(widget, page):
            assert widget.winfo_viewable()
            assert widget.winfo_rooty() >= page.winfo_rooty()
            assert widget.winfo_rooty() + widget.winfo_height() <= page.winfo_rooty() + page.winfo_height()

        def assert_recording_fits():
            for widget in (benchmark.prompt_label, benchmark.reference_entry,
                           benchmark.buttons["wizard"], benchmark.buttons["accept"]):
                assert_visible(widget, benchmark.recordings_page)

        assert_recording_fits()
        benchmark.reference.set("Corrected reference")
        chosen = benchmark.keys()
        assert "base.en-beam5" not in chosen and "small.en-beam5" not in chosen
        from dosbox_voice import benchmark_ui
        from dosbox_voice.benchmark_models import Readiness

        original_readiness = benchmark_ui.readiness
        new_models = {"rumble", "moonshine-small"}
        for key, variable in benchmark.selected.items():
            variable.set(key in new_models)
        for key in new_models:
            benchmark._readiness[key] = Readiness(False, True, "Missing model: prepare explicitly")
        state.active = False
        state.state = "idle"
        state.corpus.complete = True
        benchmark.update(state, startup_ready=True)
        benchmark.tabs.select(benchmark.comparison_page)
        root.update()
        assert benchmark.buttons["compare"].instate(["disabled"])
        assert_visible(benchmark.prepare_button, benchmark.comparison_page)
        assert "Prepare models" in benchmark.comparison_hint.get()
        assert len(benchmark.action_buttons["prepare"]) == 2
        for button in benchmark.action_buttons["prepare"]:
            assert button.instate(["!disabled"])
        assert str(benchmark.action_buttons["prepare"][1].cget("compound")) == "left"
        benchmark.models_button.invoke()
        root.update()
        assert_visible(benchmark.action_buttons["prepare"][1], benchmark.models_window)
        benchmark.models_window.withdraw()
        state.active = True
        state.state = "preparing models"
        state.busy = True
        benchmark.update(state, startup_ready=True)
        for button in benchmark.action_buttons["prepare"]:
            assert button.instate(["disabled"])
        monkeypatch.setattr(
            benchmark_ui, "readiness",
            lambda key: Readiness(True, True, "Ready: prepared")
            if key in new_models else original_readiness(key),
        )
        state.busy = False
        state.state = "ready"
        benchmark.update(state, startup_ready=True)
        wait_for_model_availability(root, benchmark)
        benchmark.update(state, startup_ready=True)
        root.update()
        assert not benchmark.prepare_button.winfo_manager()
        assert benchmark.buttons["compare"].instate(["!disabled"])
        assert benchmark._statuses["rumble"].get() == "Ready: prepared"
        assert benchmark._statuses["moonshine-small"].get() == "Ready: prepared"
        state.active = False
        state.state = "idle"
        benchmark._readiness["rumble"] = Readiness(False, False, "Missing runtime")
        benchmark.update(state, startup_ready=True)
        for button in benchmark.action_buttons["prepare"]:
            assert button.instate(["disabled"])
        assert benchmark.buttons["compare"].instate(["disabled"])
        state.active = True
        state.state = "ready"
        monkeypatch.setattr(benchmark_ui, "readiness", original_readiness)
        benchmark.refresh()
        wait_for_model_availability(root, benchmark)
        for key, variable in benchmark.selected.items():
            variable.set(key in chosen)
        state.corpus.complete = False
        benchmark.update(state, startup_ready=True)
        benchmark.tabs.select(benchmark.recordings_page)
        benchmark.tabs.focus_force()
        root.update()
        benchmark.tabs.event_generate("<Right>")
        root.update()
        assert benchmark.tabs.select() == str(benchmark.comparison_page)
        benchmark.update(state, startup_ready=True)
        assert not benchmark.reference_entry.winfo_viewable()
        assert not benchmark.details_frame.winfo_viewable()
        assert_visible(benchmark.buttons["compare"], benchmark.comparison_page)
        assert_visible(benchmark.results, benchmark.comparison_page)
        assert benchmark.reference.get() == "Corrected reference"
        assert benchmark.keys() == chosen
        assert state.active and state.index == 0
        assert len(benchmark.action_buttons["start"]) == 1
        for key in ("open", "cancel"):
            assert len(benchmark.action_buttons[key]) == 2
            assert benchmark.action_buttons[key][0].state() == benchmark.action_buttons[key][1].state()

        benchmark.models_button.invoke()
        root.update()
        assert benchmark.models_window.winfo_viewable()
        benchmark.checks[0].invoke()
        assert len(benchmark.keys()) == len(chosen) - 1
        benchmark.models_window.withdraw()
        state.report = {
            "corpus_identity": "sample",
            "models": [{
                "profile": {"label": "Example model"}, "error": None, "rows": [],
            }],
        }
        benchmark.update(state, startup_ready=True)
        benchmark.results.selection_set("0")
        benchmark._details()
        benchmark.details_button.invoke()
        root.update()
        assert_visible(benchmark.details, benchmark.comparison_page)
        assert "Example model" in benchmark.details.get("1.0", "end")
        benchmark.details_button.invoke()
        benchmark.tabs.select(benchmark.recordings_page)
        root.update()
        assert benchmark.reference.get() == "Corrected reference"
        assert benchmark.results.item("0", "text") == "Example model"
        assert benchmark._report is state.report
        state.wizard = True
        state.state = "countdown"
        state.report = None
        benchmark.update(state, startup_ready=True)
        benchmark.tabs.select(benchmark.comparison_page)
        root.update()
        state.index = 1
        state.revision += 1
        benchmark.update(state, startup_ready=True)
        assert benchmark.tabs.select() == str(benchmark.comparison_page)
        assert state.wizard and state.active and state.index == 1
        assert benchmark.reference.get() != "Corrected reference"
        benchmark.tabs.select(benchmark.recordings_page)
        root.update()

        capture = os.environ.get("DOSBOX_VOICE_UI_CAPTURE")
        if capture:
            from PIL import ImageGrab

            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
            root.update()
            time.sleep(.2)
            assert_recording_fits()
            box = (root.winfo_rootx(), root.winfo_rooty(),
                   root.winfo_rootx() + root.winfo_width(), root.winfo_rooty() + root.winfo_height())
            ImageGrab.grab(bbox=box, all_screens=True).save(capture)
            benchmark.tabs.select(benchmark.comparison_page)
            root.update()
            time.sleep(.2)
            ImageGrab.grab(bbox=box, all_screens=True).save(
                Path(capture).with_name("benchmark-comparison.png"),
            )
            benchmark.tabs.select(benchmark.recordings_page)
        root.geometry("700x560")
        root.update()
        assert_recording_fits()
        for index in range(24):
            state.index = index
            state.revision += 1
            benchmark.update(state, startup_ready=True)
            root.update()
            assert_recording_fits()
        assert all(
            group.winfo_x() + group.winfo_width() <= toolbar.frame.winfo_width()
            for group in toolbar.groups
        )
        from dosbox_voice.benchmark import PROMPTS
        from dosbox_voice.benchmark_models import PROFILES

        state.wizard = False
        state.state = "ready"
        state.corpus.complete = True
        state.corpus.manifest["recordings"] = {
            prompt.key: {"reference": prompt.text} for prompt in PROMPTS
        }
        state.revision += 1
        for key, variable in benchmark.selected.items():
            variable.set(True)
            benchmark._readiness[key] = Readiness(True, True, "Ready")
        state.report = {
            "corpus_identity": "sample", "timing_valid": False, "evaluation_mode": "quick",
            "models": [{
                "profile": asdict(profile), "error": None,
                "summary": {
                    "wer": .007, "command_accuracy": .95,
                    "median_seconds": None, "p95_seconds": None,
                    "commands_within_two_seconds": None,
                },
                "rows": [{"command": True, "exact": index < 19} for index in range(20)],
            } for profile in PROFILES],
        }
        benchmark.mode.set("Quick: 1 pass")
        benchmark.tabs.select(benchmark.comparison_page)
        benchmark.update(state, startup_ready=True)
        root.geometry("820x640")
        root.update()
        assert tuple(benchmark.results["displaycolumns"]) == ("wer", "exact")
        assert benchmark.results.item("0", "values")[:2] == ("0.7%", "19/20 (95%)")
        assert "lower is better" in benchmark.comparison_hint.get()
        assert "do not measure speed" in benchmark.comparison_hint.get()
        for row in benchmark.results.get_children():
            x, y, width, height = benchmark.results.bbox(row, "exact")
            assert y + height <= benchmark.results.winfo_height()
            assert x + width <= benchmark.results.winfo_width()
        benchmark.mode.set("Full: 3 passes")
        benchmark.update(state, startup_ready=True)
        assert tuple(benchmark.results["displaycolumns"]) == ("wer", "exact")
        state.report = dict(state.report, timing_valid=True, evaluation_mode="full")
        benchmark.update(state, startup_ready=True)
        root.update()
        assert tuple(benchmark.results["displaycolumns"]) == ("wer", "exact", "median", "p95", "target")
        assert "p95 = time covering 95%" in benchmark.comparison_hint.get()
        from tkinter import font, ttk

        result_font = font.Font(root=root, font=ttk.Style(root).lookup("Treeview", "font"))
        longest_label = max(result_font.measure(profile.label) for profile in PROFILES)
        assert benchmark.results.column("#0", "width") >= longest_label + 24
        for row in benchmark.results.get_children():
            x, y, width, height = benchmark.results.bbox(row, "target")
            assert y + height <= benchmark.results.winfo_height()
            assert x + width <= benchmark.results.winfo_width()
        from dosbox_voice.settings_ui import desktop_work_area

        left, top, available_width, available_height = desktop_work_area(root)
        view.select("hotkey")
        root.geometry(f"820x560+{left + available_width - 850}+{top + 24}")
        root.update()
        view.select("benchmark")
        root.update()
        assert root.winfo_x() >= left and root.winfo_y() >= top
        assert root.winfo_x() + root.winfo_width() <= left + available_width
        assert root.winfo_y() + root.winfo_height() <= top + available_height
        x, _, width, _ = benchmark.results.bbox("0", "target")
        assert x + width <= benchmark.results.winfo_width()
        toolbar._show_tooltip(toolbar.buttons["open"])
    finally:
        root.destroy()
    assert failures == []


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("DOSBOX_VOICE_UI_TEST") != "1",
    reason="Requires an interactive Windows desktop and DOSBOX_VOICE_UI_TEST=1",
)
@pytest.mark.parametrize(
    "scenario",
    ["accept", "decline", "failure", "prepared", "runtime-failure", "startup-accept", "startup-decline"],
)
def test_saving_model_and_allowlist_gates_restart(tmp_path, monkeypatch, request, scenario):
    if os.environ.get("DOSBOX_VOICE_UI_CASE") != request.node.nodeid:
        run_isolated_desktop_case(request.node.nodeid)
        return
    import threading
    import tkinter as tk
    from tkinter import messagebox

    import pystray

    from dosbox_voice import settings_ui, tray
    from dosbox_voice.transcription import WhisperModelManager

    path = tmp_path / "config.toml"
    config = load_config(path).config
    state_path = tmp_path / "model-prepared.json"
    calls, preparations, downloads, prompts, errors, failures = [], [], [], [], [], []
    controllers, views = [], []
    release_cleanup = threading.Event()
    cleaning_up = threading.Event()
    real_tk, real_view, real_controller = tk.Tk, settings_ui.SettingsView, tray.RuntimeController
    prepared_profile = scenario in ("prepared", "runtime-failure")
    startup = scenario.startswith("startup-")
    active = threading.Event()

    def download(name, **kwargs):
        downloads.append(kwargs["local_files_only"])
        if name == "small.en" and scenario == "failure" and len(preparations) == 1:
            raise RuntimeError("network unavailable")
        return str(tmp_path)

    def manager(profile):
        return WhisperModelManager(
            profile, state_path=state_path, cache_root=tmp_path / "cache",
            download_model=download, model_factory=lambda *args, **kwargs: object(),
        )

    manager(config.transcription).prepare(output=lambda _: None)
    if startup:
        state_path.unlink()
        release_cleanup.set()
    downloads.clear()

    class FakeApp:
        def __init__(self, saved, *, stop_event, on_ready, **kwargs):
            self.config, self.stop, self.ready = saved, stop_event, on_ready

        def run(self):
            assert not active.is_set()
            active.set()
            calls.append(self.config)
            try:
                if self.config.transcription.model == "small.en" and scenario == "runtime-failure":
                    raise RuntimeError("prepared model cache is missing")
                self.ready()
                self.stop.wait(10)
                if self.config.transcription.model == config.transcription.model:
                    cleaning_up.set()
                    release_cleanup.wait(5)
            finally:
                active.clear()

    def prepare(profile, *, output):
        assert not active.is_set()
        preparations.append(profile)
        return manager(profile).prepare(output=output)

    def create_controller(saved, **kwargs):
        controller = real_controller(saved, app_factory=FakeApp, prepare=prepare)
        controllers.append(controller)
        return controller

    def create_view(*args, **kwargs):
        view = real_view(*args, **kwargs)
        views.append(view)
        return view

    class FakeIcon:
        def __init__(self, *args, **kwargs):
            self.title = ""
            self.visible = False

        def run_detached(self, *, setup):
            setup(self)

        def update_menu(self):
            pass

        def stop(self):
            self.visible = False

    def consent(title, text, **kwargs):
        prompts.append(text)
        assert load_config(path).config.transcription.model == (config.transcription.model if startup else "small.en")
        if len(prompts) == 1:
            assert controllers[0].stop_event.is_set()
            assert downloads == []
        return scenario not in ("decline", "startup-decline") or len(prompts) > 1

    def create_root():
        root = real_tk()

        def check_startup():
            try:
                controller, view = controllers[0], views[0]
                declined = scenario == "startup-decline"
                expected = "Model preparation required" if declined else "Ready"
                if controller.status != expected:
                    root.after(50, check_startup)
                    return
                assert len(prompts) == 1
                assert not view.dirty
                assert errors == []
                assert len(calls) == (0 if declined else 1)
                assert downloads == ([] if declined else [False])
                assert len(preparations) == (0 if declined else 1)
                if declined:
                    assert controller.worker is None
                    assert view.notebook.select() == str(view.pages["transcription"])
                    assert "Prepare saved model" in view.feedback.get()
                else:
                    assert calls == [config]
                    assert view.feedback.get() == "All changes saved"
                controller.quit()
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def exercise():
            try:
                controller, view = controllers[0], views[0]
                if controller.status != "Ready":
                    root.after(50, exercise)
                    return
                if prepared_profile:
                    manager(replace(config.transcription, model="small.en")).prepare(output=lambda _: None)
                    downloads.clear()
                model = view.controls[("transcription", "model")]
                model.set("small.en")
                allowlist = view.controls[("target", "allowed_executables")]
                allowlist.delete("1.0", "end")
                allowlist.insert("1.0", "notepad.exe\ndosbox.exe")
                view.save_button.invoke()
                saved = load_config(path).config
                assert saved.transcription.model == "small.en"
                assert saved.target.allowed_executables == ("notepad.exe", "dosbox.exe")
                assert controller.config == saved
                assert not view.dirty
                assert downloads == []
                assert preparations == []
                assert len(calls) == 1
                assert len(prompts) == (0 if prepared_profile else 1)
                if not prepared_profile:
                    assert view.notebook.select() == str(view.pages["transcription"])
                    expected_feedback = "stopped" if scenario == "decline" else "Preparing"
                    assert expected_feedback in view.feedback.get()
                root.after(100, finish_cleanup)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def finish_cleanup():
            try:
                assert cleaning_up.is_set()
                assert len(calls) == 1
                assert preparations == []
                release_cleanup.set()
                root.after(100, check_result)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_result():
            try:
                controller, view = controllers[0], views[0]
                expected = (
                    "Model preparation required" if scenario == "decline"
                    else "Error" if scenario in ("failure", "runtime-failure") else "Ready"
                )
                if controller.status != expected:
                    root.after(50, check_result)
                    return
                assert not view.dirty
                assert load_config(path).config == controller.config
                if scenario == "decline":
                    assert controller.worker is None
                    assert calls == [config]
                    assert preparations == downloads == errors == []
                    assert "Prepare saved model" in view.feedback.get()
                elif scenario == "failure":
                    assert controller.worker is None
                    assert calls == [config]
                    assert len(preparations) == 1
                    assert downloads == [False]
                    assert any("network unavailable" in error for error in errors)
                    assert "failed" in view.feedback.get()
                else:
                    assert len(calls) == 2
                    assert calls[-1].target.allowed_executables == ("notepad.exe", "dosbox.exe")
                    assert len(preparations) == (0 if prepared_profile else 1)
                    assert downloads == ([] if prepared_profile else [False])
                    if scenario == "runtime-failure":
                        assert any("cache is missing" in error for error in errors)
                        assert "failed" in view.feedback.get()
                    else:
                        assert errors == []
                        assert view.feedback.get() == "All changes saved"
                if scenario in ("decline", "failure"):
                    view.prepare_button.invoke()
                    root.after(100, check_retry)
                else:
                    controller.quit()
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_retry():
            try:
                controller, view = controllers[0], views[0]
                if controller.status != "Ready":
                    root.after(50, check_retry)
                    return
                assert len(prompts) == 2
                assert len(preparations) == (2 if scenario == "failure" else 1)
                assert downloads == ([False, False] if scenario == "failure" else [False])
                assert len(calls) == 2
                assert calls[-1] == load_config(path).config
                assert not view.dirty
                assert view.feedback.get() == "All changes saved"
                controller.quit()
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def timeout():
            failures.append(AssertionError("Save preparation case timed out"))
            root.quit()

        root.after(200, check_startup if startup else exercise)
        root.after(8000, timeout)
        return root

    monkeypatch.setattr(tk, "Tk", create_root)
    monkeypatch.setattr(pystray, "Icon", FakeIcon)
    monkeypatch.setattr(tray, "RuntimeController", create_controller)
    monkeypatch.setattr(tray, "create_model_manager", manager)
    monkeypatch.setattr(settings_ui, "SettingsView", create_view)
    monkeypatch.setattr(messagebox, "askokcancel", consent)
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))
    try:
        tray.run_tray(config, path)
    finally:
        release_cleanup.set()
    assert failures == []
    assert controllers[0].worker is None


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
        lambda config, **kwargs: real_controller(config, app_factory=unexpected_app),
    )
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))

    with pytest.raises(tray.TrayError, match="notification area unavailable"):
        tray.run_tray(config, path)

    assert any("notification area unavailable" in error for error in errors)
    assert stopped == [True]
    assert started == []
