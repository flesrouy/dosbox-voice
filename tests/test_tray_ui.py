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
        assert training.output.winfo_height() >= 60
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
        embedded = CalibrationWindow(root, calibration, parent=view.speech_pages["calibration"])
        embedded.open()
        root.update()
        assert view.testing
        assert view.notebook.select() == str(view.pages["transcription"])
        assert not view.footer.winfo_ismapped()
        assert embedded.output.winfo_height() >= 60
        for widget in embedded.window.winfo_children():
            assert widget.winfo_y() + widget.winfo_height() <= embedded.window.winfo_height()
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
                key == "context" and model != "rumble"
            )
            assert view.controls[("transcription", key)].instate(["disabled"]) is disabled
        text, config = build_settings_text(original, {"transcription": values}, "")
        save_settings(path, original, text)
        assert load_config(path).config.transcription == expected == config.transcription
        view.set_value("transcription", "model", "base.en")
        for key, value in asdict(whisper).items():
            actual = view.get_value("transcription", key)
            assert actual == (str(value) if isinstance(value, int) and not isinstance(value, bool) else value)
            assert view.controls[("transcription", key)].instate(["disabled"]) is (key == "context")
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
                panel = view.speech_pages["calibration"]
                buttons = [child for frame in panel.winfo_children() for child in frame.winfo_children() if isinstance(child, ttk.Button)]
                next(button for button in buttons if button.cget("text") == "Start").invoke()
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
                panel = view.speech_pages["calibration"]
                buttons = [child for frame in panel.winfo_children() for child in frame.winfo_children() if isinstance(child, ttk.Button)]
                next(button for button in buttons if button.cget("text") == "Start").invoke()
                assert controller.automatic_recording.is_set()
                view.speech_notebook.select(view.speech_pages["model"])
                root.after(200, check_model_tab)
            except BaseException as exc:
                failures.append(exc)
                root.quit()

        def check_model_tab():
            try:
                assert not controllers[0].preview_mode.is_set()
                assert not controllers[0].automatic_recording.is_set()
                assert views[0].footer.winfo_ismapped()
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

    def create_controller(saved):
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
        lambda config: real_controller(config, app_factory=unexpected_app),
    )
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))

    with pytest.raises(tray.TrayError, match="notification area unavailable"):
        tray.run_tray(config, path)

    assert any("notification area unavailable" in error for error in errors)
    assert stopped == [True]
    assert started == []
