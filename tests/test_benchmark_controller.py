import os
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dosbox_voice.benchmark import PROMPTS, BenchmarkError, Corpus
from dosbox_voice.benchmark_controller import BenchmarkController
from dosbox_voice.configuration import AppConfig
from dosbox_voice.tray import RuntimeController


def poll_until(runtime, benchmark, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        runtime.poll()
        benchmark.poll()
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"Timed out: {runtime.status}; {benchmark.state}")


class FakeApp:
    def __init__(self, config, *, stop_event, on_ready, **kwargs):
        self.stop = stop_event
        self.ready = on_ready

    def run(self):
        self.ready()
        self.stop.wait(3)


class Recorder:
    recording = False

    def __init__(self, config):
        self.config = config
        self.starts = 0

    def start(self):
        self.recording = True
        self.starts += 1

    def stop(self):
        self.recording = False
        return SimpleNamespace(samples=np.full(3200, 0.2), duration_seconds=0.2)

    def cancel(self):
        self.recording = False

    def snapshot(self):
        return np.full(16000, 0.2, dtype=np.float32)


def test_restart_reopens_latest_nonempty_set_without_microphone_or_gameplay_changes(tmp_path):
    older = Corpus.create(tmp_path, None)
    older.accept(PROMPTS[0], np.full(3200, 0.2), "look north")
    saved = Corpus.create(tmp_path, 3)
    for prompt in PROMPTS:
        saved.accept(prompt, np.full(3200, 0.2), prompt.text)
    empty = Corpus.create(tmp_path, None)
    timestamp = time.time()
    for offset, corpus in enumerate((older, saved, empty)):
        os.utime(corpus.directory / "manifest.json", (timestamp + offset, timestamp + offset))
    identity = saved.identity
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(
        runtime, root=tmp_path,
        recorder_factory=lambda _: pytest.fail("Reopening must not initialize a microphone"),
        adapter_factory=lambda _: pytest.fail("Reopening must not initialize a model"),
    )
    assert benchmark.corpus.directory == saved.directory
    assert benchmark.corpus.complete
    assert benchmark.corpus.identity == identity
    assert "24/24 saved recordings" in benchmark.message
    assert not benchmark.active and not runtime.benchmark_active
    assert runtime.worker is None
    assert Corpus.load(saved.directory).identity == identity


def test_open_recordings_before_start_does_not_interrupt_gameplay(tmp_path):
    storage = tmp_path / "benchmarks"
    saved = Corpus.create(storage, None)
    saved.accept(PROMPTS[0], np.full(3200, 0.2), "look south")
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=storage, recorder_factory=Recorder)
    try:
        runtime.restart(runtime.config)
        poll_until(runtime, benchmark, lambda: runtime.status == "Ready")
        worker = runtime.worker
        benchmark.open_corpus(saved.directory)
        assert benchmark.corpus.identity == saved.identity
        assert benchmark.index == 1
        assert benchmark.state == "idle" and not benchmark.active
        assert runtime.worker is worker and not runtime.benchmark_active
        with pytest.raises(BenchmarkError, match="Wait"):
            benchmark.record()
        with pytest.raises(BenchmarkError, match="inside"):
            benchmark.open_corpus(tmp_path)
        assert benchmark.corpus.identity == saved.identity
    finally:
        runtime.quit()
        poll_until(runtime, benchmark, lambda: runtime.worker is None)


def test_failed_automatic_reopen_reports_corruption_without_changing_recordings(tmp_path, caplog):
    saved = Corpus.create(tmp_path, None)
    saved.accept(PROMPTS[0], np.full(3200, 0.2), "look north")
    audio = saved.directory / "prompt-01.wav"
    audio.write_bytes(b"broken")
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    messages = benchmark.poll()
    assert benchmark.corpus is None and not benchmark.active
    assert any(message.startswith("ERROR:") and "corrupt" in message for message in messages)
    assert "Could not reopen saved benchmark recordings" in caplog.text
    assert audio.read_bytes() == b"broken"


@pytest.mark.parametrize("operation", ["compare", "prepare"])
@pytest.mark.parametrize("cancel_before_ready", [False, True])
def test_model_actions_start_sessions_and_wait_for_gameplay_cleanup(
    tmp_path, operation, cancel_before_ready,
):
    from dosbox_voice.benchmark_models import profile_for

    saved = Corpus.create(tmp_path, None)
    for prompt in PROMPTS:
        saved.accept(prompt, np.full(3200, 0.2), prompt.text)
    gameplay_live, gameplay_stopping, release_gameplay = (
        threading.Event(), threading.Event(), threading.Event(),
    )
    calls = []

    class WaitingApp(FakeApp):
        def run(self):
            gameplay_live.set()
            self.ready()
            self.stop.wait(3)
            gameplay_stopping.set()
            release_gameplay.wait(3)
            gameplay_live.clear()

    class Adapter:
        def load(self):
            assert not gameplay_live.is_set() and runtime.worker is None
            calls.append("load")

        def prepare(self):
            assert not gameplay_live.is_set() and runtime.worker is None
            calls.append("prepare")

        def transcribe(self, samples):
            assert not gameplay_live.is_set()
            return "look north"

        def close(self):
            calls.append("close")

    config = AppConfig()
    runtime = RuntimeController(config, app_factory=WaitingApp)
    benchmark = BenchmarkController(
        runtime, root=tmp_path, recorder_factory=Recorder, adapter_factory=lambda _: Adapter(),
    )
    try:
        runtime.restart(config)
        poll_until(runtime, benchmark, lambda: runtime.status == "Ready")
        runtime.toggle_pause()
        if operation == "compare":
            benchmark.compare([profile_for("tiny.en-beam1")])
        else:
            benchmark.prepare(["tiny.en-beam1"])
        assert gameplay_stopping.wait(1)
        benchmark.poll()
        assert benchmark.active and benchmark.state == "waiting"
        assert calls == [] and benchmark.recorder.starts == 0
        if cancel_before_ready:
            benchmark.leave()
        release_gameplay.set()
        if cancel_before_ready:
            poll_until(runtime, benchmark, lambda: not benchmark.active)
            assert calls == [] and benchmark.report is None
        else:
            poll_until(runtime, benchmark, lambda: benchmark.state == "ready" and not benchmark.busy)
            assert calls == [("load" if operation == "compare" else "prepare"), "close"]
            if operation == "compare":
                assert len(benchmark.report["models"][0]["rows"]) == len(PROMPTS)
            benchmark.leave()
        poll_until(runtime, benchmark, lambda: not benchmark.active and runtime.status == "Paused")
        assert runtime.config is config and runtime.pause_event.is_set()
        assert Corpus.load(saved.directory).identity == saved.identity
    finally:
        release_gameplay.set()
        benchmark.leave()
        runtime.quit()
        poll_until(runtime, benchmark, lambda: runtime.worker is None and not benchmark.active)


def test_benchmark_serializes_capture_restores_pause_and_leaves_config_unchanged(tmp_path):
    config = replace(AppConfig(), audio=replace(AppConfig().audio, device=3))
    runtime = RuntimeController(config, app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    try:
        runtime.restart(config)
        poll_until(runtime, benchmark, lambda: runtime.status == "Ready")
        runtime.toggle_pause()
        benchmark.enter()
        with pytest.raises(BenchmarkError, match="Wait"):
            benchmark.record()
        poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
        assert runtime.worker is None
        assert benchmark.recorder.config.device == 3
        benchmark.new_corpus()
        benchmark.record()
        poll_until(runtime, benchmark, lambda: benchmark.state == "recording" and benchmark.worker is None)
        benchmark.stop()
        poll_until(runtime, benchmark, lambda: benchmark.clip is not None and benchmark.worker is None)
        benchmark.accept("look north")
        assert benchmark.index == 1
        benchmark.leave()
        poll_until(runtime, benchmark, lambda: not benchmark.active and runtime.status == "Paused")
        assert runtime.config is config
        assert runtime.pause_event.is_set()
    finally:
        benchmark.leave()
        runtime.quit()
        poll_until(runtime, benchmark, lambda: runtime.worker is None and not benchmark.active)


def test_unprepared_gameplay_does_not_prevent_benchmark_capture(tmp_path):
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    runtime.wait_for_preparation(runtime.config)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    benchmark.enter()
    poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
    benchmark.new_corpus()
    benchmark.record()
    poll_until(runtime, benchmark, lambda: benchmark.state == "recording" and benchmark.worker is None)
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)
    assert runtime.status == "Model preparation required"
    assert runtime.worker is None and runtime._pending is None


def test_leave_during_native_work_waits_and_discards_stale_result(tmp_path):
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    started, release = threading.Event(), threading.Event()
    closed = []

    class Adapter:
        def prepare(self):
            started.set()
            release.wait(3)

        def close(self):
            closed.append(True)

    benchmark._adapter_factory = lambda key: Adapter()
    benchmark.enter()
    poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
    benchmark.prepare(["test"])
    assert started.wait(1)
    with pytest.raises(BenchmarkError, match="Wait"):
        benchmark.open_corpus(tmp_path)
    benchmark.leave()
    benchmark.poll()
    assert benchmark.active and benchmark.leaving and runtime.benchmark_active
    release.set()
    poll_until(runtime, benchmark, lambda: not benchmark.active)
    assert closed == [True]
    assert benchmark.report is None


def test_accept_invalidates_report_and_delete_is_scoped(tmp_path):
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    benchmark.enter()
    poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
    benchmark.new_corpus()
    benchmark.report = {"old": True}
    benchmark.clip = SimpleNamespace(samples=np.full(3200, 0.2), duration_seconds=0.2)
    benchmark.accept("look north")
    assert benchmark.report is None
    directory = benchmark.corpus.directory
    benchmark.delete_corpus()
    assert not directory.exists() and benchmark.corpus is None
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)


def test_failed_recorder_setup_does_not_suspend_gameplay(tmp_path):
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)

    def fail(config):
        raise BenchmarkError("recorder unavailable")

    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=fail)
    with pytest.raises(BenchmarkError, match="recorder unavailable"):
        benchmark.enter()
    assert not runtime.benchmark_active and not benchmark.active


def test_preflight_failure_preserves_previous_report_and_starts_no_replay(tmp_path, monkeypatch):
    from dosbox_voice import benchmark_models
    from dosbox_voice.benchmark import PROMPTS

    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=Recorder)
    benchmark.enter()
    poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
    benchmark.new_corpus()
    for prompt in PROMPTS:
        benchmark.corpus.accept(prompt, np.full(3200, 0.2), prompt.text)
    previous = {"previous": True}
    benchmark.report = previous

    def refuse(keys):
        assert keys == ["rumble"]
        raise BenchmarkError("Comparison has not started: missing runtime")

    monkeypatch.setattr(benchmark_models, "preflight", refuse)
    monkeypatch.setattr(benchmark, "_factory", lambda *a, **kw: pytest.fail("must not replay"))
    try:
        benchmark.compare([benchmark_models.profile_for("rumble")])
        poll_until(runtime, benchmark, lambda: benchmark.worker is None and benchmark.state == "error")
        assert benchmark.report is previous
        assert "Comparison has not started" in benchmark.message
    finally:
        benchmark.leave()
        poll_until(runtime, benchmark, lambda: not benchmark.active)


def drive_wizard(runtime, benchmark, now, predicate):
    deadline = time.monotonic() + 3
    messages = []
    while time.monotonic() < deadline:
        if benchmark.worker is None:
            if benchmark.state == "countdown":
                now[0] += 3
            elif benchmark.state == "recording":
                now[0] += 0.5
        runtime.poll()
        messages.extend(benchmark.poll())
        if predicate():
            return messages
        time.sleep(0.001)
    raise AssertionError(f"Wizard timed out in {benchmark.state}: {benchmark.message}")


def test_one_start_automatically_records_and_accepts_all_24_prompts(tmp_path):
    from dosbox_voice.benchmark import PROMPTS

    now = [0.0]
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(
        runtime, root=tmp_path, recorder_factory=Recorder, clock=lambda: now[0],
        endpoint_detector=lambda samples: (True, True),
    )
    benchmark.begin_wizard()
    drive_wizard(runtime, benchmark, now, lambda: not benchmark.wizard and benchmark.corpus.complete)
    assert benchmark.recorder.starts == 24
    assert benchmark.index == 23
    assert all(benchmark.corpus.manifest["recordings"][p.key]["reference"] == p.text for p in PROMPTS)
    assert runtime.worker is None and runtime.benchmark_active
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)


def test_pause_discards_inflight_clip_and_resume_reuses_corpus(tmp_path):
    now = [0.0]
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    started, release = threading.Event(), threading.Event()

    def endpoint(samples):
        started.set()
        release.wait(3)
        return True, True

    benchmark = BenchmarkController(
        runtime, root=tmp_path, recorder_factory=Recorder, clock=lambda: now[0],
        endpoint_detector=endpoint,
    )
    benchmark.begin_wizard()
    drive_wizard(runtime, benchmark, now, started.is_set)
    directory = benchmark.corpus.directory
    benchmark.pause_wizard()
    release.set()
    poll_until(runtime, benchmark, lambda: benchmark.worker is None and benchmark.state == "ready")
    assert not benchmark.recorder.recording
    assert benchmark.corpus.manifest["recordings"] == {}
    assert benchmark.clip is None and benchmark.wizard_paused
    benchmark.begin_wizard()
    assert benchmark.corpus.directory == directory and benchmark.index == 0
    assert benchmark.state == "countdown"
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)


def test_no_speech_timeout_pauses_instead_of_saving_bad_reference(tmp_path):
    now = [0.0]
    runtime = RuntimeController(AppConfig(), app_factory=FakeApp)
    benchmark = BenchmarkController(
        runtime, root=tmp_path, recorder_factory=Recorder, clock=lambda: now[0],
        endpoint_detector=lambda samples: (False, False),
    )
    benchmark.begin_wizard()
    messages = drive_wizard(
        runtime, benchmark, now,
        lambda: benchmark.wizard_paused and benchmark.state == "ready" and benchmark.worker is None,
    )
    assert benchmark.corpus.manifest["recordings"] == {}
    assert not benchmark.recorder.recording
    assert any("30 seconds" in message for message in messages)
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)


def test_real_recorder_accept_uses_saved_device_without_public_config_attribute(tmp_path):
    from dosbox_voice.audio import AudioRecorder

    config = replace(AppConfig(), audio=replace(AppConfig().audio, device=7))
    runtime = RuntimeController(config, app_factory=FakeApp)
    benchmark = BenchmarkController(runtime, root=tmp_path, recorder_factory=AudioRecorder)
    benchmark.enter()
    poll_until(runtime, benchmark, lambda: benchmark.state == "ready")
    benchmark.new_corpus()
    benchmark.clip = SimpleNamespace(samples=np.full(3200, 0.2), duration_seconds=0.2)
    benchmark.accept("look north")
    assert benchmark.corpus.manifest["recordings"]["prompt-01"]["microphone"] == 7
    benchmark.leave()
    poll_until(runtime, benchmark, lambda: not benchmark.active)


@pytest.mark.parametrize(("device", "workers"), [("cpu", 2), ("auto", 1), ("cuda", 1)])
def test_gpu_comparisons_are_sequential_and_cpu_choice_is_preserved(tmp_path, monkeypatch, device, workers):
    from dosbox_voice import benchmark_controller as module
    from dosbox_voice.benchmark_models import profile_for
    from dosbox_voice.configuration import TranscriptionConfig

    runtime = SimpleNamespace(config=AppConfig(transcription=TranscriptionConfig(device=device)))
    controller = BenchmarkController(runtime, root=tmp_path, adapter_factory=lambda key: object())
    controller.corpus = SimpleNamespace(complete=True)
    calls = []
    monkeypatch.setattr(module.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(module, "evaluate", lambda *args, **kwargs: calls.append(kwargs) or {})
    monkeypatch.setattr(controller, "_start_when_ready", lambda operation, work: work())
    controller.compare([profile_for("rumble"), profile_for("tiny.en-beam1")])
    assert calls[0]["workers"] == workers


def test_snapshot_isolated_from_capture_and_reports_capture_failures():
    from dosbox_voice.audio import AudioError, AudioRecorder
    from dosbox_voice.configuration import AudioConfig

    recorder = AudioRecorder(AudioConfig())
    recorder._chunks = [np.array([0.1, 0.2], dtype=np.float32), np.array([0.3], dtype=np.float32)]
    snapshot = recorder.snapshot()
    np.testing.assert_allclose(snapshot, [0.1, 0.2, 0.3])
    snapshot[:] = 0
    np.testing.assert_allclose(recorder.snapshot(), [0.1, 0.2, 0.3])
    recorder._status_messages.append("input overflow")
    with pytest.raises(AudioError, match="input overflow"):
        recorder.snapshot()


def test_speech_endpoint_requires_a_completed_speech_segment_and_trailing_pause(monkeypatch):
    from dosbox_voice.benchmark_controller import speech_endpoint
    from faster_whisper import vad

    monkeypatch.setattr(vad, "get_speech_timestamps", lambda *args, **kwargs: [{"start": 0, "end": 8000}])
    assert speech_endpoint(np.zeros(28799, dtype=np.float32)) == (True, False)
    assert speech_endpoint(np.zeros(28800, dtype=np.float32)) == (True, True)
    monkeypatch.setattr(vad, "get_speech_timestamps", lambda *args, **kwargs: [])
    assert speech_endpoint(np.zeros(32000, dtype=np.float32)) == (False, False)
