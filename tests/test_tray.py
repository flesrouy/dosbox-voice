import threading
import time
import queue
import pytest
from dataclasses import replace
from types import SimpleNamespace

from dosbox_voice.configuration import AppConfig
from dosbox_voice.tray import RuntimeController
from dosbox_voice.app import PreviewError, PreviewEvent, SpeechPreview
from dosbox_voice.mapping import TextAction


def poll_until(controller, predicate) -> list[str]:
    messages = []
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        messages.extend(controller.poll())
        if predicate():
            return messages
        time.sleep(0.005)
    controller.quit()
    if controller.worker is not None:
        controller.worker.join(timeout=3)
    raise AssertionError(f"Controller did not reach expected state: {controller.status}")


class FakeApp:
    def __init__(self, config, *, output, stop_event, pause_event, on_ready, **kwargs):
        self.stop = stop_event
        self.ready = on_ready

    def run(self):
        self.ready()
        self.stop.wait(3)


def test_start_pause_resume_and_quit() -> None:
    controller = RuntimeController(AppConfig(), app_factory=FakeApp)
    controller.restart(controller.config)
    poll_until(controller, lambda: controller.status == "Ready")
    controller.toggle_pause()
    assert controller.status == "Paused"
    assert controller.pause_event.is_set()
    controller.toggle_pause()
    assert controller.status == "Ready"
    controller.quit()
    poll_until(controller, lambda: controller.worker is None)
    assert controller.quitting


def test_restart_waits_for_old_worker_cleanup() -> None:
    release_cleanup = threading.Event()
    cleaning_up = threading.Event()
    instances = []

    class SlowCleanupApp(FakeApp):
        def __init__(self, config, **kwargs):
            super().__init__(config, **kwargs)
            instances.append(config)

        def run(self):
            super().run()
            cleaning_up.set()
            release_cleanup.wait(3)

    controller = RuntimeController(AppConfig(), app_factory=SlowCleanupApp)
    try:
        controller.restart(controller.config)
        poll_until(controller, lambda: controller.status == "Ready")
        updated = replace(controller.config, phrases={"new": "n"})
        controller.restart(updated)
        assert cleaning_up.wait(1)
        controller.poll()
        assert len(instances) == 1
        release_cleanup.set()
        poll_until(controller, lambda: len(instances) == 2 and controller.status == "Ready")
        assert instances[-1] == updated
    finally:
        release_cleanup.set()
        controller.quit()
        poll_until(controller, lambda: controller.worker is None)


def test_model_preparation_is_explicit_and_restarts_runtime() -> None:
    calls = []

    def prepare(config, *, output):
        calls.append(config.model)
        return SimpleNamespace(model=config.model)

    controller = RuntimeController(AppConfig(), app_factory=FakeApp, prepare=prepare)
    try:
        controller.restart(controller.config)
        poll_until(controller, lambda: controller.status == "Ready")
        assert calls == []
        controller.restart(controller.config, prepare=True)
        messages = poll_until(
            controller, lambda: calls == ["tiny.en"] and controller.status == "Ready",
        )
        assert any("verified" in message for message in messages)
    finally:
        controller.quit()
        poll_until(controller, lambda: controller.worker is None)


def test_waiting_for_preparation_stops_old_runtime_and_cancels_pending_restart() -> None:
    cleanup = threading.Event()
    release = threading.Event()
    instances = []
    preparations = []

    class SlowApp(FakeApp):
        def run(self):
            instances.append(True)
            super().run()
            cleanup.set()
            release.wait(3)

    controller = RuntimeController(
        AppConfig(), app_factory=SlowApp,
        prepare=lambda *args, **kwargs: preparations.append(True),
    )
    try:
        controller.restart(controller.config)
        poll_until(controller, lambda: controller.status == "Ready")
        controller.restart(controller.config)
        updated = replace(
            controller.config,
            transcription=replace(controller.config.transcription, model="small.en"),
        )
        controller.wait_for_preparation(updated)
        assert cleanup.wait(1)
        controller.events.put(("ready", ""))
        controller.poll()
        assert controller.status == "Stopping"
        assert controller.config == updated
        release.set()
        poll_until(controller, lambda: controller.worker is None)
        for _ in range(3):
            controller.poll()
        assert controller.status == "Model preparation required"
        assert instances == [True]
        assert preparations == []
    finally:
        release.set()
        controller.quit()
        poll_until(controller, lambda: controller.worker is None)


def test_failed_preparation_does_not_start_runtime_and_reports_error() -> None:
    def fail(config, *, output):
        raise RuntimeError("download failed")

    def unexpected_app(*args, **kwargs):
        raise AssertionError("runtime must not start")

    controller = RuntimeController(AppConfig(), app_factory=unexpected_app, prepare=fail)
    controller.restart(controller.config, prepare=True)
    messages = poll_until(
        controller, lambda: controller.worker is None and controller.status == "Error",
    )
    assert any(message == "ERROR: download failed" for message in messages)


def test_runtime_failure_is_recoverable() -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("model unavailable")

    controller = RuntimeController(AppConfig(), app_factory=fail)
    controller.restart(controller.config)
    messages = poll_until(
        controller, lambda: controller.worker is None and controller.status == "Error",
    )
    assert "ERROR: model unavailable" in messages
    controller._app_factory = FakeApp
    try:
        controller.restart(controller.config)
        poll_until(controller, lambda: controller.status == "Ready")
    finally:
        controller.quit()
        poll_until(controller, lambda: controller.worker is None)


def ready_preview_controller(*, dry_run=False):
    from dosbox_voice.configuration import InjectionConfig

    clock = [100.0]
    controller = RuntimeController(
        AppConfig(injection=InjectionConfig(dry_run=dry_run)), clock=lambda: clock[0],
    )
    controller.status = "Ready"
    controller.set_test_mode(True)
    controller.preview_commands.get_nowait()
    preview = SpeechPreview("hello", None, (TextAction("hello"),), 1.0, 0.1)
    controller.preview_events.put(PreviewEvent("result", "Preview ready.", preview))
    controller.poll()
    return controller, preview, clock


def test_replay_batch_stays_busy_until_all_results_and_cancelled_results_are_discarded():
    import numpy as np
    from dosbox_voice.audio import AudioClip

    controller, preview, _ = ready_preview_controller()
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000, 1)
    controller.replay_recordings([("one", clip), ("two", clip)])
    first = controller.preview_commands.get_nowait()
    second = controller.preview_commands.get_nowait()
    assert first.cancelled is second.cancelled
    controller.preview_events.put(PreviewEvent("result", "Done", preview, "one"))
    controller.poll()
    assert controller.test_state == "transcribing"
    controller.set_test_mode(False)
    controller.set_test_mode(True)
    assert second.cancelled.is_set()
    controller.preview_events.put(PreviewEvent("result", "Stale result", preview, "two"))
    controller.poll()
    assert "two" not in controller.replay_results
    assert controller.latest_preview is None


def test_notepad_send_waits_three_seconds_and_uses_latest_preview():
    controller, preview, clock = ready_preview_controller()
    controller.schedule_notepad_send()
    clock[0] = 102.9
    controller.poll()
    with pytest.raises(queue.Empty):
        controller.preview_commands.get_nowait()
    clock[0] = 103.0
    controller.poll()
    command = controller.preview_commands.get_nowait()
    assert command.kind == "send"
    assert command.preview is preview
    assert not command.cancelled.is_set()


@pytest.mark.parametrize("cancel", ["button", "pause", "leave", "restart", "prepare-required"])
def test_pending_send_is_cancelled_on_user_or_runtime_changes(cancel):
    controller, _, clock = ready_preview_controller()
    controller.schedule_notepad_send()
    if cancel == "button":
        controller.cancel_send()
    elif cancel == "pause":
        controller.toggle_pause()
    elif cancel == "leave":
        controller.set_test_mode(False)
    elif cancel == "prepare-required":
        controller.wait_for_preparation(controller.config)
    else:
        controller.restart(controller.config)
    clock[0] = 104.0
    assert not controller.send_pending
    queued = []
    while not controller.preview_commands.empty():
        queued.append(controller.preview_commands.get_nowait())
    assert not any(command.kind == "send" for command in queued)


def test_already_queued_send_stays_cancelled_after_quick_test_reentry():
    controller, _, clock = ready_preview_controller()
    controller.schedule_notepad_send()
    clock[0] = 103.0
    controller.poll()
    command = controller.preview_commands.get_nowait()
    controller.set_test_mode(False)
    controller.set_test_mode(True)
    assert command.cancelled.is_set()
    assert controller.latest_preview is None


def test_preview_controls_reject_send_in_dry_run():
    controller, _, _ = ready_preview_controller(dry_run=True)
    with pytest.raises(PreviewError, match="dry-run"):
        controller.schedule_notepad_send()
