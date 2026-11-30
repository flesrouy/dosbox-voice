import errno
import json
import os
from threading import Event
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from dosbox_voice import automatic_training
from dosbox_voice.audio import AudioClip
from dosbox_voice.configuration import ConfigError, TranscriptionConfig, parse_config_text
from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
from dosbox_voice.recording_audit import audit_recordings
from dosbox_voice.rumble_training import atomic_json


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(automatic_training, "training_dependencies", lambda: None)
    store = FailureRecordingStore(tmp_path / "audio")
    profile = TranscriptionConfig(model="rumble", compute_type="float32")
    for index in range(40):
        samples = np.sin(np.arange(8000, dtype=np.float32) * (0.01 + index * 0.001)) * 0.2
        samples[:800] = samples[-800:] = 0
        text = f"examine object {index}"
        store.save(FailureRecording(AudioClip(samples, 16000, 0.5), text, profile), text)
    report = audit_recordings(store, profile, seen=set(), lineage=[], stop=Event())
    runtime = SimpleNamespace(worker=None, benchmark_active=False)
    runtime.suspend_for_benchmark = lambda: setattr(runtime, "benchmark_active", True)
    runtime.resume_after_benchmark = lambda: setattr(runtime, "benchmark_active", False)
    processes = []

    def launch(*args, **kwargs):
        process = SimpleNamespace(returncode=None, terminated=False)
        process.poll = lambda: process.returncode
        process.wait = lambda **kwargs: process.returncode
        process.terminate = lambda: (setattr(process, "terminated", True), setattr(process, "returncode", -15))
        processes.append(process)
        return process

    monkeypatch.setattr(automatic_training.subprocess, "Popen", launch)
    learner = automatic_training.AutomaticTraining(runtime, store)
    yield learner, report, runtime, processes
    learner.close()


def test_automatic_voice_learning_defaults_on_for_existing_configs_and_validates_opt_out():
    assert parse_config_text("").learning.automatic_fine_tuning
    assert not parse_config_text("[learning]\nautomatic_fine_tuning=false").learning.automatic_fine_tuning
    with pytest.raises(ConfigError, match="true or false"):
        parse_config_text('[learning]\nautomatic_fine_tuning="true"')


def test_saved_correction_audio_trains_and_applies_passing_improvement_without_interaction(ready):
    learner, report, runtime, processes = ready
    activated = []
    learner.offer(report)
    assert learner.poll(report.profile, enabled=True, idle=False, activate=activated.append) == []
    assert not processes
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=activated.append)
    assert "No new recordings" in messages[0] and learner.active and runtime.benchmark_active
    request = json.loads((learner.run / "request.json").read_text())
    assert request["saved_evaluation"] and request["parent"] == ""
    assert len(request["dataset"]["final"]) == 8
    assert sum(row["broad"] for row in request["dataset"]["final"]) == 4
    assert activated == []
    atomic_json(learner.run / "status.json", {"state": "validated", "message": "Raw WER improved."})
    processes[-1].returncode = 0
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=activated.append)
    assert activated == [learner.run.name] and "applied automatically" in messages[0]
    assert not learner.active and not runtime.benchmark_active
    assert learner.log is None


@pytest.mark.parametrize("state,code", [("rejected", 0), ("error", 1)])
def test_nonpassing_runs_never_activate_and_only_completed_evaluations_block_retraining(ready, state, code):
    learner, report, runtime, processes = ready
    activate = lambda _: pytest.fail("A failed candidate must not activate")
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=activate)
    atomic_json(learner.run / "status.json", {"state": state, "message": "Not improved."})
    processes[-1].returncode = code
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=activate)
    assert ("Current model retained" if state == "rejected" else "ERROR:") in messages[0]
    restarted = automatic_training.AutomaticTraining(runtime, learner.store)
    restarted.offer(report)
    messages = restarted.poll(report.profile, enabled=True, idle=True, activate=activate)
    if state == "error":
        assert "Automatically fine-tuning" in messages[0] and len(processes) == 2
        assert runtime.benchmark_active
    else:
        assert messages == [] and len(processes) == 1 and not runtime.benchmark_active
    restarted.close()


def test_gameplay_preempts_owned_training_and_same_audio_can_retry_later(ready):
    learner, report, runtime, processes = ready
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: None)
    messages = learner.poll(report.profile, enabled=True, idle=False, activate=lambda _: pytest.fail("Busy"))
    assert "Interrupted" in messages[0] and processes[0].terminated
    assert not learner.active and not runtime.benchmark_active and learner.pending is report
    learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: None)
    assert len(processes) == 2 and learner.active
    learner.poll(report.profile, enabled=False, idle=True, activate=lambda _: pytest.fail("Disabled"))
    assert processes[-1].terminated and learner.pending is None and not runtime.benchmark_active


def test_worker_failure_with_unwritable_status_points_to_log_not_stale_progress(ready):
    learner, report, _, processes = ready
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: None)
    atomic_json(learner.run / "status.json", {"state": "training", "message": "Epoch 1, clip 78"})
    processes[-1].returncode = 1
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("Failed"))
    assert "Worker exited 1" in messages[0] and "worker.log" in messages[0]
    assert "clip 78" not in messages[0]


@pytest.mark.skipif(os.name != "nt", reason="The observed text-file read raises Windows CRT EACCES")
@pytest.mark.parametrize("finished", [False, True])
def test_progress_read_lock_does_not_terminate_training_or_lose_the_final_result(ready, monkeypatch, finished):
    from dosbox_voice import rumble_training

    learner, report, runtime, processes = ready
    activated = []
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=activated.append)
    status_path = learner.run / "status.json"
    atomic_json(status_path, {"state": "validated" if finished else "training", "message": "Latest progress."})
    if finished:
        processes[-1].returncode = 0
    read_text = Path.read_text
    calls = []

    def read_with_conflict(path, *args, **kwargs):
        if path == status_path:
            calls.append(path)
            if len(calls) <= 2:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_with_conflict)
    monkeypatch.setattr(rumble_training.time, "sleep", lambda _: None)
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=activated.append)
    assert len(calls) == 3 and not processes[-1].terminated
    assert not any("ERROR:" in message for message in messages)
    assert activated == ([learner.run.name] if finished else [])
    assert learner.active is not finished and runtime.benchmark_active is not finished


def test_persistent_progress_read_lock_still_reports_failure_and_releases_worker(ready, monkeypatch):
    from dosbox_voice import rumble_training

    learner, report, runtime, processes = ready
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("No candidate"))
    status_path = learner.run / "status.json"
    atomic_json(status_path, {"state": "training", "message": "In progress."})
    read_text = Path.read_text
    calls = []

    def locked(path, *args, **kwargs):
        if path == status_path:
            calls.append(path)
            error = PermissionError("progress file remains locked")
            error.winerror = 32
            raise error
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    monkeypatch.setattr(rumble_training.time, "sleep", lambda _: None)
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("No candidate"))
    assert len(calls) == 20
    assert "ERROR:" in messages[0] and "remains locked" in messages[0]
    assert processes[-1].terminated and not learner.active and not runtime.benchmark_active


def test_changed_labels_do_not_start_training_or_activate_a_finished_candidate(ready):
    learner, report, runtime, processes = ready
    learner.offer(report)
    learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: None)
    key = report.evidence[0]["key"]
    learner.store.save(learner.store.load(key), "changed reference")
    atomic_json(learner.run / "status.json", {"state": "validated", "message": "Candidate passed."})
    processes[-1].returncode = 0
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("Stale data"))
    assert "ERROR:" in messages[0] and "changed" in messages[0]
    assert not runtime.benchmark_active
    learner.offer(report)
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("Stale data"))
    assert "ERROR:" in messages[0] and len(processes) == 1


def test_worker_start_failure_releases_runtime_and_reports_error(ready, monkeypatch):
    learner, report, runtime, _ = ready
    monkeypatch.setattr(automatic_training.subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("launch failed")))
    learner.offer(report)
    messages = learner.poll(report.profile, enabled=True, idle=True, activate=lambda _: pytest.fail("No candidate"))
    assert "launch failed" in messages[0] and "ERROR:" in messages[0]
    assert not runtime.benchmark_active and not learner.active and learner.log is None
