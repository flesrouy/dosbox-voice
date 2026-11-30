from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from typing import Any, Callable
from uuid import uuid4

from dosbox_voice.configuration import TranscriptionConfig
from dosbox_voice.benchmark import BenchmarkError
from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore
from dosbox_voice.recording_audit import RecordingAudit, validate_audit
from dosbox_voice.rumble_training import (
    TrainingError, adapter_root, atomic_json, read_json, split_collection, training_dependencies, validate_dataset,
)
from dosbox_voice.transcription import TranscriptionError


class AutomaticTraining:
    """Own idle-only local training; never capture audio or initialize inference in the tray."""

    def __init__(self, runtime: Any, store: FailureRecordingStore) -> None:
        self.runtime, self.store = runtime, store
        self.pending: RecordingAudit | None = None
        self.report: RecordingAudit | None = None
        self.process: subprocess.Popen[Any] | None = None
        self.log: Any = None
        self.run = None
        self.state_path = adapter_root().parent / "automatic-training.json"
        self.fingerprint = ""
        self.message = ""
        self.active = False

    def offer(self, report: RecordingAudit) -> None:
        self.pending = report

    def _state(self, state: str) -> None:
        attempts = read_json(self.state_path)["attempts"] if self.state_path.exists() else {}
        attempts[self.fingerprint] = {"state": state, "run": self.run.name}
        atomic_json(self.state_path, {
            "attempts": attempts,
        })

    def _release(self) -> None:
        if self.log is not None:
            self.log.close()
            self.log = None
        self.process = None
        if self.active:
            self.active = False
            self.runtime.resume_after_benchmark()

    def close(self, *, retry: bool = False) -> None:
        try:
            if self.process is not None and self.process.poll() is None:
                try:
                    (self.run / "cancel").touch()
                finally:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
            if retry and self.pending is None:
                self.pending = self.report
            if not retry:
                self.pending = None
            if self.active:
                self._state("interrupted")
        finally:
            self._release()

    def poll(
        self, profile: TranscriptionConfig, *, enabled: bool, idle: bool,
        activate: Callable[[str], None],
    ) -> list[str]:
        try:
            if self.active:
                if not enabled or not idle or self.report.profile != profile:
                    self.close(retry=enabled and self.report.profile == profile)
                    return ["VOICE LEARNING: Interrupted for gameplay/settings; your active model is unchanged."]
                status_path = self.run / "status.json"
                status = read_json(status_path) if status_path.exists() else None
                if self.process.poll() is None:
                    if status is not None and status["message"] != self.message:
                        self.message = status["message"]
                        return ["VOICE LEARNING: " + self.message]
                    return []
                code = self.process.returncode
                self._release()
                self._state("error")
                if code != 0 or status is None or status["state"] not in ("validated", "rejected"):
                    raise TrainingError(
                        status["message"] if status is not None and status["state"] == "error"
                        else f"Worker exited {code}; see {self.run / 'worker.log'}."
                    )
                if status["state"] == "validated":
                    validate_audit(self.store, self.report, profile)
                    activate(self.run.name)
                    self._state("validated")
                    return ["VOICE LEARNING: Improved Rumble adapter applied automatically. " + status["message"]]
                self._state("rejected")
                return ["VOICE LEARNING: Current model retained. " + status["message"]]
            if not enabled:
                self.pending = None
                return []
            if not idle or self.pending is None or self.runtime.worker is not None or self.runtime.benchmark_active:
                return []
            report, self.pending = self.pending, None
            if report.profile != profile:
                return []
            validate_audit(self.store, report, profile)
            dataset = split_collection(self.store, report.evidence, reserve_evaluation=True)
            tempo = any("tempo_condition" in row for rows in dataset.values() for row in rows)
            validate_dataset(dataset, tempo=tempo, saved=True)
            fingerprint = hashlib.sha256(json.dumps(
                {"profile": asdict(profile), "dataset": dataset}, sort_keys=True,
            ).encode("utf-8")).hexdigest()
            if self.state_path.exists():
                previous = read_json(self.state_path)
                if previous["attempts"].get(fingerprint, {}).get("state") in ("validated", "rejected"):
                    return []
            training_dependencies()
            self.report, self.fingerprint = report, fingerprint
            self.run = self.state_path.parent / "training-runs" / uuid4().hex
            request_path = self.run / "request.json"
            atomic_json(request_path, {
                "schema": 1, "id": self.run.name, "parent": profile.rumble_adapter,
                "dataset": dataset, "tempo_evaluation": tempo, "saved_evaluation": True,
            })
            self.runtime.suspend_for_benchmark()
            self.active = True
            self._state("running")
            self.log = (self.run / "worker.log").open("w", encoding="utf-8")
            command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "dosbox_voice"]
            self.process = subprocess.Popen(
                command + ["--training-worker", str(request_path)],
                stdout=self.log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.message = ""
            from collections import Counter
            pace = dict(Counter(row.get("tempo_condition") or "unlabelled" for row in dataset["final"]))
            return [
                f"VOICE LEARNING: Automatically fine-tuning from {len(dataset['train'])} saved clips; "
                f"{len(dataset['development'])} development and 8 evaluation clips held out. "
                f"Evaluation pace labels: {pace}. No new recordings or downloads."
            ]
        except (TrainingError, TranscriptionError, BenchmarkError, FailureRecordingError, OSError, ValueError, KeyError) as exc:
            import logging
            logging.getLogger(__name__).exception("Automatic voice fine-tuning failed")
            if self.active:
                self.close()
            return [f"ERROR: Automatic voice fine-tuning: {exc}. Current model retained."]
