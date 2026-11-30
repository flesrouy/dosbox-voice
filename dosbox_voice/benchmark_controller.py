from __future__ import annotations

import logging
import os
import queue
import threading
from math import ceil
from pathlib import Path
from time import monotonic
from typing import Any, Callable

from dosbox_voice.audio import AudioRecorder
from dosbox_voice.benchmark import (
    PROMPTS, BenchmarkCancelled, BenchmarkError, Corpus, benchmark_root, evaluate, read_audio,
)
from dosbox_voice.configuration import AudioConfig


def speech_endpoint(samples: Any) -> tuple[bool, bool]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if len(samples) < 16000:
        return False, False
    segments = get_speech_timestamps(
        samples, sampling_rate=16000,
        vad_options=VadOptions(
            min_speech_duration_ms=150, min_silence_duration_ms=1500, speech_pad_ms=200,
        ),
    )
    return bool(segments), bool(segments and len(samples) - segments[-1]["end"] >= 20800)


class BenchmarkController:
    """UI-thread coordinator; native capture and model work never overlap gameplay."""

    def __init__(
        self, runtime: Any, *, root: Path | None = None,
        recorder_factory: Callable[..., Any] = AudioRecorder,
        adapter_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] = monotonic,
        endpoint_detector: Callable[[Any], tuple[bool, bool]] = speech_endpoint,
    ) -> None:
        self.runtime = runtime
        self.root = root or benchmark_root()
        self._recorder_factory = recorder_factory
        self._adapter_factory = adapter_factory
        self.recorder: Any = None
        self.worker: threading.Thread | None = None
        self._pending_operation: tuple[str, Callable[[], Any]] | None = None
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.cancelled = threading.Event()
        self.active = False
        self.leaving = False
        self.state = "idle"
        self.message = "Start a local benchmark. Gameplay input will stop until you leave this page."
        self.corpus: Corpus | None = None
        self.clip: Any = None
        self.index = 0
        self.report: dict[str, Any] | None = None
        self.revision = 0
        self.microphone: str | int | None = None
        self.wizard = False
        self.wizard_paused = False
        self._wizard_new = False
        self._wizard_accept = False
        self._wizard_pause_capture = False
        self._wizard_pause_message = ""
        self._clock = clock
        self._endpoint_detector = endpoint_detector
        self._countdown_until = 0.0
        self._record_until = 0.0
        self._next_detection = 0.0
        self._wizard_timed_out = False
        try:
            corpus = Corpus.load_latest(self.root)
            if corpus is not None:
                self._use_corpus(corpus)
                self.message = (
                    f"Reopened {len(corpus.manifest['recordings'])}/{len(PROMPTS)} saved recordings. "
                    "Choose models, then Compare recordings. Open recordings chooses another set."
                )
        except BenchmarkError as exc:
            logging.getLogger(__name__).exception("Could not reopen saved benchmark recordings")
            self.message = f"ERROR: could not reopen saved recordings: {exc}. Use Open recordings to choose a set."
            self.events.put(("error", self.message))

    @property
    def busy(self) -> bool:
        return self.worker is not None or self.state == "recording"

    def enter(self) -> None:
        if self.active:
            return
        recorder = self._recorder_factory(AudioConfig(
            sample_rate=16000, device=self.runtime.config.audio.device,
            minimum_seconds=self.runtime.config.audio.minimum_seconds,
        ))
        self.runtime.suspend_for_benchmark()
        self.cancelled.clear()
        self.active = True
        self.leaving = False
        self.state = "waiting"
        self.message = "Waiting for gameplay capture/model/input to finish..."
        self.recorder = recorder
        self.microphone = self.runtime.config.audio.device

    def leave(self) -> None:
        if not self.active:
            return
        self.leaving = True
        self._pending_operation = None
        self.wizard = self.wizard_paused = False
        self._wizard_new = self._wizard_accept = self._wizard_pause_capture = False
        self.cancelled.set()
        self.message = "Cancelling; waiting for native work to release resources..."
        if self.worker is None and self.recorder is not None and self.recorder.recording:
            self._start("cancel", self.recorder.cancel)

    def _require_idle(self) -> None:
        if not self.active or self.leaving or self.state not in ("ready", "error") or self.busy:
            raise BenchmarkError("Wait for benchmark resources to become ready.")

    def _factory(self, key: str, *, cpu_threads: int | None = None) -> Any:
        if self._adapter_factory is not None:
            return self._adapter_factory(key)
        from dosbox_voice.benchmark_models import create_adapter
        device = self.runtime.config.transcription.device
        return create_adapter(
            key, cpu_threads=cpu_threads,
            **({"device": device} if device != "cpu" else {}),
        )

    def _start_when_ready(self, operation: str, work: Callable[[], Any]) -> None:
        if self.active:
            self._require_idle()
        else:
            self.enter()
        if self.state == "waiting":
            self._pending_operation = (operation, work)
            self.message = f"Stopping gameplay input before {operation}..."
        else:
            self._start(operation, work)

    def _start(self, operation: str, work: Callable[[], Any]) -> None:
        self.state = operation
        self.message = f"Benchmark: {operation}..."

        def run() -> None:
            try:
                value = work()
                if self.cancelled.is_set():
                    raise BenchmarkCancelled("Benchmark operation cancelled.")
                self.events.put(("complete", (operation, value)))
            except BenchmarkCancelled:
                self.events.put(("cancelled", None))
            except Exception as exc:
                logging.getLogger(__name__).exception("Benchmark %s failed", operation)
                self.events.put(("error", f"ERROR: {operation}: {exc}"))
            finally:
                if self.cancelled.is_set() and self.recorder is not None and self.recorder.recording:
                    try:
                        self.recorder.cancel()
                    except Exception as exc:
                        logging.getLogger(__name__).exception("Benchmark capture cleanup failed")
                        self.events.put(("error", f"ERROR: capture cleanup: {exc}"))

        self.worker = threading.Thread(target=run, name="dosbox-voice-benchmark")
        self.worker.start()

    def new_corpus(self) -> None:
        self._require_idle()
        self._create_corpus()

    def _create_corpus(self) -> None:
        self._use_corpus(Corpus.create(self.root, self.runtime.config.audio.device))
        self.state = "ready"
        self.message = f"Read prompt 1 of {len(PROMPTS)}. Recordings stay in {self.corpus.directory}"

    def _use_corpus(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.clip = None
        self.report = None
        self.index = next(
            (index for index, prompt in enumerate(PROMPTS)
             if prompt.key not in corpus.manifest["recordings"]), 0,
        )
        self.revision += 1

    def begin_wizard(self) -> None:
        if self.active:
            self._require_idle()
        else:
            self.enter()
        self._wizard_new = self._wizard_new or not self.wizard_paused or self.corpus is None
        self.wizard = True
        self.wizard_paused = False
        self._wizard_accept = self._wizard_pause_capture = False
        self._wizard_timed_out = False
        if self.state != "waiting":
            if self._wizard_new:
                self._create_corpus()
                self._wizard_new = False
            self._countdown()

    def _countdown(self) -> None:
        self.state = "countdown"
        self._countdown_until = self._clock() + 3
        self.message = f"Prompt {self.index + 1}/{len(PROMPTS)} starts in 3 seconds. Read when Recording appears."

    def pause_wizard(self) -> None:
        if not self.wizard:
            return
        self.wizard = False
        self.wizard_paused = True
        self._wizard_accept = False
        self._wizard_pause_capture = True
        self._wizard_pause_message = "Wizard paused. The current unfinished clip is discarded. Resume rereads this prompt."
        self.message = self._wizard_pause_message

    def _poll_wizard(self, messages: list[str]) -> None:
        if not self.active or self.leaving or self.worker is not None or self.runtime.worker is not None:
            return
        if self._wizard_pause_capture:
            if self.recorder.recording:
                self._start("pausing wizard", self.recorder.cancel)
            else:
                self._wizard_pause_capture = False
                self.clip = None
                self.state = "ready"
                self.message = self._wizard_pause_message
            return
        if not self.wizard:
            return
        if self._wizard_new and self.state == "ready":
            try:
                self._create_corpus()
            except BenchmarkError as exc:
                self.wizard = False
                self.state = "error"
                self.message = f"ERROR: {exc}"
                messages.append(self.message)
                return
            self._wizard_new = False
            self._countdown()
        if self.state == "countdown":
            remaining = self._countdown_until - self._clock()
            if remaining <= 0:
                self.clip = None
                self._start("starting recording", self.recorder.start)
            else:
                self.message = (
                    f"Prompt {self.index + 1}/{len(PROMPTS)} starts in {ceil(remaining)} seconds. "
                    "Read when Recording appears."
                )
        elif self.state == "recording":
            if self._clock() >= self._record_until:
                self.wizard = False
                self.wizard_paused = True
                self._wizard_accept = False
                self._wizard_timed_out = True
                self._start("stopping recording", self.recorder.stop)
                self.message = "ERROR: No speech endpoint within 30 seconds. Review/rerecord this prompt, then Resume."
                messages.append(self.message)
            elif self._clock() >= self._next_detection:
                self._next_detection = self._clock() + 0.5
                self._start("checking speech", lambda: self._endpoint_detector(self.recorder.snapshot()))
                self.message = "Recording. Read the prompt, then pause for 1.5 seconds; advancement is automatic."
        elif self.state == "ready" and self._wizard_accept:
            self._wizard_accept = False
            try:
                self.accept(PROMPTS[self.index].text)
            except BenchmarkError as exc:
                self.wizard = False
                self.wizard_paused = True
                self.message = f"ERROR: {exc}. Listen/rerecord, then Resume."
                messages.append(self.message)
                return
            if self.corpus.complete:
                self.wizard = False
                self.message = "All 24 prompts recorded automatically. Review if needed, then Compare recordings."
            else:
                self._countdown()

    def open_corpus(self, directory: Path) -> None:
        if self.leaving or self.busy or self.wizard:
            raise BenchmarkError("Wait for benchmark resources to become ready.")
        if self.active:
            self._require_idle()
        resolved = directory.resolve()
        if resolved.parent != self.root.resolve():
            raise BenchmarkError("Choose a corpus directory inside the displayed benchmark location.")
        self._use_corpus(Corpus.load(resolved))
        self.state = "ready" if self.active else "idle"
        self.message = (
            "Saved recordings opened. Completed corpora can be compared immediately."
            if self.active else "Saved recordings opened. Choose models, then Compare recordings."
        )

    def select_prompt(self, index: int) -> None:
        self._require_idle()
        if not 0 <= index < len(PROMPTS):
            raise BenchmarkError("Invalid prompt index.")
        self.index = index
        self.clip = None
        self.revision += 1

    def record(self) -> None:
        self._require_idle()
        if self.corpus is None:
            raise BenchmarkError("Create or open a recording set first.")
        self.clip = None
        self._start("starting recording", self.recorder.start)

    def stop(self) -> None:
        if self.state != "recording" or self.worker is not None or self.leaving:
            raise BenchmarkError("No benchmark recording is ready to stop.")
        self._start("stopping recording", self.recorder.stop)

    def accept(self, reference: str) -> None:
        self._require_idle()
        if self.corpus is None or self.clip is None:
            raise BenchmarkError("Record this prompt before accepting it.")
        if self.clip.duration_seconds < self.runtime.config.audio.minimum_seconds:
            raise BenchmarkError("Recording is too short; rerecord the whole prompt.")
        self.corpus.accept(
            PROMPTS[self.index], self.clip.samples, reference,
            microphone=self.microphone,
        )
        self.clip = None
        self.report = None
        if self.index < len(PROMPTS) - 1:
            self.index += 1
        self.message = (
            "All prompts accepted. Prepare/select models, then compare."
            if self.corpus.complete else f"Accepted. Read prompt {self.index + 1} of {len(PROMPTS)}."
        )
        self.revision += 1

    def playback(self) -> None:
        self._require_idle()
        if self.clip is not None:
            samples = self.clip.samples.copy()
        elif self.corpus is not None and PROMPTS[self.index].key in self.corpus.manifest["recordings"]:
            samples = read_audio(self.corpus.directory / f"{PROMPTS[self.index].key}.wav")
        else:
            raise BenchmarkError("Record this prompt before playback.")

        def play() -> None:
            import sounddevice as sd
            with sd.OutputStream(samplerate=16000, channels=1, dtype="float32") as stream:
                for offset in range(0, len(samples), 1600):
                    if self.cancelled.is_set():
                        stream.abort()
                        raise BenchmarkCancelled("Playback cancelled.")
                    stream.write(samples[offset:offset + 1600])
        self._start("playback", play)

    def prepare(self, keys: list[str]) -> None:
        if not keys:
            raise BenchmarkError("Select benchmark models first.")

        def prepare_models() -> None:
            if self._adapter_factory is None:
                from dosbox_voice.benchmark_models import verify_runtimes

                verify_runtimes(keys)
            for key in keys:
                if self.cancelled.is_set():
                    raise BenchmarkCancelled("Preparation cancelled.")
                adapter = self._factory(key)
                try:
                    self.events.put(("progress", f"Preparing {key}; downloads explicitly allowed..."))
                    adapter.prepare()
                finally:
                    adapter.close()
        self._start_when_ready("preparing models", prepare_models)

    def compare(self, profiles: list[Any], *, quick: bool = True) -> None:
        if not profiles:
            raise BenchmarkError("Select at least one model before comparing.")
        if self.corpus is None or not self.corpus.complete:
            raise BenchmarkError(f"Accept all {len(PROMPTS)} prompts before comparing.")
        corpus = self.corpus
        workers = min(2, len(profiles), os.cpu_count() or 1) if quick else 1
        if self.runtime.config.transcription.device != "cpu":
            workers = 1
        cpu_threads = max(1, (os.cpu_count() or 1) // workers) if quick else None

        def compare_models() -> dict[str, Any]:
            from dosbox_voice.benchmark_models import preflight

            self.events.put(("progress", "Checking selected models locally before comparison..."))
            if self._adapter_factory is None:
                preflight([profile.key for profile in profiles])
            if self.cancelled.is_set():
                raise BenchmarkCancelled("Comparison cancelled before replay.")
            self.events.put(("comparison_started", None))
            return evaluate(
                corpus, profiles, lambda key: self._factory(key, cpu_threads=cpu_threads),
                cancelled=self.cancelled.is_set, workers=workers, quick=quick,
                progress=lambda text: self.events.put(("progress", text)),
            )

        self._start_when_ready("comparing", compare_models)

    def cancel(self) -> None:
        self.leave()

    def delete_corpus(self) -> None:
        self._require_idle()
        if self.corpus is None:
            raise BenchmarkError("No recording set is open.")
        self.corpus.delete(self.root)
        self.corpus = None
        self.clip = None
        self.report = None
        self.index = 0
        self.message = "Recordings deleted. Exported reports outside this directory are not deleted."
        self.revision += 1

    def poll(self) -> list[str]:
        messages = []
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "error":
                self.message = value
                self.state = "error"
                messages.append(value)
                if self.wizard:
                    self.wizard = False
                    self.wizard_paused = True
                    self._wizard_accept = False
                    self._wizard_pause_capture = True
                    self._wizard_pause_message = value + ". Wizard paused; fix the problem before resuming."
            elif not self.leaving and kind == "progress":
                self.message = value
                if value.startswith("ERROR:"):
                    messages.append(value)
            elif not self.leaving and kind == "comparison_started":
                self.report = None
                self.revision += 1
            elif not self.leaving and kind == "complete":
                operation, result = value
                if operation == "starting recording":
                    self.state = "recording"
                    if self.wizard:
                        self._record_until = self._clock() + 30
                        self._next_detection = self._clock() + 0.5
                        self.message = "Recording. Read the prompt, then pause for 1.5 seconds."
                    else:
                        self.message = "Recording. Read the full prompt, then Stop."
                elif operation == "checking speech":
                    self.state = "recording"
                    if self.wizard and result[1]:
                        self._wizard_accept = True
                        # Stop only after the detector worker has joined.
                        self.state = "endpoint"
                else:
                    self.state = "ready"
                    if operation == "stopping recording":
                        self.clip = result
                        self.message = (
                            f"{result.duration_seconds:.2f}s recorded. Listen, correct reference if needed, Accept."
                        )
                        if self._wizard_timed_out:
                            self.message = "Wizard paused at the 30-second limit. Listen/rerecord this prompt, then Resume."
                            self._wizard_timed_out = False
                    elif operation == "comparing":
                        self.report = result
                        failed = sum(model["error"] is not None for model in result["models"])
                        self.message = (
                            f"{result['evaluation_mode'].title()} comparison finished in "
                            f"{result['elapsed_seconds']:.1f}s: {failed} failed model(s)."
                        )
                        self.revision += 1
                    else:
                        self.message = f"Finished: {operation}."
        if self.worker is not None and not self.worker.is_alive():
            self.worker.join()
            self.worker = None
        if self.active and self.state == "waiting" and self.runtime.worker is None:
            self.state = "ready"
            self.message = (
                "Gameplay input stopped. Saved recordings are open; review, record, or compare."
                if self.corpus is not None else
                "Gameplay input stopped. Create or open a recording set."
            )
            if self._pending_operation is not None and not self.leaving:
                operation, work = self._pending_operation
                self._pending_operation = None
                self._start(operation, work)
        if self.wizard and self.state == "endpoint" and self.worker is None:
            self._start("stopping recording", self.recorder.stop)
        self._poll_wizard(messages)
        if self.leaving and self.worker is None:
            if self.recorder is not None and self.recorder.recording:
                self._start("cancel", self.recorder.cancel)
            else:
                self.active = False
                self.leaving = False
                self.state = "idle"
                self.clip = None
                self.recorder = None
                self.runtime.resume_after_benchmark()
                self.message = "Benchmark resources released. Saved recordings remain open for another comparison."
        return messages
