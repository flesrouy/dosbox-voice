from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from dosbox_voice.app import PreviewError, SpeechPreview
from dosbox_voice.audio import AudioClip
from dosbox_voice.calibration import CalibrationController, target_reached
from dosbox_voice.configuration import AppConfig, TranscriptionConfig
from dosbox_voice.failure_recordings import (
    FailureRecording, FailureRecordingError, FailureRecordingStore, recording_diagnostics,
)
from dosbox_voice.transcription import CalibratedTranscriber


def example(text="look not", *, profile=None):
    samples = np.zeros(16000, dtype=np.float32)
    samples[4000:12000] = 0.25
    return FailureRecording(AudioClip(samples, 16000, 1), text, profile or TranscriptionConfig())


def test_explicit_save_verifies_audio_and_reference_edits_never_change_wav(tmp_path):
    store = FailureRecordingStore(tmp_path / "failures")
    assert not store.root.exists()
    key = store.save(example(), "look north")
    before = (store.root / f"{key}.wav").read_bytes()
    loaded = store.load(key)
    assert loaded.reference == "look north"
    assert np.array_equal(loaded.clip.samples, example().clip.samples)
    store.add_result(key, "look north", TranscriptionConfig(), 0.2)
    store.save(loaded, "look east")
    assert store.metadata(key)["results"] == []
    assert (store.root / f"{key}.wav").read_bytes() == before
    data = bytearray(before)
    data[-1] ^= 1
    (store.root / f"{key}.wav").write_bytes(data)
    with pytest.raises(FailureRecordingError, match="corrupt"):
        store.load(key)
    with pytest.raises(FailureRecordingError, match="identifier"):
        store.delete("..\\other")


def test_audio_indicators_distinguish_quiet_clipped_and_boundary_audio():
    quiet = replace(example(), clip=AudioClip(np.zeros(16000, dtype=np.float32), 16000, 1))
    assert "low level" in recording_diagnostics(quiet.clip)
    assert "possible cutoff" not in recording_diagnostics(example().clip)
    clipped = replace(example(), clip=AudioClip(np.ones(16000, dtype=np.float32), 16000, 1))
    assert "possible clipping" in recording_diagnostics(clipped.clip)
    assert "possible cutoff" in recording_diagnostics(clipped.clip)


def test_corrections_are_opt_in_per_model_exact_and_ambiguous_pairs_are_skipped(tmp_path, monkeypatch):
    store = FailureRecordingStore(tmp_path)
    store.save(example(), "look north")
    store.save(example("look not"), "look south")
    store.save(example("open a hatch"), "open the hatch")
    store.save(example("give key", profile=TranscriptionConfig(model="base.en")), "give the key")
    monkeypatch.setattr("dosbox_voice.failure_recordings.FailureRecordingStore", lambda: store)

    class Decoder:
        loaded = True
        text = "open a hatch"

        def transcribe(self, samples, **kwargs):
            return self.text

    decoder = Decoder()
    runtime = CalibratedTranscriber(decoder, TranscriptionConfig(use_corrections=True))
    runtime.reload_corrections()
    assert runtime.transcribe([]) == "open the hatch"
    assert runtime.raw_transcript == "open a hatch"
    decoder.text = "look not"
    assert runtime.transcribe([]) == "look not"
    decoder.text = "give key"
    assert runtime.transcribe([]) == "give key"
    decoder.text = "please open a hatch"
    assert runtime.transcribe([]) == decoder.text


def test_target_is_strictly_above_99_percent_not_equal():
    assert not target_reached(99, 100)
    assert target_reached(100, 100)
    assert not target_reached(0, 0)


@pytest.mark.parametrize(("reference", "transcript"), [
    ("give the silver coin to the bridge keeper", "Give the silver coin to the bridgekeeper."),
    ("take the matchbook", "take the match book"),
    ("ask the storyteller", "ask the story teller"),
    ("examine the footprints", "examine the foot prints"),
])
def test_known_compound_spacing_is_not_a_recognition_error(reference, transcript):
    from dosbox_voice.calibration import command_words, missed_words

    assert command_words(reference) == command_words(transcript)
    assert missed_words(reference, transcript) == []


@pytest.mark.parametrize(("reference", "transcript"), [
    ("look behind the damaged control panel", "look behind the damage control panel"),
    ("give the coin to the bridge keeper", "give the coin to the keeper"),
    ("give the coin to the bridge keeper", "give the coin to the bridge keepers"),
    ("now here", "nowhere"),
])
def test_compound_matching_preserves_real_word_and_boundary_differences(reference, transcript):
    from dosbox_voice.calibration import command_words

    assert command_words(reference) != command_words(transcript)


class Runtime:
    def __init__(self):
        self.config = AppConfig()
        self.status = "Ready"
        self.preview_mode, self.automatic_recording, self.pause_event = Event(), Event(), Event()
        self.preview_mode.set()
        self.test_state = "idle"
        self.recording_revision = 0
        self.recording_started_revision = 0
        self.latest_preview = self.last_recording = None
        self.current_app = None
        self.calls = []

    def _require_test_ready(self):
        pass

    def cancel_test(self):
        self.calls.append("cancel")

    def record_test(self):
        self.calls.append("record")
        self.test_state = "recording"
        self.recording_started_revision += 1

    def stop_test(self):
        self.calls.append("stop")
        self.test_state = "transcribing"

    def refresh_corrections(self):
        self.calls.append("refresh")


def complete_capture(controller, runtime, text, assisted=None):
    controller.state = "transcribing"
    runtime.recording_revision += 1
    runtime.last_recording = example(text)
    runtime.latest_preview = SpeechPreview(assisted or text, None, (), 1, 0.1, text)
    runtime.test_state = "result"
    controller.poll()


def test_misses_pause_and_fresh_rounds_do_not_count_saved_corrections_as_raw_success(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("dosbox_voice.calibration", fromlist=["GAME_PROMPTS"]).GAME_PROMPTS, "Test", ("look north", "open the hatch"))
    runtime, now = Runtime(), [0.0]
    store = FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store, clock=lambda: now[0])
    controller.start("Test", "Raw recognition")
    now[0] = 3
    controller.poll()
    assert runtime.calls[-1] == "record"
    complete_capture(controller, runtime, "look not", "look north")
    assert controller.state == "review"
    assert (controller.raw_correct, controller.assisted_correct) == (0, 1)
    controller.accept("look north")
    assert controller.state == "countdown"
    assert controller.raw_correct == 0
    complete_capture(controller, runtime, "open the hatch")
    assert controller.round == 2 and controller.active
    assert controller.attempts == 0
    assert controller.history[0]["raw_correct"] == 1
    assert controller.history[0]["assisted_correct"] == 2
    assert "refresh" in runtime.calls
    while controller.active:
        complete_capture(controller, runtime, controller.prompt)
    assert controller.state == "done" and not controller.active
    assert not runtime.automatic_recording.is_set()
    assert "fresh round only" in controller.message


def test_five_unsuccessful_rounds_stop_instead_of_recording_forever(tmp_path, monkeypatch):
    from dosbox_voice.calibration import GAME_PROMPTS

    runtime = Runtime()
    controller = CalibrationController(runtime, FailureRecordingStore(tmp_path / "recordings"))
    controller.start("Space Quest", "Raw recognition")
    while controller.active:
        complete_capture(controller, runtime, "look not")
        controller.accept(controller.prompt)
    assert controller.round == 5 and not controller.active
    assert "without reaching" in controller.message


def test_targeted_round_uses_unseen_weak_word_variations_and_coverage():
    from dosbox_voice.calibration import GAME_PROMPTS, adaptive_prompts

    source = GAME_PROMPTS["Space Quest"][5]
    seen = set(GAME_PROMPTS["Space Quest"])
    failures = [{"source": source, "focus": ["switch"]}]
    prompts = adaptive_prompts("Space Quest", failures, seen, 2)
    assert len(prompts) == 8
    assert all(item["text"] not in seen for item in prompts)
    assert sum(item["source"] == source and "switch" in item["text"] for item in prompts) == 4
    assert sum(item["reason"] == "Coverage check" and item["source"] != source for item in prompts) == 4
    seen.update(item["text"] for item in prompts)
    next_round = adaptive_prompts("Space Quest", failures, seen, 3)
    assert next_round and all(item["text"] not in seen for item in next_round)
    recent_source = GAME_PROMPTS["Space Quest"][1]
    recent = adaptive_prompts("Space Quest", [
        {"source": source, "focus": ["switch"], "round": 1},
        {"source": recent_source, "focus": ["access card"], "round": 2},
    ], seen, 3)
    assert all(item["source"] == recent_source for item in recent if item["reason"] == "Previous miss")


def test_partial_round_resumes_exact_queue_scores_and_isolates_profiles(tmp_path):
    store, runtime = FailureRecordingStore(tmp_path / "recordings"), Runtime()
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, runtime, controller.prompt)
    expected = controller.prompt
    controller.cancel()
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert (restored.round, restored.index, restored.attempts, restored.raw_correct) == (1, 1, 1, 1)
    assert restored.prompt == expected
    assert restored.state == "countdown"
    restored.cancel()
    runtime.config = replace(runtime.config, transcription=TranscriptionConfig(model="base.en"))
    isolated = CalibrationController(runtime, store)
    assert isolated.saved_session("Space Quest", "Raw recognition") is None


def test_compound_match_advances_without_creating_a_weak_family(tmp_path):
    controller = CalibrationController(Runtime(), FailureRecordingStore(tmp_path / "recordings"))
    controller.start("King's Quest", "Raw recognition")
    controller.index = 1
    complete_capture(controller, controller.runtime, "give the silver coin to the bridgekeeper")
    assert controller.state == "countdown" and controller.index == 2
    assert (controller.raw_correct, controller.assisted_correct) == (1, 1)
    assert controller.failures == []
    controller.cancel()


@pytest.mark.parametrize(("assisted", "old_correct"), [
    ("give the silver coin to the bridge keeper", 1),
    ("give the silver coin to the bridgekeeper", 0),
])
def test_legacy_pending_compound_miss_resumes_as_match_without_double_counting(tmp_path, monkeypatch, assisted, old_correct):
    from dosbox_voice.benchmark import words
    from dosbox_voice import calibration

    store, runtime = FailureRecordingStore(tmp_path / "recordings"), Runtime()
    controller = CalibrationController(runtime, store)
    controller.start("King's Quest", "Raw recognition")
    controller.index = 1
    with monkeypatch.context() as patch:
        patch.setattr(calibration, "command_words", words)
        complete_capture(controller, runtime, "give the silver coin to the bridgekeeper",
                         assisted)
        assert controller.state == "review" and controller.assisted_correct == old_correct
        controller.cancel()
    restored = CalibrationController(runtime, store)
    restored.start("King's Quest", "Raw recognition")
    assert restored.state == "countdown" and restored.index == 2
    assert (restored.attempts, restored.raw_correct, restored.assisted_correct) == (1, 1, 1)
    assert restored.pending_key is None and restored.failures == []
    restored.cancel()


def test_resume_pending_review_does_not_learn_unconfirmed_audio(tmp_path):
    store, runtime = FailureRecordingStore(tmp_path / "recordings"), Runtime()
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    prompt = controller.prompt
    complete_capture(controller, runtime, "look behind damage panel")
    pending = controller.pending_key
    assert store.keys() == []
    controller.cancel()
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.state == "review" and restored.prompt == prompt
    assert (restored.attempts, restored.raw_correct) == (1, 0)
    with pytest.raises(PreviewError, match="Enter what"):
        restored.accept(" ")
    assert restored.active and restored.state == "review"
    restored.accept(prompt)
    assert len(store.keys()) == 1 and restored.raw_correct == 0
    assert restored.failures[0]["source"] == prompt
    assert not (restored.pending_store.root / f"{pending}.wav").exists()
    restored.cancel()
    saved = restored.saved_session("Space Quest", "Raw recognition")
    assert saved["pending_key"] is None and saved["index"] == 1


def test_different_confirmed_reference_is_not_a_model_weakness(tmp_path):
    controller = CalibrationController(Runtime(), FailureRecordingStore(tmp_path / "recordings"))
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, controller.runtime, "look around")
    controller.accept("look around")
    assert controller.failures == [] and controller.raw_correct == 0
    controller.cancel()


def test_invalid_session_and_checkpoint_failure_are_visible_and_release_capture(tmp_path, monkeypatch):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    controller.cancel()
    data = controller.saved_session("Space Quest", "Raw recognition")
    data["raw_correct"] = 999
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", data)
    with pytest.raises(FailureRecordingError, match="score totals"):
        controller.start("Space Quest", "Raw recognition")
    assert not controller.active and not runtime.automatic_recording.is_set()

    monkeypatch.setattr(store, "save_calibration_session",
                        lambda *args: (_ for _ in ()).throw(FailureRecordingError("disk full")))
    with pytest.raises(FailureRecordingError):
        controller.start("King's Quest", "Raw recognition")
    assert not controller.active and controller._executor is None
    assert not runtime.automatic_recording.is_set()


def test_failed_correction_checkpoint_preserves_resumable_pending_audio(tmp_path, monkeypatch):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, runtime, "look around")
    pending, prompt = controller.pending_key, controller.prompt
    monkeypatch.setattr(store, "save_calibration_session",
                        lambda *args: (_ for _ in ()).throw(FailureRecordingError("disk full")))
    with pytest.raises(FailureRecordingError, match="disk full"):
        controller.accept(prompt)
    assert not controller.active and not runtime.automatic_recording.is_set()
    assert controller.state == "error"
    assert controller.pending_store.load(pending).transcript == "look around"
    assert controller.saved_session("Space Quest", "Raw recognition")["phase"] == "review"


def test_automatic_wizard_runs_through_real_runtime_queue_without_microphone_or_typing(tmp_path, monkeypatch):
    import time
    from dosbox_voice.app import VoiceApp
    from dosbox_voice.calibration import GAME_PROMPTS
    from dosbox_voice.configuration import InjectionConfig
    from dosbox_voice.tray import RuntimeController

    monkeypatch.setitem(GAME_PROMPTS, "Test", ("look north", "open the hatch"))
    transcripts = ["look not"]
    audio = example().clip

    class Recorder:
        recording = False

        def start(self):
            self.recording = True

        def stop(self):
            self.recording = False
            return audio

        def snapshot(self):
            return audio.samples.copy() if self.recording else np.zeros(0, dtype=np.float32)

        def cancel(self):
            self.recording = False

    class Decoder:
        def load(self):
            pass

        def warm(self):
            pass

        def transcribe(self, samples):
            return transcripts.pop(0) if transcripts else controller.prompt

        def close(self):
            pass

    class Hotkey:
        def install(self):
            pass

        def set_enabled(self, value):
            pass

        def get(self, timeout):
            time.sleep(0.005)
            return None

        def close(self):
            pass

    runtime = RuntimeController(
        AppConfig(injection=InjectionConfig(dry_run=True)),
        app_factory=lambda config, **kwargs: VoiceApp(
            config, recorder=Recorder(), transcriber=Decoder(), hotkey=Hotkey(), **kwargs,
        ),
    )
    clock = [0.0]
    controller = CalibrationController(
        runtime, FailureRecordingStore(tmp_path / "recordings"), clock=lambda: clock[0],
        endpoint=lambda samples: (bool(len(samples)), len(samples) >= 16000),
    )
    try:
        runtime.restart(runtime.config)
        for _ in range(100):
            runtime.poll()
            if runtime.status == "Ready":
                break
            time.sleep(0.005)
        runtime.set_test_mode(True)
        controller.start("Test", "Raw recognition")
        for _ in range(500):
            clock[0] += 0.5
            runtime.poll()
            controller.poll()
            if controller.state == "review":
                controller.accept(controller.prompt)
            if not controller.active:
                break
            time.sleep(0.005)
        assert controller.state == "done", controller.message
        assert controller.round == 2
        assert runtime.recording_revision == 2 + len(controller.prompts)
        assert len(controller.store.keys()) == runtime.recording_revision
        assert controller.history[0]["raw_correct"] == 1
        assert controller.history[1]["raw_correct"] == len(controller.prompts)
    finally:
        controller.cancel()
        runtime.quit()
        if runtime.worker is not None:
            runtime.worker.join(timeout=5)
