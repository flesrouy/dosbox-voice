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
        self.quitting = False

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


def saved_ending_audit(store, profile):
    from dosbox_voice.recording_audit import audit_recordings

    for index in range(11):
        samples = np.zeros(8000, dtype=np.float32)
        samples[2000:6000] = np.sin(np.arange(4000, dtype=np.float32) * (0.04 + index * 0.001)) * 0.2
        text = "look behind the damaged control panel"
        store.save(FailureRecording(AudioClip(samples, 16000, 0.5),
                                    text.replace("damaged", "damage") if index < 3 else text, profile), text)
    return audit_recordings(store, profile, seen=set(), lineage=[], stop=Event())


def test_recommended_round_preserves_completed_scores_resumes_and_finishes_without_more_practice(tmp_path):
    runtime = Runtime()
    runtime.config = AppConfig(transcription=TranscriptionConfig(model="rumble", compute_type="float32"))
    store = FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("All three games", "Raw recognition", resume=False)
    controller.cancel()
    baseline = {"round": 1, "kind": "baseline", "attempts": 36, "raw_correct": 35}
    controller.history, controller.state, controller.completed = [baseline.copy()], "done", True
    controller.attempts, controller.raw_correct = 36, 35
    controller._checkpoint()
    report = saved_ending_audit(store, runtime.config.transcription)
    controller.start_recommended_round(report, "All three games")
    assert controller.round == 2 and controller.history == [baseline]
    assert controller.collection_kind == "diagnostic" and len(controller.prompts) == 6
    controller.cancel()
    resumed = CalibrationController(runtime, store)
    resumed.start("All three games", "Raw recognition")
    try:
        assert resumed.collection_kind == "diagnostic" and resumed.prompt == "change the route"
        for index in range(6):
            reference = resumed.prompt
            raw = reference.replace("changed", "change") if index == 1 else reference
            recording = example(raw, profile=runtime.config.transcription)
            recording = replace(recording, clip=replace(recording.clip, samples=recording.clip.samples * (1 + index * 0.01)))
            resumed.recording, resumed.raw_text = recording, raw
            key = store.save(recording, reference)
            resumed.attempts += 1
            resumed.raw_correct += raw == reference
            resumed._record_evidence(key, reference)
            resumed._advance()
        assert resumed.completed and resumed.state == "done" and not resumed.active
        assert len(resumed.prompts) == 6 and resumed.raw_correct == 5
        assert resumed.history[0] == baseline and resumed.history[-1]["kind"] == "diagnostic"
        assert resumed.saved_session("All three games", "Raw recognition")["collection_kind"] == "diagnostic"
        with pytest.raises(PreviewError, match="Analyze"):
            resumed.extend()
    finally:
        resumed.cancel()


def test_audit_recommendation_cannot_replace_an_attempted_round_or_pending_correction(tmp_path):
    runtime = Runtime()
    runtime.config = AppConfig(transcription=TranscriptionConfig(model="rumble", compute_type="float32"))
    store = FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("All three games", "Raw recognition", resume=False)
    controller.attempts = 1
    controller.cancel()
    report = saved_ending_audit(store, runtime.config.transcription)
    path = store._progress_path(runtime.config.transcription, "All three games", "Raw recognition")
    original = path.read_bytes()
    with pytest.raises(PreviewError, match="unfinished"):
        controller.start_recommended_round(report, "All three games")
    assert path.read_bytes() == original
    controller.pending_key = controller.pending_store.save(example(profile=runtime.config.transcription), controller.prompt)
    controller._checkpoint()
    original = path.read_bytes()
    with pytest.raises(PreviewError, match="pending correction"):
        controller.start_recommended_round(report, "All three games")
    assert path.read_bytes() == original and controller.pending_store.load(controller.pending_key)


def test_canceling_audit_releases_ownership_without_recording_or_checkpointing(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError

    entered, exited = Event(), Event()

    def blocked_audit(*args, stop, **kwargs):
        entered.set()
        try:
            assert stop.wait(3)
            raise CancelledError()
        finally:
            exited.set()

    monkeypatch.setattr("dosbox_voice.calibration.audit_recordings", blocked_audit)
    runtime = Runtime()
    runtime.status = "Model not loaded"
    store = FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.analyze_saved("All three games", "Raw recognition")
    assert entered.wait(2) and controller.auditing and runtime.automatic_recording.is_set()
    assert runtime.calls == [] and not store.root.exists()
    controller.cancel()
    assert exited.wait(2)
    assert not controller.auditing and not runtime.automatic_recording.is_set()
    assert controller.audit_report is None and not store.root.exists()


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
    assert controller.state == "between"
    controller.next_round()
    assert controller.attempts == 0
    assert controller.history[0]["raw_correct"] == 1
    assert controller.history[0]["assisted_correct"] == 2
    assert "refresh" in runtime.calls
    while controller.active:
        if controller.state == "between":
            controller.next_round()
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
    assert len(prompts) == 12
    assert all(item["text"] not in seen for item in prompts)
    assert sum(item["source"] == source and "switch" in item["text"] and item["reason"] == "Previous miss" for item in prompts) == 1
    new = [item for item in prompts if item["reason"].startswith(("New word", "New coverage"))]
    assert len(new) == 11
    prior_words = {word for text in seen for word in text.split()}
    assert all(item["focus"] not in prior_words and item["focus"] in item["text"] for item in new)
    assert not any(item["reason"] == "Coverage check" for item in prompts)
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
            if controller.state == "between":
                controller.next_round()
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


def test_analysis_retains_confirmed_confusions_exposures_and_resumes_new_queue(tmp_path, monkeypatch):
    from dosbox_voice.calibration import GAME_PROMPTS
    monkeypatch.setitem(GAME_PROMPTS, "Test", ("look north", "take the feather"))
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Test", "Raw recognition")
    complete_capture(controller, runtime, "look not")
    controller.accept("look north")
    complete_capture(controller, runtime, "take the feather")
    assert controller.state == "between"
    pattern = controller.analysis["patterns"][0]
    assert (pattern["expected"], pattern["heard"], pattern["count"], pattern["exposures"]) == ("north", "not", 1, 1)
    assert "th" in controller.analysis["families"]
    queue = controller.prompts.copy()
    controller.cancel()
    restored = CalibrationController(runtime, store)
    restored.start("Test", "Raw recognition")
    assert restored.state == "between" and restored.prompts == queue
    restored.next_round()
    assert restored.state == "countdown"
    restored.cancel()


def test_insertion_only_confusion_is_analyzed_and_new_words_never_repeat(tmp_path):
    from dosbox_voice.calibration import adaptive_prompts, command_words, GAME_PROMPTS
    controller = CalibrationController(Runtime(), FailureRecordingStore(tmp_path / "recordings"))
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, controller.runtime, controller.prompt + " please")
    controller.accept(controller.prompt)
    assert controller.evidence[0]["errors"] == [{"kind": "insert", "expected": "", "heard": "please"}]
    seen = set(GAME_PROMPTS["Space Quest"])
    for number in range(2, 6):
        prompts = adaptive_prompts("Space Quest", controller.failures, seen, number, controller.evidence)
        old_words = {word for text in seen for word in command_words(text)}
        new = [item for item in prompts if item["reason"].startswith(("New word", "New coverage"))]
        assert len(new) >= 10
        assert all(item["focus"] not in old_words for item in new)
        seen.update(item["text"] for item in prompts)
    controller.cancel()


def test_completed_collection_extends_one_round_without_rewriting_scores(tmp_path, monkeypatch):
    from dosbox_voice.calibration import GAME_PROMPTS
    monkeypatch.setitem(GAME_PROMPTS, "Test", ("look north",))
    controller = CalibrationController(Runtime(), FailureRecordingStore(tmp_path / "recordings"))
    controller.start("Test", "Raw recognition")
    complete_capture(controller, controller.runtime, controller.prompt)
    report = controller.history.copy()
    assert controller.completed and not controller.active
    controller.extend()
    assert controller.round == 2 and controller.state == "between"
    assert controller.history == report
    with pytest.raises(PreviewError, match="Finish"):
        controller.extend()
    controller.cancel()


def test_schema_two_identity_and_pending_queue_are_migrated(tmp_path):
    import hashlib
    import json
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    controller.cancel()
    saved = controller.saved_session("Space Quest", "Raw recognition")
    saved["schema"] = 2
    saved["profile"].pop("rumble_adapter")
    for key in ("evidence", "round_limit"):
        saved.pop(key)
    path = store._progress_path(runtime.config.transcription, "Space Quest", "Raw recognition")
    path.unlink()
    identity = json.dumps([saved["profile"], "Space Quest", "Raw recognition"], sort_keys=True)
    legacy = path.parent / f"session-{hashlib.sha256(identity.encode()).hexdigest()}.json"
    legacy.write_text(json.dumps(saved), encoding="utf-8")
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.prompts == saved["prompts"] and restored.evidence == []
    restored.cancel()
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == 3


def test_trained_versions_do_not_learn_original_model_corrections(tmp_path, monkeypatch):
    base = TranscriptionConfig(model="rumble", compute_type="float32")
    store = FailureRecordingStore(tmp_path / "recordings")
    store.save(example("look not", profile=base), "look north")
    monkeypatch.setattr("dosbox_voice.failure_recordings.FailureRecordingStore", lambda: store)
    decoder = SimpleNamespace(transcribe=lambda _: "look not")
    wrapper = CalibratedTranscriber(decoder, replace(base, use_corrections=True, rumble_adapter="a" * 32))
    wrapper.reload_corrections()
    assert wrapper.transcribe([]) == "look not"
    original = CalibratedTranscriber(decoder, replace(base, use_corrections=True))
    original.reload_corrections()
    assert original.transcribe([]) == "look north"


def legacy_session(runtime, store, *, index=0, pending=None):
    from dosbox_voice.calibration import GAME_PROMPTS

    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    controller.cancel()
    data = controller.saved_session("Space Quest", "Raw recognition")
    old_prompts = [
        {"text": f"before leaving, {source}", "source": source, "focus": "switch", "reason": "Previous miss"}
        for source in GAME_PROMPTS["Space Quest"]
    ]
    data.update({
        "schema": 2, "round": 2, "index": index, "prompts": old_prompts,
        "history": [{"round": 1, "attempts": 15, "raw_correct": 9, "assisted_correct": 10}],
        "failures": [{"source": GAME_PROMPTS["Space Quest"][5], "focus": ["switch"], "round": 1}],
        "seen": list(GAME_PROMPTS["Space Quest"]) + [item["text"] for item in old_prompts[:index]],
        "attempts": index, "raw_correct": max(0, index - 1), "assisted_correct": index,
    })
    if pending is not None:
        data.update(phase="review", pending_key=pending, attempts=index + 1, recognized="wrong words")
        data["seen"].append(old_prompts[index]["text"])
    data["profile"].pop("rumble_adapter")
    for key in ("evidence", "analysis", "queue_strategy", "analysis_pending", "round_limit"):
        data.pop(key)
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", data)
    return data


def test_legacy_resume_analyzes_verified_clips_and_refreshes_only_unattempted_prompts(tmp_path):
    from dosbox_voice.calibration import GAME_PROMPTS, command_words

    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    old = legacy_session(runtime, store, index=3)
    source = GAME_PROMPTS["Space Quest"][5]
    key = store.save(example(source.replace("switch", "witch")), source)
    store.save(example("other words"), "words not in this calibration")
    store.save(example(source, profile=TranscriptionConfig(model="base.en")), source)
    store.save(replace(example(source), error="runtime failed"), source)
    original_files = {file.name: file.read_bytes() for file in store.root.iterdir() if file.is_file()}

    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.state == "between" and restored.round == 2 and restored.index == 3
    assert (restored.attempts, restored.raw_correct, restored.assisted_correct) == (3, 2, 3)
    assert restored.history == old["history"]
    assert restored.prompts[:3] == old["prompts"][:3]
    assert restored.prompts[3:] != old["prompts"][3:]
    assert len(restored.prompts) == len(old["prompts"])
    assert len(restored.evidence) == 1 and restored.evidence[0]["key"] == key
    assert restored.evidence[0]["round"] == 0 and restored.evidence[0]["origin"] == "legacy"
    assert restored.analysis["patterns"][0]["heard"] == "witch"
    assert restored.analysis["patterns"][0]["recent"] == 0
    assert any("no reliable round tags" in warning for warning in restored.analysis["warnings"])
    prior_words = {word for text in old["seen"] for word in command_words(text)}
    new = [item for item in restored.prompts[3:] if item["reason"].startswith(("New word", "New coverage"))]
    assert len(new) == 9 and all(item["focus"] not in prior_words for item in new)
    assert original_files == {file.name: file.read_bytes() for file in store.root.iterdir() if file.is_file()}
    queue = restored.prompts.copy()
    restored.cancel()
    again = CalibrationController(runtime, store)
    again.start("Space Quest", "Raw recognition")
    assert again.prompts == queue and len(again.evidence) == 1
    again.next_round()
    assert again.state == "countdown" and again.index == 3
    again.cancel()


def test_legacy_pending_correction_is_preserved_before_showing_refreshed_analysis(tmp_path):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    original = legacy_session(runtime, store, index=2)
    old_prompt = original["prompts"][2]["text"]
    pending_store = FailureRecordingStore(store.root.parent / "calibration-pending")
    key = pending_store.save(example("wrong words"), old_prompt)
    old = legacy_session(runtime, store, index=2, pending=key)
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.state == "review" and restored.prompt == old_prompt
    assert restored.pending_key == key and restored.analysis_pending
    assert restored.prompts[:3] == old["prompts"][:3]
    refreshed = restored.prompts.copy()
    restored.cancel()
    again = CalibrationController(runtime, store)
    again.start("Space Quest", "Raw recognition")
    assert again.pending_key == key and again.prompts == refreshed
    again.accept(old_prompt)
    assert again.state == "between" and again.index == 3
    assert again.history == old["history"]
    assert (again.attempts, again.raw_correct, again.assisted_correct) == (3, 1, 2)
    assert not again.analysis_pending and again.pending_key is None
    again.cancel()


def test_legacy_baseline_resume_preserves_the_baseline_and_imports_only_seen_examples(tmp_path):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, runtime, controller.prompt)
    controller.cancel()
    saved = controller.saved_session("Space Quest", "Raw recognition")
    saved["schema"] = 2
    saved["profile"].pop("rumble_adapter")
    for key in ("evidence", "analysis", "queue_strategy", "analysis_pending", "round_limit"):
        saved.pop(key)
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", saved)
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.prompts == saved["prompts"] and restored.index == 1
    assert restored.state == "countdown" and restored.raw_correct == 1
    assert len(restored.evidence) == 1 and restored.evidence[0]["round"] == 0
    restored.cancel()


def test_modern_new_word_queue_without_version_marker_is_not_regenerated(tmp_path):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    complete_capture(controller, runtime, "wrong words")
    controller.accept(controller.prompt)
    while controller.round == 1:
        complete_capture(controller, runtime, controller.prompt)
    controller.cancel()
    saved = controller.saved_session("Space Quest", "Raw recognition")
    saved.pop("queue_strategy")
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", saved)
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.state == "between" and restored.prompts == saved["prompts"]
    assert len(restored.evidence) == len(saved["evidence"])
    assert restored.queue_strategy == "word-patterns-v2"
    restored.cancel()


def test_legacy_failed_prompt_is_kept_for_retake_while_future_prompts_change(tmp_path):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    saved = legacy_session(runtime, store, index=2)
    current = saved["prompts"][2]["text"]
    saved["seen"].append(current)
    saved["attempts"] += 1
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", saved)
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.prompt == current and restored.prompts[:3] == saved["prompts"][:3]
    assert restored.prompts[3:] != saved["prompts"][3:]
    assert (restored.attempts, restored.raw_correct, restored.assisted_correct) == (3, 1, 2)
    restored.next_round()
    assert restored.state == "countdown" and restored.prompt == current
    restored.cancel()


def test_legacy_import_failure_is_visible_and_does_not_overwrite_saved_progress(tmp_path, monkeypatch):
    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    legacy_session(runtime, store)
    store.save(example(), "look around")
    progress = store.root.parent / "calibration-progress"
    before = {file.name: file.read_bytes() for file in progress.iterdir()}

    def fail_load(key):
        raise FailureRecordingError("Recording integrity failure")

    monkeypatch.setattr(store, "load", fail_load)
    restored = CalibrationController(runtime, store)
    with pytest.raises(FailureRecordingError, match="integrity failure"):
        restored.start("Space Quest", "Raw recognition")
    assert restored.state == "error" and "integrity failure" in restored.message
    assert not restored.active and not runtime.automatic_recording.is_set()
    assert before == {file.name: file.read_bytes() for file in progress.iterdir()}


def test_one_spelling_miss_produces_eleven_unseen_words_and_varied_sentences():
    from dosbox_voice.calibration import GAME_PROMPTS, adaptive_prompts, command_words
    from dosbox_voice.calibration_analysis import alignment, analyze, describe

    reference = "ask Larry Laffer about the theater tickets"
    transcript = "Ask Larry Lafer about the theater tickets."
    evidence = [{"reference": reference, "transcript": transcript, "round": 1, "eligible": True,
                 "errors": alignment(reference, transcript, command_words)}]
    failures = [{"source": reference, "focus": ["laffer"], "round": 1}]
    seen = set(GAME_PROMPTS["All three games"])
    prompts = adaptive_prompts("All three games", failures, seen, 2, evidence)
    novel = [item for item in prompts if item["reason"].startswith(("New word", "New coverage"))]
    old_words = {word for text in seen for word in command_words(text)}
    assert len(prompts) == 12 and len(novel) == 11
    assert len({item["focus"] for item in novel}) == 11
    assert all(item["focus"] not in old_words for item in novel)
    assert len({item["text"].replace(item["focus"], "WORD") for item in novel}) == 11
    assert len({item["reason"] for item in novel}) >= 4
    assert prompts[-1]["source"] == reference
    analysis = analyze(evidence, failures, 1, command_words)
    assert analysis["patterns"][0]["count"] == 1
    explanation = describe(analysis, prompts)
    assert "laffer -> lafer" in explanation and "may not be an audible pronunciation error" in explanation
    assert "11 new words, 1 retest" in explanation
    assert "not changed your active weights" in explanation
    assert command_words(reference) != command_words(transcript)


def test_many_misses_never_pad_the_round_with_more_than_two_retests():
    from dosbox_voice.calibration import GAME_PROMPTS, adaptive_prompts

    failures = [{"source": text, "focus": [text.split()[-1]], "round": 1}
                for text in GAME_PROMPTS["Space Quest"]]
    prompts = adaptive_prompts("Space Quest", failures, set(GAME_PROMPTS["Space Quest"]), 2)
    assert len(prompts) == 12
    assert sum(item["reason"] == "Previous miss" for item in prompts) == 2
    assert sum(item["reason"].startswith(("New word", "New coverage")) for item in prompts) == 10


def test_previous_word_strategy_refreshes_unread_prompts_without_changing_completed_prefix(tmp_path):
    from dosbox_voice.calibration import GAME_PROMPTS, adaptive_prompts, command_words

    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    saved = legacy_session(runtime, store, index=3)
    first = adaptive_prompts("Space Quest", [], set(GAME_PROMPTS["Space Quest"]), 2)
    saved["prompts"][:6] = first[:6]
    saved["seen"] = list(GAME_PROMPTS["Space Quest"]) + [item["text"] for item in saved["prompts"][:3]]
    saved["schema"] = 3
    saved["profile"]["rumble_adapter"] = ""
    saved["queue_strategy"] = "word-patterns-v1"
    store.save_calibration_session(runtime.config.transcription, "Space Quest", "Raw recognition", saved)
    restored = CalibrationController(runtime, store)
    restored.start("Space Quest", "Raw recognition")
    assert restored.state == "between" and restored.index == 3
    assert restored.prompts[:3] == saved["prompts"][:3]
    assert restored.prompts[3:] != saved["prompts"][3:]
    assert restored.history == saved["history"] and restored.attempts == saved["attempts"]
    old_words = {word for text in saved["seen"] for word in command_words(text)}
    assert all(item["focus"] not in old_words for item in restored.prompts[3:])
    assert restored.queue_strategy == "word-patterns-v2"
    restored.cancel()


def test_exhausted_vocabulary_finishes_instead_of_queueing_a_recycled_only_round(tmp_path):
    from dosbox_voice.calibration_analysis import FAMILIES

    runtime, store = Runtime(), FailureRecordingStore(tmp_path / "recordings")
    controller = CalibrationController(runtime, store)
    controller.start("Space Quest", "Raw recognition")
    controller.seen.add(" ".join(word for _, vocabulary in FAMILIES.values() for word in vocabulary))
    complete_capture(controller, runtime, "wrong words")
    controller.accept(controller.prompt)
    while controller.active:
        complete_capture(controller, runtime, controller.prompt)
    assert controller.state == "done" and controller.completed and controller.round == 1
    assert "inventory exhausted" in controller.message
    assert controller.saved_session("Space Quest", "Raw recognition")["phase"] == "complete"
