from concurrent.futures import CancelledError, Future
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import count
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from dosbox_voice.audio import AudioClip
from dosbox_voice.configuration import TranscriptionConfig
from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingError, FailureRecordingStore
from dosbox_voice.recording_audit import (
    ENDING_CONTRASTS, CorrectionTrainingMonitor, audit_recordings, validate_audit,
)
from dosbox_voice.tempo_diagnostics import TempoLabel, audio_timing, prompt_label, tempo_prompts


PROFILE = TranscriptionConfig(model="rumble", compute_type="float32")


@pytest.fixture(autouse=True)
def recording_clock(monkeypatch):
    # Recent-clip assertions require chronological saves, even on coarse clocks.
    ticks = count()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda tz: (start + timedelta(seconds=next(ticks))).astimezone(tz)
    monkeypatch.setattr("dosbox_voice.failure_recordings.datetime", clock)


def save_clip(store, reference, transcript=None, *, profile=PROFILE, error="", tempo=None, span=4000):
    samples = np.zeros(span + 4000, dtype=np.float32)
    samples[2000:2000 + span] = np.sin(np.arange(span, dtype=np.float32) * (0.04 + len(store.keys()) * 0.001)) * 0.2
    return store.save(FailureRecording(AudioClip(samples, 16000, len(samples) / 16000),
                                      transcript if transcript is not None else reference, profile, error, tempo=tempo), reference)


def test_flagged_clips_persist_without_assumed_labels_and_require_review(tmp_path):
    store = FailureRecordingStore(tmp_path)
    samples = np.zeros(8000, dtype=np.float32)
    samples[2000:6000] = np.sin(np.arange(4000) * 0.07) * 0.2
    key = store.save(FailureRecording(AudioClip(samples, 16000, 0.5), "open the damage gate", PROFILE),
                     "", needs_review=True)
    original = (tmp_path / f"{key}.wav").read_bytes()
    recording = store.load(key)
    assert recording.needs_review and recording.reference == ""
    report = audit(store)
    assert report.stats["unreviewed"] == 1 and report.stats["usable"] == 0
    assert report.recommendation == "capture" and not report.prompts and not report.evidence
    assert "excluded from accuracy and training" in report.text
    assert store.save(recording, "open the damaged gate") == key
    assert (tmp_path / f"{key}.wav").read_bytes() == original
    assert not store.load(key).needs_review
    report = audit(store)
    assert report.stats["unreviewed"] == 0 and report.stats["usable"] == 1
    assert report.evidence[0]["reference"] == "open the damaged gate"


def test_explicit_tempo_check_is_new_counterbalanced_and_read_only(tmp_path):
    store = FailureRecordingStore(tmp_path)
    save_clip(store, "inspect the silver compass")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    report = audit(store, tempo=True)
    assert report.recommendation == "diagnostic" and report.diagnostic_kind == "tempo"
    assert len(report.prompts) == 9 and len({item["text"] for item in report.prompts}) == 3
    assert all("silver compass" not in item["focus"] for item in report.prompts)
    assert [item["tempo_condition"] for item in report.prompts] == [
        "natural", "faster", "varied", "faster", "varied", "natural", "varied", "natural", "faster",
    ]
    assert len({prompt_label(item).run for item in report.prompts}) == 1
    assert len({item["source"] for item in report.prompts}) == 3
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("mistakes", [False, True])
def test_tempo_comparison_uses_paired_phrases_and_not_spelling_artifacts(tmp_path, mistakes):
    store = FailureRecordingStore(tmp_path)
    prompts = tempo_prompts(set(), set())
    for prompt in prompts:
        text = prompt["text"]
        transcript = text.replace("silver", "simple").replace("woven", "broken").replace("copper", "copy") if mistakes and prompt["tempo_condition"] != "natural" else text
        if not mistakes and prompt["tempo_condition"] == "faster":
            transcript = transcript.replace("copper", "coper")
        save_clip(store, text, transcript, tempo=prompt_label(prompt),
                  span=8000 if prompt["tempo_condition"] == "natural" else 4000)
    report = audit(store)
    assert report.tempo_summary["complete"] == 3
    assert report.tempo_summary["supported"] is mistakes
    assert report.tempo_summary["conditions"]["natural"]["matched"] == 3
    assert report.tempo_summary["conditions"]["faster"]["matched"] == (0 if mistakes else 3)
    assert "not measured word timings" in report.text
    assert not report.prompts or all("tempo_condition" not in item for item in report.prompts)
    if not mistakes:
        assert report.recommendation == "vocabulary"


def test_tempo_labels_survive_reloads_and_deviations_do_not_become_pace_evidence(tmp_path):
    store = FailureRecordingStore(tmp_path)
    prompt = tempo_prompts(set(), set())[0]
    label = prompt_label(prompt)
    key = save_clip(store, prompt["text"], tempo=label)
    assert store.load(key).tempo == label
    save_clip(store, "words actually spoken", tempo=label)
    report = audit(store)
    assert report.stats["deviations"] == 1 and report.tempo_summary["complete"] == 0
    with pytest.raises(FailureRecordingError, match="relabel"):
        store.save(replace(store.load(key), tempo=replace(label, condition="faster")), prompt["text"])


def test_tempo_cutoff_indicators_take_priority_over_tuning(tmp_path):
    store = FailureRecordingStore(tmp_path)
    for index, prompt in enumerate(tempo_prompts(set(), set())):
        label = prompt_label(prompt)
        if index == 1:
            samples = np.sin(np.arange(8000, dtype=np.float32) * 0.08) * 0.2
            store.save(FailureRecording(AudioClip(samples, 16000, 0.5), "carry the silver",
                                        PROFILE, tempo=label), prompt["text"])
        else:
            save_clip(store, prompt["text"], tempo=label)
    report = audit(store)
    assert report.tempo_summary["capture"] and report.recommendation == "capture"
    assert "Capture-review clips" in report.text and not report.prompts


def test_energy_timing_distinguishes_internal_pauses_from_padding():
    audio = np.zeros(24000, dtype=np.float32)
    audio[1600:6400] = audio[12800:20800] = 0.2
    timing = audio_timing(AudioClip(audio, 16000, 1.5))
    assert timing["pauses"] == 1
    assert timing["longest_pause"] == pytest.approx(0.4, abs=0.02)
    assert timing["leading_silence"] == pytest.approx(0.1, abs=0.02)
    assert timing["trailing_silence"] == pytest.approx(0.2, abs=0.02)
    assert timing["end_sound"] is False
    with pytest.raises(ValueError):
        audio_timing(AudioClip(np.array([float("nan")]), 16000, 1))


def test_tempo_inventory_does_not_recycle_used_words():
    from dosbox_voice.tempo_diagnostics import TARGETS
    used = {word for focus, _ in TARGETS for word in focus.split()}
    assert tempo_prompts(used, set()) == []


def ending_corpus(store):
    for _ in range(3):
        save_clip(store, "look behind the damaged control panel", "look behind the damage control panel")
    for _ in range(8):
        save_clip(store, "look behind the damaged control panel")


def audit(store, **kwargs):
    return audit_recordings(store, PROFILE, seen=set(), lineage=[], stop=Event(), **kwargs)


def test_confirmed_corrections_offer_real_training_without_changing_recordings(tmp_path):
    store = FailureRecordingStore(tmp_path)
    for index in range(28):
        save_clip(store, f"inspect object {index}")
    save_clip(store, "follow the changed route", "follow the change route")
    save_clip(store, "describe the arranged lanterns", "describe the arrange lanterns")
    original = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monitor = CorrectionTrainingMonitor(store)
    try:
        monitor.request(PROFILE)
        assert monitor.poll(PROFILE) is None
        monitor._future.result(timeout=5)
        report = monitor.poll(PROFILE)
        assert report.recommendation == "tuning"
        assert report.stats["training"] >= 20 and report.stats["development"] >= 8
        assert len(report.evidence) == 30
        monitor.request(PROFILE)
        assert monitor.poll(PROFILE) is None and monitor._future is None
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original
    finally:
        monitor.close()


@pytest.mark.parametrize("change", ["new-correction", "profile", "recordings"])
def test_correction_readiness_does_not_offer_stale_results(tmp_path, monkeypatch, change):
    store = FailureRecordingStore(tmp_path)
    report = replace(audit(store), recommendation="tuning")
    future = Future()
    executor = Mock()
    executor.submit.return_value = future
    monkeypatch.setattr("dosbox_voice.recording_audit.ThreadPoolExecutor", Mock(return_value=executor))
    monitor = CorrectionTrainingMonitor(store)
    try:
        monitor.request(PROFILE)
        monitor.poll(PROFILE)
        current = PROFILE
        if change == "new-correction":
            monitor.request(PROFILE)
            assert executor.submit.call_args.kwargs["stop"].is_set()
        elif change == "profile":
            current = replace(PROFILE, context="new game vocabulary")
        else:
            save_clip(store, "open the gate")
        future.set_result(report)
        assert monitor.poll(current) is None
        assert not monitor._offered
    finally:
        monitor.close()
    executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)


def test_correction_readiness_preserves_audit_gates_and_surfaces_failures(tmp_path):
    store = FailureRecordingStore(tmp_path)
    save_clip(store, "open the gate", "open a gate")
    monitor = CorrectionTrainingMonitor(store)
    try:
        monitor.request(TranscriptionConfig())
        assert monitor.poll(TranscriptionConfig()) is None and monitor._future is None
        monitor.request(PROFILE)
        monitor.poll(PROFILE)
        monitor._future.result(timeout=5)
        assert monitor.poll(PROFILE) is None and not monitor._offered
        failed = Future()
        failed.set_exception(FailureRecordingError("saved audio unavailable"))
        monitor._future = failed
        with pytest.raises(FailureRecordingError, match="saved audio unavailable"):
            monitor.poll(PROFILE)
    finally:
        monitor.close()


def test_automatic_monitor_reaudits_new_corrections_and_checks_saved_evaluation_readiness(tmp_path):
    store = FailureRecordingStore(tmp_path)
    for index in range(36):
        save_clip(store, f"inspect object {index}")
    save_clip(store, "follow the changed route", "follow the change route")
    save_clip(store, "describe the arranged lanterns", "describe the arrange lanterns")
    monitor = CorrectionTrainingMonitor(store, repeat=True)
    try:
        for expected in (38, 39):
            monitor.request(PROFILE)
            monitor.poll(PROFILE)
            monitor._future.result(timeout=5)
            report = monitor.poll(PROFILE)
            assert report is not None and len(report.evidence) == expected
            assert report.stats["training"] >= 20 and report.stats["development"] >= 8
            save_clip(store, f"additional correction {expected}")
    finally:
        monitor.close()


def test_audit_is_read_only_separates_artifacts_and_tests_transfer_not_recycled_context(tmp_path):
    store = FailureRecordingStore(tmp_path)
    ending_corpus(store)
    save_clip(store, "give the coin to the bridge keeper", "give the coin to the bridgekeeper")
    save_clip(store, "ask Larry Laffer about tickets", "ask Larry Lafer about tickets",
              profile=replace(PROFILE, use_corrections=True))
    original = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    report = audit(store)
    assert report.stats["usable"] == 13 and report.stats["other_profiles"] == 0
    assert report.stats["spacing"] == report.stats["spelling"] == 1
    assert "3/11 clips; 1 source context; 0/8 recent" in report.text
    assert report.recommendation == "diagnostic"
    assert [item["focus"] for item in report.prompts] == ["change", "changed", "arrange", "arranged", "polish", "polished"]
    assert len({item["text"] for item in report.prompts}) == 6
    assert report.prompts[0]["source"] == report.prompts[1]["source"]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original


def test_successful_new_contrasts_end_collection_instead_of_extending_it_forever(tmp_path):
    store = FailureRecordingStore(tmp_path)
    ending_corpus(store)
    for _, _, first, second in ENDING_CONTRASTS[:3]:
        save_clip(store, first)
        save_clip(store, second)
    report = audit(store)
    assert report.recommendation == "none" and report.prompts == []
    assert "No further calibration" in report.text


def test_spelling_only_and_clean_data_do_not_recommend_more_rounds(tmp_path):
    store = FailureRecordingStore(tmp_path)
    save_clip(store, "ask Larry Laffer", "ask Larry Lafer")
    report = audit(store)
    assert report.recommendation == "vocabulary" and not report.prompts
    store.save(store.load(store.keys()[0]), "ask Larry Lafer")
    report = audit(store)
    assert report.recommendation == "none" and not report.prompts


def test_bad_audio_other_profiles_and_prompt_deviations_are_visible_and_excluded(tmp_path):
    store = FailureRecordingStore(tmp_path)
    bad = save_clip(store, "look north")
    (store.root / f"{bad}.wav").write_bytes(b"corrupt")
    save_clip(store, "look north", profile=replace(PROFILE, context="different hints"))
    deviation = save_clip(store, "look east", "look north")
    save_clip(store, "look north", error="recognizer failed")
    report = audit_recordings(
        store, PROFILE, seen=set(), lineage=[{"key": deviation, "source": "look north", "eligible": False}], stop=Event(),
    )
    assert report.stats["invalid"] == report.stats["other_profiles"] == report.stats["deviations"] == report.stats["runtime_errors"] == 1
    assert report.stats["usable"] == 0 and report.prompts == []
    assert report.recommendation == "capture" and "corrupt" in report.text


def test_multiple_current_word_errors_and_sufficient_independent_data_can_recommend_optional_tuning(tmp_path):
    store = FailureRecordingStore(tmp_path)
    for index in range(28):
        save_clip(store, f"inspect object {index}")
    save_clip(store, "follow the changed route", "follow the change route")
    save_clip(store, "describe the arranged lanterns", "describe the arrange lanterns")
    report = audit(store)
    assert report.recommendation == "tuning" and report.prompts == []
    assert report.stats["training"] >= 20 and report.stats["development"] >= 8
    assert "improvement is not guaranteed" in report.text
    from dosbox_voice.calibration import CalibrationController
    from dosbox_voice.configuration import AppConfig
    from dosbox_voice.tray import RuntimeController

    controller = CalibrationController(RuntimeController(AppConfig(transcription=PROFILE)), store)
    controller.prepare_recommended_training(report, "All three games")
    assert controller.round == 0 and controller.history == []
    assert len(controller.evidence) == 30
    assert not (tmp_path.parent / "calibration-progress").exists()


def test_cancellation_and_stale_audits_cannot_be_used_for_recording_or_training(tmp_path):
    store = FailureRecordingStore(tmp_path)
    ending_corpus(store)
    report = audit(store)
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        audit_recordings(store, PROFILE, seen=set(), lineage=[], stop=stop)
    save_clip(store, "inspect the cabinet")
    with pytest.raises(FailureRecordingError, match="changed"):
        validate_audit(store, report, PROFILE)


def test_duplicate_audio_does_not_create_a_recurring_pattern_and_conflicting_labels_block_conclusions(tmp_path):
    store = FailureRecordingStore(tmp_path)
    key = save_clip(store, "look behind the damaged control panel", "look behind the damage control panel")
    recording = replace(store.load(key), key=None)
    store.save(recording, recording.reference)
    report = audit(store)
    assert report.stats["usable"] == 1 and report.stats["duplicates"] == 1
    assert report.recommendation == "none" and not report.prompts
    store.save(recording, "inspect the control panel")
    report = audit(store)
    assert report.stats["usable"] == 0 and report.recommendation == "capture"
    assert "conflicting reference" in report.text


def test_repeating_a_word_twice_in_one_clip_does_not_establish_a_recurring_weakness(tmp_path):
    store = FailureRecordingStore(tmp_path)
    save_clip(store, "damaged panel and damaged gate", "damage panel and damage gate")
    report = audit(store)
    assert report.recommendation == "none" and not report.prompts
    assert "damaged -> damage: 1/1 clips" in report.text
