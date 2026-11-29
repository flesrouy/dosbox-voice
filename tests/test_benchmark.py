import json
import threading
from dataclasses import dataclass

import numpy as np
import pytest

from dosbox_voice.benchmark import (
    PROMPTS, BenchmarkCancelled, BenchmarkError, Corpus, evaluate, export_report,
    read_audio, score, summarize,
)


def test_alignment_counts_word_errors_and_normalizes_numbers() -> None:
    measured = score("Take three silver coins.", "take 3 gold coins now")
    assert (measured.substitutions, measured.deletions, measured.insertions) == (1, 0, 1)
    assert measured.wer == 0.5
    assert measured.errors == ("silver -> gold", "extra: now")
    assert score("LOOK NORTH!", "look north").wer == 0
    empty = score("open the chest", "")
    assert empty.deletions == 3 and empty.wer == 1
    assert score("take brass key", "take key").errors == ("missing: brass",)
    with pytest.raises(BenchmarkError, match="Reference"):
        score("", "hello")


def test_aggregate_weights_words_not_prompt_percentages() -> None:
    rows = []
    for reference, transcript, command, seconds in (
        ("look", "", True, [1, 3, 1]),
        ("take the key from the wooden chest", "take the key from the wooden chest", False, [4, 5, 6]),
    ):
        from dataclasses import asdict
        measured = score(reference, transcript)
        rows.append({"score": asdict(measured), "command": command, "exact": measured.wer == 0,
                     "seconds": seconds})
    summary = summarize(rows)
    assert summary["wer"] == 1 / 8
    assert summary["command_accuracy"] == 0
    assert summary["commands_within_two_seconds"] == 2 / 3
    assert summary["p95_seconds"] == 6


def test_recording_roundtrip_rerecord_identity_and_safe_deletion(tmp_path) -> None:
    corpus = Corpus.create(tmp_path, 2)
    corpus.accept(PROMPTS[0], np.full(3200, 0.2, dtype=np.float32), "look north")
    loaded = Corpus.load(corpus.directory)
    assert loaded.identity == corpus.identity
    assert len(read_audio(corpus.directory / "prompt-01.wav")) == 3200
    before = corpus.identity
    corpus.accept(PROMPTS[0], np.full(3200, 0.3, dtype=np.float32), "look south")
    assert corpus.identity != before
    unexpected = corpus.directory / "unrelated.txt"
    unexpected.write_text("keep", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="unexpected"):
        corpus.delete(tmp_path)
    assert (corpus.directory / "prompt-01.wav").exists()
    unexpected.unlink()
    corpus.delete(tmp_path)
    assert not corpus.directory.exists()


def test_silent_invalid_and_changed_audio_are_rejected(tmp_path) -> None:
    corpus = Corpus.create(tmp_path, None)
    for samples in (np.zeros(3200), np.array([float("nan")]), np.ones((2, 2))):
        with pytest.raises(BenchmarkError):
            corpus.accept(PROMPTS[0], samples, "look north")
    corpus.accept(PROMPTS[0], np.full(3200, 0.2), "look north")
    (corpus.directory / "prompt-01.wav").write_bytes(b"broken")
    with pytest.raises(BenchmarkError, match="corrupt"):
        Corpus.load(corpus.directory)


def test_manifest_cannot_escape_corpus(tmp_path) -> None:
    corpus = Corpus.create(tmp_path, None)
    corpus.manifest["recordings"]["prompt-01"] = {
        "file": "..\\outside.wav", "reference": "look", "sha256": "x",
    }
    corpus.save()
    with pytest.raises(BenchmarkError, match="Invalid recording"):
        Corpus.load(corpus.directory)


def test_manifest_cannot_falsify_recording_duration(tmp_path) -> None:
    corpus = Corpus.create(tmp_path, None)
    corpus.accept(PROMPTS[0], np.full(3200, 0.2), "look north")
    corpus.manifest["recordings"][PROMPTS[0].key]["duration_seconds"] = 10
    corpus.save()
    with pytest.raises(BenchmarkError, match="duration"):
        Corpus.load(corpus.directory)


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    model: str = "test"
    precision: str = "float32"
    beam: int | None = None


@pytest.fixture
def complete_corpus(tmp_path):
    corpus = Corpus.create(tmp_path, None)
    for index, prompt in enumerate(PROMPTS, 1):
        corpus.accept(prompt, np.full(3200, index / 100, dtype=np.float32), prompt.text)
    return corpus


def test_models_receive_identical_audio_with_mutation_isolated_and_export(complete_corpus, tmp_path) -> None:
    inputs = {}
    closed = []

    class Adapter:
        runtime_info = {"test_version": "1"}

        def __init__(self, key):
            self.key = key
            inputs[key] = []

        def load(self):
            pass

        def transcribe(self, samples):
            inputs[self.key].append(samples.copy())
            index = round(float(samples.mean()) * 100) - 1
            samples[:] = 0
            return PROMPTS[index].text

        def close(self):
            closed.append(self.key)

    report = evaluate(complete_corpus, [Profile("one", "One"), Profile("two", "Two")], Adapter)
    assert closed == ["one", "two"]
    for one, two in zip(inputs["one"], inputs["two"]):
        np.testing.assert_array_equal(one, two)
    assert all(model["summary"]["wer"] == 0 for model in report["models"])
    assert len(report["models"][0]["rows"][0]["seconds"]) == 3
    for suffix in ("json", "csv"):
        path = tmp_path / f"report.{suffix}"
        export_report(path, report)
        assert "corpus_identity" in path.read_text(encoding="utf-8")
    loaded = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert loaded["models"][0]["runtime"]["test_version"] == "1"


def test_failed_model_is_not_scored_as_empty_speech(complete_corpus) -> None:
    closed = []

    class Adapter:
        def load(self):
            raise BenchmarkError("model missing")

        def close(self):
            closed.append(True)

    report = evaluate(complete_corpus, [Profile("missing", "Missing")], lambda key: Adapter())
    result = report["models"][0]
    assert result["error"] == "model missing"
    assert result["rows"] == [] and "summary" not in result
    assert closed == [True]


def test_cancellation_during_inference_discards_results_and_closes(complete_corpus) -> None:
    cancelled = threading.Event()
    closed = []

    class Adapter:
        def load(self):
            pass

        def transcribe(self, samples):
            cancelled.set()
            return "look north"

        def close(self):
            closed.append(True)

    with pytest.raises(BenchmarkCancelled):
        evaluate(complete_corpus, [Profile("test", "Test")], lambda key: Adapter(),
                 cancelled=cancelled.is_set)
    assert closed == [True]


def test_quick_profiles_overlap_with_two_workers_one_pass_and_no_latency_ranking(complete_corpus, tmp_path):
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = 0
    maximum = 0
    inputs = {}

    class Adapter:
        def __init__(self, key):
            self.key = key
            inputs[key] = []

        def load(self):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            if self.key in ("one", "two"):
                barrier.wait(timeout=2)

        def transcribe(self, samples):
            inputs[self.key].append(samples.copy())
            index = round(float(samples.mean()) * 100) - 1
            samples[:] = 0
            return PROMPTS[index].text

        def close(self):
            nonlocal active
            with lock:
                active -= 1

    report = evaluate(
        complete_corpus, [Profile(key, key) for key in ("one", "two", "three")],
        Adapter, quick=True, workers=2, repeats=9,
    )
    assert maximum == 2 and active == 0
    assert report["repeats"] == 1 and report["timing_valid"] is False
    assert len(report["models"]) == 3
    for result in report["models"]:
        assert result["error"] is None and result["summary"]["wer"] == 0
        assert result["summary"]["median_seconds"] is None
        assert result["summary"]["p95_seconds"] is None
        assert result["summary"]["commands_within_two_seconds"] is None
        assert len(inputs[result["profile"]["key"]]) == len(PROMPTS)
    for first, second in zip(inputs["one"], inputs["two"]):
        np.testing.assert_array_equal(first, second)
    export_report(tmp_path / "quick.csv", report)
    assert "timing_valid" in (tmp_path / "quick.csv").read_text()
    assert "no latency ranking" in report["ranking"]


def test_parallel_cancellation_waits_for_native_work_and_never_starts_queued_model(complete_corpus):
    cancelled, blocked, release, first_closed = (threading.Event() for _ in range(4))
    barrier = threading.Barrier(2)
    created, closed, errors = [], [], []

    class Adapter:
        def __init__(self, key):
            self.key = key
            created.append(key)

        def load(self):
            barrier.wait(timeout=2)

        def transcribe(self, samples):
            if self.key == "two":
                blocked.set()
                assert release.wait(3)
            else:
                assert blocked.wait(2)
                cancelled.set()
            return "look north"

        def close(self):
            closed.append(self.key)
            if self.key == "one":
                first_closed.set()

    def run():
        try:
            evaluate(
                complete_corpus, [Profile(key, key) for key in ("one", "two", "queued")],
                Adapter, quick=True, workers=2, cancelled=cancelled.is_set,
            )
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert first_closed.wait(2)
        assert worker.is_alive()
        assert set(created) == {"one", "two"}
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    assert set(closed) == {"one", "two"}
    assert len(errors) == 1 and isinstance(errors[0], BenchmarkCancelled)


def test_parallel_replay_cannot_produce_full_latency_scores(complete_corpus):
    with pytest.raises(BenchmarkError, match="quick accuracy mode"):
        evaluate(complete_corpus, [Profile("one", "One")], lambda key: None, workers=2)
