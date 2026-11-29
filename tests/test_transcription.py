from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dosbox_voice.configuration import TranscriptionConfig
from dosbox_voice.transcription import (
    AlternativeModelManager,
    AlternativeTranscriber,
    TranscriptionError,
    WhisperModelManager,
    WhisperTranscriber,
    create_model_manager,
    create_transcriber,
    prepare_configured_model,
)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, samples: object, **options: object) -> tuple:
        self.calls.append(options)
        return iter((SimpleNamespace(text="  Hello   there. "),)), object()


def test_prepare_downloads_verifies_and_writes_marker(tmp_path: Path) -> None:
    calls: list[dict] = []
    model = FakeModel()

    def download_model(name: str, **kwargs: object) -> str:
        calls.append({"name": name, **kwargs})
        path = tmp_path / "snapshot"
        path.mkdir()
        return str(path)

    manager = WhisperModelManager(
        TranscriptionConfig(),
        cache_root=tmp_path / "cache",
        state_path=tmp_path / "state.json",
        download_model=download_model,
        model_factory=lambda *args, **kwargs: model,
    )

    prepared = manager.prepare(output=lambda _: None)

    assert prepared.downloaded_or_repaired is True
    assert calls[0]["local_files_only"] is False
    assert (tmp_path / "state.json").is_file()


def test_prepare_failure_never_writes_marker(tmp_path: Path) -> None:
    def fail_download(*args: object, **kwargs: object) -> str:
        raise RuntimeError("network unavailable")

    state_path = tmp_path / "state.json"
    manager = WhisperModelManager(
        TranscriptionConfig(),
        cache_root=tmp_path / "cache",
        state_path=state_path,
        download_model=fail_download,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )

    with pytest.raises(TranscriptionError, match="download or initialize"):
        manager.prepare(output=lambda _: None)

    assert not state_path.exists()


def test_runtime_is_cache_only_after_successful_prepare(tmp_path: Path) -> None:
    local_flags: list[bool] = []

    def download_model(name: str, **kwargs: object) -> str:
        local_flags.append(bool(kwargs["local_files_only"]))
        path = tmp_path / "snapshot"
        path.mkdir(exist_ok=True)
        return str(path)

    manager = WhisperModelManager(
        TranscriptionConfig(),
        cache_root=tmp_path / "cache",
        state_path=tmp_path / "state.json",
        download_model=download_model,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    manager.prepare(output=lambda _: None)

    manager.load_runtime()

    assert local_flags == [False, True]


def test_runtime_without_matching_marker_refuses_download(tmp_path: Path) -> None:
    download_called = False

    def download_model(*args: object, **kwargs: object) -> str:
        nonlocal download_called
        download_called = True
        return str(tmp_path)

    manager = WhisperModelManager(
        TranscriptionConfig(),
        cache_root=tmp_path / "cache",
        state_path=tmp_path / "missing-state.json",
        download_model=download_model,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )

    with pytest.raises(TranscriptionError, match="not prepared"):
        manager.load_runtime()

    assert download_called is False


@pytest.mark.parametrize(
    ("changes", "matches"),
    [
        ({}, True),
        ({"model": "small.en"}, False),
        ({"device": "cuda"}, False),
        ({"compute_type": "float32"}, False),
        ({"beam_size": 2}, True),
    ],
)
def test_preparation_check_reuses_profile_identity_without_loading(tmp_path, changes, matches):
    config = TranscriptionConfig()
    state_path = tmp_path / "state.json"
    manager = WhisperModelManager(
        config, state_path=state_path, cache_root=tmp_path / "cache",
        download_model=lambda *args, **kwargs: str(tmp_path),
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    manager.prepare(output=lambda _: None)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("Marker checks must not download or initialize models")

    saved = WhisperModelManager(
        replace(config, **changes), state_path=state_path, cache_root=tmp_path / "cache",
        download_model=unexpected_load, model_factory=unexpected_load,
    )
    assert saved.has_preparation_marker() is matches


@pytest.mark.parametrize("marker", [None, "invalid json", "[]", '{"key": 1}'])
def test_preparation_check_requires_valid_marker(tmp_path, marker):
    state_path = tmp_path / "state.json"
    if marker is not None:
        state_path.write_text(marker, encoding="utf-8")
    manager = WhisperModelManager(
        TranscriptionConfig(), state_path=state_path, cache_root=tmp_path / "cache",
    )
    assert not manager.has_preparation_marker()


def test_changed_model_invalidates_preparation_marker(tmp_path: Path) -> None:
    path = tmp_path / "snapshot"
    path.mkdir()

    def download_model(name: str, **kwargs: object) -> str:
        return str(path)

    state_path = tmp_path / "state.json"
    first = WhisperModelManager(
        TranscriptionConfig(model="base.en"),
        cache_root=tmp_path / "cache",
        state_path=state_path,
        download_model=download_model,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    first.prepare(output=lambda _: None)
    changed = WhisperModelManager(
        TranscriptionConfig(model="tiny.en"),
        cache_root=tmp_path / "cache",
        state_path=state_path,
        download_model=download_model,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )

    with pytest.raises(TranscriptionError, match="not prepared"):
        changed.load_runtime()


def test_fast_decode_options_apply_to_warmup_and_transcription() -> None:
    model = FakeModel()

    class FakeManager:
        def load_runtime(self) -> tuple[Path, FakeModel]:
            return Path("model"), model

    transcriber = WhisperTranscriber(
        TranscriptionConfig(
            model="tiny.en",
            beam_size=1,
            vad_filter=False,
        ),
        manager=FakeManager(),  # type: ignore[arg-type]
    )

    transcriber.warm()
    text = transcriber.transcribe(np.zeros(32, dtype=np.float32))

    assert text == "Hello there."
    assert len(model.calls) == 2
    for options in model.calls:
        assert options["beam_size"] == 1
        assert options["best_of"] == 1
        assert options["vad_filter"] is False
        assert options["condition_on_previous_text"] is False


class FakeAdapter:
    def __init__(self, path: Path, *, ready: bool = True) -> None:
        self.model_path = path
        self.cache_root = path
        self.state_root = path
        self.ready = ready
        self.calls = []
        self.audio = []

    def check_ready(self):
        self.calls.append("check")
        if not self.ready:
            raise RuntimeError("Missing local model files")

    def load(self):
        self.check_ready()
        self.calls.append("load")

    def prepare(self):
        self.calls.append("prepare-download")
        self.ready = True

    def transcribe(self, samples):
        self.audio.append(samples.copy())
        return "  Hello   there. "

    def close(self):
        self.calls.append("close")


@pytest.mark.parametrize(("key", "precision"), [("rumble", "float32"), ("moonshine-small", "int8")])
def test_alternative_runtime_reuses_local_adapter_and_normalizes_text(tmp_path, key, precision):
    config = TranscriptionConfig(model=key, compute_type=precision)
    adapter = FakeAdapter(tmp_path)
    manager = AlternativeModelManager(config, adapter_factory=lambda name: adapter)
    runtime = AlternativeTranscriber(config, manager=manager, sample_rate=48000)
    runtime.load()
    runtime.warm()
    assert runtime.transcribe(np.ones(48000, dtype=np.float32)) == "Hello there."
    assert [len(audio) for audio in adapter.audio] == [4000, 16000]
    assert all(audio.dtype == np.float32 for audio in adapter.audio)
    assert adapter.calls.count("load") == 1
    assert "prepare-download" not in adapter.calls
    assert runtime.loaded
    runtime.close()
    runtime.close()
    assert not runtime.loaded
    assert adapter.calls.count("close") == 1


def test_missing_alternative_files_never_download_during_runtime(tmp_path):
    adapter = FakeAdapter(tmp_path, ready=False)
    manager = AlternativeModelManager(
        TranscriptionConfig(model="rumble", compute_type="float32"),
        adapter_factory=lambda key: adapter,
    )
    with pytest.raises(TranscriptionError, match="Prepare saved model"):
        manager.load_runtime()
    assert adapter.calls == ["check", "close"]


@pytest.mark.parametrize("cached", [False, True])
def test_explicit_preparation_dispatches_and_reuses_cached_alternative(tmp_path, cached):
    config = TranscriptionConfig(model="rumble", compute_type="float32")
    adapter = FakeAdapter(tmp_path, ready=cached)
    manager = AlternativeModelManager(config, adapter_factory=lambda key: adapter)
    result = prepare_configured_model(config, manager=manager, output=lambda text: None)
    assert result.model_path == tmp_path
    assert result.downloaded_or_repaired is not cached
    assert ("prepare-download" in adapter.calls) is not cached
    assert adapter.calls[-1] == "close"


def test_backend_dispatch_preserves_whisper_and_rejects_incompatible_alternative():
    assert isinstance(create_transcriber(TranscriptionConfig()), WhisperTranscriber)
    assert isinstance(create_model_manager(TranscriptionConfig()), WhisperModelManager)
    for model, precision in (("rumble", "float32"), ("moonshine-small", "int8")):
        config = TranscriptionConfig(model=model, compute_type=precision)
        assert isinstance(create_transcriber(config), AlternativeTranscriber)
        assert isinstance(create_model_manager(config), AlternativeModelManager)
        with pytest.raises(TranscriptionError, match="requires device"):
            create_transcriber(replace(config, beam_size=5))


def test_alternative_transcription_failure_is_visible_and_releases_model(tmp_path):
    config = TranscriptionConfig(model="moonshine-small")
    adapter = FakeAdapter(tmp_path)
    runtime = AlternativeTranscriber(
        config, manager=AlternativeModelManager(config, adapter_factory=lambda key: adapter),
    )
    with pytest.raises(TranscriptionError, match="finite mono"):
        runtime.transcribe(np.array([np.nan], dtype=np.float32))
    runtime.close()
    assert adapter.calls[-1] == "close"
