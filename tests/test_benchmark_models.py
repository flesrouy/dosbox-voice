from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib
import json
import runpy
import sys

import numpy as np
import pytest

from dosbox_voice import benchmark_models as models
from dosbox_voice.benchmark import BenchmarkError


def install_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def runtimes(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "_dependency_status", lambda profile: None)
    monkeypatch.setattr(models, "_state_root", lambda: tmp_path / "model-state")


def test_profiles_immutable_and_unknown_key_is_visible():
    profile = models.profile_for("base.en-beam5")
    assert profile.model == "base.en" and profile.beam == 5
    with pytest.raises(FrozenInstanceError):
        profile.beam = 1
    with pytest.raises(BenchmarkError, match="Unknown"):
        models.create_adapter("unlisted")


def test_module_import_and_adapter_creation_are_runtime_lazy(monkeypatch):
    def forbidden(name, *args, **kwargs):
        if name in ("torch", "transformers", "moonshine_voice", "faster_whisper"):
            raise AssertionError(f"Unexpected eager import: {name}")
        return original(name, *args, **kwargs)

    original = __import__
    monkeypatch.setattr("builtins.__import__", forbidden)
    importlib.reload(models)
    for profile in models.PROFILES:
        assert models.create_adapter(profile.key).profile == profile


@pytest.mark.parametrize("key", [p.key for p in models.PROFILES if p.beam is not None])
def test_whisper_cpu_offline_replay_and_isolated_metadata(tmp_path, monkeypatch, runtimes, key):
    calls = []
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    gameplay = tmp_path / "model-prepared.json"
    gameplay.write_text("gameplay state stays untouched")

    def download(name, **options):
        calls.append(("resolve", name, options))
        return str(snapshot)

    class Whisper:
        def __init__(self, path, **options):
            calls.append(("load", path, options))

        def transcribe(self, samples, **options):
            calls.append(("audio", samples.copy(), options))
            samples[:] = 0
            return iter([SimpleNamespace(text="  Look north. ")]), None

    install_module(monkeypatch, "faster_whisper", WhisperModel=Whisper)
    install_module(monkeypatch, "faster_whisper.utils", download_model=download)
    adapter = models.WhisperAdapter(models.profile_for(key), cache_root=tmp_path, state_root=tmp_path)
    adapter.prepare()
    assert adapter._model is None
    payload = json.loads(adapter.state_path.read_text())
    assert payload["profile"]["key"] == key
    assert gameplay.read_text() == "gameplay state stays untouched"
    adapter.load()
    samples = np.ones(160, dtype=np.float32)
    assert adapter.transcribe(samples) == "Look north."
    np.testing.assert_array_equal(samples, np.ones(160, dtype=np.float32))
    resolves = [call[2] for call in calls if call[0] == "resolve"]
    assert [call["local_files_only"] for call in resolves] == [False, True]
    assert all(call[2] == {
        "device": "cpu", "compute_type": "int8", "local_files_only": True,
    } for call in calls if call[0] == "load")
    options = next(call[2] for call in calls if call[0] == "audio")
    assert options == {
        "language": "en", "beam_size": models.profile_for(key).beam,
        "temperature": 0.0, "vad_filter": False, "condition_on_previous_text": False,
    }
    adapter.close()
    adapter.close()
    with pytest.raises(BenchmarkError, match="not loaded"):
        adapter.transcribe(samples)


def test_failed_prepare_does_not_mark_ready(tmp_path, monkeypatch, runtimes):
    adapter = models.create_adapter("rumble")
    adapter.state_root = tmp_path
    monkeypatch.setattr(adapter, "_resolve", lambda **kwargs: tmp_path)

    def fail(path):
        adapter._processor = object()
        raise RuntimeError("unsupported native API")

    monkeypatch.setattr(adapter, "_load_path", fail)
    with pytest.raises(BenchmarkError, match="unsupported native API"):
        adapter.prepare()
    assert not adapter.state_path.exists()
    assert adapter._processor is None


@pytest.mark.parametrize("operation", ["prepare", "load"])
def test_missing_runtime_blocks_before_any_resolution(monkeypatch, operation):
    adapter = models.create_adapter("rumble")
    monkeypatch.setattr(models, "_dependency_status", lambda profile: "Missing dependency: torch")
    monkeypatch.setattr(adapter, "_resolve", lambda **kwargs: pytest.fail("must not resolve"))
    with pytest.raises(BenchmarkError, match="Missing dependency: torch"):
        getattr(adapter, operation)()


@pytest.mark.parametrize("samples", [
    np.ones((2, 2), dtype=np.float32), np.ones(2, dtype=np.float64),
    np.array([np.nan], dtype=np.float32), np.array([np.inf], dtype=np.float32), [0.0],
])
def test_invalid_audio_is_rejected(samples):
    adapter = models.create_adapter("rumble")
    adapter._model = object()
    with pytest.raises(BenchmarkError, match="finite mono float32"):
        adapter.transcribe(samples)


@pytest.mark.parametrize("threads", [None, 2])
@pytest.mark.parametrize("context", ["", "Roger Wilco, access card"])
def test_rumble_uses_native_api_cpu_float32_and_local_load(tmp_path, monkeypatch, runtimes, threads, context):
    calls = []

    class Inputs(dict):
        def to(self, device, **options):
            calls.append(("inputs", device, options))
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **options):
            calls.append(("processor", path, options))
            return cls()

        def apply_transcription_request(self, **options):
            calls.append(("audio", options))
            return Inputs(input_ids=np.ones((1, 3), dtype=np.int64))

        def decode(self, generated, **options):
            assert generated.shape == (1, 2)
            calls.append(("decode", options))
            return ["Open the chest."]

    class Model:
        @classmethod
        def from_pretrained(cls, path, **options):
            calls.append(("model", path, options))
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def generate(self, **options):
            assert options["do_sample"] is False and options["max_new_tokens"] == 512
            return np.ones((1, 5), dtype=np.int64)

    class Inference:
        def __enter__(self):
            calls.append(("inference",))

        def __exit__(self, *args):
            pass

    def resolve(**options):
        calls.append(("resolve", options))
        return str(tmp_path)

    install_module(
        monkeypatch, "torch", float32="float32", inference_mode=Inference,
        get_num_threads=lambda: 8,
        set_num_threads=lambda value: calls.append(("threads", value)),
    )
    install_module(monkeypatch, "transformers", AutoProcessor=Processor, AutoModelForMultimodalLM=Model)
    install_module(monkeypatch, "huggingface_hub", snapshot_download=resolve)
    adapter = models.RumbleAdapter(
        models.profile_for("rumble"), cache_root=tmp_path, state_root=tmp_path,
        cpu_threads=threads,
        context=context,
    )
    adapter.prepare()
    adapter.load()
    assert adapter.transcribe(np.ones(160, dtype=np.float32)) == "Open the chest."
    request = next(call[1] for call in calls if call[0] == "audio")
    assert request.get("prompt", "") == context
    assert [c[1]["local_files_only"] for c in calls if c[0] == "resolve"] == [False, True]
    for call in calls:
        if call[0] in ("processor", "model"):
            assert call[2]["local_files_only"] is True
            assert call[2]["trust_remote_code"] is False
        if call[0] == "model":
            assert call[2]["dtype"] == "float32"
            assert call[2]["attn_implementation"] == "eager"
        if call[0] == "audio":
            assert isinstance(call[1]["audio"], np.ndarray)
            assert call[1]["sampling_rate"] == 16000 and call[1]["language"] == "English"
    assert ("inference",) in calls
    adapter.close()
    if threads is not None:
        assert [call[1] for call in calls if call[0] == "threads"] == [2, 8, 2, 8]


@pytest.mark.parametrize("failure", [None, "add", "flush"])
def test_moonshine_fixed_replay_final_flush_and_cleanup(tmp_path, monkeypatch, runtimes, failure):
    calls = []
    arch = SimpleNamespace(SMALL_STREAMING=4)

    class Stream:
        def start(self):
            calls.append("start")

        def add_audio(self, samples, sample_rate):
            calls.append(("chunk", len(samples), sample_rate))
            if failure == "add":
                raise RuntimeError("audio error")

        def update_transcription(self):
            calls.append("update")

        def stop(self):
            calls.append("stop")
            return None if failure == "flush" else SimpleNamespace(
                lines=[SimpleNamespace(text="Take"), SimpleNamespace(text="the key.")]
            )

        def close(self):
            calls.append("stream-close")

    class Transcriber:
        def __init__(self, path, model_arch):
            assert Path(path) == tmp_path and model_arch == 4

        def create_stream(self, update_interval):
            assert update_interval == float("inf")
            return Stream()

        def close(self):
            calls.append("model-close")

    def download(info, *, cache_root):
        calls.append(("download", info, cache_root))
        return str(tmp_path), 4

    install_module(monkeypatch, "moonshine_voice", Transcriber=Transcriber)
    install_module(monkeypatch, "moonshine_voice.moonshine_api", ModelArch=arch)
    install_module(
        monkeypatch, "moonshine_voice.download", download_model_from_info=download,
        find_model_info=lambda language, model_arch: {"language": language, "arch": model_arch},
    )
    adapter = models.MoonshineAdapter(models.profile_for("moonshine-small"), state_root=tmp_path)
    with pytest.raises(BenchmarkError, match="Missing Moonshine"):
        adapter.load()
    assert not calls
    adapter.prepare()
    assert len([c for c in calls if isinstance(c, tuple) and c[0] == "download"]) == 1
    adapter.load()
    if failure:
        with pytest.raises(BenchmarkError, match="transcription failed"):
            adapter.transcribe(np.ones(17000, dtype=np.float32))
    else:
        assert adapter.transcribe(np.ones(17000, dtype=np.float32)) == "Take the key."
        replay = [c for c in calls if c in ("start", "update", "stop", "stream-close") or isinstance(c, tuple) and c[0] == "chunk"]
        assert replay == [
            "start", ("chunk", 8000, 16000), "update",
            ("chunk", 8000, 16000), "update", ("chunk", 1000, 16000),
            "update", "stop", "stream-close",
        ]
    assert calls[-1] == "stream-close"
    adapter.close()
    assert calls[-1] == "model-close"
    assert len([c for c in calls if isinstance(c, tuple) and c[0] == "download"]) == 1


def test_availability_never_loads_or_downloads(tmp_path, monkeypatch, runtimes):
    adapter = models.WhisperAdapter(models.profile_for("tiny.en-beam1"), state_root=tmp_path)
    monkeypatch.setattr(models, "create_adapter", lambda key: adapter)
    cached = tmp_path / "config.json"
    cached.write_text("{}")
    (tmp_path / "model.bin").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    install_module(monkeypatch, "huggingface_hub", try_to_load_from_cache=lambda *a, **k: str(cached))
    monkeypatch.setattr(adapter, "_load_path", lambda path: pytest.fail("must not load"))
    monkeypatch.setattr(adapter, "_resolve", lambda **kwargs: pytest.fail("must not resolve"))
    assert models.availability(adapter.profile.key).startswith("Cached:")
    adapter._write_state(tmp_path)
    assert models.availability(adapter.profile.key).startswith("Ready:")
    adapter.state_path.write_text("invalid")
    cached.unlink()
    assert models.availability(adapter.profile.key).startswith("Missing model:")


def test_availability_distinguishes_dependency_and_incompatible_version(monkeypatch):
    monkeypatch.setattr(models.importlib.util, "find_spec", lambda module: None)
    assert models.availability("rumble").startswith("Missing dependency: torch")
    monkeypatch.setattr(models.importlib.util, "find_spec", lambda module: object())
    monkeypatch.setattr(models.importlib.metadata, "version", lambda distribution: "0.0")
    assert models.availability("rumble").startswith("Incompatible: tested API")


def test_runtime_info_records_versions_and_streaming_replay(monkeypatch):
    monkeypatch.setattr(models.importlib.metadata, "version", lambda distribution: "test-version")
    adapter = models.create_adapter("moonshine-small")
    info = adapter.runtime_info
    assert info["device"] == "cpu"
    assert info["packages"] == {"moonshine-voice": "test-version"}
    assert info["replay_chunk_samples"] == 8000
    assert info["latency_kind"] == "fixed-schedule replay including final flush"


@pytest.mark.parametrize("requested", [None, "", "moonshine", "rumble", "rumble,moonshine"])
def test_portable_spec_includes_runtimes_by_default_and_supports_explicit_lean_build(monkeypatch, requested):
    calls = []
    install_module(monkeypatch, "PyInstaller")
    install_module(monkeypatch, "PyInstaller.utils")
    install_module(
        monkeypatch, "PyInstaller.utils.hooks",
        collect_all=lambda name: (calls.append(name) or [], [], []),
        collect_data_files=lambda name: [],
        copy_metadata=lambda name, **kwargs: [],
    )
    monkeypatch.setattr(models.importlib.util, "find_spec", lambda module: object())
    if requested is None:
        monkeypatch.delenv("DOSBOX_VOICE_BENCHMARK_RUNTIMES", raising=False)
    else:
        monkeypatch.setenv("DOSBOX_VOICE_BENCHMARK_RUNTIMES", requested)
    analyses = []

    def analysis(*args, **kwargs):
        analyses.append(kwargs)
        return SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[])

    root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(root / "dosbox-voice.spec"), init_globals={
        "SPECPATH": str(root), "Analysis": analysis, "PYZ": lambda *a: None,
        "EXE": lambda *a, **k: None, "COLLECT": lambda *a, **k: None,
    })
    for package, option in (("torch", "rumble"), ("transformers", "rumble"), ("moonshine_voice", "moonshine")):
        selected = requested is None or option in requested
        assert (package in calls) == selected
        assert (package in analyses[0]["excludes"]) == (not selected)


def test_partial_cache_is_not_available_and_never_loads_or_downloads(tmp_path, monkeypatch, runtimes):
    adapter = models.create_adapter("tiny.en-beam1")
    cached = tmp_path / "config.json"
    cached.write_text("{}")
    install_module(monkeypatch, "huggingface_hub", try_to_load_from_cache=lambda *a, **k: str(cached))
    monkeypatch.setattr(models, "create_adapter", lambda key: adapter)
    monkeypatch.setattr(adapter, "_load_path", lambda path: pytest.fail("must not initialize"))
    state = models.readiness(adapter.profile.key)
    assert not state.can_compare and state.can_prepare
    assert "model.bin" in state.message


def test_preflight_rejects_all_missing_profiles_before_initialization(tmp_path, monkeypatch, runtimes):
    adapters = [models.create_adapter(key) for key in ("tiny.en-beam1", "rumble")]
    for adapter in adapters:
        monkeypatch.setattr(adapter, "_resolve", lambda **kw: tmp_path)
        monkeypatch.setattr(adapter, "_load_path", lambda path: pytest.fail("must not initialize"))
    monkeypatch.setattr(models, "create_adapter", lambda key: next(a for a in adapters if a.profile.key == key))
    with pytest.raises(BenchmarkError, match="Comparison has not started") as error:
        models.preflight([a.profile.key for a in adapters])
    assert "Whisper tiny.en" in str(error.value) and "Rumble" in str(error.value)


def test_preflight_checks_every_weight_shard_and_refuses_escape(tmp_path, monkeypatch, runtimes):
    adapter = models.create_adapter("rumble")
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "model-01.safetensors").write_bytes(b"first shard")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"one": "model-01.safetensors", "two": "model-02.safetensors"}}))
    monkeypatch.setattr(adapter, "_resolve", lambda **kw: tmp_path)
    with pytest.raises(BenchmarkError, match="model-02"):
        adapter.check_ready()
    (tmp_path / "model-02.safetensors").write_bytes(b"second shard")
    adapter.check_ready()
    index.write_text(json.dumps({"weight_map": {"one": "..\\outside.safetensors"}}))
    with pytest.raises(BenchmarkError, match="invalid local model file"):
        adapter.check_ready()


def test_frozen_missing_runtime_does_not_recommend_installing_weights(monkeypatch):
    monkeypatch.setattr(models.sys, "frozen", True, raising=False)
    monkeypatch.setattr(models.importlib.util, "find_spec", lambda module: None)
    state = models.readiness("rumble")
    assert not state.can_compare and not state.can_prepare
    assert "packaged runtime: torch" in state.message
    assert "preparing weights cannot install" in state.message


def test_prepared_moonshine_rejects_truncated_or_deleted_files(tmp_path, monkeypatch, runtimes):
    adapter = models.create_adapter("moonshine-small")
    adapter.state_root = tmp_path
    model = tmp_path / "encoder.bin"
    model.write_bytes(b"model data")
    adapter._write_state(tmp_path)
    monkeypatch.setattr(adapter, "_resolve", lambda **kw: tmp_path)
    adapter.check_ready()
    model.write_bytes(b"short")
    with pytest.raises(BenchmarkError, match="file changed"):
        adapter.check_ready()
    model.unlink()
    with pytest.raises(BenchmarkError, match="invalid local model file"):
        adapter.check_ready()


@pytest.mark.parametrize("requested,missing,exception", [
    ("cuda", False, ValueError), ("rumble", True, RuntimeError),
])
def test_portable_spec_refuses_invalid_or_missing_opt_in_runtime(monkeypatch, requested, missing, exception):
    install_module(monkeypatch, "PyInstaller")
    install_module(monkeypatch, "PyInstaller.utils")
    install_module(
        monkeypatch, "PyInstaller.utils.hooks",
        collect_all=lambda name: ([], [], []),
        collect_data_files=lambda name: [],
        copy_metadata=lambda name, **kwargs: [],
    )
    monkeypatch.setenv("DOSBOX_VOICE_BENCHMARK_RUNTIMES", requested)
    monkeypatch.setattr(models.importlib.util, "find_spec", lambda module: None if missing else object())
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(exception):
        runpy.run_path(str(root / "dosbox-voice.spec"), init_globals={"SPECPATH": str(root)})
