"""Benchmark-only, CPU adapters. Only ``prepare`` may access the network.

Rumble's native Transformers API is verified against 5.24.1; its published
weights default to BF16, which we explicitly override. Moonshine's 0.1.6 Windows
wheel exposes the streaming API used here. Installed wheels/API compatibility
does not establish real model accuracy or CPU latency; those require recordings
and explicitly prepared weights.
"""

from __future__ import annotations

import gc
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dosbox_voice.transcription import default_huggingface_cache


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    model: str
    precision: str
    beam: int | None


@dataclass(frozen=True)
class Readiness:
    can_compare: bool
    can_prepare: bool
    message: str


PROFILES = (
    Profile("tiny.en-beam1", "Whisper tiny.en - beam 1", "tiny.en", "int8", 1),
    Profile("base.en-beam1", "Whisper base.en - beam 1", "base.en", "int8", 1),
    Profile("small.en-beam1", "Whisper small.en - beam 1", "small.en", "int8", 1),
    Profile("base.en-beam5", "Whisper base.en - beam 5", "base.en", "int8", 5),
    Profile("small.en-beam5", "Whisper small.en - beam 5", "small.en", "int8", 5),
    Profile("rumble", "Reson8 Rumble-2-Flash", "Reson8/Rumble-2-Flash", "float32", None),
    Profile(
        "moonshine-small", "Moonshine English Small Streaming",
        "moonshine/en/small-streaming", "native quantized", None,
    ),
)


def profile_for(key: str) -> Profile:
    for profile in PROFILES:
        if profile.key == key:
            return profile
    raise _error(f"Unknown benchmark profile: {key!r}")


def _error(message: str) -> RuntimeError:
    from dosbox_voice.benchmark import BenchmarkError

    return BenchmarkError(message)


def _state_root() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    return root / "dosbox-voice" / "benchmark-models"


def _dependencies(profile: Profile) -> tuple[tuple[str, str], ...]:
    if profile.key == "rumble":
        return (
            ("torch", "torch"), ("transformers", "transformers"),
            ("huggingface_hub", "huggingface-hub"), ("soxr", "soxr"),
            ("jinja2", "Jinja2"),
        )
    if profile.key == "moonshine-small":
        return (("moonshine_voice", "moonshine-voice"),)
    return (("faster_whisper", "faster-whisper"),)


def _dependency_status(profile: Profile) -> str | None:
    for module, distribution in _dependencies(profile):
        if importlib.util.find_spec(module) is None:
            if getattr(sys, "frozen", False):
                return (
                    f"Missing packaged runtime: {distribution}. Use a portable build with "
                    "benchmark runtimes; preparing weights cannot install packaged dependencies."
                )
            return f"Missing dependency: {distribution}. Install dosbox-voice[benchmark]."
    if profile.key == "moonshine-small":
        if platform.system() == "Windows" and platform.machine().lower() not in ("amd64", "x86_64"):
            return "Incompatible: Moonshine 0.1.6 Windows wheel requires x64."
    versions = {
        "rumble": (("transformers", "5.24.1"), ("torch", "2.15.0")),
        "moonshine-small": (("moonshine-voice", "0.1.6"),),
    }
    for distribution, required in versions.get(profile.key, ()):
        try:
            installed = importlib.metadata.version(distribution).split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            return f"Incompatible: {distribution} package metadata is missing."
        if installed != required:
            return f"Incompatible: tested API requires {distribution} {required}; found {installed}."
    return None


class _Adapter:
    def __init__(
        self, profile: Profile, *, cache_root: Path | None = None,
        state_root: Path | None = None, cpu_threads: int | None = None, context: str = "",
        device: str = "cpu", precision: str | None = None,
    ) -> None:
        self.profile = profile
        self.cache_root = (cache_root or default_huggingface_cache()).resolve()
        self.state_root = (state_root or _state_root()).resolve()
        self._model: Any = None
        self._processor: Any = None
        self._model_path: Path | None = None
        self.cpu_threads = cpu_threads
        self.context = context
        self.device = device
        self.precision = precision or self.profile.precision
        self.effective_device = "cpu"
        self.effective_precision = self.profile.precision
        self.device_reason = "Explicit CPU selection."
        self._remote = None

    @property
    def state_path(self) -> Path:
        return self.state_root / f"{self.profile.key}.json"

    @property
    def model_path(self) -> Path | None:
        return self._model_path

    @property
    def runtime_info(self) -> dict[str, Any]:
        versions = {}
        for _, distribution in _dependencies(self.profile):
            try:
                versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                versions[distribution] = "unavailable"
        info: dict[str, Any] = {
            "device": self.effective_device, "precision": self.effective_precision,
            "selection_reason": self.device_reason,
            "beam": self.profile.beam, "packages": versions,
            "cpu_threads": self.cpu_threads,
            "context": self.context,
            "model_path": str(self._model_path) if self._model_path else None,
        }
        if self.profile.key == "moonshine-small":
            info["replay_chunk_samples"] = 8000
            info["replay_sample_rate"] = 16000
            info["latency_kind"] = "fixed-schedule replay including final flush"
        if self._remote is not None:
            info["gpu"] = {
                key: self._remote.info[key]
                for key in ("device_name", "torch_version", "cuda_version")
                if key in self._remote.info
            }
        return info

    def _marked_path(self) -> Path | None:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if (
                state["profile"] == asdict(self.profile)
                and state["cache_root"] == str(self.cache_root)
                and state["schema"] == 1
            ):
                path = Path(state["model_path"])
                if path.is_dir():
                    return path.resolve()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _write_state(self, path: Path) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1, "profile": asdict(self.profile),
            "cache_root": str(self.cache_root), "model_path": str(path.resolve()),
            "files": {
                str(file.relative_to(path)): file.stat().st_size
                for file in path.rglob("*") if file.is_file()
            },
        }
        temporary = self.state_path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def prepare(self) -> None:
        self.close()
        try:
            status = _dependency_status(self.profile)
            if status:
                raise _error(status)
            path = self._resolve(allow_download=True)
            self._load_path(path)
            self._model_path = path
            self._write_state(path)
        except Exception as exc:
            raise _error(f"Could not prepare {self.profile.label}: {exc}") from exc
        finally:
            self.close()

    def load(self) -> None:
        self.close()
        status = _dependency_status(self.profile)
        if status:
            raise _error(status)
        try:
            path = self._resolve(allow_download=False)
            self._load_path(path)
            self._model_path = path
        except Exception as exc:
            self.close()
            raise _error(
                f"Could not load {self.profile.label} locally. "
                f"Use Prepare selected models to verify/download its weights. Details: {exc}"
            ) from exc

    def check_ready(self) -> None:
        status = _dependency_status(self.profile)
        if status:
            raise _error(status)
        path = self._resolve(allow_download=False)
        self._check_files(path)

    def _check_files(self, path: Path) -> None:
        if self.profile.beam is not None:
            names = ("config.json", "model.bin", "tokenizer.json")
        elif self.profile.key == "rumble":
            names = ["config.json", "preprocessor_config.json", "tokenizer_config.json"]
            names += (
                ["tokenizer.json"] if (path / "tokenizer.json").is_file()
                else ["vocab.json", "merges.txt"]
            )
            index = path / "model.safetensors.index.json"
            if index.is_file():
                mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                if not isinstance(mapping, dict) or not mapping:
                    raise _error("Invalid model weight index.")
                names += list(set(mapping.values()))
            else:
                names += ["model.safetensors"]
        else:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            files = state.get("files")
            if not isinstance(files, dict) or not files:
                raise _error("Prepared file manifest is missing; prepare this model again.")
            names = list(files)
        for name in names:
            if not isinstance(name, str):
                raise _error("Invalid model file name.")
            relative = Path(name)
            file = path / relative
            if relative.is_absolute() or ".." in relative.parts or not file.is_file() or file.stat().st_size == 0:
                raise _error(f"Missing or invalid local model file: {name}")
            if self.profile.key == "moonshine-small" and file.stat().st_size != files[name]:
                raise _error(f"Prepared model file changed: {name}")

    def transcribe(self, samples: np.ndarray) -> str:
        if self._model is None:
            raise _error(f"{self.profile.label} is not loaded.")
        if (
            not isinstance(samples, np.ndarray) or samples.dtype != np.float32
            or samples.ndim != 1 or not np.isfinite(samples).all()
        ):
            raise _error("Benchmark audio must be finite mono float32 samples at 16000 Hz.")
        if not samples.size:
            return ""
        try:
            # Some feature extractors mutate their input; each replay owns its copy.
            return self._transcribe(np.array(samples, dtype=np.float32, copy=True)).strip()
        except Exception as exc:
            raise _error(f"{self.profile.label} transcription failed: {exc}") from exc

    def close(self) -> None:
        if self._remote is not None:
            self._remote.close()
            self._remote = None
        model, self._model = self._model, None
        self._processor = None
        if model is not None:
            try:
                if self.profile.key == "moonshine-small":
                    model.close()
            finally:
                del model
                gc.collect()

    def _resolve(self, *, allow_download: bool) -> Path:
        raise NotImplementedError

    def _load_path(self, path: Path) -> None:
        raise NotImplementedError

    def _transcribe(self, samples: np.ndarray) -> str:
        raise NotImplementedError


class WhisperAdapter(_Adapter):
    def _resolve(self, *, allow_download: bool) -> Path:
        from faster_whisper.utils import download_model

        return Path(download_model(
            self.profile.model, cache_dir=str(self.cache_root),
            local_files_only=not allow_download, use_auth_token=False,
        )).resolve()

    def _load_path(self, path: Path) -> None:
        from faster_whisper import WhisperModel

        if self.device != "cpu" or self.precision == "auto":
            from dosbox_voice.gpu_runtime import whisper_options

            self.effective_device, self.effective_precision = whisper_options(self.device, self.precision)
            self.device_reason = (
                "Auto selected CPU: GPU runtime/hardware unavailable or unsupported."
                if self.device == "auto" and self.effective_device == "cpu"
                else f"Selected {self.effective_device}."
            )
        self._model = WhisperModel(
            str(path), device=self.effective_device, compute_type=self.effective_precision, local_files_only=True,
            **({"cpu_threads": self.cpu_threads} if self.cpu_threads is not None else {}),
        )

    def _transcribe(self, samples: np.ndarray) -> str:
        segments, _ = self._model.transcribe(
            samples, language="en", beam_size=self.profile.beam,
            temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments)


class RumbleAdapter(_Adapter):
    _previous_threads: int | None = None
    adapter_id: str = ""

    def check_ready(self) -> None:
        super().check_ready()
        if self.adapter_id:
            from dosbox_voice.rumble_training import training_dependencies, verify_adapter
            training_dependencies()
            verify_adapter(self.adapter_id, self._resolve(allow_download=False))

    def _resolve(self, *, allow_download: bool) -> Path:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(
            repo_id=self.profile.model, cache_dir=str(self.cache_root),
            local_files_only=not allow_download,
            allow_patterns=["*.json", "model*.safetensors", "*.txt", "*.jinja", "*.jinja2"],
        )).resolve()

    def _load_path(self, path: Path) -> None:
        self.effective_device, self.effective_precision = "cpu", "float32"
        if self.device != "cpu":
            from dosbox_voice.gpu_runtime import GpuError, installed_path
            from dosbox_voice.gpu_worker import RemoteRumble

            if installed_path() is not None:
                self._remote = RemoteRumble()
                if self._remote.info["available"]:
                    result = self._remote.load(path, self.precision, self.adapter_id, self.context)
                    self.effective_device = result["device"]
                    self.effective_precision = result["precision"]
                    self.device_reason = "Compatible NVIDIA GPU selected."
                    self._model = self._remote
                    logging.getLogger(__name__).info("Rumble: %s / %s (%s)", self.effective_device, self.effective_precision, self._remote.info["device_name"])
                    return
                self._remote.close()
                self._remote = None
            if self.device == "cuda":
                raise GpuError("Rumble CUDA requires Download GPU support and a compatible NVIDIA GPU/driver.")
            if self.precision not in ("auto", "float32"):
                raise GpuError("No compatible Rumble GPU is available; use auto precision or CPU float32.")
            logging.getLogger(__name__).info("Rumble auto: CPU float32 (GPU runtime/hardware unavailable).")
            self.device_reason = "Auto selected CPU: GPU runtime/hardware unavailable or unsupported."
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if self.cpu_threads is not None:
            self._previous_threads = torch.get_num_threads()
            torch.set_num_threads(self.cpu_threads)

        self._processor = AutoProcessor.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
        )
        if not callable(getattr(self._processor, "apply_transcription_request", None)):
            raise _error("Incompatible Transformers: native Qwen3-ASR processor API is missing.")
        self._model = AutoModelForMultimodalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="eager",
        ).to("cpu").eval()
        if self.adapter_id:
            from peft import PeftModel
            from dosbox_voice.rumble_training import verify_adapter
            adapter_path = verify_adapter(self.adapter_id, path)
            self._model = PeftModel.from_pretrained(self._model, str(adapter_path), local_files_only=True).eval()

    def _transcribe(self, samples: np.ndarray) -> str:
        if self._remote is not None:
            return self._remote.transcribe(samples)
        import torch

        inputs = self._processor.apply_transcription_request(
            audio=samples, language="English", sampling_rate=16000,
            **({"prompt": self.context} if self.context else {}),
        ).to("cpu", dtype=torch.float32)
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=512, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[-1]:]
        decoded = self._processor.decode(generated, return_format="transcription_only")
        return decoded if isinstance(decoded, str) else decoded[0]

    def close(self) -> None:
        try:
            super().close()
        finally:
            if self._previous_threads is not None:
                import torch

                torch.set_num_threads(self._previous_threads)
                self._previous_threads = None


class MoonshineAdapter(_Adapter):
    def _resolve(self, *, allow_download: bool) -> Path:
        from moonshine_voice.download import download_model_from_info, find_model_info
        from moonshine_voice.moonshine_api import ModelArch

        if not allow_download:
            path = self._marked_path()
            if path is None:
                raise _error("Missing Moonshine model preparation metadata; prepare explicitly.")
            return path
        info = find_model_info("en", ModelArch.SMALL_STREAMING)
        path, arch = download_model_from_info(
            info, cache_root=self.state_root / "moonshine-cache",
        )
        if arch != ModelArch.SMALL_STREAMING:
            raise _error("Incompatible Moonshine download: expected English Small Streaming.")
        return Path(path).resolve()

    def _load_path(self, path: Path) -> None:
        from moonshine_voice import Transcriber
        from moonshine_voice.moonshine_api import ModelArch

        self._model = Transcriber(str(path), model_arch=ModelArch.SMALL_STREAMING)

    def _transcribe(self, samples: np.ndarray) -> str:
        # Disable adaptive wall-clock cadence: explicitly update each 0.5s chunk.
        stream = self._model.create_stream(update_interval=float("inf"))
        try:
            stream.start()
            for start in range(0, len(samples), 8000):
                stream.add_audio(samples[start:start + 8000].tolist(), sample_rate=16000)
                stream.update_transcription()
            result = stream.stop()
            # Moonshine's stop() emits errors to listeners and otherwise returns None.
            if result is None:
                raise _error("Moonshine final streaming flush failed.")
            return " ".join(line.text for line in result.lines)
        finally:
            stream.close()


def create_adapter(
    key: str, *, cpu_threads: int | None = None, context: str = "",
    device: str = "cpu", precision: str | None = None,
) -> _Adapter:
    if context and key != "rumble":
        raise _error("Vocabulary context is supported only by Rumble.")
    profile = profile_for(key)
    adapter_type = (
        RumbleAdapter if key == "rumble" else
        MoonshineAdapter if key == "moonshine-small" else WhisperAdapter
    )
    return adapter_type(
        profile, cpu_threads=cpu_threads if key != "moonshine-small" else None,
        context=context,
        device="cpu" if key == "moonshine-small" else device,
        precision=precision or ("auto" if device != "cpu" else None),
    )


def readiness(key: str) -> Readiness:
    profile = profile_for(key)
    dependency_status = _dependency_status(profile)
    if dependency_status:
        return Readiness(False, False, dependency_status)
    adapter = create_adapter(key)
    marked = adapter._marked_path()
    if marked is not None:
        try:
            adapter._check_files(marked)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            return Readiness(False, True, f"Missing/incomplete model: {exc}; prepare again.")
        return Readiness(True, True, "Ready: prepared locally; files reverified before comparison.")
    if key == "moonshine-small":
        return Readiness(False, True, "Missing model: explicit preparation required.")
    try:
        # Resolve cache metadata only; never import/load an inference runtime here.
        from huggingface_hub import try_to_load_from_cache

        repo = profile.model if key == "rumble" else f"Systran/faster-whisper-{profile.model}"
        cached = try_to_load_from_cache(
            repo, "config.json", cache_dir=str(adapter.cache_root),
        )
        if isinstance(cached, str) and Path(cached).is_file():
            adapter._check_files(Path(cached).parent)
            return Readiness(True, True, "Cached: complete files and compatibility checked before replay.")
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        return Readiness(False, True, f"Incompatible cache/runtime: {exc}")
    return Readiness(False, True, "Missing model: explicit preparation required.")


def availability(key: str) -> str:
    return readiness(key).message


def preflight(keys: list[str]) -> None:
    problems = []
    try:
        verify_runtimes(keys)
    except RuntimeError as exc:
        problems.append(str(exc))
    for key in keys:
        adapter = create_adapter(key)
        try:
            adapter.check_ready()
        except Exception as exc:
            problems.append(f"{adapter.profile.label}: {exc}")
        finally:
            adapter.close()
    if problems:
        raise _error(
            "Comparison has not started. Fix the selected models first:\n\n"
            + "\n".join(problems)
            + "\n\nUse Models to prepare missing weights or deselect unavailable profiles."
        )


def verify_runtimes(keys: list[str]) -> None:
    problems = []
    for key in keys:
        profile = profile_for(key)
        try:
            status = _dependency_status(profile)
            if status:
                raise _error(status)
            if key == "rumble":
                torch = importlib.import_module("torch")
                importlib.import_module("transformers.models.qwen3_asr.processing_qwen3_asr")
                importlib.import_module("transformers.models.qwen3_asr.modeling_qwen3_asr")
                if torch.ones(2).sum().item() != 2:
                    raise _error("Native Torch CPU verification failed.")
            elif key == "moonshine-small":
                api = importlib.import_module("moonshine_voice.moonshine_api")
                if not api.moonshine_get_stt_catalog_string():
                    raise _error("Native Moonshine catalog API returned no data.")
            else:
                importlib.import_module("faster_whisper")
        except Exception as exc:
            problems.append(f"{profile.label}: {exc}")
    if problems:
        raise _error("Benchmark runtime verification failed:\n" + "\n".join(problems))
    logging.getLogger(__name__).info("Benchmark runtimes verified locally: %s", ", ".join(keys))
