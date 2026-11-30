from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from dosbox_voice.configuration import (
    ALTERNATIVE_MODELS, ConfigError, TranscriptionConfig, validate_transcription_profile,
)
from dosbox_voice.mapping import normalize_transcript


class TranscriptionError(RuntimeError):
    """Raised when local speech-to-text setup or transcription fails."""


@dataclass(frozen=True)
class PreparedModel:
    model: str
    model_path: Path
    cache_root: Path
    downloaded_or_repaired: bool


def default_model_state_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    root = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return root / "dosbox-voice" / "model-prepared.json"


def default_huggingface_cache() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE).resolve()
    except ImportError:
        pass
    configured = os.environ.get("HF_HUB_CACHE")
    if configured:
        return Path(configured).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


class WhisperModelManager:
    def __init__(
        self,
        config: TranscriptionConfig,
        *,
        cache_root: Path | None = None,
        state_path: Path | None = None,
        download_model: Callable[..., str] | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config
        self.cache_root = (cache_root or default_huggingface_cache()).resolve()
        self.state_path = (state_path or default_model_state_path()).resolve()
        self._download_model = download_model
        self._model_factory = model_factory
        self.effective_device = config.device
        self.effective_precision = config.compute_type

    def prepare(self, output: Callable[[str], None] = print) -> PreparedModel:
        output(f"Configured model: {self._config.model!r}")
        output(f"Model cache: {self.cache_root}")
        state_matches = self.has_preparation_marker()

        if state_matches:
            output("Existing preparation marker matches; verifying cached model locally...")
            try:
                model_path, _ = self._load(local_files_only=True)
                output(
                    f"Model verified from local cache: {self._config.model!r} "
                    f"at {model_path}"
                )
                return PreparedModel(
                    self._config.model,
                    model_path,
                    self.cache_root,
                    False,
                )
            except Exception as exc:
                output(f"Local verification failed; download/repair will resume: {exc}")
        else:
            output("No matching verified marker; preparing cache (download if needed)...")

        try:
            model_path, _ = self._load(local_files_only=False)
        except Exception as exc:
            raise TranscriptionError(
                f"Could not download or initialize model {self._config.model!r}. "
                "Check the internet connection and rerun "
                "DOSBox Voice.exe --prepare-model (or choose Prepare saved model in Settings). "
                f"Details: {exc}"
            ) from exc

        self._write_state(model_path)
        output(
            f"Model prepared and verified: {self._config.model!r} at {model_path}"
        )
        return PreparedModel(
            self._config.model,
            model_path,
            self.cache_root,
            True,
        )

    def has_preparation_marker(self) -> bool:
        """Check the saved profile marker without loading or downloading a model."""
        return self._read_state_key() == self._state_key()

    def load_runtime(self) -> tuple[Path, Any]:
        if not self.has_preparation_marker():
            raise TranscriptionError(
                f"Model {self._config.model!r} is not prepared for the current "
                "model/device/compute configuration. Run "
                "DOSBox Voice.exe --prepare-model while online, or choose "
                "Prepare saved model on the Speech model page."
            )
        try:
            return self._load(local_files_only=True)
        except Exception as exc:
            raise TranscriptionError(
                f"Prepared model {self._config.model!r} is missing or incomplete in "
                f"{self.cache_root}. Run DOSBox Voice.exe --prepare-model "
                f"to repair it. Details: {exc}"
            ) from exc

    def _load(self, *, local_files_only: bool) -> tuple[Path, Any]:
        download_model, model_factory = self._dependencies()
        model_path = Path(
            download_model(
                self._config.model,
                local_files_only=local_files_only,
                cache_dir=str(self.cache_root),
                use_auth_token=False,
            )
        ).resolve()
        device, precision = self._config.device, self._config.compute_type
        if device != "cpu" or precision == "auto":
            from dosbox_voice.gpu_runtime import whisper_options

            device, precision = whisper_options(device, precision)
        model = model_factory(
            str(model_path),
            device=device,
            compute_type=precision,
        )
        self.effective_device, self.effective_precision = device, precision
        return model_path, model

    def _dependencies(self) -> tuple[Callable[..., str], Callable[..., Any]]:
        if self._download_model is not None and self._model_factory is not None:
            return self._download_model, self._model_factory
        try:
            from faster_whisper import WhisperModel
            from faster_whisper.utils import download_model
        except ImportError as exc:
            raise TranscriptionError(
                "faster-whisper is unavailable; reinstall the portable application "
                "or install the project dependencies for a source checkout"
            ) from exc
        return self._download_model or download_model, self._model_factory or WhisperModel

    def _identity(self) -> dict[str, str | int]:
        return {
            "schema": 1,
            "model": self._config.model,
            "device": self._config.device,
            "compute_type": self._config.compute_type,
        }

    def _state_key(self) -> str:
        encoded = json.dumps(
            self._identity(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _read_state_key(self) -> str | None:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return None
        key = state.get("key") if isinstance(state, dict) else None
        return key if isinstance(key, str) else None

    def _write_state(self, model_path: Path) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "key": self._state_key(),
            "configuration": self._identity(),
            "model_path": str(model_path),
            "cache_root": str(self.cache_root),
        }
        temporary = self.state_path.with_suffix(".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.state_path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise TranscriptionError(
                f"Model loaded successfully but preparation marker could not be saved "
                f"to {self.state_path}: {exc}"
            ) from exc


class WhisperTranscriber:
    def __init__(
        self,
        config: TranscriptionConfig,
        *,
        manager: WhisperModelManager | None = None,
    ) -> None:
        self._config = config
        self._manager = manager or WhisperModelManager(config)
        self._model: Any = None

    @property
    def warnings(self) -> tuple[str, ...]:
        device = getattr(self._manager, "effective_device", self._config.device)
        precision = getattr(self._manager, "effective_precision", self._config.compute_type)
        reason = " (auto: GPU runtime/hardware unavailable or unsupported)" if self._config.device == "auto" and device == "cpu" else ""
        return (f"Speech runtime: Whisper {device} / {precision}{reason}",)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return
        _, self._model = self._manager.load_runtime()

    def warm(self) -> None:
        self.load()
        try:
            import numpy as np

            segments, _ = self._model.transcribe(
                np.zeros(4_000, dtype=np.float32),
                **self._decode_options(),
            )
            list(segments)
        except Exception as exc:
            raise TranscriptionError(
                f"Could not warm local model {self._config.model!r}: {exc}. "
                "Choose Prepare saved model in Settings, or run "
                "DOSBox Voice.exe --prepare-model."
            ) from exc

    def transcribe(self, samples: Any, *, sample_rate: int = 16000) -> str:
        self.load()
        try:
            if sample_rate != 16000:
                import soxr

                samples = soxr.resample(samples, sample_rate, 16000)
            segments, _ = self._model.transcribe(
                samples,
                **self._decode_options(),
            )
            return normalize_transcript("".join(segment.text for segment in segments))
        except Exception as exc:
            raise TranscriptionError(f"Speech transcription failed: {exc}") from exc

    def close(self) -> None:
        self._model = None

    def _decode_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "language": self._config.language,
            "beam_size": self._config.beam_size,
            "vad_filter": self._config.vad_filter,
            "condition_on_previous_text": False,
        }
        if self._config.beam_size == 1:
            options["best_of"] = 1
        return options


def prepare_configured_model(
    config: TranscriptionConfig,
    *,
    output: Callable[[str], None] = print,
    manager: WhisperModelManager | AlternativeModelManager | None = None,
) -> PreparedModel:
    return (manager or create_model_manager(config)).prepare(output)


class AlternativeModelManager:
    """Share the validated offline adapters and prepared weights with benchmarking."""

    def __init__(
        self, config: TranscriptionConfig, *,
        adapter_factory: Callable[[str], Any] | None = None,
    ) -> None:
        try:
            validate_transcription_profile(config)
        except ConfigError as exc:
            raise TranscriptionError(str(exc)) from exc
        if config.model not in ALTERNATIVE_MODELS:
            raise TranscriptionError(f"Unknown alternative model: {config.model}")
        self._config = config
        self._adapter_factory = adapter_factory

    def _adapter(self) -> Any:
        if self._adapter_factory is not None:
            return self._adapter_factory(self._config.model)
        from dosbox_voice.benchmark_models import create_adapter

        adapter = create_adapter(
            self._config.model,
            **({"context": self._config.context} if self._config.context else {}),
            **({"device": self._config.device, "precision": self._config.compute_type}
               if self._config.model == "rumble" and (
                   self._config.device != "cpu" or self._config.compute_type == "auto"
               ) else {}),
        )
        if self._config.rumble_adapter:
            adapter.adapter_id = self._config.rumble_adapter
        return adapter

    def has_preparation_marker(self) -> bool:
        if self._adapter_factory is None and not self._config.rumble_adapter:
            from dosbox_voice.benchmark_models import readiness

            return readiness(self._config.model).can_compare
        adapter = self._adapter()
        try:
            adapter.check_ready()
            return True
        except (RuntimeError, OSError, ValueError) as exc:
            if self._config.rumble_adapter:
                raise TranscriptionError(f"Trained Rumble readiness failed: {exc}") from exc
            if not isinstance(exc, RuntimeError):
                raise
            return False
        finally:
            adapter.close()

    def load_runtime(self) -> tuple[Path, Any]:
        adapter = self._adapter()
        try:
            adapter.check_ready()
            adapter.load()
            if adapter.model_path is None:
                raise TranscriptionError("Loaded model did not provide its local path.")
            return adapter.model_path, adapter
        except Exception as exc:
            adapter.close()
            raise TranscriptionError(
                f"Could not load {self._config.model!r} offline. Choose Prepare saved model "
                f"on the Speech model page to verify or repair its weights. Details: {exc}"
            ) from exc

    def prepare(self, output: Callable[[str], None] = print) -> PreparedModel:
        cached = self.has_preparation_marker()
        output(f"Preparing {self._config.model!r}; reusing local benchmark weights when available.")
        adapter = self._adapter()
        try:
            if cached:
                adapter.check_ready()
                adapter.load()
            else:
                if self._adapter_factory is None:
                    from dosbox_voice.benchmark_models import verify_runtimes

                    verify_runtimes([self._config.model])
                adapter.prepare()
            path = adapter.model_path
            if path is None:
                raise TranscriptionError("Prepared model did not provide its local path.")
            cache = (
                adapter.state_root / "moonshine-cache"
                if self._config.model == "moonshine-small" else adapter.cache_root
            )
            output(f"Model verified locally: {self._config.model!r} at {path}")
            return PreparedModel(self._config.model, path, cache, not cached)
        except Exception as exc:
            raise TranscriptionError(f"Could not prepare {self._config.model!r}: {exc}") from exc
        finally:
            adapter.close()


class AlternativeTranscriber:
    def __init__(
        self, config: TranscriptionConfig, *, sample_rate: int = 16000,
        manager: AlternativeModelManager | None = None,
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 8000:
            raise TranscriptionError("Audio sample rate must be an integer of at least 8000 Hz.")
        self._manager = manager or AlternativeModelManager(config)
        self._sample_rate = sample_rate
        self._model: Any = None

    @property
    def warnings(self) -> tuple[str, ...]:
        info = getattr(self._model, "runtime_info", None)
        if info is None:
            return ()
        suffix = ". Moonshine is CPU-only." if info.get("latency_kind") else f". {info.get('selection_reason', '')}"
        return (f"Speech runtime: {info['device']} / {info['precision']}{suffix}",)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if not self.loaded:
            _, self._model = self._manager.load_runtime()

    def warm(self) -> None:
        import numpy as np

        self.transcribe(np.zeros(self._sample_rate // 4, dtype=np.float32))

    def transcribe(self, samples: Any, *, sample_rate: int | None = None) -> str:
        self.load()
        try:
            import numpy as np

            audio = np.asarray(samples, dtype=np.float32)
            if audio.ndim != 1 or not np.isfinite(audio).all():
                raise TranscriptionError("Speech audio must contain finite mono samples.")
            input_rate = self._sample_rate if sample_rate is None else sample_rate
            if isinstance(input_rate, bool) or not isinstance(input_rate, int) or input_rate < 8000:
                raise TranscriptionError("Invalid recording sample rate.")
            if input_rate != 16000 and audio.size:
                import soxr

                audio = soxr.resample(audio, input_rate, 16000)
            return normalize_transcript(self._model.transcribe(audio))
        except Exception as exc:
            raise TranscriptionError(f"Speech transcription failed: {exc}") from exc

    def close(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            model.close()


def create_model_manager(config: TranscriptionConfig) -> WhisperModelManager | AlternativeModelManager:
    return (
        AlternativeModelManager(config) if config.model in ALTERNATIVE_MODELS
        else WhisperModelManager(config)
    )


def create_transcriber(
    config: TranscriptionConfig, *, sample_rate: int = 16000,
) -> WhisperTranscriber | AlternativeTranscriber | CalibratedTranscriber:
    try:
        validate_transcription_profile(config)
    except ConfigError as exc:
        raise TranscriptionError(str(exc)) from exc
    transcriber = (
        AlternativeTranscriber(config, sample_rate=sample_rate)
        if config.model in ALTERNATIVE_MODELS else WhisperTranscriber(config)
    )
    return CalibratedTranscriber(transcriber, config) if config.use_corrections else transcriber


class CalibratedTranscriber:
    """An opt-in exact command correction layer, not model-weight training."""

    def __init__(self, transcriber: Any, config: TranscriptionConfig) -> None:
        self._transcriber = transcriber
        self._config = config
        self.raw_transcript = ""
        self._corrections: dict[str, str] = {}
        self.warnings: tuple[str, ...] = ()

    @property
    def loaded(self) -> bool:
        return self._transcriber.loaded

    def load(self) -> None:
        self.reload_corrections()
        self._transcriber.load()

    def reload_corrections(self) -> None:
        from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore
        from dosbox_voice.benchmark import words
        import logging

        corrections: dict[str, str] = {}
        ambiguous: set[str] = set()
        try:
            store = FailureRecordingStore()
            for key in store.keys():
                recording = store.load(key)
                if (
                    recording.profile.model != self._config.model
                    or recording.profile.rumble_adapter != self._config.rumble_adapter
                    or recording.profile.language != self._config.language or recording.error
                ):
                    continue
                original = " ".join(words(recording.transcript))
                reference = recording.reference
                if not original or words(recording.transcript) == words(reference):
                    continue
                if original in corrections and words(corrections[original]) != words(reference):
                    ambiguous.add(original)
                corrections[original] = reference
        except FailureRecordingError as exc:
            raise TranscriptionError(f"Could not load calibration corrections: {exc}") from exc
        for key in ambiguous:
            corrections.pop(key, None)
            logging.getLogger(__name__).warning("Ambiguous calibration correction ignored: %r", key)
        self.warnings = tuple(f"WARNING: ambiguous learned correction skipped: {key!r}" for key in sorted(ambiguous))
        self._corrections = corrections

    def warm(self) -> None:
        self._transcriber.warm()

    def transcribe(self, samples: Any, **kwargs: Any) -> str:
        from dosbox_voice.benchmark import words

        self.raw_transcript = self._transcriber.transcribe(samples, **kwargs)
        return self._corrections.get(" ".join(words(self.raw_transcript)), self.raw_transcript)

    def close(self) -> None:
        self._corrections.clear()
        self._transcriber.close()
