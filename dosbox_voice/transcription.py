from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from dosbox_voice.configuration import TranscriptionConfig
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
        model = model_factory(
            str(model_path),
            device=self._config.device,
            compute_type=self._config.compute_type,
        )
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

    def transcribe(self, samples: Any) -> str:
        self.load()
        try:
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
    manager: WhisperModelManager | None = None,
) -> PreparedModel:
    return (manager or WhisperModelManager(config)).prepare(output)
