from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tomlkit

from dosbox_voice.audio import AudioClip
from dosbox_voice.benchmark import score, words
from dosbox_voice.configuration import ConfigError, TranscriptionConfig, parse_config_text
from dosbox_voice.tempo_diagnostics import TempoLabel


class FailureRecordingError(RuntimeError):
    """A review example could not be saved, verified or opened."""


@dataclass(frozen=True)
class FailureRecording:
    clip: AudioClip
    transcript: str
    profile: TranscriptionConfig
    error: str = ""
    reference: str = ""
    key: str | None = None
    tempo: TempoLabel | None = None
    needs_review: bool = False


def recording_diagnostics(clip: AudioClip) -> str:
    audio = np.asarray(clip.samples)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise FailureRecordingError("Recording must contain finite mono audio.")
    if not isinstance(clip.sample_rate, int) or isinstance(clip.sample_rate, bool) or not 8000 <= clip.sample_rate <= 192000:
        raise FailureRecordingError("Recording sample rate must be between 8000 and 192000 Hz.")
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(audio)))
    level = lambda value: f"{20 * math.log10(value):.1f} dBFS" if value else "silence"
    warnings = []
    if np.any(np.abs(audio) >= 0.999):
        warnings.append("possible clipping: lower microphone gain")
    if rms < 0.01:
        warnings.append("low level: check microphone distance/gain")
    edge = max(1, clip.sample_rate // 20)
    if any(float(np.sqrt(np.mean(part.astype(np.float64) ** 2))) > max(0.005, rms * 0.5)
           for part in (audio[:edge], audio[-edge:])):
        warnings.append("sound at clip boundary: possible cutoff; hold the key before/after speech")
    return (
        f"{len(audio) / clip.sample_rate:.2f}s / {clip.sample_rate} Hz / "
        f"peak {level(peak)} / average {level(rms)}\n"
        + ("; ".join(warnings) if warnings else "No obvious level/boundary warning.")
        + " These are indicators, not a diagnosis."
    )


class FailureRecordingStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "dosbox-voice" / "failure-recordings"
        if self.root.is_symlink():
            raise FailureRecordingError("Recording folder must not be a symbolic link.")
        self.root = self.root.resolve()

    def _paths(self, key: str) -> tuple[Path, Path]:
        if not re.fullmatch(r"[0-9a-f]{32}", key):
            raise FailureRecordingError("Invalid recording identifier.")
        paths = self.root / f"{key}.json", self.root / f"{key}.wav"
        if any(path.is_symlink() for path in paths):
            raise FailureRecordingError("Recording files must not be symbolic links.")
        return paths

    def _write(self, path: Path, data: dict[str, Any]) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        except (OSError, ValueError) as exc:
            raise FailureRecordingError(f"Could not save recording metadata: {exc}") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def metadata(self, key: str) -> dict[str, Any]:
        path, _ = self._paths(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict) or data.get("schema") != 1 or data.get("key") != key
                or not isinstance(data.get("reference"), str)
                or type(data.get("needs_review", False)) is not bool
                or (data["reference"] != "" if data.get("needs_review", False) else not words(data["reference"]))
                or len(data["reference"]) > 1000 or not isinstance(data.get("transcript"), str)
                or len(data["transcript"]) > 8000 or not isinstance(data.get("error"), str)
                or not isinstance(data.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", data["sha256"])
                or not isinstance(data.get("results"), list)
            ):
                raise FailureRecordingError(f"Invalid recording metadata: {key}")
            parse_config_text(tomlkit.dumps({"transcription": data["profile"]}))
            if data.get("tempo") is not None:
                TempoLabel.parse(data["tempo"])
            for result in data["results"]:
                if (
                    not isinstance(result, dict) or not isinstance(result.get("transcript"), str)
                    or len(result["transcript"]) > 8000 or not isinstance(result.get("error"), str)
                    or not isinstance(result.get("profile"), dict)
                    or not isinstance(result.get("seconds"), (int, float))
                    or not math.isfinite(result["seconds"]) or result["seconds"] < 0
                ):
                    raise FailureRecordingError("Invalid replay result metadata.")
                parse_config_text(tomlkit.dumps({"transcription": result["profile"]}))
            return data
        except (OSError, ValueError, TypeError, KeyError, ConfigError) as exc:
            raise FailureRecordingError(f"Could not read recording {key}: {exc}") from exc

    def keys(self) -> list[str]:
        try:
            return [path.stem for path in sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)]
        except OSError as exc:
            raise FailureRecordingError(f"Could not list recordings: {exc}") from exc

    def load(self, key: str) -> FailureRecording:
        data = self.metadata(key)
        _, audio_path = self._paths(key)
        try:
            if audio_path.stat().st_size > 24_000_100:
                raise FailureRecordingError("Recording exceeds the 60-second size limit.")
            if hashlib.sha256(audio_path.read_bytes()).hexdigest() != data["sha256"]:
                raise FailureRecordingError("Recording audio changed or is corrupt.")
            with wave.open(str(audio_path), "rb") as stream:
                rate, count = stream.getframerate(), stream.getnframes()
                if (
                    (stream.getnchannels(), stream.getsampwidth()) != (1, 2)
                    or not 8000 <= rate <= 192000 or not 0 < count <= rate * 60
                ):
                    raise FailureRecordingError("Invalid saved audio format or duration.")
                raw = stream.readframes(count)
            if len(raw) != count * 2:
                raise FailureRecordingError("Saved recording is truncated.")
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            profile = parse_config_text(tomlkit.dumps({"transcription": data["profile"]})).transcription
            return FailureRecording(AudioClip(samples, rate, count / rate), data["transcript"], profile,
                                    data["error"], data["reference"], key,
                                    TempoLabel.parse(data["tempo"]) if data.get("tempo") is not None else None,
                                    data.get("needs_review", False))
        except (OSError, wave.Error, EOFError) as exc:
            raise FailureRecordingError(f"Could not load recording: {exc}") from exc

    def save(self, recording: FailureRecording, reference: str, *, needs_review: bool = False) -> str:
        reference = reference.strip()
        if type(needs_review) is not bool or (reference != "" if needs_review else not words(reference)) or len(reference) > 1000:
            raise FailureRecordingError("Enter the words you actually said (at most 1000 characters).")
        recording_diagnostics(recording.clip)
        tempo = asdict(recording.tempo) if recording.tempo is not None else None
        if tempo is not None:
            try:
                TempoLabel.parse(tempo)
            except ValueError as exc:
                raise FailureRecordingError(str(exc)) from exc
        duration = len(recording.clip.samples) / recording.clip.sample_rate
        if duration > 60:
            raise FailureRecordingError("Failure examples must be at most 60 seconds.")
        if recording.key is not None:
            self.load(recording.key)
            data = self.metadata(recording.key)
            if tempo is not None and tempo != data.get("tempo"):
                raise FailureRecordingError("Existing audio cannot be relabeled as a different tempo attempt.")
            if needs_review:
                raise FailureRecordingError("An existing reviewed example cannot be changed into an unlabeled miss.")
            if data["reference"] != reference or data.get("needs_review", False):
                data["reference"], data["results"] = reference, []
                data["needs_review"] = False
                self._write(self._paths(recording.key)[0], data)
            return recording.key
        key = uuid.uuid4().hex
        path, audio_path = self._paths(key)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            pcm = (np.clip(recording.clip.samples, -1, 1 - 1 / 32768) * 32768).astype("<i2")
            with wave.open(str(audio_path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(recording.clip.sample_rate)
                stream.writeframes(pcm.tobytes())
            self._write(path, {
                "schema": 1, "key": key, "created": datetime.now(timezone.utc).isoformat(),
                "reference": reference, "transcript": recording.transcript,
                "error": recording.error, "profile": asdict(recording.profile),
                "sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(), "results": [],
                **({"tempo": tempo} if tempo is not None else {}),
                **({"needs_review": True} if needs_review else {}),
            })
        except (OSError, wave.Error, FailureRecordingError) as exc:
            audio_path.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            raise FailureRecordingError(f"Could not save failure example: {exc}") from exc
        return key

    def add_result(self, key: str, transcript: str, profile: TranscriptionConfig, seconds: float, error: str = "", assisted_transcript: str = "") -> None:
        data = self.metadata(key)
        data["results"] = (data["results"] + [{
            "transcript": transcript, "profile": asdict(profile), "seconds": seconds,
            "error": error, "created": datetime.now(timezone.utc).isoformat(),
            "assisted_transcript": assisted_transcript,
        }])[-10:]
        self._write(self._paths(key)[0], data)

    def delete(self, key: str) -> None:
        try:
            for path in self._paths(key):
                path.unlink(missing_ok=True)
        except OSError as exc:
            raise FailureRecordingError(f"Could not delete recording: {exc}") from exc

    def save_calibration_round(self, report: dict[str, Any]) -> None:
        folder = self.root.parent / "calibration-progress"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            folder.mkdir(parents=True, exist_ok=True)
            identity = report["profile"]["model"]
            if report["profile"].get("rumble_adapter"):
                identity += ":" + report["profile"]["rumble_adapter"]
            key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            self._write(folder / f"{key}.json", report)
        except OSError as exc:
            raise FailureRecordingError(f"Could not save calibration progress: {exc}") from exc

    def _progress_path(self, profile: TranscriptionConfig, game: str, goal: str) -> Path:
        identity = json.dumps([asdict(profile), game, goal], sort_keys=True)
        folder = self.root.parent / "calibration-progress"
        path = folder / f"session-{hashlib.sha256(identity.encode('utf-8')).hexdigest()}.json"
        if folder.is_symlink() or path.is_symlink():
            raise FailureRecordingError("Calibration progress must not be a symbolic link.")
        return path

    def save_calibration_session(self, profile: TranscriptionConfig, game: str, goal: str, data: dict[str, Any]) -> None:
        path = self._progress_path(profile, game, goal)
        if len(json.dumps(data, allow_nan=False).encode("utf-8")) > 2_000_000:
            raise FailureRecordingError("Calibration progress exceeds its size limit. Start a new collection.")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write(path, data)
        except OSError as exc:
            raise FailureRecordingError(f"Could not save calibration session: {exc}") from exc

    def load_calibration_session(self, profile: TranscriptionConfig, game: str, goal: str) -> dict[str, Any] | None:
        path = self._progress_path(profile, game, goal)
        if not path.exists() and not profile.rumble_adapter:
            legacy_profile = asdict(profile)
            legacy_profile.pop("rumble_adapter")
            identity = json.dumps([legacy_profile, game, goal], sort_keys=True)
            legacy = path.parent / f"session-{hashlib.sha256(identity.encode('utf-8')).hexdigest()}.json"
            if legacy.is_symlink():
                raise FailureRecordingError("Calibration progress must not be a symbolic link.")
            if legacy.exists():
                path = legacy
        try:
            if path.stat().st_size > 2_000_000:
                raise FailureRecordingError("Calibration progress exceeds the size limit.")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise FailureRecordingError("Invalid calibration progress.")
            return data
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise FailureRecordingError(f"Could not load calibration session: {exc}") from exc


def word_error_label(reference: str, transcript: str, error: str = "") -> str:
    return "failed" if error else f"{score(reference, transcript).wer:.1%}"
