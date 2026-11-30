from __future__ import annotations

import math
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when the configuration is invalid."""


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    device: str | int | None = None
    minimum_seconds: float = 0.15
    pre_record_enabled: bool = False
    pre_record_ms: int = 300


def validate_audio_config(config: AudioConfig) -> None:
    if not isinstance(config.pre_record_enabled, bool):
        raise ConfigError("audio.pre_record_enabled must be a boolean")
    if type(config.pre_record_ms) is not int or not 50 <= config.pre_record_ms <= 2000:
        raise ConfigError("audio.pre_record_ms must be an integer between 50 and 2000 milliseconds")


@dataclass(frozen=True)
class TranscriptionConfig:
    model: str = "tiny.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "en"
    beam_size: int = 1
    vad_filter: bool = False
    context: str = ""
    use_corrections: bool = False
    rumble_adapter: str = ""


ALTERNATIVE_MODELS = {"rumble": "float32", "moonshine-small": "int8"}


def validate_transcription_profile(config: TranscriptionConfig) -> None:
    if not isinstance(config.rumble_adapter, str) or (
        config.rumble_adapter and (config.model != "rumble" or not re.fullmatch(r"[0-9a-f]{32}", config.rumble_adapter))
    ):
        raise ConfigError("Trained Rumble must be a validated 32-character identifier, or blank for the original; other models cannot use it.")
    if not isinstance(config.use_corrections, bool):
        raise ConfigError("transcription.use_corrections must be a boolean")
    if not isinstance(config.context, str) or len(config.context) > 1000:
        raise ConfigError("transcription.context must be a string of at most 1000 characters")
    if config.context.strip() and config.model != "rumble":
        raise ConfigError("Vocabulary context is supported only by rumble; clear it for other models.")
    if config.model not in ALTERNATIVE_MODELS:
        return
    required = ALTERNATIVE_MODELS[config.model]
    if config.model == "rumble":
        if (
            config.device not in ("cpu", "cuda", "auto")
            or config.compute_type not in ("float32", "float16", "bfloat16", "auto")
            or (config.device == "cpu" and config.compute_type not in ("float32", "auto"))
            or config.language != "en" or config.beam_size != 1 or config.vad_filter
        ):
            raise ConfigError("rumble requires device cpu/cuda/auto, CPU float32 or GPU float16/bfloat16/float32 (auto supported), language='en', beam_size=1 and vad_filter=false.")
        return
    if (
        config.device != "cpu" or config.compute_type != required or config.language != "en"
        or config.beam_size != 1 or config.vad_filter
    ):
        raise ConfigError(
            f"{config.model} requires device='cpu', compute_type={required!r}, language='en', "
            "beam_size=1 and vad_filter=false. Beam and VAD options are Whisper-only."
        )


@dataclass(frozen=True)
class HotkeyConfig:
    combination: str = "f1"
    suppress: bool = True
    flag_miss: str = "f8"


DOSBOX_EXECUTABLES = (
    "dosbox.exe", "dosbox-x.exe", "dosbox-x-sdl2.exe",
    "dosbox-x-sdl1.exe", "dosbox-staging.exe", "dosbox_staging.exe",
)


@dataclass(frozen=True)
class TargetConfig:
    allowed_executables: tuple[str, ...] = (*DOSBOX_EXECUTABLES, "notepad.exe")


@dataclass(frozen=True)
class InjectionConfig:
    press_enter: bool = True
    character_delay_ms: int = 30
    dry_run: bool = False
    spoken_punctuation: bool = True
    keep_final_period: bool = False


@dataclass(frozen=True)
class LearningConfig:
    automatic_fine_tuning: bool = True


@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    phrases: dict[str, str] = field(default_factory=dict)
    learning: LearningConfig = field(default_factory=LearningConfig)


@dataclass(frozen=True)
class LoadedConfig:
    config: AppConfig
    path: Path
    created: bool


DEFAULT_CONFIG_TEXT = """# DOSBox Voice configuration
# Run --prepare-model during setup before starting the live app.

[learning]
automatic_fine_tuning = true

[hotkey]
combination = "f1"
suppress = true
flag_miss = "f8"

[audio]
sample_rate = 16000
device = ""
minimum_seconds = 0.15
# Optional rolling RAM buffer; Windows reports the microphone in use while armed.
pre_record_enabled = false
pre_record_ms = 300

[transcription]
model = "tiny.en"
device = "cpu"
compute_type = "int8"
language = "en"
beam_size = 1
vad_filter = false

[target]
allowed_executables = [
  "dosbox.exe",
  "dosbox-x.exe",
  "dosbox-x-sdl2.exe",
  "dosbox-x-sdl1.exe",
  "dosbox-staging.exe",
  "dosbox_staging.exe",
  "notepad.exe",
]

[injection]
press_enter = true
character_delay_ms = 30
dry_run = false
# Optional English punctuation commands inside an utterance; output only.
spoken_punctuation = true
keep_final_period = false

[phrases]
inventory = "i<ENTER>"
"look around" = "look<ENTER>"
"open parenthesis" = "("
"close parenthesis" = ")"
"question mark" = "?"
"forward slash" = "/"
backslash = "\\\\\\\\"
"""


def default_config_path() -> Path:
    app_data = os.environ.get("APPDATA")
    if app_data:
        return Path(app_data) / "dosbox-voice" / "config.toml"
    return Path.home() / ".config" / "dosbox-voice" / "config.toml"


def ensure_default_config(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as config_file:
            config_file.write(DEFAULT_CONFIG_TEXT)
    except FileExistsError:
        return False
    return True


def load_config(path: Path | None = None, *, create: bool = True) -> LoadedConfig:
    resolved_path = (path or default_config_path()).expanduser().resolve()
    created = ensure_default_config(resolved_path) if create else False

    try:
        with resolved_path.open("rb") as config_file:
            raw = tomllib.load(config_file)
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {resolved_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {resolved_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration {resolved_path}: {exc}") from exc

    return LoadedConfig(_parse_config(raw), resolved_path, created)


def parse_config_text(text: str) -> AppConfig:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML: {exc}") from exc
    return _parse_config(raw)


def _parse_config(raw: dict[str, Any]) -> AppConfig:
    audio = _section(raw, "audio")
    transcription = _section(raw, "transcription")
    hotkey = _section(raw, "hotkey")
    target = _section(raw, "target")
    injection = _section(raw, "injection")
    phrases = _section(raw, "phrases")
    learning = _section(raw, "learning")

    sample_rate = _integer(audio, "sample_rate", 16_000, minimum=8_000)
    minimum_seconds = _number(audio, "minimum_seconds", 0.15, minimum=0.0)
    audio_device = audio.get("device")
    if audio_device == "":
        audio_device = None
    if isinstance(audio_device, bool) or (
        audio_device is not None and not isinstance(audio_device, (str, int))
    ):
        raise ConfigError("audio.device must be a device name, device number, or empty")
    audio_config = AudioConfig(
        sample_rate, audio_device, minimum_seconds,
        _boolean(audio, "pre_record_enabled", False),
        _integer(audio, "pre_record_ms", 300, minimum=50),
    )
    validate_audio_config(audio_config)

    model = _string(transcription, "model", "tiny.en")
    stt_device = _string(transcription, "device", "cpu")
    compute_type = _string(transcription, "compute_type", "int8")
    language_value = transcription.get("language", "en")
    if language_value == "":
        language_value = None
    if language_value is not None and not isinstance(language_value, str):
        raise ConfigError("transcription.language must be a string or empty")
    beam_size = _integer(transcription, "beam_size", 1, minimum=1)
    vad_filter = _boolean(transcription, "vad_filter", False)
    context = transcription.get("context", "")
    use_corrections = _boolean(transcription, "use_corrections", False)
    rumble_adapter = transcription.get("rumble_adapter", "")
    profile = TranscriptionConfig(model, stt_device, compute_type, language_value, beam_size, vad_filter, context, use_corrections, rumble_adapter)
    validate_transcription_profile(profile)

    combination = _string(hotkey, "combination", "f1")
    suppress = _boolean(hotkey, "suppress", True)
    flag_miss = hotkey.get("flag_miss", "f8")
    if not isinstance(flag_miss, str):
        raise ConfigError("hotkey.flag_miss must be a single key, or empty to disable.")
    flag_miss = flag_miss.strip()
    allowed_raw = target.get(
        "allowed_executables",
        [
            "dosbox.exe",
            "dosbox-x.exe",
            "dosbox-x-sdl2.exe",
            "dosbox-x-sdl1.exe",
            "dosbox-staging.exe",
            "dosbox_staging.exe",
            "notepad.exe",
        ],
    )
    if not isinstance(allowed_raw, list) or not allowed_raw:
        raise ConfigError("target.allowed_executables must be a non-empty array")
    if not all(isinstance(item, str) and item.strip() for item in allowed_raw):
        raise ConfigError("Every target.allowed_executables value must be a non-empty string")
    allowed = tuple(dict.fromkeys(item.strip().casefold() for item in allowed_raw))

    press_enter = _boolean(injection, "press_enter", True)
    delay = _integer(injection, "character_delay_ms", 30, minimum=0)
    dry_run = _boolean(injection, "dry_run", False)
    spoken_punctuation = _boolean(injection, "spoken_punctuation", True)
    keep_final_period = _boolean(injection, "keep_final_period", False)

    phrase_map: dict[str, str] = {}
    for phrase, sequence in phrases.items():
        if not isinstance(phrase, str) or not phrase.strip():
            raise ConfigError("Phrase mapping names must be non-empty strings")
        if not isinstance(sequence, str):
            raise ConfigError(f"Phrase mapping {phrase!r} must contain a string sequence")
        phrase_map[phrase] = sequence

    return AppConfig(
        audio=audio_config,
        transcription=profile,
        hotkey=HotkeyConfig(combination, suppress, flag_miss),
        target=TargetConfig(allowed),
        injection=InjectionConfig(press_enter, delay, dry_run, spoken_punctuation, keep_final_period),
        phrases=phrase_map,
        learning=LearningConfig(_boolean(learning, "automatic_fine_tuning", True)),
    )


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a TOML table")
    return value


def _string(section: dict[str, Any], key: str, default: str) -> str:
    value = section.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a non-empty string")
    return value.strip()


def _integer(
    section: dict[str, Any],
    key: str,
    default: int,
    *,
    minimum: int,
) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{key} must be an integer greater than or equal to {minimum}")
    return value


def _number(
    section: dict[str, Any],
    key: str,
    default: float,
    *,
    minimum: float,
) -> float:
    value = section.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ConfigError(f"{key} must be a number greater than or equal to {minimum}")
    return float(value)


def _boolean(section: dict[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false")
    return value
