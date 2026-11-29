from __future__ import annotations

import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from dosbox_voice.app import validate_configured_mappings
from dosbox_voice.configuration import AppConfig, ConfigError, parse_config_text
from dosbox_voice.hotkey import validate_hotkey, validate_miss_key


def build_settings_text(
    original: str,
    values: dict[str, dict[str, Any]],
    phrases_text: str,
) -> tuple[str, AppConfig]:
    import tomlkit

    try:
        parsed_phrases = tomllib.loads("[phrases]\n" + phrases_text)
        document = tomlkit.parse(original)
    except ValueError as exc:
        raise ConfigError(f"Invalid settings TOML: {exc}") from exc
    if set(parsed_phrases) != {"phrases"}:
        raise ConfigError("Enter phrase entries only, without additional TOML sections.")
    phrases = parsed_phrases["phrases"]
    for section, options in values.items():
        if section not in document:
            document[section] = tomlkit.table()
        for key, value in options.items():
            document[section][key] = value
    if "phrases" not in document:
        document["phrases"] = tomlkit.table()
    for key in list(document["phrases"]):
        if key not in phrases:
            del document["phrases"][key]
    for key, sequence in phrases.items():
        document["phrases"][key] = sequence
    text = tomlkit.dumps(document)
    config = parse_config_text(text)
    validate_configured_mappings(config)
    validate_hotkey(config.hotkey.combination, suppress=config.hotkey.suppress)
    validate_miss_key(config.hotkey.combination, config.hotkey.flag_miss)
    return text, config


def save_settings(path: Path, original: str, text: str) -> None:
    temporary: Path | None = None
    try:
        if path.read_text(encoding="utf-8") != original:
            raise ConfigError(
                "Configuration changed outside this window. Reload settings before saving."
            )
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise ConfigError(f"Could not save configuration {path}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
