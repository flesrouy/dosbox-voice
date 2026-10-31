from pathlib import Path

import pytest

from dosbox_voice.configuration import ConfigError, load_config


def test_creates_and_loads_default_config(tmp_path: Path) -> None:
    path = tmp_path / "settings" / "config.toml"

    loaded = load_config(path)

    assert loaded.created is True
    assert loaded.path == path.resolve()
    assert loaded.config.transcription.model == "tiny.en"
    assert loaded.config.transcription.device == "cpu"
    assert loaded.config.transcription.compute_type == "int8"
    assert loaded.config.transcription.beam_size == 1
    assert loaded.config.transcription.vad_filter is False
    assert loaded.config.hotkey.combination == "f1"
    assert loaded.config.hotkey.suppress is True
    assert loaded.config.target.allowed_executables == (
        "dosbox.exe",
        "dosbox-x.exe",
        "dosbox-x-sdl2.exe",
        "dosbox-x-sdl1.exe",
        "dosbox-staging.exe",
        "dosbox_staging.exe",
        "notepad.exe",
    )


def test_loads_custom_values(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        """
[hotkey]
combination = "f9"
suppress = false
[audio]
sample_rate = 22050
device = 3
minimum_seconds = 0.25
[transcription]
model = "small.en"
device = "cpu"
compute_type = "int8"
language = ""
beam_size = 2
vad_filter = true
[target]
allowed_executables = ["CUSTOM.EXE", "custom.exe"]
[injection]
press_enter = false
character_delay_ms = 0
dry_run = true
[phrases]
map = "m<ENTER>"
""",
        encoding="utf-8",
    )

    config = load_config(path).config

    assert config.hotkey.combination == "f9"
    assert config.hotkey.suppress is False
    assert config.audio.device == 3
    assert config.transcription.language is None
    assert config.transcription.beam_size == 2
    assert config.transcription.vad_filter is True
    assert config.target.allowed_executables == ("custom.exe",)
    assert config.injection.dry_run is True
    assert config.phrases == {"map": "m<ENTER>"}


def test_rejects_invalid_executable_list(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[target]\nallowed_executables = []\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="non-empty array"):
        load_config(path)


def test_rejects_invalid_beam_size(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[transcription]\nbeam_size = 0\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="beam_size"):
        load_config(path)


def test_missing_config_without_create_is_explicit(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml", create=False)
