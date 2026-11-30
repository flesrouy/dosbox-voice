from pathlib import Path

import pytest

from dosbox_voice.configuration import DEFAULT_CONFIG_TEXT, ConfigError, load_config
from dosbox_voice.hotkey import HotkeyError
from dosbox_voice.mapping import SequenceParseError
from dosbox_voice.settings import build_settings_text, save_settings


def test_settings_round_trip_preserves_comments_and_unknown_tables(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    original = DEFAULT_CONFIG_TEXT + '\n[custom]\nlabel = "keep me"\n'
    path.write_text(original, encoding="utf-8")
    text, config = build_settings_text(
        original,
        {
            "audio": {"device": 2, "pre_record_enabled": True, "pre_record_ms": 500},
            "injection": {
                "dry_run": True, "character_delay_ms": 24, "spoken_punctuation": True,
                "keep_final_period": False, "press_enter": False,
            },
            "target": {"allowed_executables": ["notepad.exe"]},
        },
        '"say hello" = "hello<ENTER>"\n',
    )
    save_settings(path, original, text)

    assert "# DOSBox Voice configuration" in text
    assert '[custom]\nlabel = "keep me"' in text
    assert config == load_config(path).config
    assert config.audio.device == 2
    assert config.audio.pre_record_enabled and config.audio.pre_record_ms == 500
    assert config.injection.dry_run is True
    assert config.injection.spoken_punctuation
    assert not config.injection.keep_final_period and not config.injection.press_enter
    assert config.phrases == {"say hello": "hello<ENTER>"}
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("values", "phrases", "error"),
    [
        ({"transcription": {"beam_size": 0}}, "", ConfigError),
        ({"target": {"allowed_executables": []}}, "", ConfigError),
        ({"audio": {"minimum_seconds": float("nan")}}, "", ConfigError),
        ({"audio": {"pre_record_ms": 2001}}, "", ConfigError),
        ({"hotkey": {"combination": "ctrl+alt+space"}}, "", HotkeyError),
        ({}, '"oops" = "<INVALID_KEY>"', SequenceParseError),
        ({}, '"bad" = ', ConfigError),
        ({}, '[target]\nallowed_executables = ["other.exe"]', ConfigError),
    ],
)
def test_invalid_settings_are_rejected(values, phrases, error) -> None:
    with pytest.raises(error):
        build_settings_text(DEFAULT_CONFIG_TEXT, values, phrases)


def test_unsuppressed_combination_can_be_saved() -> None:
    _, config = build_settings_text(
        DEFAULT_CONFIG_TEXT,
        {"hotkey": {"combination": "ctrl+alt+space", "suppress": False}},
        "",
    )
    assert config.hotkey.suppress is False
    assert config.phrases == {}


@pytest.mark.parametrize("key", ["f1", "ctrl+f8", "not-a-real-key"])
def test_miss_shortcut_is_validated_before_saving(key):
    with pytest.raises(HotkeyError):
        build_settings_text(DEFAULT_CONFIG_TEXT, {"hotkey": {"flag_miss": key}}, "")


def test_miss_shortcut_can_be_disabled():
    _, config = build_settings_text(DEFAULT_CONFIG_TEXT, {"hotkey": {"flag_miss": ""}}, "")
    assert config.hotkey.flag_miss == ""


def test_retained_phrase_comments_are_preserved() -> None:
    original = DEFAULT_CONFIG_TEXT.replace(
        'inventory = "i<ENTER>"', '# Inventory shortcut\ninventory = "i<ENTER>" # keep',
    )
    text, _ = build_settings_text(original, {}, 'inventory = "items<ENTER>"')
    assert "# Inventory shortcut" in text
    assert 'inventory = "items<ENTER>" # keep' in text


def test_external_edits_are_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("external change", encoding="utf-8")

    with pytest.raises(ConfigError, match="changed outside"):
        save_settings(path, DEFAULT_CONFIG_TEXT, DEFAULT_CONFIG_TEXT)

    assert path.read_text(encoding="utf-8") == "external change"


def test_failed_atomic_save_leaves_original_intact(tmp_path: Path, monkeypatch) -> None:
    from dosbox_voice import settings

    path = tmp_path / "config.toml"
    path.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")

    def fail_replace(*args):
        raise PermissionError("file locked")

    monkeypatch.setattr(settings.os, "replace", fail_replace)
    with pytest.raises(ConfigError, match="file locked"):
        save_settings(path, DEFAULT_CONFIG_TEXT, "new")
    assert path.read_text(encoding="utf-8") == DEFAULT_CONFIG_TEXT
    assert list(tmp_path.iterdir()) == [path]
