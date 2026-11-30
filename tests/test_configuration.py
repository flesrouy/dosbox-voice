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
    assert loaded.config.injection.character_delay_ms == 30
    assert loaded.config.injection.press_enter and loaded.config.injection.spoken_punctuation
    assert not loaded.config.injection.keep_final_period
    assert loaded.config.phrases == {
        "inventory": "i<ENTER>",
        "look around": "look<ENTER>",
        "open parenthesis": "(",
        "close parenthesis": ")",
        "question mark": "?",
        "forward slash": "/",
        "backslash": r"\\",
    }
    from dosbox_voice.configuration import InjectionConfig
    from dosbox_voice.mapping import CommandMapper, TextAction

    assert loaded.config.injection == InjectionConfig()
    assert CommandMapper(loaded.config.phrases).resolve("backslash.").actions == (TextAction("\\"),)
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
spoken_punctuation = false
keep_final_period = true
[phrases]
map = "m<ENTER>"
""",
        encoding="utf-8",
    )

    original = path.read_bytes()
    loaded = load_config(path)
    config = loaded.config
    assert not loaded.created and path.read_bytes() == original

    assert config.hotkey.combination == "f9"
    assert config.hotkey.suppress is False
    assert config.audio.device == 3
    assert config.transcription.language is None
    assert config.transcription.beam_size == 2
    assert config.transcription.vad_filter is True
    assert config.target.allowed_executables == ("custom.exe",)
    assert config.injection.dry_run is True
    assert not config.injection.spoken_punctuation and config.injection.keep_final_period
    assert config.phrases == {"map": "m<ENTER>"}


@pytest.mark.parametrize(("saved_delay", "expected"), [(None, 30), (25, 25), (12, 12), (0, 0)])
def test_typing_delay_defaults_only_when_omitted(tmp_path: Path, saved_delay, expected) -> None:
    path = tmp_path / "config.toml"
    text = "[injection]\npress_enter = false\n"
    if saved_delay is not None:
        text += f"character_delay_ms = {saved_delay}\n"
    path.write_text(text, encoding="utf-8")

    assert load_config(path).config.injection.character_delay_ms == expected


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


def test_pre_record_is_opt_in_and_duration_is_configurable():
    from dosbox_voice.configuration import parse_config_text

    assert not parse_config_text("").audio.pre_record_enabled
    config = parse_config_text("[audio]\npre_record_enabled=true\npre_record_ms=500\n")
    assert config.audio.pre_record_enabled and config.audio.pre_record_ms == 500


@pytest.mark.parametrize("setting", [
    "pre_record_enabled=1", 'pre_record_enabled="true"',
    "pre_record_ms=true", "pre_record_ms=49", "pre_record_ms=2001", "pre_record_ms=300.5",
])
def test_pre_record_settings_reject_invalid_types_and_durations(setting):
    from dosbox_voice.configuration import parse_config_text

    with pytest.raises(ConfigError, match="pre_record"):
        parse_config_text("[audio]\n" + setting)


def test_spoken_punctuation_defaults_on_and_requires_a_boolean():
    from dosbox_voice.configuration import parse_config_text

    assert parse_config_text("").injection.spoken_punctuation
    assert not parse_config_text("[injection]\nspoken_punctuation=false").injection.spoken_punctuation
    for value in ("1", '"yes"'):
        with pytest.raises(ConfigError, match="spoken_punctuation"):
            parse_config_text("[injection]\nspoken_punctuation=" + value)


def test_final_period_defaults_off_and_requires_a_boolean():
    from dosbox_voice.configuration import parse_config_text

    assert not parse_config_text("").injection.keep_final_period
    assert parse_config_text("[injection]\nkeep_final_period=true").injection.keep_final_period
    for value in ("1", '"no"'):
        with pytest.raises(ConfigError, match="keep_final_period"):
            parse_config_text("[injection]\nkeep_final_period=" + value)


def test_missing_config_without_create_is_explicit(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml", create=False)


@pytest.mark.parametrize(("model", "precision"), [("rumble", "float32"), ("moonshine-small", "int8")])
def test_alternative_profiles_validate_before_startup(tmp_path, model, precision):
    path = tmp_path / "config.toml"
    text = f'[transcription]\nmodel = "{model}"\ncompute_type = "{precision}"\n'
    path.write_text(text, encoding="utf-8")
    assert load_config(path).config.transcription.model == model
    for incompatible in (
        'device = "cuda"', 'language = ""', "beam_size = 5",
        "vad_filter = true", 'compute_type = "float16"',
    ):
        if model == "rumble" and incompatible == 'device = "cuda"':
            continue
        prefix = text if not incompatible.startswith("compute_type") else text.split("compute_type")[0]
        path.write_text(prefix + incompatible + "\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="requires device"):
            load_config(path)


@pytest.mark.parametrize(("device", "precision"), [
    ("auto", "auto"), ("cuda", "float32"), ("cuda", "float16"),
    ("cuda", "bfloat16"), ("cpu", "auto"),
])
def test_rumble_accepts_supported_gpu_aware_profiles(tmp_path, device, precision):
    path = tmp_path / "config.toml"
    path.write_text(f'[transcription]\nmodel="rumble"\ndevice="{device}"\ncompute_type="{precision}"\n')
    config = load_config(path).config.transcription
    assert (config.device, config.compute_type) == (device, precision)


def test_vocabulary_context_is_bounded_and_rumble_only(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[transcription]\nmodel="rumble"\ncompute_type="float32"\ncontext="Roger Wilco, access card"\nuse_corrections=true\n')
    config = load_config(path).config.transcription
    assert config.context == "Roger Wilco, access card" and config.use_corrections
    for text in ('context="Roger Wilco"', f'context="{ "x" * 1001 }"'):
        path.write_text("[transcription]\n" + text)
        with pytest.raises(ConfigError, match="context"):
            load_config(path)
