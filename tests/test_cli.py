from pathlib import Path

from dosbox_voice import cli
from dosbox_voice.transcription import PreparedModel, TranscriptionError


def test_check_config_never_prepares_model(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"

    def unexpected_prepare(*args, **kwargs):
        raise AssertionError("model preparation must not run")

    monkeypatch.setattr(cli, "prepare_configured_model", unexpected_prepare)

    assert cli.main(["--config", str(config_path), "--check-config"]) == 0


def test_prepare_model_reports_success(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr(
        cli,
        "prepare_configured_model",
        lambda config: PreparedModel(
            config.model,
            tmp_path / "snapshot",
            tmp_path / "cache",
            True,
        ),
    )

    assert cli.main(["--config", str(config_path), "--prepare-model"]) == 0


def test_prepare_model_failure_is_nonzero(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"

    def fail_prepare(config):
        raise TranscriptionError("download failed")

    monkeypatch.setattr(cli, "prepare_configured_model", fail_prepare)

    assert cli.main(["--config", str(config_path), "--prepare-model"]) == 1


def test_default_launch_uses_tray_and_preserves_dry_run(tmp_path: Path, monkeypatch) -> None:
    from dosbox_voice import tray

    calls = []
    monkeypatch.setattr(
        tray, "run_tray",
        lambda config, path, **kwargs: calls.append((config, path, kwargs)),
    )
    path = tmp_path / "config.toml"
    assert cli.main(["--config", str(path), "--dry-run"]) == 0
    config, used_path, options = calls[0]
    assert config.injection.dry_run
    assert used_path == path
    assert options["force_dry_run"]


def test_console_launch_does_not_initialize_tray(tmp_path: Path, monkeypatch) -> None:
    from dosbox_voice import tray

    calls = []

    class ConsoleApp:
        def __init__(self, config):
            calls.append(config)

        def run(self):
            calls.append("run")

    def unexpected_tray(*args, **kwargs):
        raise AssertionError("tray must not start")

    monkeypatch.setattr(cli, "VoiceApp", ConsoleApp)
    monkeypatch.setattr(tray, "run_tray", unexpected_tray)
    assert cli.main(["--config", str(tmp_path / "config.toml"), "--console"]) == 0
    assert calls[-1] == "run"


def test_tray_failure_returns_nonzero(tmp_path: Path, monkeypatch) -> None:
    from dosbox_voice import tray

    def fail(*args, **kwargs):
        raise tray.TrayError("desktop unavailable")

    monkeypatch.setattr(tray, "run_tray", fail)
    assert cli.main(["--config", str(tmp_path / "config.toml")]) == 1
