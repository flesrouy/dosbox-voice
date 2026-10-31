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
