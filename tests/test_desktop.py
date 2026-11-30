from pathlib import Path

from dosbox_voice import desktop


def configure_desktop(tmp_path: Path, monkeypatch):
    log = tmp_path / "logs" / "application.log"
    messages = []
    monkeypatch.setattr(desktop, "desktop_log_path", lambda: log)
    monkeypatch.setattr(desktop, "show_message", lambda text, **kwargs: messages.append((text, kwargs["error"])))
    return log, messages


def test_desktop_logs_startup_and_reports_failure(tmp_path, monkeypatch):
    log, messages = configure_desktop(tmp_path, monkeypatch)

    def fail(args):
        print("ERROR: Invalid configuration")
        return 2

    monkeypatch.setattr(desktop.cli, "main", fail)
    assert desktop.run_desktop([]) == 2
    assert "Invalid configuration" in log.read_text(encoding="utf-8")
    assert messages == [(f"DOSBox Voice exited with code 2.\n\nOpen this log for the startup error:\n{log}", True)]


def test_unhandled_desktop_failure_is_logged_and_visible(tmp_path, monkeypatch):
    log, messages = configure_desktop(tmp_path, monkeypatch)

    def fail(args):
        raise RuntimeError("Unexpected startup failure")

    monkeypatch.setattr(desktop.cli, "main", fail)
    assert desktop.run_desktop([]) == 1
    assert "Unexpected startup failure" in log.read_text(encoding="utf-8")
    assert messages[0][1] is True


def test_desktop_preparation_remains_explicit(tmp_path, monkeypatch):
    _, messages = configure_desktop(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(desktop.cli, "main", lambda args: calls.append(args) or 0)
    assert desktop.run_desktop(["--dry-run"]) == 0
    assert calls == [["--dry-run"]]
    assert messages == []


def test_config_check_results_are_visible_without_console(tmp_path, monkeypatch):
    _, messages = configure_desktop(tmp_path, monkeypatch)

    def check(args):
        print("Configuration valid")
        return 0

    monkeypatch.setattr(desktop.cli, "main", check)
    assert desktop.run_desktop(["--check-config"]) == 0
    assert "Configuration valid" in messages[0][0]
    assert messages[0][1] is False


def test_log_creation_failure_is_visible(tmp_path, monkeypatch):
    log, messages = configure_desktop(tmp_path, monkeypatch)
    log.parent.write_text("not a directory", encoding="utf-8")
    assert desktop.run_desktop([]) == 1
    assert "Could not start" in messages[0][0]
    assert messages[0][1] is True


def test_console_output_is_logged_and_errors_never_open_dialogs(tmp_path, monkeypatch):
    import io

    log, messages = configure_desktop(tmp_path, monkeypatch)
    output = io.StringIO()
    monkeypatch.setattr(desktop, "open_console", lambda stack: (output, output))

    def check(args):
        print("ERROR: diagnostic")
        return 2

    monkeypatch.setattr(desktop.cli, "main", check)
    assert desktop.run_desktop(["--console", "--check-config"]) == 2
    assert "ERROR: diagnostic" in log.read_text(encoding="utf-8")
    assert "ERROR: diagnostic" in output.getvalue()
    assert not messages


def test_speech_worker_entrypoint_bypasses_gui_and_regular_startup(tmp_path, monkeypatch):
    from dosbox_voice import speech_worker

    log, messages = configure_desktop(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(speech_worker, "run_worker", lambda port: calls.append(port) or 0)
    monkeypatch.setattr(desktop.cli, "main", lambda args: calls.append("unexpected CLI"))
    assert desktop.run_desktop(["--speech-worker", "1234"]) == 0
    assert calls == [1234] and messages == []
    assert not log.exists()
