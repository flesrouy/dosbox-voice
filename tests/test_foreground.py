from pathlib import Path
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dosbox_voice.foreground import (
    ForegroundProcess,
    TargetGuard,
    TargetNotAllowedError,
    ForegroundError,
    PROCESSENTRY32W,
    dosbox_running,
)


class FakeInspector:
    def __init__(self, executable: str) -> None:
        self.process = ForegroundProcess(
            pid=42,
            executable=executable,
            path=Path(f"C:/Games/{executable}"),
            window_title="DOSBox",
        )

    def current(self) -> ForegroundProcess:
        return self.process


def test_target_guard_allows_case_insensitive_exact_name() -> None:
    guard = TargetGuard(("dosbox-x.exe",), FakeInspector("DOSBox-X.exe"))
    assert guard.require_allowed().pid == 42


def test_target_guard_rejects_non_allowlisted_process() -> None:
    guard = TargetGuard(("dosbox.exe",), FakeInspector("notepad.exe"))
    with pytest.raises(TargetNotAllowedError, match="not allowed"):
        guard.require_allowed()


@pytest.mark.parametrize(("names", "expected"), [
    (["explorer.exe", "Notepad.exe"], False),
    (["other-dosbox.exe", "dosbox.exe.bak"], False),
    (["explorer.exe", "DOSBOX.EXE", "dosbox-x.exe"], True),
    (["dosbox-staging.exe"], True),
])
def test_dosbox_process_scan_checks_all_exact_names_and_closes_snapshot(monkeypatch, names, expected):
    entries = iter(names)

    def next_entry(handle, pointer):
        name = next(entries, None)
        if name is None:
            return False
        ctypes.cast(pointer, ctypes.POINTER(PROCESSENTRY32W)).contents.szExeFile = name
        return True

    kernel = SimpleNamespace(
        CreateToolhelp32Snapshot=Mock(return_value=123),
        Process32FirstW=Mock(side_effect=next_entry),
        Process32NextW=Mock(side_effect=next_entry),
        CloseHandle=Mock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 18)
    assert dosbox_running() is expected
    kernel.CloseHandle.assert_called_once_with(123)


def test_dosbox_process_scan_reports_failure_instead_of_false_absence(monkeypatch):
    kernel = SimpleNamespace(
        CreateToolhelp32Snapshot=Mock(return_value=123),
        Process32FirstW=Mock(return_value=False), Process32NextW=Mock(),
        CloseHandle=Mock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)
    with pytest.raises(ForegroundError, match="Could not read"):
        dosbox_running()
    kernel.CloseHandle.assert_called_once_with(123)
