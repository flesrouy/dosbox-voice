from pathlib import Path

import pytest

from dosbox_voice.foreground import (
    ForegroundProcess,
    TargetGuard,
    TargetNotAllowedError,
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
