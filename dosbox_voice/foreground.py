from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dosbox_voice.configuration import DOSBOX_EXECUTABLES


class ForegroundError(RuntimeError):
    """Raised when the foreground process cannot be inspected."""


class TargetNotAllowedError(ForegroundError):
    """Raised when the foreground executable is not allowlisted."""


@dataclass(frozen=True)
class ForegroundProcess:
    pid: int
    executable: str
    path: Path
    window_title: str


class ForegroundInspector(Protocol):
    def current(self) -> ForegroundProcess: ...


class WindowsForegroundInspector:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    def current(self) -> ForegroundProcess:
        if sys.platform != "win32":
            raise ForegroundError("Foreground process detection is supported only on Windows")

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.GetForegroundWindow.argtypes = ()
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = (
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        )
        user32.GetWindowTextW.restype = ctypes.c_int
        kernel32.OpenProcess.argtypes = (
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = (
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        )
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            raise ForegroundError("Windows did not report a foreground window")

        pid = wintypes.DWORD()
        if not user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            raise ForegroundError(_last_error("Could not identify the foreground process"))

        process = kernel32.OpenProcess(
            self.PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            pid.value,
        )
        if not process:
            raise ForegroundError(_last_error(f"Could not open foreground process {pid.value}"))
        try:
            capacity = wintypes.DWORD(32_768)
            path_buffer = ctypes.create_unicode_buffer(capacity.value)
            if not kernel32.QueryFullProcessImageNameW(
                process,
                0,
                path_buffer,
                ctypes.byref(capacity),
            ):
                raise ForegroundError(
                    _last_error(f"Could not read the path for foreground process {pid.value}")
                )
        finally:
            if not kernel32.CloseHandle(process):
                close_error = ForegroundError(
                    _last_error("Could not close the foreground process handle")
                )
                if sys.exc_info()[0] is None:
                    raise close_error

        title_length = user32.GetWindowTextLengthW(hwnd)
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        if title_length:
            user32.GetWindowTextW(hwnd, title_buffer, title_length + 1)
        path = Path(path_buffer.value)
        return ForegroundProcess(pid.value, path.name, path, title_buffer.value)


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = (
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", wintypes.WPARAM),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    )


def dosbox_running() -> bool:
    """Inspect all processes, including minimized and background DOSBox windows."""
    if sys.platform != "win32":
        raise ForegroundError("DOSBox process monitoring is supported only on Windows")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        function = getattr(kernel32, name)
        function.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
        function.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise ForegroundError(_last_error("Could not enumerate DOSBox processes"))
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        available = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while available:
            if entry.szExeFile.casefold() in DOSBOX_EXECUTABLES:
                return True
            available = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ForegroundError(_last_error("Could not read the DOSBox process list"))
        return False
    finally:
        if not kernel32.CloseHandle(snapshot) and sys.exc_info()[0] is None:
            raise ForegroundError(_last_error("Could not close the DOSBox process snapshot"))


class TargetGuard:
    def __init__(
        self,
        allowed_executables: tuple[str, ...],
        inspector: ForegroundInspector | None = None,
    ) -> None:
        self._allowed = frozenset(name.casefold() for name in allowed_executables)
        self._inspector = inspector or WindowsForegroundInspector()

    def require_allowed(self) -> ForegroundProcess:
        process = self._inspector.current()
        if process.executable.casefold() not in self._allowed:
            allowed = ", ".join(sorted(self._allowed))
            raise TargetNotAllowedError(
                f"Foreground process {process.executable!r} is not allowed; expected one of: {allowed}"
            )
        return process

    def inspect(self) -> ForegroundProcess:
        return self._inspector.current()


def _last_error(message: str) -> str:
    code = ctypes.get_last_error()
    detail = os.strerror(code) if code else "unknown Windows error"
    return f"{message}: [WinError {code}] {detail}"
