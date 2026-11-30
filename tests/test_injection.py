import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dosbox_voice.injection import (
    HARDWAREINPUT,
    INPUT,
    INPUTUNION,
    KEYBDINPUT,
    MOUSEINPUT,
    InjectionError,
    KeyboardInjector,
    WindowsSendInputBackend,
)
from dosbox_voice.mapping import KeyAction, TextAction


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def send_character(self, character: str) -> None:
        self.calls.append(("character", character))

    def send_key(self, key: str, modifiers: tuple[str, ...]) -> None:
        self.calls.append(("key", key, modifiers))

    def release_pressed_modifiers(self) -> None:
        self.calls.append(("release",))


def test_injector_uses_backend_without_native_input() -> None:
    backend = FakeBackend()
    injector = KeyboardInjector(backend=backend, sleep=lambda _: None)

    injector.inject(
        (TextAction("hi"), KeyAction("S", ("CTRL",)), KeyAction("ENTER")),
        character_delay_ms=0,
    )

    assert backend.calls == [
        ("character", "h"),
        ("character", "i"),
        ("key", "S", ("CTRL",)),
        ("key", "ENTER", ()),
        ("release",),
    ]


def test_win32_input_structures_match_native_architecture() -> None:
    is_64_bit = ctypes.sizeof(ctypes.c_void_p) == 8

    assert ctypes.sizeof(KEYBDINPUT) == (24 if is_64_bit else 16)
    assert ctypes.sizeof(MOUSEINPUT) == (32 if is_64_bit else 24)
    assert ctypes.sizeof(HARDWAREINPUT) == 8
    assert ctypes.sizeof(INPUTUNION) == (32 if is_64_bit else 24)
    assert ctypes.sizeof(INPUT) == (40 if is_64_bit else 28)
    assert INPUT.value.offset == (8 if is_64_bit else 4)


@pytest.fixture
def native_backend(monkeypatch):
    events = []

    def send_input(count, pointer, size):
        event = ctypes.cast(pointer, ctypes.POINTER(INPUT)).contents
        events.append((event.ki.wVk, event.ki.wScan, event.ki.dwFlags))
        return 1

    user32 = SimpleNamespace(
        SendInput=Mock(side_effect=send_input),
        VkKeyScanW=Mock(side_effect=lambda char: {
            "a": 0x41, "A": 0x0141, "?": 0x01BF,
        }.get(char, -1)),
        MapVirtualKeyW=Mock(side_effect=lambda key, mode: {
            0x41: 0x1E, 0x10: 0x2A, 0xBF: 0x35, 0x0D: 0x1C,
            0x27: 0xE04D, 0x11: 0x1D, 0x12: 0x38, 0x5B: 0xE05B,
        }.get(key, 0)),
    )
    monkeypatch.setattr("dosbox_voice.injection.sys.platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=user32))
    return WindowsSendInputBackend(), user32, events


@pytest.mark.parametrize(("character", "expected"), [
    ("a", [(0, 0x1E, 0x08), (0, 0x1E, 0x0A)]),
    ("A", [(0, 0x2A, 0x08), (0, 0x1E, 0x08), (0, 0x1E, 0x0A), (0, 0x2A, 0x0A)]),
    ("?", [(0, 0x2A, 0x08), (0, 0x35, 0x08), (0, 0x35, 0x0A), (0, 0x2A, 0x0A)]),
])
def test_native_characters_include_scan_codes_and_layout_modifiers(native_backend, character, expected):
    backend, user32, events = native_backend

    backend.send_character(character)

    assert events == expected
    user32.VkKeyScanW.assert_called_once_with(character)
    assert all(call.args[1] == 4 for call in user32.MapVirtualKeyW.call_args_list)


@pytest.mark.parametrize(("key", "scan", "flags"), [
    ("ENTER", 0x1C, 0x08),
    ("RIGHT", 0x4D, 0x09),
    ("WIN", 0x5B, 0x09),
])
def test_native_named_keys_preserve_extended_scan_codes(native_backend, key, scan, flags):
    backend, _, events = native_backend

    backend.send_key(key, ())

    assert events == [(0, scan, flags), (0, scan, flags | 0x02)]


def test_unmapped_scan_code_fails_explicitly_and_releases_modifiers(native_backend):
    backend, _, events = native_backend

    with pytest.raises(InjectionError, match="scan code"):
        backend.send_key("F1", ("CTRL",))

    assert events == [(0, 0x1D, 0x08), (0, 0x1D, 0x0A)]


def test_failed_native_send_reports_error_and_releases_modifiers(native_backend, monkeypatch):
    backend, user32, events = native_backend
    send_input = user32.SendInput.side_effect

    def fail_letter(count, pointer, size):
        event = ctypes.cast(pointer, ctypes.POINTER(INPUT)).contents
        if event.ki.wScan == 0x1E:
            return 0
        return send_input(count, pointer, size)

    user32.SendInput.side_effect = fail_letter
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5)

    with pytest.raises(InjectionError, match="SendInput.*WinError 5"):
        backend.send_character("A")

    assert events == [(0, 0x2A, 0x08), (0, 0x2A, 0x0A)]
