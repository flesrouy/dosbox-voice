from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from typing import Callable, Protocol

from dosbox_voice.mapping import InputAction, KeyAction, TextAction

ULONG_PTR = wintypes.WPARAM


class MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    )


class KEYBDINPUT(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    )


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = (
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    )


class INPUTUNION(ctypes.Union):
    _fields_ = (
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    )


class INPUT(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = (
        ("type", wintypes.DWORD),
        ("value", INPUTUNION),
    )


class InjectionError(RuntimeError):
    """Raised when keyboard input cannot be injected."""


class InputBackend(Protocol):
    def send_character(self, character: str) -> None: ...

    def send_key(self, key: str, modifiers: tuple[str, ...]) -> None: ...

    def release_pressed_modifiers(self) -> None: ...


class KeyboardInjector:
    def __init__(
        self,
        backend: InputBackend | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._backend = backend or WindowsSendInputBackend()
        self._sleep = sleep

    def inject(self, actions: tuple[InputAction, ...], character_delay_ms: int) -> None:
        delay = character_delay_ms / 1000
        try:
            for action in actions:
                if isinstance(action, TextAction):
                    for character in action.text:
                        self._backend.send_character(character)
                        if delay:
                            self._sleep(delay)
                else:
                    self._backend.send_key(action.key, action.modifiers)
                    if delay:
                        self._sleep(delay)
        finally:
            self._backend.release_pressed_modifiers()

    def release_pressed_modifiers(self) -> None:
        self._backend.release_pressed_modifiers()


class WindowsSendInputBackend:
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008
    MAPVK_VK_TO_VSC_EX = 4

    _VK_KEYS = {
        "BACKSPACE": 0x08,
        "TAB": 0x09,
        "ENTER": 0x0D,
        "SHIFT": 0x10,
        "CTRL": 0x11,
        "ALT": 0x12,
        "ESC": 0x1B,
        "SPACE": 0x20,
        "PAGEUP": 0x21,
        "PAGEDOWN": 0x22,
        "END": 0x23,
        "HOME": 0x24,
        "LEFT": 0x25,
        "UP": 0x26,
        "RIGHT": 0x27,
        "DOWN": 0x28,
        "INSERT": 0x2D,
        "DELETE": 0x2E,
        "WIN": 0x5B,
        **{f"F{number}": 0x6F + number for number in range(1, 13)},
    }
    _SHIFT_STATE = ((1, "SHIFT"), (2, "CTRL"), (4, "ALT"))

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise InjectionError("SendInput injection is supported only on Windows")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._pressed_modifiers: list[int] = []
        self._user32.SendInput.argtypes = (
            wintypes.UINT,
            ctypes.POINTER(INPUT),
            ctypes.c_int,
        )
        self._user32.SendInput.restype = wintypes.UINT
        self._user32.VkKeyScanW.argtypes = (wintypes.WCHAR,)
        self._user32.VkKeyScanW.restype = ctypes.c_short
        self._user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
        self._user32.MapVirtualKeyW.restype = wintypes.UINT

    def send_character(self, character: str) -> None:
        if character == "\n":
            self.send_key("ENTER", ())
            return
        if character == "\t":
            self.send_key("TAB", ())
            return
        if len(character) != 1:
            raise InjectionError(f"Expected one character, received {character!r}")

        encoded = self._user32.VkKeyScanW(character)
        if encoded == -1:
            raise InjectionError(
                f"Character {character!r} cannot be typed with the active Windows keyboard layout"
            )
        virtual_key = encoded & 0xFF
        shift_state = (encoded >> 8) & 0xFF
        modifiers = tuple(name for mask, name in self._SHIFT_STATE if shift_state & mask)
        self._send_virtual_key(virtual_key, modifiers)

    def send_key(self, key: str, modifiers: tuple[str, ...]) -> None:
        if key in self._VK_KEYS:
            self._send_virtual_key(self._VK_KEYS[key], modifiers)
            return
        if len(key) == 1:
            encoded = self._user32.VkKeyScanW(key)
            if encoded == -1:
                raise InjectionError(
                    f"Key {key!r} cannot be typed with the active Windows keyboard layout"
                )
            implied = tuple(
                name for mask, name in self._SHIFT_STATE if ((encoded >> 8) & 0xFF) & mask
            )
            combined = tuple(dict.fromkeys((*modifiers, *implied)))
            self._send_virtual_key(encoded & 0xFF, combined)
            return
        raise InjectionError(f"Unsupported key {key!r}")

    def release_pressed_modifiers(self) -> None:
        while self._pressed_modifiers:
            virtual_key = self._pressed_modifiers.pop()
            self._send_event(virtual_key, key_up=True)

    def _send_virtual_key(self, virtual_key: int, modifiers: tuple[str, ...]) -> None:
        try:
            for modifier in modifiers:
                modifier_key = self._VK_KEYS[modifier]
                self._send_event(modifier_key, key_up=False)
                self._pressed_modifiers.append(modifier_key)
            self._send_event(virtual_key, key_up=False)
            self._send_event(virtual_key, key_up=True)
        finally:
            self.release_pressed_modifiers()

    def _send_event(self, virtual_key: int, *, key_up: bool) -> None:
        scan_code = self._user32.MapVirtualKeyW(virtual_key, self.MAPVK_VK_TO_VSC_EX)
        if not scan_code:
            raise InjectionError(f"No keyboard scan code for virtual key {virtual_key:#x}")
        # SDL-based emulators need physical scan codes, not virtual-key-only events.
        flags = self.KEYEVENTF_SCANCODE
        if scan_code & 0xFF00 == 0xE000:
            flags |= self.KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= self.KEYEVENTF_KEYUP
        keyboard_input = KEYBDINPUT(
            0,
            scan_code & 0xFF,
            flags,
            0,
            0,
        )
        event = INPUT(type=1, ki=keyboard_input)
        sent = self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))
        if sent != 1:
            code = ctypes.get_last_error()
            raise InjectionError(f"SendInput failed for virtual key {virtual_key:#x} (WinError {code})")
