import ctypes

from dosbox_voice.injection import (
    HARDWAREINPUT,
    INPUT,
    INPUTUNION,
    KEYBDINPUT,
    MOUSEINPUT,
    KeyboardInjector,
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
