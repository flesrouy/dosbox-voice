from types import SimpleNamespace

import pytest

from dosbox_voice.hotkey import GlobalPushToTalk, HotkeyError, HotkeyEventKind


class FakeKeyboard:
    KEY_DOWN = "down"
    KEY_UP = "up"

    def __init__(self) -> None:
        self.hook_key_calls: list[tuple] = []
        self.hook_calls: list[tuple] = []
        self.unhook_calls: list[object] = []
        self.pressed = False

    def parse_hotkey(self, combination: str) -> tuple:
        if combination == "f1":
            return (((59,),),)
        if combination == "f8":
            return (((66,),),)
        if combination == "ctrl+alt+space":
            return (((29,), (56,), (57,)),)
        raise ValueError("unknown key")

    def hook_key(self, key: str, callback: object, suppress: bool) -> object:
        handle = object()
        self.hook_key_calls.append((key, callback, suppress, handle))
        return handle

    def hook(self, callback: object, suppress: bool) -> object:
        handle = object()
        self.hook_calls.append((callback, suppress, handle))
        return handle

    def unhook(self, handle: object) -> None:
        self.unhook_calls.append(handle)

    def is_pressed(self, combination: str) -> bool:
        assert combination == "ctrl+alt+space"
        return self.pressed


def test_suppressed_single_key_uses_selective_key_hook() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, keyboard_module=keyboard)

    hotkey.install()

    assert len(keyboard.hook_key_calls) == 1
    assert keyboard.hook_key_calls[0][0] == "f1"
    assert keyboard.hook_key_calls[0][2] is True
    assert keyboard.hook_calls == []


def test_suppressed_key_reports_one_press_and_release_despite_repeat() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, keyboard_module=keyboard)
    hotkey.install()
    callback = keyboard.hook_key_calls[0][1]

    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    callback(SimpleNamespace(event_type=keyboard.KEY_UP))

    assert hotkey.get(0).kind is HotkeyEventKind.PRESSED
    assert hotkey.get(0).kind is HotkeyEventKind.RELEASED
    assert hotkey.get(0) is None


def test_suppressed_combination_fails_without_installing_any_hook() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk(
        "ctrl+alt+space",
        suppress=True,
        keyboard_module=keyboard,
    )

    with pytest.raises(HotkeyError, match="one key only"):
        hotkey.install()

    assert keyboard.hook_key_calls == []
    assert keyboard.hook_calls == []


def test_unsuppressed_combination_remains_supported() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk(
        "ctrl+alt+space",
        suppress=False,
        keyboard_module=keyboard,
    )
    hotkey.install()
    callback = keyboard.hook_calls[0][0]

    keyboard.pressed = True
    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    keyboard.pressed = False
    callback(SimpleNamespace(event_type=keyboard.KEY_UP))

    assert keyboard.hook_calls[0][1] is False
    assert hotkey.get(0).kind is HotkeyEventKind.PRESSED
    assert hotkey.get(0).kind is HotkeyEventKind.RELEASED


def test_close_removes_the_exact_selective_hook() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, keyboard_module=keyboard)
    hotkey.install()
    handle = keyboard.hook_key_calls[0][3]

    hotkey.close()

    assert keyboard.unhook_calls == [handle]


def test_disabled_monitor_discards_events_and_rearms_cleanly() -> None:
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, keyboard_module=keyboard)
    hotkey.install()
    callback = keyboard.hook_key_calls[0][1]

    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    hotkey.set_enabled(False)
    callback(SimpleNamespace(event_type=keyboard.KEY_UP))
    hotkey.set_enabled(True)
    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    callback(SimpleNamespace(event_type=keyboard.KEY_UP))

    assert hotkey.get(0).kind is HotkeyEventKind.PRESSED
    assert hotkey.get(0).kind is HotkeyEventKind.RELEASED
    assert hotkey.get(0) is None


def test_miss_hotkey_survives_processing_and_does_not_start_recording():
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, flag_miss="f8", keyboard_module=keyboard)
    hotkey.install()
    callback = keyboard.hook_key_calls[1][1]
    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    hotkey.set_enabled(False)
    callback(SimpleNamespace(event_type=keyboard.KEY_DOWN))
    callback(SimpleNamespace(event_type=keyboard.KEY_UP))
    assert hotkey.get(0).kind is HotkeyEventKind.FLAG_MISS
    assert hotkey.get(0) is None
    hotkey.close()
    assert keyboard.unhook_calls == [item[3] for item in keyboard.hook_key_calls]


def test_miss_hotkey_conflict_rejected_before_install():
    keyboard = FakeKeyboard()
    hotkey = GlobalPushToTalk("f1", suppress=True, flag_miss="f1", keyboard_module=keyboard)
    with pytest.raises(HotkeyError, match="overlap"):
        hotkey.install()
    assert not keyboard.hook_key_calls
