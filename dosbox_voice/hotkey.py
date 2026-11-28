from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any


class HotkeyError(RuntimeError):
    """Raised when the global hotkey cannot be monitored."""


class HotkeyEventKind(Enum):
    PRESSED = "pressed"
    RELEASED = "released"
    ERROR = "error"


@dataclass(frozen=True)
class HotkeyEvent:
    kind: HotkeyEventKind
    message: str | None = None


class GlobalPushToTalk:
    def __init__(
        self,
        combination: str,
        *,
        suppress: bool,
        keyboard_module: Any = None,
    ) -> None:
        self._combination = combination
        self._suppress = suppress
        self._events: queue.Queue[HotkeyEvent] = queue.Queue()
        self._keyboard: Any = keyboard_module
        self._hook: Any = None
        self._enabled = True
        self._latched = False
        self._lock = threading.Lock()

    def install(self) -> None:
        if self._hook is not None:
            return
        keyboard = self._keyboard
        if keyboard is None:
            try:
                import keyboard
            except ImportError as exc:
                raise HotkeyError(
                    "keyboard is not installed; install project dependencies first"
                ) from exc
        try:
            parsed = keyboard.parse_hotkey(self._combination)
            self._keyboard = keyboard
            if self._suppress:
                self._require_suppressible_single_key(parsed)
                self._hook = keyboard.hook_key(
                    self._combination,
                    self._handle_suppressed_key_event,
                    suppress=True,
                )
            else:
                self._hook = keyboard.hook(
                    self._handle_combination_event,
                    suppress=False,
                )
        except HotkeyError:
            raise
        except Exception as exc:
            raise HotkeyError(
                f"Could not install global hotkey {self._combination!r}: {exc}"
            ) from exc

    def get(self, timeout: float) -> HotkeyEvent | None:
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return None

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
            if not enabled:
                self._drain_events()

    def close(self) -> None:
        hook = self._hook
        self._hook = None
        if hook is not None and self._keyboard is not None:
            try:
                self._keyboard.unhook(hook)
            except Exception as exc:
                raise HotkeyError(f"Could not remove the global hotkey hook: {exc}") from exc

    def _handle_suppressed_key_event(self, event: Any) -> None:
        event_type = getattr(event, "event_type", None)
        if event_type == self._keyboard.KEY_DOWN:
            self._update_latched_state(True)
        elif event_type == self._keyboard.KEY_UP:
            self._update_latched_state(False)
        else:
            self._events.put(
                HotkeyEvent(
                    HotkeyEventKind.ERROR,
                    f"Unexpected event type for {self._combination!r}: {event_type!r}",
                )
            )

    def _handle_combination_event(self, event: Any) -> None:
        del event
        try:
            is_pressed = bool(self._keyboard.is_pressed(self._combination))
        except Exception as exc:
            self._events.put(HotkeyEvent(HotkeyEventKind.ERROR, str(exc)))
            return
        self._update_latched_state(is_pressed)

    def _update_latched_state(self, is_pressed: bool) -> None:
        with self._lock:
            previous = self._latched
            self._latched = is_pressed
            if not self._enabled or previous == is_pressed:
                return
        kind = HotkeyEventKind.PRESSED if is_pressed else HotkeyEventKind.RELEASED
        self._events.put(HotkeyEvent(kind))

    def _require_suppressible_single_key(self, parsed: Any) -> None:
        require_suppressible_single_key(self._combination, parsed)

    def _drain_events(self) -> None:
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return


def require_suppressible_single_key(combination: str, parsed: Any) -> None:
    try:
        is_single_key = len(parsed) == 1 and len(parsed[0]) == 1
    except TypeError as exc:
        raise HotkeyError(
            f"Could not interpret hotkey {combination!r} for selective suppression"
        ) from exc
    if not is_single_key:
        raise HotkeyError(
            "Selective suppression supports one key only. "
            f"Hotkey {combination!r} is a combination or sequence; "
            "set hotkey.suppress = false or configure a single key such as \"f1\"."
        )


def validate_hotkey(combination: str, *, suppress: bool) -> None:
    try:
        import keyboard

        parsed = keyboard.parse_hotkey(combination)
    except (ImportError, ValueError, KeyError) as exc:
        raise HotkeyError(f"Could not parse global hotkey {combination!r}: {exc}") from exc
    if suppress:
        require_suppressible_single_key(combination, parsed)
