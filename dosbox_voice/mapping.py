from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


class SequenceParseError(ValueError):
    """Raised when a configured phrase sequence is invalid."""


@dataclass(frozen=True)
class TextAction:
    text: str


@dataclass(frozen=True)
class KeyAction:
    key: str
    modifiers: tuple[str, ...] = ()


InputAction = TextAction | KeyAction

_MODIFIER_ALIASES = {
    "CONTROL": "CTRL",
    "CTRL": "CTRL",
    "SHIFT": "SHIFT",
    "ALT": "ALT",
    "WINDOWS": "WIN",
    "WIN": "WIN",
}
_MODIFIER_ORDER = ("CTRL", "SHIFT", "ALT", "WIN")
_NAMED_KEYS = {
    "ENTER",
    "ESC",
    "TAB",
    "BACKSPACE",
    "DELETE",
    "INSERT",
    "HOME",
    "END",
    "PAGEUP",
    "PAGEDOWN",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "SPACE",
    *(f"F{number}" for number in range(1, 13)),
}


@dataclass(frozen=True)
class MappingResult:
    transcript: str
    matched_phrase: str | None
    actions: tuple[InputAction, ...]


class CommandMapper:
    def __init__(self, phrases: dict[str, str]) -> None:
        self._phrases: dict[str, tuple[str, tuple[InputAction, ...]]] = {}
        for spoken_phrase, sequence in phrases.items():
            normalized = normalize_phrase(spoken_phrase)
            if not normalized:
                raise SequenceParseError("Phrase mapping names cannot normalize to an empty value")
            if normalized in self._phrases:
                original = self._phrases[normalized][0]
                raise SequenceParseError(
                    f"Phrase mappings {original!r} and {spoken_phrase!r} normalize to the same phrase"
                )
            self._phrases[normalized] = (spoken_phrase, parse_sequence(sequence))

    def resolve(self, transcript: str) -> MappingResult:
        cleaned = normalize_transcript(transcript)
        match = self._phrases.get(normalize_phrase(cleaned))
        if match is not None:
            original, actions = match
            return MappingResult(cleaned, original, actions)
        actions: tuple[InputAction, ...] = (TextAction(cleaned),) if cleaned else ()
        return MappingResult(cleaned, None, actions)


def normalize_transcript(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_phrase(value: str) -> str:
    return normalize_transcript(value).casefold().rstrip(" .,!?:;")


def parse_sequence(sequence: str) -> tuple[InputAction, ...]:
    actions: list[InputAction] = []
    text: list[str] = []
    index = 0

    def flush_text() -> None:
        if text:
            actions.append(TextAction("".join(text)))
            text.clear()

    while index < len(sequence):
        character = sequence[index]
        if character == "\\" and index + 1 < len(sequence):
            escaped = sequence[index + 1]
            if escaped in "\\<>":
                text.append(escaped)
                index += 2
                continue
        if character != "<":
            text.append(character)
            index += 1
            continue

        end = sequence.find(">", index + 1)
        if end == -1:
            raise SequenceParseError(f"Unclosed key token at character {index}")
        flush_text()
        token = sequence[index + 1 : end].strip()
        actions.append(_parse_key_token(token))
        index = end + 1

    flush_text()
    return tuple(actions)


def append_enter_if_missing(actions: tuple[InputAction, ...]) -> tuple[InputAction, ...]:
    if actions and isinstance(actions[-1], KeyAction) and actions[-1].key == "ENTER":
        return actions
    return (*actions, KeyAction("ENTER"))


def describe_actions(actions: tuple[InputAction, ...]) -> str:
    parts: list[str] = []
    for action in actions:
        if isinstance(action, TextAction):
            parts.append(repr(action.text))
        else:
            parts.append(f"<{'+'.join((*action.modifiers, action.key))}>")
    return " ".join(parts) if parts else "(nothing)"


def _parse_key_token(token: str) -> KeyAction:
    if not token:
        raise SequenceParseError("Key tokens cannot be empty")
    parts = [part.strip().upper() for part in token.split("+")]
    if any(not part for part in parts):
        raise SequenceParseError(f"Invalid key token <{token}>")

    key = parts[-1]
    if key == "ESCAPE":
        key = "ESC"
    elif key == "PGUP":
        key = "PAGEUP"
    elif key == "PGDN":
        key = "PAGEDOWN"

    if key not in _NAMED_KEYS and not (len(key) == 1 and key.isascii()):
        raise SequenceParseError(f"Unsupported key {parts[-1]!r} in <{token}>")

    modifiers: set[str] = set()
    for modifier in parts[:-1]:
        canonical = _MODIFIER_ALIASES.get(modifier)
        if canonical is None:
            raise SequenceParseError(f"Unsupported modifier {modifier!r} in <{token}>")
        modifiers.add(canonical)
    ordered = tuple(modifier for modifier in _MODIFIER_ORDER if modifier in modifiers)
    return KeyAction(key, ordered)
