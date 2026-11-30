from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher


class SequenceParseError(ValueError):
    """Raised when a phrase sequence or spoken punctuation correction is invalid."""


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
_SPOKEN_PUNCTUATION = {
    "question mark": "?",
    "forward slash": "/",
    "slash": "/",
    "backslash": "\\",
    "back slash": "\\",
    "open parenthesis": "(",
    "open parentheses": "(",
    "close parenthesis": ")",
    "close parentheses": ")",
}
_SPOKEN_PUNCTUATION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(name) for name in sorted(_SPOKEN_PUNCTUATION, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MappingResult:
    transcript: str
    matched_phrase: str | None
    actions: tuple[InputAction, ...]


class CommandMapper:
    def __init__(
        self, phrases: dict[str, str], *, spoken_punctuation: bool = False, keep_final_period: bool = True,
    ) -> None:
        if not isinstance(spoken_punctuation, bool):
            raise SequenceParseError("Spoken punctuation must be a boolean")
        self._spoken_punctuation = spoken_punctuation
        if not isinstance(keep_final_period, bool):
            raise SequenceParseError("Keep final period must be a boolean")
        self._keep_final_period = keep_final_period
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
        typed = apply_spoken_punctuation(cleaned) if self._spoken_punctuation else cleaned
        if not self._keep_final_period and typed.endswith(".") and not typed.endswith(".."):
            typed = typed[:-1].rstrip()
        actions: tuple[InputAction, ...] = (TextAction(typed),) if typed else ()
        return MappingResult(cleaned, None, actions)


def normalize_transcript(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_phrase(value: str) -> str:
    return normalize_transcript(value).casefold().rstrip(" .,!?:;")


def apply_spoken_punctuation(text: str) -> str:
    return _format_spoken_punctuation(text)[0]


def restore_spoken_punctuation(source: str, edited: str) -> str:
    formatted, commands = _format_spoken_punctuation(source)
    if edited == formatted:
        return source
    restored: dict[int, str] = {}
    for block in SequenceMatcher(None, formatted, edited, autojunk=False).get_matching_blocks():
        for position, spoken in commands:
            if block.a <= position < block.a + block.size:
                restored[block.b + position - block.a] = spoken
    if len(restored) != len(commands):
        raise SequenceParseError(
            "To change or remove a spoken punctuation command, enable "
            "'Show spoken words' before editing its symbol."
        )
    return normalize_transcript("".join(
        " " + restored[index] + " " if index in restored else character
        for index, character in enumerate(edited)
    ))


def _format_spoken_punctuation(text: str) -> tuple[str, tuple[tuple[int, str], ...]]:
    text = normalize_transcript(text)
    rendered = ""
    cursor = 0
    commands = []
    for match in _SPOKEN_PUNCTUATION_PATTERN.finditer(text):
        symbol = _SPOKEN_PUNCTUATION[match.group().casefold()]
        before = re.sub(r",\s*$", " ", text[cursor:match.start()])
        if symbol in ("?", "/", "\\", ")"):
            before = before.rstrip()
        if symbol == "?":
            before = re.sub(r"[.!?,;:]+$", "", before).rstrip()
        commands.append((len(rendered) + len(before), match.group()))
        rendered += before + symbol
        cursor = match.end()
        # Remove symbols the recognizer already supplied beside the spoken command.
        duplicate = re.match(r"\s*" + re.escape(symbol) + r"+", text[cursor:])
        if duplicate is not None:
            cursor += duplicate.end()
        if symbol == "?":
            suffix = re.match(r"\s*[.!?,;:]+", text[cursor:])
            if suffix is not None:
                cursor += suffix.end()
        if symbol in ("/", "\\", "("):
            separator = re.match(r"\s*,\s*", text[cursor:])
            if separator is not None:
                cursor += separator.end()
        if re.fullmatch(r"\s*[.!?,;:]*", text[cursor:]):
            cursor = len(text)
        if symbol in ("/", "\\", "("):
            cursor += len(text[cursor:]) - len(text[cursor:].lstrip())
    rendered += text[cursor:]
    leading = len(rendered) - len(rendered.lstrip())
    return rendered.strip(), tuple((position - leading, spoken) for position, spoken in commands)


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
