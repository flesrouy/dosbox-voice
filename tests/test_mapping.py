import pytest

from dosbox_voice.mapping import (
    CommandMapper,
    KeyAction,
    SequenceParseError,
    TextAction,
    append_enter_if_missing,
    normalize_phrase,
    normalize_transcript,
    parse_sequence,
)


def test_normalizes_transcript_without_losing_punctuation() -> None:
    assert normalize_transcript("  Look   over\nthere!  ") == "Look over there!"


def test_phrase_normalization_is_case_and_terminal_punctuation_insensitive() -> None:
    assert normalize_phrase("  INVENTORY. ") == "inventory"


def test_exact_normalized_phrase_uses_mapping() -> None:
    mapper = CommandMapper({"inventory": "i<ENTER>"})

    result = mapper.resolve("Inventory.")

    assert result.matched_phrase == "inventory"
    assert result.actions == (TextAction("i"), KeyAction("ENTER"))


def test_unmatched_speech_remains_free_form_dictation() -> None:
    mapper = CommandMapper({"inventory": "i"})

    result = mapper.resolve("open the red door")

    assert result.matched_phrase is None
    assert result.actions == (TextAction("open the red door"),)


def test_duplicate_normalized_phrases_are_rejected() -> None:
    with pytest.raises(SequenceParseError, match="normalize to the same"):
        CommandMapper({"Map": "m", "map.": "x"})


def test_sequence_parses_text_named_keys_and_combo() -> None:
    assert parse_sequence(r"go\<north\><ENTER><CTRL+s>") == (
        TextAction("go<north>"),
        KeyAction("ENTER"),
        KeyAction("S", ("CTRL",)),
    )


def test_sequence_rejects_unknown_key() -> None:
    with pytest.raises(SequenceParseError, match="Unsupported key"):
        parse_sequence("<LAUNCH>")


def test_append_enter_does_not_duplicate_existing_enter() -> None:
    actions = (TextAction("i"), KeyAction("ENTER"))
    assert append_enter_if_missing(actions) == actions
    assert append_enter_if_missing((TextAction("look"),)) == (
        TextAction("look"),
        KeyAction("ENTER"),
    )
