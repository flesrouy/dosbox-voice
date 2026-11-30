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
    restore_spoken_punctuation,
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


@pytest.mark.parametrize(("spoken", "typed"), [
    ("Why do you come here, question mark?", "Why do you come here?"),
    ("Why do you come here question mark.", "Why do you come here?"),
    ("Why do you come here? question mark", "Why do you come here?"),
    ("games forward slash saves", "games/saves"),
    ("games forward slash/ saves", "games/saves"),
    ("games, forward slash, saves", "games/saves"),
    ("games slash saves", "games/saves"),
    ("games backslash saves", r"games\saves"),
    ("games back slash saves", r"games\saves"),
    ("Please open parenthesis hello close parenthesis now.", "Please (hello) now."),
    ("open parentheses hello close parentheses.", "(hello)"),
    ("open parenthesis, hello, close parenthesis.", "(hello)"),
    ("Well, hello open parenthesis a close parenthesis, next.", "Well, hello (a), next."),
    ("open parenthesis open parenthesis x close parenthesis close parenthesis", "((x))"),
    ("backslash backslash server backslash share", r"\\server\share"),
    ("backslash backslash server backslash <ENTER>", r"\\server\<ENTER>"),
    ("question mark question mark", "??"),
    ("FORWARD SLASH.", "/"),
    ("This slashed folder has a question marker.", "This slashed folder has a question marker."),
])
def test_inline_spoken_punctuation_formats_only_named_commands(spoken, typed):
    result = CommandMapper({}, spoken_punctuation=True).resolve(spoken)
    assert result.transcript == spoken
    assert result.actions == (TextAction(typed),)


def test_spoken_punctuation_is_disabled_by_default_and_custom_shortcuts_win():
    spoken = "Why do you come here, question mark?"
    assert CommandMapper({}).resolve(spoken).actions == (TextAction(spoken),)
    mapper = CommandMapper({"question mark": "<CTRL+s>"}, spoken_punctuation=True)
    result = mapper.resolve("Question mark?")
    assert result.matched_phrase == "question mark"
    assert result.actions == (KeyAction("S", ("CTRL",)),)


@pytest.mark.parametrize(("source", "edited", "reference"), [
    ("Why have you come here to question Mark?", "Why have you come here to?",
     "Why have you come here to question Mark?"),
    ("Why have you come here to question Mark?", "Why have they come here to?",
     "Why have they come here to question Mark"),
    ("games back slash saves", r"games\save", "games back slash save"),
    ("open parentheses hello close parentheses.", "(goodbye)",
     "open parentheses goodbye close parentheses"),
    ("question mark question mark", "??", "question mark question mark"),
    ("Question mark?", "?", "Question mark?"),
    ("hello question mark Then why?", "goodbye? Then why?",
     "goodbye question mark Then why?"),
])
def test_punctuation_correction_restores_only_known_spoken_commands(source, edited, reference):
    assert restore_spoken_punctuation(source, edited) == reference


def test_punctuation_command_edits_require_explicit_spoken_word_mode():
    with pytest.raises(SequenceParseError, match="Show spoken words"):
        restore_spoken_punctuation("Why question mark", "Why/")


@pytest.mark.parametrize(("recognized", "typed"), [
    ("A short phrase.", "A short phrase"),
    ("Version 1.2 is ready.", "Version 1.2 is ready"),
    ("A question?", "A question?"),
    ("An exclamation!", "An exclamation!"),
    ("Wait...", "Wait..."),
    (".", ""),
])
def test_optional_final_period_changes_only_single_terminal_period(recognized, typed):
    result = CommandMapper({}, keep_final_period=False).resolve(recognized)
    assert result.transcript == recognized
    assert result.actions == ((TextAction(typed),) if typed else ())


def test_final_period_is_kept_by_default_and_explicit_shortcuts_are_unchanged():
    assert CommandMapper({}).resolve("A short phrase.").actions == (TextAction("A short phrase."),)
    mapper = CommandMapper({"save": "saved.<ENTER>"}, keep_final_period=False)
    assert mapper.resolve("save.").actions == (TextAction("saved."), KeyAction("ENTER"))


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
