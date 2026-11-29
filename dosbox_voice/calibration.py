from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from difflib import SequenceMatcher
from time import monotonic
from typing import Any, Callable

from dosbox_voice.app import PreviewError
from dosbox_voice.benchmark import words
from dosbox_voice.benchmark_controller import speech_endpoint
from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore


# Original practice commands, not quotations or verified game walkthroughs.
GAME_PROMPTS = {
    "Space Quest": (
        "look behind the damaged control panel",
        "take the access card from the maintenance locker",
        "use the access card on the laboratory door",
        "ask Roger Wilco about the missing navigation coordinates",
        "put the broken translator into the storage compartment",
        "turn the emergency power switch off",
        "search the captain's jacket for a small key",
        "read the warning label beside the escape pod",
        "show the security badge to the station guard",
        "open the hatch before climbing down the ladder",
        "give the spare battery to the repair technician",
        "examine the glowing crystal without touching the console",
    ),
    "Leisure Suit Larry": (
        "ask the bartender about the missing wallet",
        "look beneath the table near the front entrance",
        "give the restaurant coupon to the waiter",
        "show the hotel reservation to the receptionist",
        "take the matchbook from the empty chair",
        "read the address written on the back of the card",
        "put the room key into the jacket pocket",
        "call the taxi from the telephone beside the lobby",
        "ask Larry Laffer about the theater tickets",
        "open the envelope without tearing the photograph",
        "examine the painting above the reception desk",
        "offer the cab driver enough money for the return trip",
    ),
    "King's Quest": (
        "ask the old storyteller about the enchanted forest",
        "give the silver coin to the bridge keeper",
        "look beneath the stone beside the castle gate",
        "take the golden feather from the abandoned nest",
        "show the royal seal to the palace guard",
        "put the small emerald inside the wooden chest",
        "read the inscription above the hidden passage",
        "use the brass key to unlock the tower door",
        "ask King Graham about the missing royal mirror",
        "fill the empty flask with water from the spring",
        "examine the footprints before crossing the river",
        "leave the lantern beside the entrance to the cave",
    ),
}
GAME_PROMPTS["All three games"] = tuple(prompt for prompts in GAME_PROMPTS.values() for prompt in prompts)


def target_reached(correct: int, attempts: int) -> bool:
    return attempts > 0 and correct / attempts > 0.99


COMPOUND_WORDS = {
    ("bridge", "keeper"): "bridgekeeper",
    ("match", "book"): "matchbook",
    ("story", "teller"): "storyteller",
    ("foot", "prints"): "footprints",
}


def command_words(text: str) -> list[str]:
    tokens = words(text)
    normalized: list[str] = []
    index = 0
    while index < len(tokens):
        compound = COMPOUND_WORDS.get(tuple(tokens[index:index + 2]))
        normalized.append(compound or tokens[index])
        index += 2 if compound else 1
    return normalized


def missed_words(reference: str, transcript: str) -> list[str]:
    expected, actual = command_words(reference), command_words(transcript)
    return [
        " ".join(expected[start:end])
        for tag, start, end, _, _ in SequenceMatcher(None, expected, actual, autojunk=False).get_opcodes()
        if tag != "equal" and start < end
    ]


def adaptive_prompts(game: str, failures: list[dict[str, Any]], seen: set[str], round_number: int) -> list[dict[str, str]]:
    """Local, unseen variations retaining the words missed in confirmed attempts."""
    templates = (
        "before leaving, {command}",
        "{command}, then check your inventory",
        "first {command}, then look around",
        "make sure you {command}",
        "{command}, then close your inventory",
        "{command} before looking at the map",
        "after checking your inventory, {command}",
        "when the room is quiet, {command}",
        "remember to {command}",
        "before continuing, {command}",
        "next, {command}, then wait",
        "{command}, then examine the doorway",
        "after looking around, {command}",
        "carefully {command}, then step back",
        "when you are ready, {command}",
        "{command} before leaving the room",
    )
    ranked: dict[str, tuple[int, list[str]]] = {}
    for failure in failures:
        if failure.get("round", round_number - 1) != round_number - 1:
            continue
        source = failure["source"]
        count, focus = ranked.get(source, (0, []))
        ranked[source] = count + 1, list(dict.fromkeys((*focus, *failure["focus"])))
    prompts: list[dict[str, str]] = []
    used = set(seen)

    def add(source: str, focus: list[str], template: str) -> None:
        text = template.format(command=source)
        if text not in used:
            used.add(text)
            prompts.append({"text": text, "source": source, "focus": ", ".join(focus),
                            "reason": "Previous miss" if focus else "Coverage check"})

    for source, (_, focus) in sorted(ranked.items(), key=lambda item: -item[1][0]):
        added = 0
        for offset in range(len(templates)):
            before = len(prompts)
            add(source, focus, templates[(offset + round_number - 2) % len(templates)])
            added += len(prompts) > before
            if added >= 4 or len(prompts) >= 8:
                break
        if len(prompts) >= 8:
            break
    # Reserve four new contexts outside the weak families where possible.
    focused = {prompt["source"] for prompt in prompts}
    sources = tuple(source for source in GAME_PROMPTS[game] if source not in focused) + tuple(source for source in GAME_PROMPTS[game] if source in focused)
    coverage = 0
    for source in sources:
        for template in templates:
            before = len(prompts)
            add(source, [], template)
            if len(prompts) > before:
                coverage += 1
                break
        if coverage >= 4 or len(prompts) >= 12:
            break
    return prompts


class CalibrationController:
    """Guided local practice with fresh rounds and honest raw/assisted scores."""

    def __init__(
        self, runtime: Any, store: FailureRecordingStore, *,
        clock: Callable[[], float] = monotonic,
        endpoint: Callable[[Any], tuple[bool, bool]] = speech_endpoint,
    ) -> None:
        self.runtime, self.store = runtime, store
        self.clock, self.endpoint = clock, endpoint
        self.active = False
        self.state = "idle"
        self.message = "Choose a game and the saved speech model. Calibration is not weight training."
        self.game = "All three games"
        self.goal = "Raw recognition"
        self.profile = runtime.config.transcription
        self.index = 0
        self.round = 0
        self.attempts = self.raw_correct = self.assisted_correct = 0
        self.recording: Any = None
        self.recognized = ""
        self.raw_text = ""
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future[tuple[bool, bool]] | None = None
        self._deadline = self._next_check = 0.0
        self._revision = 0
        self._started_revision = 0
        self._last_preview: Any = None
        self.history: list[dict[str, Any]] = []
        self.prompts: list[dict[str, str]] = []
        self.failures: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.pending_key: str | None = None
        self._pending_cleanup: str | None = None
        self.completed = False
        self.pending_store = FailureRecordingStore(store.root.parent / "calibration-pending")

    @property
    def prompt(self) -> str:
        return self.prompts[self.index]["text"] if self.prompts else GAME_PROMPTS[self.game][self.index]

    @property
    def prompt_count(self) -> int:
        return len(self.prompts) or len(GAME_PROMPTS[self.game])

    @property
    def focus(self) -> str:
        if not self.prompts or self.round == 1:
            return "Baseline recognition; keyboard delivery is not tested."
        item = self.prompts[self.index]
        return f"{item['reason']}: {item['focus'] or 'new phrasing'}. Recognition only."

    def saved_session(self, game: str, goal: str) -> dict[str, Any] | None:
        data = self.store.load_calibration_session(self.runtime.config.transcription, game, goal)
        if data is None:
            return None
        try:
            if (
                data["schema"] != 2 or data["profile"] != asdict(self.runtime.config.transcription)
                or data["game"] != game or data["goal"] != goal
                or data["phase"] not in ("ready", "review", "complete")
                or type(data["round"]) is not int or not 1 <= data["round"] <= 5
                or not isinstance(data["prompts"], list) or not 1 <= len(data["prompts"]) <= 36
                or type(data["index"]) is not int or not 0 <= data["index"] < len(data["prompts"])
                or not isinstance(data["history"], list) or len(data["history"]) > 5
                or not isinstance(data["failures"], list) or len(data["failures"]) > 1000
                or not isinstance(data["seen"], list) or len(data["seen"]) > 180
            ):
                raise ValueError("invalid session shape")
            for name in ("attempts", "raw_correct", "assisted_correct"):
                if type(data[name]) is not int or data[name] < 0:
                    raise ValueError("invalid score")
            if max(data["raw_correct"], data["assisted_correct"]) > data["attempts"]:
                raise ValueError("invalid score totals")
            for prompt in data["prompts"]:
                if not isinstance(prompt, dict) or any(
                    not isinstance(prompt.get(key), str) or len(prompt[key]) > 1000
                    for key in ("text", "source", "focus", "reason")
                ) or not words(prompt["text"]) or prompt["source"] not in GAME_PROMPTS[game]:
                    raise ValueError("invalid prompt")
            for failure in data["failures"]:
                if (
                    not isinstance(failure, dict) or failure.get("source") not in GAME_PROMPTS[game]
                    or not isinstance(failure.get("focus"), list)
                    or any(not isinstance(word, str) or len(word) > 1000 for word in failure["focus"])
                ):
                    raise ValueError("invalid failure")
            if any(not isinstance(text, str) or len(text) > 1000 for text in data["seen"]):
                raise ValueError("invalid seen prompts")
            if data["phase"] == "review":
                recording = self.pending_store.load(data["pending_key"])
                if recording.profile != self.runtime.config.transcription or not isinstance(data["recognized"], str) or len(data["recognized"]) > 8000:
                    raise ValueError("invalid pending recording profile")
            elif data["pending_key"] is not None:
                raise ValueError("unexpected pending recording")
            return data
        except (KeyError, TypeError, ValueError) as exc:
            raise FailureRecordingError(f"Invalid calibration session: {exc}") from exc

    def _checkpoint(self) -> None:
        if not self.round:
            return
        self.store.save_calibration_session(self.profile, self.game, self.goal, {
            "schema": 2, "profile": asdict(self.profile), "game": self.game, "goal": self.goal,
            "phase": "complete" if self.completed else "review" if self.pending_key else "ready",
            "round": self.round, "index": self.index, "attempts": self.attempts,
            "raw_correct": self.raw_correct, "assisted_correct": self.assisted_correct,
            "prompts": self.prompts, "history": self.history, "failures": self.failures,
            "seen": sorted(self.seen), "pending_key": self.pending_key, "recognized": self.recognized,
            "normalization": "known-compounds-v1",
        })
        if self._pending_cleanup:
            self.pending_store.delete(self._pending_cleanup)
            self._pending_cleanup = None

    def start(self, game: str, goal: str, *, resume: bool = True) -> None:
        self.runtime._require_test_ready()
        if game not in GAME_PROMPTS or goal not in ("Raw recognition", "Assisted commands"):
            raise PreviewError("Choose a known game and accuracy metric.")
        if self.runtime.test_state in ("recording", "transcribing", "countdown", "sending"):
            raise PreviewError("Finish the current test before starting calibration.")
        self.cancel()
        self.game, self.goal = game, goal
        self.profile = self.runtime.config.transcription
        if goal == "Assisted commands" and not self.profile.use_corrections:
            raise PreviewError("Enable learned command corrections in Speech model and save first.")
        saved = self.saved_session(game, goal)
        if saved is not None and resume and saved["phase"] != "complete":
            for name in ("round", "index", "attempts", "raw_correct", "assisted_correct", "prompts", "history", "failures", "pending_key", "recognized"):
                setattr(self, name, saved[name])
            self.seen = set(saved["seen"])
            self.completed = False
            if self.pending_key:
                self.recording = self.pending_store.load(self.pending_key)
                self.raw_text = self.recording.transcript
        else:
            if saved is not None and saved["pending_key"]:
                self._pending_cleanup = saved["pending_key"]
            self.round = 1
            self.history, self.failures, self.seen = [], [], set()
            self.prompts = [{"text": text, "source": text, "focus": "", "reason": "Baseline"} for text in GAME_PROMPTS[game]]
            self.pending_key, self.completed = None, False
            self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
        self.active = True
        self.runtime.automatic_recording.set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-endpoint")
        try:
            if self.pending_key:
                if not self.recording.error and command_words(self.raw_text) == command_words(self.prompt):
                    self.raw_correct += 1
                    if command_words(self.recognized) == command_words(self.prompt) and words(self.recognized) != words(self.prompt):
                        self.assisted_correct += 1
                    self.store.save(replace(self.recording, key=None), self.prompt)
                    self._clear_pending()
                    self._advance()
                else:
                    self.state = "review"
                    self.message = "Resumed correction review. Confirm what you said or rerecord; no keys sent."
            else:
                self.runtime.refresh_corrections()
                self._countdown()
            self._checkpoint()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not start calibration: {exc}"
            raise

    def _countdown(self) -> None:
        self.state = "countdown"
        self._deadline = self.clock() + 3
        self.recording = None
        self.recognized = self.raw_text = ""
        self.message = "Get ready; wait for Recording before speaking."

    def _detect(self, clip: Any) -> tuple[bool, bool]:
        audio = clip.samples
        if clip.sample_rate != 16000:
            import soxr

            audio = soxr.resample(audio, clip.sample_rate, 16000)
        return self.endpoint(audio)

    def poll(self) -> None:
        if not self.active:
            return
        try:
            if (
                not self.runtime.preview_mode.is_set() or self.runtime.status != "Ready"
                or self.runtime.pause_event.is_set() or self.runtime.config.transcription != self.profile
            ):
                self.cancel()
                self.message = "Calibration paused. Return with the same ready profile and press Start to resume."
                return
            now = self.clock()
            if self.state == "countdown":
                if now < self._deadline:
                    self.message = f"Starts in {max(1, int(self._deadline - now + 0.999))} seconds."
                else:
                    self._revision = self.runtime.recording_revision
                    self._started_revision = self.runtime.recording_started_revision
                    self._last_preview = self.runtime.latest_preview
                    self.runtime.record_test()
                    self.state = "starting"
                    self.message = "Opening microphone; wait for Recording before speaking."
            elif self.state == "starting":
                if self.runtime.test_state == "error":
                    raise PreviewError(self.runtime.test_message)
                if self.runtime.recording_started_revision > self._started_revision:
                    self.state = "recording"
                    self._deadline, self._next_check = now + 30, now + 1
                    self.message = "Recording: read the prompt, then pause for 1.5 seconds."
            elif self.state == "recording":
                if self.runtime.test_state == "error":
                    raise PreviewError(self.runtime.test_message)
                if self._future is not None and self._future.done():
                    _, ended = self._future.result()
                    self._future = None
                    if ended:
                        self.runtime.stop_test()
                        self.state = "transcribing"
                        self.message = "Transcribing; no keys are sent."
                        return
                if now >= self._deadline:
                    self.runtime.stop_test()
                    self.state = "transcribing"
                    self.message = "30-second limit reached; review the recording before continuing."
                elif self._future is None and now >= self._next_check and self.runtime.current_app is not None:
                    self._next_check = now + 0.5
                    clip = self.runtime.current_app.recording_snapshot()
                    if self._executor is not None:
                        self._future = self._executor.submit(self._detect, clip)
            elif self.state == "transcribing":
                if self.runtime.recording_revision <= self._revision:
                    if self.runtime.test_state == "error":
                        raise PreviewError(self.runtime.test_message)
                    return
                if self.runtime.test_state not in ("result", "error"):
                    return
                self.recording = self.runtime.last_recording
                preview = self.runtime.latest_preview
                self.raw_text = self.recording.transcript
                self.recognized = preview.text if preview is not None and preview is not self._last_preview else ""
                self.attempts += 1
                raw_match = not self.recording.error and command_words(self.raw_text) == command_words(self.prompt)
                assisted_match = not self.recording.error and command_words(self.recognized) == command_words(self.prompt)
                self.raw_correct += raw_match
                self.assisted_correct += assisted_match
                self.seen.add(self.prompt)
                if raw_match:
                    self.store.save(self.recording, self.prompt)
                    self._advance()
                else:
                    self.pending_key = self.pending_store.save(self.recording, self.prompt)
                    self.state = "review"
                    self.message = "Check what you actually said, save the correction, or rerecord. Retakes count as additional attempts."
                    self._checkpoint()
        except Exception as exc:
            logging.getLogger(__name__).exception("Calibration failed")
            self.cancel(save=False)
            self.state, self.message = "error", f"Calibration failed: {exc}"

    def accept(self, reference: str) -> None:
        if self.state != "review" or self.recording is None:
            raise PreviewError("There is no failed recording to correct.")
        reference = reference.strip()
        if not words(reference) or len(reference) > 1000:
            raise PreviewError("Enter what you actually said (at most 1000 characters).")
        try:
            self.store.save(replace(self.recording, key=None), reference)
            if command_words(reference) == command_words(self.prompt):
                self.failures.append({"source": self.prompts[self.index]["source"],
                                      "focus": missed_words(self.prompt, self.raw_text) or [self.prompt],
                                      "round": self.round})
            self._clear_pending()
            self._advance()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not save calibration correction: {exc}"
            raise

    def rerecord(self) -> None:
        if self.state != "review":
            raise PreviewError("Wait for a result before rerecording.")
        try:
            self._clear_pending()
            self._countdown()
            self._checkpoint()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not save calibration retake: {exc}"
            raise

    def _clear_pending(self) -> None:
        self._pending_cleanup, self.pending_key = self.pending_key, None

    def _advance(self) -> None:
        if self.index + 1 < len(self.prompts):
            self.index += 1
            self._countdown()
            self._checkpoint()
            return
        report = {
            "profile": asdict(self.profile), "game": self.game, "round": self.round,
            "attempts": self.attempts, "raw_correct": self.raw_correct,
            "assisted_correct": self.assisted_correct, "goal": self.goal,
            "prompt_count": len(self.prompts), "kind": "baseline" if self.round == 1 else "targeted practice",
            "normalization": "known-compounds-v1",
        }
        self.history.append(report)
        self.store.save_calibration_round({"latest": report, "rounds": self.history, "profile": asdict(self.profile)})
        correct = self.raw_correct if self.goal == "Raw recognition" else self.assisted_correct
        if target_reached(correct, self.attempts):
            self.completed = True
            self.cancel()
            self.state = "done"
            self.message = ">99% on this fresh round only. Targeted practice is not independent gameplay accuracy or keyboard-delivery validation."
        elif self.round >= 5:
            self.completed = True
            self.cancel()
            self.state = "done"
            self.message = "Stopped after five rounds without reaching the target. Repetition does not retrain weights; review failures/hints or try another model."
        else:
            self.round += 1
            self.prompts = adaptive_prompts(self.game, self.failures, self.seen, self.round)
            if not self.prompts:
                self.completed = True
                self.cancel()
                self.state, self.message = "done", "No unseen practice variations remain. Saved failures are available for review."
                return
            self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
            self.runtime.refresh_corrections()
            self._countdown()
            self._checkpoint()

    def cancel(self, *, save: bool = True) -> None:
        try:
            if self.active and save:
                self._checkpoint()
        finally:
            if self.active:
                self.runtime.automatic_recording.clear()
                self.runtime.cancel_test()
            self.active = False
            self._future = None
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
        if self.state not in ("done", "error"):
            self.state = "idle"
            self.message = "Calibration paused. Progress saved; Start can resume." if self.round else "Calibration stopped. Saved recordings remain local."
