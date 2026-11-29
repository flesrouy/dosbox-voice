from __future__ import annotations

import logging
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from difflib import SequenceMatcher
from time import monotonic
from threading import Event
from typing import Any, Callable

from dosbox_voice.app import PreviewError
from dosbox_voice.benchmark import words
from dosbox_voice.benchmark_controller import speech_endpoint
from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore, recording_diagnostics
from dosbox_voice.calibration_analysis import alignment, analyze, describe, new_word_prompts
from dosbox_voice.recording_audit import RecordingAudit, audit_recordings, validate_audit
from dosbox_voice.tempo_diagnostics import TempoLabel, prompt_label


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


def adaptive_prompts(
    game: str, failures: list[dict[str, Any]], seen: set[str], round_number: int,
    evidence: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """New content words, confirmed-miss retests, and independent coverage."""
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
    used = set(seen)
    used_words = {word for text in (*seen, *GAME_PROMPTS[game]) for word in command_words(text)}
    analysis = analyze(evidence or [], failures, round_number - 1, command_words)
    prompts = new_word_prompts(analysis, used_words, used, 12 - min(2, len(ranked)))
    if not prompts:
        return []

    def add(source: str, focus: list[str], template: str) -> None:
        text = template.format(command=source)
        if text not in used:
            used.add(text)
            prompts.append({"text": text, "source": source, "focus": ", ".join(focus),
                            "reason": "Previous miss" if focus else "Coverage check"})

    for source, (_, focus) in sorted(ranked.items(), key=lambda item: -item[1][0])[:2]:
        added = 0
        for offset in range(len(templates)):
            before = len(prompts)
            add(source, focus, templates[(offset + round_number - 2) % len(templates)])
            added += len(prompts) > before
            if added >= 1 or len(prompts) >= 12:
                break
        if len(prompts) >= 12:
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
        self.message = "Choose a game and saved speech model. Collect examples first; Prepare fine-tuning leads to actual Rumble weight updates here between rounds."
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
        self.evidence: list[dict[str, Any]] = []
        self.analysis: dict[str, Any] = {}
        self.round_limit = 5
        self.training: Any = None
        self.queue_strategy = "word-patterns-v2"
        self.analysis_pending = False
        self.collection_kind = "practice"
        self.audit_report: RecordingAudit | None = None
        self.audit_error = ""
        self._audit_executor: ThreadPoolExecutor | None = None
        self._audit_future: Future[RecordingAudit] | None = None
        self._audit_stop = Event()
        self.pending_store = FailureRecordingStore(store.root.parent / "calibration-pending")

    @property
    def auditing(self) -> bool:
        return self._audit_future is not None

    def analyze_saved(self, game: str, goal: str, *, tempo: bool = False) -> None:
        if self.auditing or self.training is not None or self.state not in ("idle", "between", "done", "error"):
            raise PreviewError("Pause recording or finish the current review before auditing saved recordings.")
        if self.runtime.test_state in ("recording", "transcribing", "countdown", "sending"):
            raise PreviewError("Finish the current microphone test before auditing.")
        saved = self.saved_session(game, goal)
        lineage = self.evidence if self.profile == self.runtime.config.transcription else []
        lineage = lineage + (saved["evidence"] if saved else [])
        seen = self.seen | (set(saved["seen"]) if saved else set())
        self.audit_report, self.audit_error = None, ""
        self._audit_stop = Event()
        self._audit_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recording-audit")
        self._audit_future = self._audit_executor.submit(
            audit_recordings, self.store, self.runtime.config.transcription,
            seen=seen, lineage=lineage, stop=self._audit_stop, tempo=tempo,
        )
        self.runtime.automatic_recording.set()

    def _stop_audit(self) -> None:
        if self._audit_executor is not None:
            self._audit_stop.set()
            self._audit_executor.shutdown(wait=False, cancel_futures=True)
            self._audit_executor = None
            self._audit_future = None
            if not self.active:
                self.runtime.automatic_recording.clear()

    def _poll_audit(self) -> None:
        future = self._audit_future
        if future is None or not future.done():
            return
        try:
            self.audit_report = future.result()
            if self.audit_report.profile != self.runtime.config.transcription:
                self.audit_report = None
                self.audit_error = "The saved speech profile changed during analysis. Analyze again."
        except CancelledError:
            self.audit_report = None
        except Exception as exc:
            logging.getLogger(__name__).exception("Saved recording audit failed")
            self.audit_report = None
            self.audit_error = f"Could not analyze saved recordings: {exc}"
        finally:
            self._stop_audit()

    def _restore_session(self, saved: dict[str, Any]) -> None:
        for name in (
            "round", "index", "attempts", "raw_correct", "assisted_correct", "prompts", "history",
            "failures", "pending_key", "recognized", "evidence", "round_limit", "analysis",
            "queue_strategy", "analysis_pending", "collection_kind",
        ):
            setattr(self, name, saved[name])
        self.seen = set(saved["seen"])
        self.completed = saved["phase"] == "complete"

    def _use_audit(self, report: RecordingAudit, game: str) -> None:
        if self.auditing or self.training is not None or self.state not in ("idle", "between", "done", "error"):
            raise PreviewError("Finish or pause the current recording first.")
        validate_audit(self.store, report, self.runtime.config.transcription)
        if game not in GAME_PROMPTS:
            raise PreviewError("Choose a known game.")
        saved = self.saved_session(game, "Raw recognition")
        if saved is not None and (
            saved["phase"] == "review" or saved["phase"] == "ready" and (saved["attempts"] or saved["index"])
        ):
            raise PreviewError("Resume the unfinished round or pending correction first. Its recordings and prompt queue have not been replaced.")
        self.cancel()
        self.game, self.goal, self.profile = game, "Raw recognition", self.runtime.config.transcription
        if saved:
            self._restore_session(saved)
        else:
            self.round = self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
            self.history, self.failures, self.evidence, self.prompts = [], [], [], []
            self.seen, self.analysis = set(), {}
            self.round_limit, self.collection_kind = 5, "practice"
            self.completed = False
        existing = {item["key"]: item for item in self.evidence}
        self.evidence = [
            existing[item["key"]] if item["key"] in existing
            and existing[item["key"]]["reference"] == item["reference"]
            and existing[item["key"]]["transcript"] == item["transcript"] else item.copy()
            for item in report.evidence
        ]
        self.seen.update(item["reference"] for item in report.evidence)
        self.pending_key, self.recording = None, None
        self.raw_text = self.recognized = ""
        self.analysis = analyze(self.evidence, self.failures, max(1, self.round), command_words)
        self.state = "done" if self.completed else "between"

    def start_recommended_round(self, report: RecordingAudit, game: str) -> None:
        if report.recommendation != "diagnostic" or not report.prompts:
            raise PreviewError("The audit does not recommend additional recordings.")
        self.runtime._require_test_ready()
        self._use_audit(report, game)
        if self.history and self.history[-1]["round"] >= 100:
            raise PreviewError("Session capacity reached (100 rounds). Start a new collection.")
        self.round = self.history[-1]["round"] + 1 if self.history else 1
        self.round_limit = max(self.round_limit, self.round)
        self.prompts = [item.copy() for item in report.prompts]
        self.seen.update(item["text"] for item in self.prompts)
        self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
        self.completed, self.analysis_pending = False, False
        self.collection_kind, self.queue_strategy = "diagnostic", "word-patterns-v2"
        self.active = True
        self.runtime.automatic_recording.set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-endpoint")
        try:
            self.runtime.refresh_corrections()
            self._countdown()
            self._checkpoint()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not start diagnostic round: {exc}"
            raise

    def prepare_recommended_training(self, report: RecordingAudit, game: str) -> None:
        if report.recommendation != "tuning":
            raise PreviewError("The audit does not recommend weight training.")
        self._use_audit(report, game)
        if not self.history:
            self.round = 0

    @property
    def prompt(self) -> str:
        return self.prompts[self.index]["text"] if self.prompts else GAME_PROMPTS[self.game][self.index]

    @property
    def prompt_count(self) -> int:
        return len(self.prompts) or len(GAME_PROMPTS[self.game])

    @property
    def focus(self) -> str:
        if not self.prompts or self.round == 1 and self.collection_kind != "diagnostic":
            return "Baseline recognition; keyboard delivery is not tested."
        item = self.prompts[self.index]
        return f"{item['reason']}: {item['focus'] or 'new phrasing'}. Recognition only."

    def saved_session(self, game: str, goal: str) -> dict[str, Any] | None:
        data = self.store.load_calibration_session(self.runtime.config.transcription, game, goal)
        if data is None:
            return None
        try:
            if data.get("schema") == 2 and isinstance(data.get("profile"), dict):
                data["profile"].setdefault("rumble_adapter", "")
            if (
                data["schema"] not in (2, 3) or data["profile"] != asdict(self.runtime.config.transcription)
                or data["game"] != game or data["goal"] != goal
                or data["phase"] not in ("ready", "review", "complete", "between")
                or type(data["round"]) is not int or not 1 <= data["round"] <= 100
                or not isinstance(data["prompts"], list) or not 1 <= len(data["prompts"]) <= 36
                or type(data["index"]) is not int or not 0 <= data["index"] < len(data["prompts"])
                or not isinstance(data["history"], list) or len(data["history"]) > 100
                or not isinstance(data["failures"], list) or len(data["failures"]) > 5000
                or not isinstance(data["seen"], list) or len(data["seen"]) > 1300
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
                ) or not words(prompt["text"]) or not words(prompt["source"]):
                    raise ValueError("invalid prompt")
                prompt_label(prompt)
            for failure in data["failures"]:
                if (
                    not isinstance(failure, dict) or not isinstance(failure.get("source"), str)
                    or not words(failure["source"]) or len(failure["source"]) > 1000
                    or not isinstance(failure.get("focus"), list)
                    or any(not isinstance(word, str) or len(word) > 1000 for word in failure["focus"])
                    or ("round" in failure and (type(failure["round"]) is not int or not 1 <= failure["round"] <= data["round"]))
                ):
                    raise ValueError("invalid failure")
            if any(not isinstance(text, str) or len(text) > 1000 for text in data["seen"]):
                raise ValueError("invalid seen prompts")
            if any(not isinstance(report, dict) or type(report.get("round")) is not int or not 1 <= report["round"] <= data["round"] for report in data["history"]):
                raise ValueError("invalid round history")
            if data["phase"] in ("between", "complete") and not data["history"]:
                raise ValueError("completed round history is missing")
            if data["phase"] == "review":
                recording = self.pending_store.load(data["pending_key"])
                if recording.profile != self.runtime.config.transcription or not isinstance(data["recognized"], str) or len(data["recognized"]) > 8000:
                    raise ValueError("invalid pending recording profile")
                if recording.tempo != prompt_label(data["prompts"][data["index"]]):
                    raise ValueError("pending tempo recording does not match its prompt")
            elif data["pending_key"] is not None:
                raise ValueError("unexpected pending recording")
            data.setdefault("evidence", [])
            data.setdefault("analysis", {})
            data.setdefault("queue_strategy", "legacy")
            data.setdefault("analysis_pending", False)
            data.setdefault("collection_kind", "practice")
            if data["collection_kind"] not in ("practice", "diagnostic"):
                raise ValueError("invalid collection kind")
            if data["queue_strategy"] not in ("legacy", "word-patterns-v1", "word-patterns-v2") or type(data["analysis_pending"]) is not bool:
                raise ValueError("invalid prompt strategy")
            data.setdefault("round_limit", 5)
            report = data["analysis"]
            if not isinstance(report, dict):
                raise ValueError("invalid analysis")
            if report:
                if (
                    type(report.get("round")) is not int or not 1 <= report["round"] <= data["round"]
                    or type(report.get("examples")) is not int or not 0 <= report["examples"] <= 5000
                    or not isinstance(report.get("families"), list) or len(report["families"]) > 20
                    or not isinstance(report.get("warnings"), list) or len(report["warnings"]) > 10
                    or any(not isinstance(text, str) or len(text) > 1000 for text in report["families"] + report["warnings"])
                    or not isinstance(report.get("patterns"), list) or len(report["patterns"]) > 30
                ):
                    raise ValueError("invalid analysis shape")
                for pattern in report["patterns"]:
                    if (
                        not isinstance(pattern, dict) or pattern.get("kind") not in ("replace", "delete", "insert")
                        or any(not isinstance(pattern.get(key), str) or len(pattern[key]) > 8000 for key in ("expected", "heard"))
                        or any(type(pattern.get(key)) is not int or not 0 <= pattern[key] <= 100000 for key in ("count", "exposures", "recent"))
                    ):
                        raise ValueError("invalid analysis pattern")
            if type(data["round_limit"]) is not int or not data["round"] <= data["round_limit"] <= 100:
                raise ValueError("invalid round limit")
            if not isinstance(data["evidence"], list) or len(data["evidence"]) > 5000:
                raise ValueError("invalid evidence")
            for item in data["evidence"]:
                if (
                    not isinstance(item, dict) or type(item.get("eligible")) is not bool
                    or type(item.get("round")) is not int or not 0 <= item["round"] <= data["round"]
                    or (item["round"] == 0 and item.get("origin") != "legacy")
                    or any(not isinstance(item.get(key), str) or len(item[key]) > limit
                           for key, limit in (("key", 32), ("reference", 1000), ("transcript", 8000), ("source", 1000)))
                    or not words(item["reference"]) or not words(item["source"])
                    or not isinstance(item.get("diagnostics", ""), str) or len(item.get("diagnostics", "")) > 1000
                ):
                    raise ValueError("invalid evidence item")
                self.store._paths(item["key"])
                if item.get("tempo") is not None:
                    label = TempoLabel.parse(item["tempo"])
                    if item["eligible"] and command_words(label.reference) != command_words(item["reference"]):
                        raise ValueError("tempo reference does not match eligible evidence")
                item["errors"] = alignment(item["reference"], item["transcript"], command_words) if item["eligible"] else []
            return data
        except (KeyError, TypeError, ValueError) as exc:
            raise FailureRecordingError(f"Invalid calibration session: {exc}") from exc

    def _checkpoint(self) -> None:
        if not self.round:
            return
        self.store.save_calibration_session(self.profile, self.game, self.goal, {
            "schema": 3, "profile": asdict(self.profile), "game": self.game, "goal": self.goal,
            "phase": "complete" if self.completed else "review" if self.pending_key else "between" if self.state == "between" else "ready",
            "round": self.round, "index": self.index, "attempts": self.attempts,
            "raw_correct": self.raw_correct, "assisted_correct": self.assisted_correct,
            "prompts": self.prompts, "history": self.history, "failures": self.failures,
            "seen": sorted(self.seen), "pending_key": self.pending_key, "recognized": self.recognized,
            "normalization": "known-compounds-v1",
            "evidence": self.evidence, "round_limit": self.round_limit,
            "analysis": self.analysis,
            "queue_strategy": self.queue_strategy, "analysis_pending": self.analysis_pending,
            "collection_kind": self.collection_kind,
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
        if saved is not None and resume:
            self._restore_session(saved)
            if saved["phase"] in ("complete", "between"):
                try:
                    if self.queue_strategy != "word-patterns-v2":
                        self._upgrade_legacy_resume()
                    if not self.analysis:
                        self.analysis = analyze(self.evidence, self.failures, self.history[-1]["round"], command_words)
                    self.state = "done" if self.completed else "between"
                    self.active = not self.completed
                    if self.active:
                        self.runtime.automatic_recording.set()
                    self.message = "Progress restored. Review analysis, then explicitly continue collecting."
                    self._checkpoint()
                except Exception as exc:
                    self.cancel(save=False)
                    self.state, self.message = "error", f"Could not restore calibration analysis: {exc}"
                    raise
                return
            if self.pending_key:
                self.recording = self.pending_store.load(self.pending_key)
                self.raw_text = self.recording.transcript
        else:
            if saved is not None and saved["pending_key"]:
                self._pending_cleanup = saved["pending_key"]
            self.round = 1
            self.history, self.failures, self.seen, self.evidence = [], [], set(), []
            self.analysis, self.round_limit = {}, 5
            self.queue_strategy, self.analysis_pending = "word-patterns-v2", False
            self.collection_kind = "practice"
            self.raw_text = self.recognized = ""
            self.prompts = [{"text": text, "source": text, "focus": "", "reason": "Baseline"} for text in GAME_PROMPTS[game]]
            self.pending_key, self.completed = None, False
            self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
        self.active = True
        self.runtime.automatic_recording.set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-endpoint")
        try:
            if saved is not None and resume and self.queue_strategy != "word-patterns-v2":
                self._upgrade_legacy_resume()
            if self.pending_key:
                if not self.recording.error and command_words(self.raw_text) == command_words(self.prompt):
                    self.raw_correct += 1
                    if command_words(self.recognized) == command_words(self.prompt) and words(self.recognized) != words(self.prompt):
                        self.assisted_correct += 1
                    key = self.store.save(replace(self.recording, key=None), self.prompt)
                    self._record_evidence(key, self.prompt)
                    self._clear_pending()
                    self._advance()
                else:
                    self.state = "review"
                    self.message = "Resumed correction review. Confirm what you said or rerecord; no keys sent."
            elif self.state != "between":
                self.runtime.refresh_corrections()
                self._countdown()
            self._checkpoint()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not start calibration: {exc}"
            raise

    def _upgrade_legacy_resume(self) -> None:
        known_text = self.seen | {item["text"] for item in self.prompts[:self.index]}
        known_words = {tuple(command_words(text)) for text in known_text}
        existing = {item["key"] for item in self.evidence}
        baseline = [(source, command_words(source)) for source in GAME_PROMPTS[self.game]]
        for key in self.store.keys() if self.queue_strategy == "legacy" else []:
            if key in existing:
                continue
            recording = self.store.load(key)
            tokens = command_words(recording.reference)
            if recording.needs_review or recording.profile != self.profile or recording.error or tuple(tokens) not in known_words:
                continue
            sources = [
                source for source, source_words in baseline
                if any(tokens[start:start + len(source_words)] == source_words
                       for start in range(len(tokens) - len(source_words) + 1))
            ]
            if len(self.evidence) >= 5000:
                raise PreviewError("Too many matching legacy recordings; start a separate collection.")
            self.evidence.append({
                "key": key, "reference": recording.reference, "transcript": recording.transcript,
                "source": sources[0] if len(sources) == 1 else recording.reference,
                "round": 0, "origin": "legacy", "eligible": True,
                "errors": alignment(recording.reference, recording.transcript, command_words),
                "diagnostics": recording_diagnostics(recording.clip),
            })
        analysis_round = (
            self.round if any(item["round"] == self.round and item["eligible"] for item in self.evidence)
            else self.history[-1]["round"] if self.history else self.round
        )
        self.analysis = analyze(self.evidence, self.failures, analysis_round, command_words)
        legacy_queue = self.round > 1 and (
            self.queue_strategy == "word-patterns-v1" or not any(
                item["reason"].startswith(("New word", "New coverage")) for item in self.prompts
            )
        )
        if legacy_queue and not self.completed:
            keep = self.index + int(self.pending_key is not None or self.prompt in self.seen)
            slots = len(self.prompts) - keep
            if slots:
                replacements = adaptive_prompts(
                    self.game, self.failures, self.seen | {item["text"] for item in self.prompts},
                    self.round, self.evidence,
                )[:slots]
                if not replacements:
                    raise PreviewError("No fresh local prompts remain for this collection.")
                self.prompts = self.prompts[:keep] + replacements
                self.analysis_pending = self.pending_key is not None
                if not self.pending_key:
                    self.state = "between"
                    self.message = "Progress kept. Saved recordings analyzed; unattempted legacy prompts replaced with new-word practice. Review, then continue."
        self.queue_strategy = "word-patterns-v2"

    def _countdown(self) -> None:
        self.audit_report, self.audit_error = None, ""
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
        if self.auditing:
            if self.runtime.quitting:
                self._stop_audit()
            else:
                self._poll_audit()
            return
        if not self.active:
            return
        try:
            if self.training is not None:
                self.training.poll()
                return
            if (
                not self.runtime.preview_mode.is_set() or self.runtime.status != "Ready"
                or self.runtime.pause_event.is_set() or self.runtime.config.transcription != self.profile
            ):
                self.cancel()
                self.message = "Calibration paused. Return with the same ready profile and choose Resume."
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
                label = prompt_label(self.prompts[self.index])
                if label is not None:
                    self.recording = replace(self.recording, tempo=label)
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
                    key = self.store.save(self.recording, self.prompt)
                    self._record_evidence(key, self.prompt)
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
            key = self.store.save(replace(self.recording, key=None), reference)
            self._record_evidence(key, reference)
            if not self.recording.error and command_words(reference) == command_words(self.prompt):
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

    def _record_evidence(self, key: str, reference: str) -> None:
        self.audit_report = None
        if len(self.evidence) >= 5000:
            raise PreviewError("Calibration evidence capacity reached. Start a new collection.")
        eligible = not self.recording.error and command_words(reference) == command_words(self.prompt)
        self.evidence.append({
            "key": key, "reference": reference, "transcript": self.raw_text,
            "source": self.prompts[self.index]["source"], "round": self.round, "eligible": eligible,
            "errors": alignment(reference, self.raw_text, command_words) if eligible else [],
            "diagnostics": recording_diagnostics(self.recording.clip),
            **({"tempo": asdict(self.recording.tempo)} if self.recording.tempo is not None else {}),
        })

    @property
    def analysis_text(self) -> str:
        return describe(self.analysis, self.prompts[self.index:] if self.state == "between" else None) if self.analysis else ""

    def next_round(self) -> None:
        self.runtime._require_test_ready()
        if self.state != "between":
            raise PreviewError("Review the between-round analysis before continuing.")
        if self.runtime.config.transcription != self.profile:
            raise PreviewError("The saved model changed. Restore it or start a new calibration collection.")
        self.active = True
        self.runtime.automatic_recording.set()
        try:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-endpoint")
            self.runtime.refresh_corrections()
            self._countdown()
            self._checkpoint()
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not start next round: {exc}"
            raise

    def extend(self) -> None:
        if self.collection_kind == "diagnostic":
            raise PreviewError("Analyze saved recordings again before deciding whether another diagnostic round is useful.")
        self.runtime._require_test_ready()
        if self.state != "done" or not self.completed:
            raise PreviewError("Finish the current collection before extending it.")
        if self.runtime.config.transcription != self.profile:
            raise PreviewError("The saved model changed. Restore it or start a new calibration collection.")
        if self.round >= 100:
            raise PreviewError("Session capacity reached (100 rounds). Start a new collection.")
        try:
            self._prepare_round(extending=True)
        except Exception as exc:
            self.cancel(save=False)
            self.state, self.message = "error", f"Could not extend collection: {exc}"
            raise

    def _prepare_round(self, *, extending: bool = False) -> None:
        self.analysis = analyze(self.evidence, self.failures, self.round, command_words)
        next_prompts = adaptive_prompts(self.game, self.failures, self.seen | {item["text"] for item in self.prompts}, self.round + 1, self.evidence)
        if not next_prompts:
            self.completed = True
            self.state = "done"
            self.message = "New-word inventory exhausted. Recordings remain available for explicit local training; no recycled-only round was queued."
            self.cancel()
            self._checkpoint()
            return
        if extending:
            self.round_limit = max(self.round_limit, self.round + 1)
            self.completed, self.active = False, True
            self.runtime.automatic_recording.set()
        self.round += 1
        self.queue_strategy = "word-patterns-v2"
        self.prompts = next_prompts
        if len(next_prompts) < 12:
            self.analysis["warnings"].append("Local new-word inventory is limited; this round is shorter rather than padded with recycled commands.")
        self.index = self.attempts = self.raw_correct = self.assisted_correct = 0
        self.state = "between"
        self.message = "Microphone off. Review the Round analysis tab and new vocabulary, then choose Continue."
        self._checkpoint()

    def _advance(self) -> None:
        if self.index + 1 < len(self.prompts):
            self.index += 1
            if self.analysis_pending:
                self.analysis_pending = False
                self.state = "between"
                self.message = "Correction kept. Review the saved-recording analysis and refreshed remaining prompts."
            else:
                self._countdown()
            self._checkpoint()
            return
        report = {
            "profile": asdict(self.profile), "game": self.game, "round": self.round,
            "attempts": self.attempts, "raw_correct": self.raw_correct,
            "assisted_correct": self.assisted_correct, "goal": self.goal,
            "prompt_count": len(self.prompts), "kind": "diagnostic" if self.collection_kind == "diagnostic" else "baseline" if self.round == 1 else "targeted practice",
            "normalization": "known-compounds-v1",
        }
        self.history.append(report)
        self.analysis = analyze(self.evidence, self.failures, self.round, command_words)
        self.store.save_calibration_round({"latest": report, "rounds": self.history, "profile": asdict(self.profile)})
        correct = self.raw_correct if self.goal == "Raw recognition" else self.assisted_correct
        if self.collection_kind == "diagnostic":
            self.completed = True
            self.cancel()
            self.state = "done"
            self.message = "Diagnostic round saved. Analyze saved recordings again to decide whether further collection or tuning is justified; no automatic follow-up was queued."
        elif target_reached(correct, self.attempts):
            self.completed = True
            self.cancel()
            self.state = "done"
            self.message = ">99% on this fresh round only. Targeted practice is not independent gameplay accuracy or keyboard-delivery validation."
        elif self.round >= self.round_limit:
            self.completed = True
            self.cancel()
            self.state = "done"
            self.message = f"Stopped after {self.round} rounds without reaching the target. More recordings adds one explicit round; Prepare fine-tuning leads to actual Rumble weight updates."
        else:
            self._prepare_round()

    def cancel(self, *, save: bool = True) -> None:
        self._stop_audit()
        if self.training is not None:
            self.training.close()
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
            self.message = "Calibration paused. Progress saved; choose Resume." if self.round else "Calibration stopped. Saved recordings remain local."
