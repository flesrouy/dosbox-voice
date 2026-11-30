from __future__ import annotations

from collections import Counter
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from threading import Event
from typing import Any

from dosbox_voice.benchmark import words
from dosbox_voice.calibration_analysis import FAMILIES, alignment, new_word_prompts, spelling_note
from dosbox_voice.configuration import TranscriptionConfig
from dosbox_voice.failure_recordings import FailureRecordingError, FailureRecordingStore, recording_diagnostics
from dosbox_voice.tempo_diagnostics import audio_timing, compare_tempo, tempo_prompts


Snapshot = tuple[tuple[str, int, int, int, int], ...]
ENDING_CONTRASTS = (
    ("change", "changed", "change the route", "follow the changed route"),
    ("arrange", "arranged", "arrange the lanterns", "describe the arranged lanterns"),
    ("polish", "polished", "polish the helmet", "inspect the polished helmet"),
    ("charge", "charged", "charge the battery", "carry the charged battery"),
    ("patch", "patched", "patch the canvas", "inspect the patched canvas"),
    ("fold", "folded", "fold the blanket", "inspect the folded blanket"),
    ("paint", "painted", "paint the cabinet", "inspect the painted cabinet"),
    ("mend", "mended", "mend the curtain", "inspect the mended curtain"),
)


@dataclass(frozen=True)
class RecordingAudit:
    profile: TranscriptionConfig
    snapshot: Snapshot
    text: str
    recommendation: str
    prompts: list[dict[str, str]]
    evidence: list[dict[str, Any]]
    stats: dict[str, int]
    diagnostic_kind: str = "words"
    tempo_summary: dict[str, Any] = field(default_factory=dict)


class CorrectionTrainingMonitor:
    """Offer audited training readiness without pausing gameplay or loading a model."""

    def __init__(self, store: FailureRecordingStore, *, repeat: bool = False) -> None:
        self.store = store
        self.repeat = repeat
        self._last_report: tuple[TranscriptionConfig, Snapshot] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future[RecordingAudit] | None = None
        self._pending: TranscriptionConfig | None = None
        self._stop = Event()
        self._offered: set[TranscriptionConfig] = set()

    def request(self, profile: TranscriptionConfig, *, force: bool = False) -> None:
        if force:
            self._last_report = None
        if profile.model == "rumble" and (self.repeat or profile not in self._offered):
            self._pending = profile
            self._stop.set()

    def poll(self, profile: TranscriptionConfig) -> RecordingAudit | None:
        if self._future is not None and self._future.done():
            future, self._future = self._future, None
            try:
                report = future.result()
            except CancelledError:
                pass
            else:
                if (
                    self._pending is None and report.profile == profile
                    and (self.repeat or profile not in self._offered) and report.recommendation == "tuning"
                    and self._last_report != (profile, report.snapshot)
                    and snapshot(self.store) == report.snapshot
                ):
                    self._offered.add(profile)
                    self._last_report = (profile, report.snapshot)
                    return report
        if self._future is None and self._pending is not None:
            pending, self._pending = self._pending, None
            if pending == profile:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="correction-readiness")
                self._stop = Event()
                self._future = self._executor.submit(
                    audit_recordings, self.store, profile, seen=set(), lineage=[], stop=self._stop,
                    reserve_evaluation=self.repeat,
                )
        return None

    def close(self) -> None:
        self._pending = None
        self._stop.set()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._future = None


def raw_profile(profile: TranscriptionConfig) -> dict[str, Any]:
    result = asdict(profile)
    result.pop("use_corrections")
    return result


def snapshot(store: FailureRecordingStore) -> Snapshot:
    rows = []
    for path in sorted(store.root.glob("*.json")):
        info = path.lstat()
        audio = path.with_suffix(".wav")
        audio_info = audio.lstat() if audio.exists() else None
        rows.append((path.name, info.st_mtime_ns, info.st_size,
                     audio_info.st_mtime_ns if audio_info else -1,
                     audio_info.st_size if audio_info else -1))
    if len(rows) > 5000:
        raise FailureRecordingError("Audit capacity is 5,000 recordings. Review a smaller recording folder.")
    return tuple(rows)


def validate_audit(store: FailureRecordingStore, report: RecordingAudit, profile: TranscriptionConfig) -> None:
    if report.profile != profile or snapshot(store) != report.snapshot:
        raise FailureRecordingError("Recordings or the saved speech profile changed. Analyze saved recordings again.")
    for item in report.evidence:
        recording = store.load(item["key"])
        if (
            recording.reference != item["reference"] or recording.transcript != item["transcript"]
            or raw_profile(recording.profile) != raw_profile(profile)
            or (asdict(recording.tempo) if recording.tempo is not None else None) != item.get("tempo")
        ):
            raise FailureRecordingError("An audited recording changed. Analyze saved recordings again.")


def audit_recordings(
    store: FailureRecordingStore, profile: TranscriptionConfig, *,
    seen: set[str], lineage: list[dict[str, Any]], stop: Event, tempo: bool = False,
    reserve_evaluation: bool = False,
) -> RecordingAudit:
    from dosbox_voice.calibration import GAME_PROMPTS, command_words
    from dosbox_voice.rumble_training import TrainingError, split_collection

    def check_cancel() -> None:
        if stop.is_set():
            raise CancelledError()

    before = snapshot(store)
    known = {item["key"]: item for item in lineage}
    baseline = GAME_PROMPTS["All three games"]
    rows, evidence, problems = [], [], []
    quality: Counter[str] = Counter()
    other_profiles = deviations = runtime_errors = duplicates = unreviewed = 0
    audio_positions: dict[str, int] = {}
    ambiguous: set[str] = set()
    quality_seen: set[str] = set()
    for name, *_ in before:
        check_cancel()
        key = name[:-5]
        try:
            recording = store.load(key)
            metadata = store.metadata(key)
            created = datetime.fromisoformat(metadata["created"])
            if created.tzinfo is None:
                raise ValueError("recording timestamp has no timezone")
        except (FailureRecordingError, KeyError, TypeError, ValueError) as exc:
            problems.append(f"{key}: {exc}")
            continue
        if raw_profile(recording.profile) != raw_profile(profile):
            other_profiles += 1
            continue
        if recording.needs_review:
            unreviewed += 1
            continue
        diagnostic = recording_diagnostics(recording.clip)
        digest = metadata["sha256"]
        if digest not in quality_seen:
            quality_seen.add(digest)
            for label in ("possible clipping", "low level", "sound at clip boundary"):
                quality[label] += label in diagnostic
        previous = known.get(key)
        if recording.error:
            runtime_errors += 1
            continue
        if previous is not None and not previous["eligible"] or (
            recording.tempo is not None
            and command_words(recording.tempo.reference) != command_words(recording.reference)
        ):
            deviations += 1
            continue
        tokens = command_words(recording.reference)
        source = next((
            text for text in baseline
            if any(tokens[i:i + len(command_words(text))] == command_words(text)
                   for i in range(len(tokens) - len(command_words(text)) + 1))
        ), recording.reference)
        item = {
            "key": key, "reference": recording.reference, "transcript": recording.transcript,
            "source": previous["source"] if previous else recording.tempo.reference if recording.tempo else source, "eligible": True,
            "round": 0, "origin": "legacy", "errors": alignment(recording.reference, recording.transcript, command_words),
            "diagnostics": diagnostic, "audio_digest": digest,
        }
        if recording.tempo is not None:
            item["tempo"] = asdict(recording.tempo)
            item["timing"] = audio_timing(recording.clip)
        if digest in audio_positions:
            duplicates += 1
            position = audio_positions[digest]
            if command_words(evidence[position]["reference"]) != tokens:
                ambiguous.add(digest)
                problems.append(f"{key}: identical audio has conflicting reference labels; excluded from conclusions.")
            elif created > rows[position][0]:
                evidence[position], rows[position] = item, (created, item)
            continue
        audio_positions[digest] = len(evidence)
        evidence.append(item)
        rows.append((created, item))
    evidence = [item for item in evidence if item["audio_digest"] not in ambiguous]
    rows = [row for row in rows if row[1]["audio_digest"] not in ambiguous]
    rows.sort(key=lambda row: row[0])
    check_cancel()
    patterns: Counter[tuple[str, str, str]] = Counter()
    spacing = spelling = exact = 0
    for _, item in rows:
        item["speech_errors"] = sum(
            max(len(words(error["expected"])), len(words(error["heard"])))
            for error in item["errors"] if not spelling_note(error["expected"], error["heard"])
        )
        exact += not item["errors"]
        spacing += not item["errors"] and words(item["reference"]) != words(item["transcript"])
        clip_patterns = set()
        for error in item["errors"]:
            if spelling_note(error["expected"], error["heard"]):
                spelling += 1
            else:
                clip_patterns.add((error["kind"], error["expected"], error["heard"]))
        patterns.update(clip_patterns)
    details = []
    for (kind, expected, heard), count in patterns.most_common(20):
        span = command_words(expected)
        exposures = [
            item for _, item in rows
            if not span or any(command_words(item["reference"])[i:i + len(span)] == span
                               for i in range(len(command_words(item["reference"])) - len(span) + 1))
        ]
        recent = exposures[-8:]
        recent_misses = sum(any(
            (error["kind"], error["expected"], error["heard"]) == (kind, expected, heard)
            for error in item["errors"]
        ) for item in recent)
        ending = (
            kind == "replace" and expected.isalpha() and heard.isalpha()
            and expected.startswith(heard) and expected[len(heard):] in ("d", "ed", "s", "es", "ing")
        )
        details.append({
            "expected": expected, "heard": heard, "count": count, "exposures": len(exposures),
            "recent": len(recent), "recent_misses": recent_misses, "ending": ending,
            "contexts": len({item["source"] for item in exposures}),
        })
    used_text = seen | {item["reference"] for item in evidence}
    used_words = {word for text in used_text for word in command_words(text)}
    tested_pairs = sum(
        all(any(base in command_words(item["reference"]) for _, item in rows) for base in (root, ending))
        for root, ending, _, _ in ENDING_CONTRASTS
    )
    active = [item for item in details if item["recent_misses"]]
    recurring = [item for item in details if item["count"] >= 2]
    prompts: list[dict[str, str]] = []
    if any(item["ending"] for item in recurring) and (tested_pairs < 3 or active):
        for root, ending, first, second in ENDING_CONTRASTS:
            if root in used_words or ending in used_words or first in used_text or second in used_text:
                continue
            for word, text in ((root, first), (ending, second)):
                prompts.append({
                    "text": text, "source": first, "focus": word,
                    "reason": f"Diagnostic contrast {root}/{ending}: test ending transfer, not pronunciation",
                })
            if len(prompts) == 6:
                break
    elif any(item["count"] >= 2 for item in active):
        families = [
            name for name, (seeds, vocabulary) in FAMILIES.items()
            if any(set(command_words(item["expected"] + " " + item["heard"])) & (seeds | set(vocabulary))
                   for item in active)
            and name != "double-letter spelling"
        ]
        if families:
            prompts = new_word_prompts({"families": families}, used_words, used_text, 6)
    training = development = tempo_training = 0
    training_problem = ""
    if profile.model == "rumble" and evidence:
        try:
            dataset = split_collection(store, evidence, check_cancel=check_cancel, reserve_evaluation=reserve_evaluation)
            training, development = len(dataset["train"]), len(dataset["development"])
            tempo_training = sum(row.get("tempo_condition") in ("faster", "varied") for row in dataset["train"])
        except TrainingError as exc:
            training_problem = str(exc)
    recommendation = "none"
    reason = "No further calibration is supported by the current evidence."
    tempo_summary = compare_tempo(rows)
    diagnostic_kind = "words"
    if unreviewed:
        recommendation = "capture"
        reason = f"Review {unreviewed} flagged utterance(s) in Speech model > Test > Review failures and enter what you said. Unlabeled misses are excluded from scores and training."
        prompts = []
    elif problems or runtime_errors or sum(quality.values()) >= max(3, len(evidence) // 4):
        recommendation = "capture"
        reason = "Review recording/runtime problems before attributing differences to the speech model."
        prompts = []
    elif tempo_summary.get("capture"):
        recommendation, reason, prompts = "capture", tempo_summary["reason"], []
        diagnostic_kind = "tempo"
    elif tempo:
        prompts = tempo_prompts(used_words | {word for text in baseline for word in command_words(text)}, used_text)
        diagnostic_kind = "tempo"
        if prompts:
            recommendation = "diagnostic"
            reason = "Test the reported tempo issue with three new phrases at natural, faster and varied pace. Nine recordings compare the same words; no baseline restart or automatic training."
        else:
            reason = "The local tempo inventory has fewer than three unused targets. Review existing comparisons; no recycled tempo round was queued."
    elif tempo_summary.get("supported"):
        prompts = []
        diagnostic_kind = "tempo"
        if training >= 20 and development >= 8 and tempo_training:
            recommendation, reason = "tuning", tempo_summary["reason"]
        else:
            reason = "A requested-pace pattern appeared, but eligible faster/varied training clips or independent data are missing. Review readiness and the 12-second clip limit before tuning."
    elif len({item["expected"] for item in active}) >= 2 and training >= 20 and development >= 8:
        recommendation = "tuning"
        reason = "Mismatches remain across multiple words. A bounded Rumble tuning experiment is reasonable after reviewing the saved references; improvement is not guaranteed."
        prompts = []
    elif prompts:
        recommendation = "diagnostic"
        reason = "A repeated mismatch has not been tested across enough new vocabulary. Record this bounded diagnostic round naturally, then audit again before deciding about tuning."
    elif spelling:
        recommendation = "vocabulary"
        reason = "Review proper-name/vocabulary spelling rather than repeating speech practice for letter-count differences."
    elif active:
        reason = "Review the isolated saved mismatch; it does not yet establish a repeatable weakness. No additional round is justified automatically."
    if not evidence and not tempo:
        if not problems and not runtime_errors:
            reason = "No usable recordings match the current raw speech profile. Collect examples explicitly, or select the profile used for the saved recordings."
        prompts = []
    stats = {
        "files": len(before), "usable": len(evidence), "invalid": len(problems), "other_profiles": other_profiles,
        "runtime_errors": runtime_errors, "deviations": deviations, "exact": exact,
        "duplicates": duplicates,
        "spacing": spacing, "spelling": spelling, "contexts": len({item["source"] for item in evidence}),
        "references": len({tuple(command_words(item["reference"])) for item in evidence}),
        "training": training, "development": development,
        "unreviewed": unreviewed,
    }
    lines = [
        "RECOMMENDED NEXT STEP", reason, "",
        "WHAT WAS AUDITED",
        f"{len(before)} saved files; {len(evidence)} usable clips matching the current raw speech profile.",
        f"{other_profiles} other-profile clips, {deviations} known prompt deviations, {runtime_errors} runtime failures, {duplicates} duplicate-audio copies and {len(problems)} recording/label problems excluded.",
        f"{unreviewed} flagged utterances awaiting your reference text; excluded from accuracy and training.",
        "Correction on/off settings do not split raw recognition evidence. Expected text is used only for comparison.",
        "", "WHAT WORKED",
        f"{exact}/{len(evidence)} match after case/punctuation and known compound normalization.",
        "These are saved practice results, not an independent measure of general gameplay accuracy.",
        f"{stats['references']} distinct full references across {stats['contexts']} command contexts; repeated wording is not new coverage.",
        "", "SPELLING / SCORING ARTIFACTS",
        f"{spacing} spacing-only clips already covered by known compound normalization; {spelling} repeated-letter spelling spans.",
        "Letter-count differences are not evidence of mispronunciation. Vocabulary/correction changes remain explicit.",
        "", "RECOGNITION MISMATCHES - NOT A PRONUNCIATION DIAGNOSIS",
    ]
    for item in details:
        lines.append(
            f"{item['expected'] or '(extra words)'} -> {item['heard'] or '(omitted)'}: "
            f"{item['count']}/{item['exposures']} clips; {item['contexts']} source context{'s' if item['contexts'] != 1 else ''}; "
            f"{item['recent_misses']}/{item['recent']} recent clips still show this mismatch."
        )
    if not details:
        lines.append("No non-spelling mismatch found in the usable recordings.")
    lines.extend(("", "AUDIO INDICATORS", "; ".join(f"{label}: {count}" for label, count in quality.items()),
                  "Level/boundary checks are indicators, not a noise or phonetic diagnosis. No model was loaded or audio retranscribed.",
                  "", "TUNING READINESS"))
    lines.append(
        f"{training} training / {development} development clips after duplicate/context separation. Readiness is not proof that training will help."
        if training else training_problem or (
            "No eligible Rumble training clips." if profile.model == "rumble" else "Local weight tuning here is available only for Rumble."
        )
    )
    lines.append("These counts assess data only; runtime/model readiness is checked in fine-tuning preparation.")
    if tempo_summary:
        lines.append(f"{tempo_training} faster/varied clips are actually selected for weight training, not just development.")
    lines.append("Automatic voice learning uses held-out saved audio and applies only passing improvements when enabled. Manual training remains optional.")
    if prompts:
        lines.extend(("", f"PROPOSED DIAGNOSTIC ROUND - {len(prompts)} prompts, no baseline restart",
                      "Follow the displayed pace cue; do not strain or exaggerate speech. Successful clips are retained too."
                      if diagnostic_kind == "tempo" else "Read naturally without emphasizing endings. Successful clips are retained too."))
        lines.extend(
            f"{item['tempo_condition']}: {item['text']}" if "tempo_condition" in item else item["text"]
            for item in prompts
        )
    if tempo_summary:
        lines.extend(("", tempo_summary["text"]))
    if problems:
        lines.extend(("", "UNREADABLE RECORDINGS", *problems[:10]))
    lines.extend(("", "This audit is local and read-only. It changes no recordings, progress, corrections or weights."))
    check_cancel()
    if snapshot(store) != before:
        raise FailureRecordingError("Recordings changed during analysis. Analyze saved recordings again.")
    if tempo_summary and recommendation == "none":
        diagnostic_kind = "tempo"
    return RecordingAudit(profile, before, "\n".join(lines), recommendation, prompts, evidence, stats,
                          diagnostic_kind, tempo_summary)
