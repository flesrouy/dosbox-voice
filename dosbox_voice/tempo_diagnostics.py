from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
from uuid import uuid4

import numpy as np

from dosbox_voice.audio import AudioClip
from dosbox_voice.benchmark import words


CONDITIONS = ("natural", "faster", "varied")
INSTRUCTIONS = {
    "natural": "Natural pace: speak as you normally would",
    "faster": "Faster, steady pace: comfortable, not rushed",
    "varied": "Vary pace within the phrase; keep pauses brief",
}
TARGETS = (
    ("silver compass", "carry the silver compass across the courtyard"),
    ("woven tapestry", "inspect the woven tapestry beside the staircase"),
    ("copper cabinet", "unlock the copper cabinet behind the balcony"),
    ("velvet cushion", "place the velvet cushion underneath the portrait"),
    ("marble fountain", "search around the marble fountain for a token"),
    ("scarlet ribbon", "tie the scarlet ribbon around the parcel"),
    ("bronze telescope", "point the bronze telescope toward the horizon"),
    ("wooden pavilion", "walk past the wooden pavilion toward the orchard"),
    ("crystal pendant", "put the crystal pendant inside the satchel"),
)


@dataclass(frozen=True)
class TempoLabel:
    run: str
    condition: str
    reference: str

    @classmethod
    def parse(cls, data: Any) -> TempoLabel:
        if (
            not isinstance(data, dict) or set(data) != {"run", "condition", "reference"}
            or not isinstance(data["run"], str) or not re.fullmatch(r"[0-9a-f]{32}", data["run"])
            or data["condition"] not in CONDITIONS
            or not isinstance(data["reference"], str) or not words(data["reference"])
            or len(data["reference"]) > 1000
        ):
            raise ValueError("Invalid tempo diagnostic label.")
        return cls(**data)


def prompt_label(prompt: dict[str, str]) -> TempoLabel | None:
    if "tempo_condition" not in prompt and "tempo_run" not in prompt:
        return None
    return TempoLabel.parse({
        "run": prompt.get("tempo_run"), "condition": prompt.get("tempo_condition"),
        "reference": prompt["text"],
    })


def tempo_prompts(used_words: set[str], seen: set[str]) -> list[dict[str, str]]:
    targets = [(focus, text) for focus, text in TARGETS if not set(words(focus)) & used_words and text not in seen][:3]
    if len(targets) != 3:
        return []
    run = uuid4().hex
    result = []
    for index, (focus, text) in enumerate(targets):
        for condition in CONDITIONS[index:] + CONDITIONS[:index]:
            result.append({
                "text": text, "source": text, "focus": focus,
                "reason": "Diagnostic tempo: " + INSTRUCTIONS[condition],
                "tempo_run": run, "tempo_condition": condition,
            })
    return result


def audio_timing(clip: AudioClip) -> dict[str, float | int | bool]:
    audio = np.asarray(clip.samples, dtype=np.float64)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or type(clip.sample_rate) is not int or not 8000 <= clip.sample_rate <= 192000:
        raise ValueError("Tempo analysis requires finite mono audio at a supported sample rate.")
    step = max(1, clip.sample_rate // 50)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    threshold = max(0.005, rms * 0.15)
    frames = np.array([np.sqrt(np.mean(audio[start:start + step] ** 2)) for start in range(0, len(audio), step)])
    active = np.flatnonzero(frames > threshold)
    start = int(active[0]) * step if active.size else 0
    end = min(len(audio), (int(active[-1]) + 1) * step) if active.size else 0
    gaps = np.diff(active) - 1 if active.size else np.array([], dtype=int)
    edge = max(1, clip.sample_rate // 20)
    return {
        "active_span": (end - start) / clip.sample_rate,
        "leading_silence": start / clip.sample_rate,
        "trailing_silence": (len(audio) - end) / clip.sample_rate,
        "pauses": int(np.sum(gaps * step / clip.sample_rate >= 0.25)),
        "longest_pause": float(np.max(gaps) * step / clip.sample_rate) if gaps.size else 0.0,
        "end_sound": bool(np.sqrt(np.mean(audio[-edge:] ** 2)) > max(0.005, rms * 0.5)),
        "start_sound": bool(np.sqrt(np.mean(audio[:edge] ** 2)) > max(0.005, rms * 0.5)),
        "low_level": bool(rms < 0.01),
        "clipping": bool(np.any(np.abs(audio) >= 0.999)),
    }


def compare_tempo(rows: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
    tagged = [(created, item) for created, item in rows if item.get("tempo")]
    if not tagged:
        return {}
    run = tagged[-1][1]["tempo"]["run"]
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    attempts = 0
    for _, item in tagged:
        tag = item["tempo"]
        if tag["run"] != run:
            continue
        attempts += 1
        groups.setdefault(tag["reference"], {}).setdefault(tag["condition"], item)
    complete = {reference: group for reference, group in groups.items() if set(group) == set(CONDITIONS)}
    totals: dict[str, dict[str, Any]] = {}
    capture_keys = []
    for condition in CONDITIONS:
        clips = [group[condition] for group in complete.values()]
        totals[condition] = {
            "clips": len(clips), "matched": sum(item["speech_errors"] == 0 for item in clips),
            "word_errors": sum(item["speech_errors"] for item in clips),
            "omitted_words": sum(
                len(words(error["expected"])) for item in clips for error in item["errors"] if error["kind"] == "delete"
            ),
            "ending_losses": sum(
                error["kind"] == "replace" and error["expected"].isalpha() and error["heard"].isalpha()
                and error["expected"].startswith(error["heard"])
                and error["expected"][len(error["heard"]):] in ("d", "ed", "s", "es", "ing")
                for item in clips for error in item["errors"]
            ),
            "active_span": sum(item["timing"]["active_span"] for item in clips),
            "longest_pause": max((item["timing"]["longest_pause"] for item in clips), default=0),
        }
        for item in clips:
            timing = item["timing"]
            expected, heard = words(item["reference"]), words(item["transcript"])
            tail_missing = bool(heard) and len(heard) < len(expected) and expected[:len(heard)] == heard
            if item["speech_errors"] and (
                timing["end_sound"] or timing["start_sound"] or timing["low_level"] or timing["clipping"] or tail_missing and (
                    timing["trailing_silence"] >= 1.4 or timing["longest_pause"] >= 1.0
                )
            ):
                capture_keys.append(item["key"])
    worse = {
        condition: sum(group[condition]["speech_errors"] > group["natural"]["speech_errors"] for group in complete.values())
        for condition in ("faster", "varied")
    }
    supported = len(complete) == 3 and any(count >= 2 for count in worse.values()) and not capture_keys
    lines = [
        "PACE AND RHYTHM COMPARISON",
        f"{len(complete)}/3 complete prompt comparisons; {attempts} verified attempts in the latest tempo run.",
        "Each phrase is compared with itself. The first verified attempt per condition is used; retakes do not inflate the sample.",
    ]
    for condition, values in totals.items():
        lines.append(
            f"{condition}: {values['matched']}/{values['clips']} without non-spelling mismatches; "
            f"{values['word_errors']} word errors, {values['omitted_words']} omitted words, {values['ending_losses']} ending losses; "
            f"active-span estimate {values['active_span']:.2f}s; "
            f"longest internal pause estimate {values['longest_pause']:.2f}s."
        )
    for reference, group in complete.items():
        lines.append("Phrase: " + reference)
        lines.extend(f"  {condition}: heard {group[condition]['transcript']!r}" for condition in CONDITIONS)
    if len(complete) != 3:
        reason = "A phrase is missing a usable pace condition. Resume unfinished recordings or explicitly prepare a new tempo check; do not draw conclusions yet."
    elif capture_keys:
        reason = "Misses coincide with capture warnings. Review microphone level, clipping and possible cutoffs before blaming the decoder or training."
        lines.append("Capture-review clips: " + ", ".join(capture_keys))
    elif supported:
        reason = "Requested faster/varied pacing produced more errors across multiple matched prompts. This small pilot supports an optional varied-pace tuning experiment, not a claim of proven improvement."
    else:
        reason = "This small comparison did not establish a repeatable pace-associated weakness. No extra tempo practice is justified automatically."
    lines.extend((
        reason,
        "Conditions describe the requested delivery, not measured word timings. Energy-based spans/pauses are indicators; average rate cannot prove bursts or rhythm.",
        "No recordings were retranscribed and no model weights changed.",
    ))
    return {
        "run": run, "complete": len(complete), "conditions": totals, "supported": supported,
        "capture": bool(capture_keys), "text": "\n".join(lines), "reason": reason,
    }
