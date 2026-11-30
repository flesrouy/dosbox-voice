from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Callable


# Curated pronunciation families, not an acoustic diagnosis from spelling.
FAMILIES = {
    "sh/ch": (
        {"switch", "hatch", "jacket", "matchbook", "chair", "chest", "enchanted", "search"},
        ("shield", "chain", "chisel", "chalice", "shovel", "shutter", "torch", "pouch", "brooch", "shelf"),
    ),
    "th": (
        {"north", "beneath", "theater", "feather", "with", "without", "mouth", "south"},
        ("thimble", "thread", "wreath", "cloth", "thorn", "weathervane", "leather", "tooth"),
    ),
    "consonant clusters": (
        {"crystal", "flask", "spring", "prints", "footprints", "brass", "bridge", "switch", "small"},
        ("clasp", "scroll", "flint", "spear", "sprocket", "grate", "trunk", "strap", "crest", "plaque"),
    ),
    "word endings": (
        {"damaged", "damage", "missing", "enchanted", "abandoned", "glowing", "written", "keeper", "keepers"},
        ("locket", "pendant", "gauntlet", "helmet", "compartment", "ointment", "goblet", "tablet"),
    ),
    "long vowels": (
        {"key", "coin", "seal", "gate", "cave", "room", "read", "take", "show"},
        ("sundial", "spool", "needle", "wheel", "rope", "quill", "kite", "stoneware"),
    ),
    "multisyllable words": (
        {"coordinates", "navigation", "maintenance", "reservation", "receptionist", "laboratory", "translator"},
        ("telescope", "medallion", "generator", "manuscript", "observatory", "mechanism", "compass", "tapestry"),
    ),
    "word boundaries": (
        {"bridgekeeper", "matchbook", "storyteller", "footprints", "access", "card", "room", "key"},
        ("hourglass", "trapdoor", "bookcase", "locksmith", "drawbridge", "signpost", "moonstone", "keyhole"),
    ),
    "double-letter spelling": (
        {"laffer", "ladder", "mirror", "letter", "riddle"},
        ("riddle", "hammer", "saddle", "ribbon", "button", "letter", "copper", "pepper", "raccoon", "terrace", "paddle", "rubble"),
    ),
}

NEW_WORD_TEMPLATES = (
    "carry the {word} through the corridor",
    "look for a {word} near the courtyard",
    "place the {word} on the desk",
    "tell the guard where you found the {word}",
    "check whether the {word} is still in your backpack",
    "bring a {word} to the visitor at the doorway",
    "describe the {word} before moving it",
    "leave the {word} next to the window",
    "ask your companion to find the {word}",
    "pick up the {word} and return to the courtyard",
    "remember where you last saw the {word}",
    "inspect a {word} without disturbing the nearby furniture",
)


def spelling_note(expected: str, heard: str) -> str:
    if expected != heard and expected.isalpha() and heard.isalpha():
        if re.sub(r"(.)\1+", r"\1", expected) == re.sub(r"(.)\1+", r"\1", heard):
            return (
                "Repeated-letter spelling differs; this may not be an audible pronunciation error. "
                "Raw scoring still requires the intended spelling."
            )
    return ""


@dataclass(frozen=True)
class Confusion:
    kind: str
    expected: str
    heard: str
    count: int
    exposures: int
    recent: int


def alignment(reference: str, transcript: str, tokenize: Callable[[str], list[str]]) -> list[dict[str, str]]:
    expected, heard = tokenize(reference), tokenize(transcript)
    return [
        {"kind": tag, "expected": " ".join(expected[a:b]), "heard": " ".join(heard[c:d])}
        for tag, a, b, c, d in SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes()
        if tag != "equal"
    ]


def analyze(
    evidence: list[dict[str, Any]], failures: list[dict[str, Any]], round_number: int,
    tokenize: Callable[[str], list[str]],
) -> dict[str, Any]:
    eligible = [item for item in evidence if item["eligible"]]
    references = [tokenize(item["reference"]) for item in eligible]
    counts: Counter[tuple[str, str, str]] = Counter()
    recent: Counter[tuple[str, str, str]] = Counter()
    families: Counter[str] = Counter()
    legacy_families: Counter[str] = Counter()
    for item in eligible:
        for error in item["errors"]:
            key = error["kind"], error["expected"], error["heard"]
            counts[key] += 1
            if item["round"] == round_number:
                recent[key] += 1
            family_counts = families if item["round"] == round_number else legacy_families if item["round"] == 0 else None
            if family_counts is not None:
                tokens = set(tokenize(error["expected"]) + tokenize(error["heard"]))
                for name, (seeds, vocabulary) in FAMILIES.items():
                    if tokens & (seeds | set(vocabulary)):
                        family_counts[name] += 1
                if error["kind"] == "insert":
                    family_counts["word boundaries"] += 1
    # Older checkpoints contain missed spans, but no transcripts or denominators.
    if not families:
        for failure in failures:
            if failure.get("round", round_number) != round_number:
                continue
            tokens = set(tokenize(" ".join(failure["focus"])))
            for name, (seeds, vocabulary) in FAMILIES.items():
                if tokens & (seeds | set(vocabulary)):
                    families[name] += 1
    patterns = []
    for (kind, expected, heard), count in sorted(counts.items(), key=lambda pair: (-recent[pair[0]], -pair[1], pair[0]))[:30]:
        span = tokenize(expected)
        exposures = sum(
            sum(tokens[i:i + len(span)] == span for i in range(len(tokens) - len(span) + 1))
            for tokens in references
        ) if span else len(eligible)
        patterns.append(asdict(Confusion(kind, expected, heard, count, exposures, recent[kind, expected, heard])))
    return {
        "round": round_number, "examples": len(eligible), "patterns": patterns[:30],
        "families": [name for name, _ in families.most_common()] + [
            name for name, _ in legacy_families.most_common() if name not in families
        ],
        "warnings": (
            ["Pronunciation families are hypotheses from confirmed text, not an acoustic diagnosis."]
            + (["Sparse evidence: collect more examples before drawing conclusions."] if len(eligible) < 12 else [])
            + (["Older misses have no recorded confusion transcript or exposure denominator."] if failures and not evidence else [])
            + ([f"{sum(item['round'] == 0 for item in eligible)} imported legacy examples have no reliable round tags; their patterns are aggregate, not recent-round scores."]
               if any(item["round"] == 0 for item in eligible) else [])
            + (["Some clips have microphone level/boundary warnings; check capture quality before attributing errors to word patterns."]
               if any("possible" in item.get("diagnostics", "") or "low level" in item.get("diagnostics", "") for item in eligible) else [])
        ),
    }


def new_word_prompts(
    analysis: dict[str, Any], used_words: set[str], used_text: set[str], limit: int,
) -> list[dict[str, str]]:
    targeted = analysis["families"]
    broader = [name for name in FAMILIES if name not in targeted]

    def interleave(names: list[str]) -> list[tuple[str, str]]:
        available = {name: [word for word in FAMILIES[name][1] if word not in used_words] for name in names}
        return [
            (name, available[name][index])
            for index in range(max((len(items) for items in available.values()), default=0))
            for name in names if index < len(available[name])
        ]

    focused = interleave(targeted)
    budget = (limit + 1) // 2
    candidates = focused[:budget] + interleave(broader) + focused[budget:]
    prompts = []
    for family, word in candidates:
        text = NEW_WORD_TEMPLATES[len(prompts) % len(NEW_WORD_TEMPLATES)].format(word=word)
        if word in used_words or text in used_text:
            continue
        prompts.append({
            "text": text, "source": text, "focus": word,
            "reason": f"New word: {family}" if family in analysis["families"] else f"New coverage: {family}",
        })
        used_words.add(word)
        used_text.add(text)
        if len(prompts) == limit:
            break
    return prompts


def describe(analysis: dict[str, Any], prompts: list[dict[str, str]] | None) -> str:
    lines = [f"LOCAL ROUND {analysis['round']} ANALYSIS - {analysis['examples']} confirmed recordings", "", "WHAT DIFFERED"]
    for item in analysis["patterns"][:8]:
        lines.append(
            f"{item['kind']}: {item['expected'] or '(extra words)'} -> {item['heard'] or '(omitted)'}; "
            f"{item['count']}/{item['exposures']} exposures, {item['recent']} this round."
        )
        note = spelling_note(item["expected"], item["heard"])
        if note:
            lines.append(note)
    if not analysis["patterns"]:
        lines.append("No detailed confirmed confusion evidence yet.")
    if prompts is not None:
        novel = [item["focus"] for item in prompts if item["reason"].startswith(("New word", "New coverage"))]
        retests = len(prompts) - len(novel)
        lines.extend(("", f"NEXT UP - {len(novel)} new words, {retests} retest{'s' if retests != 1 else ''}", ", ".join(novel)))
        lines.append("Targeted families: " + (", ".join(analysis["families"]) or "none established; broad vocabulary coverage"))
        for item in prompts:
            lines.append(f"{item['reason']}: {item['text']}")
    else:
        lines.extend(("", "Continue collecting prepares another new-word round."))
    lines.extend(("", "NEXT STEP: ACTUAL MODEL LEARNING", "This collection step has saved audio/text pairs, not changed your active weights. Automatic voice learning is on by default: it uses independent saved evaluation audio, waits until DOSBox and settings are closed, and applies only passing improvements. Prepare fine-tuning opens the optional manual workflow; no new recordings are needed.", "", "LIMITS"))
    lines.extend(analysis["warnings"])
    return "\n".join(lines)
