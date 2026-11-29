from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import statistics
import tempfile
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable


class BenchmarkError(RuntimeError):
    """A benchmark operation could not be completed."""


class BenchmarkCancelled(BenchmarkError):
    """The benchmark was cancelled between native operations."""


@dataclass(frozen=True)
class Prompt:
    key: str
    text: str
    command: bool = True


PROMPTS = tuple(
    Prompt(f"prompt-{index:02}", text, command)
    for index, (text, command) in enumerate((
        ("look north", True),
        ("go southeast", True),
        ("open the wooden chest", True),
        ("close the cellar door", True),
        ("take the brass key", True),
        ("drop the rusty sword", True),
        ("light the lantern", True),
        ("extinguish the torch", True),
        ("examine the silver amulet", True),
        ("read the ancient grimoire", True),
        ("unlock the iron gate with the brass key", True),
        ("put the lantern beside the wooden chest", True),
        ("ask the ferryman about the ruined tower", True),
        ("give the emerald to the merchant", True),
        ("take three silver coins from the leather pouch", True),
        ("turn the wheel twice", True),
        ("drink the healing potion", True),
        ("pull the lever beneath the portcullis", True),
        ("search the sarcophagus for a hidden compartment", True),
        ("climb the rope and cross the narrow bridge", True),
        ("The knight left his shield beside the night watchman's chair.", False),
        ("A dragon guards the crystal cavern beyond the waterfall.", False),
        ("I have twenty arrows, four gems, and one empty flask in my inventory.", False),
        ("The inscription says to wait until midnight before entering the sanctuary.", False),
    ), 1)
)


def benchmark_root() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "dosbox-voice" / "benchmarks"


def _write_json(path: Path, value: Any) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except OSError as exc:
        raise BenchmarkError(f"Could not save {path}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_audio(path: Path) -> Any:
    import numpy as np

    try:
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
                raise BenchmarkError(f"Expected mono 16-bit 16 kHz WAV: {path}")
            count = stream.getnframes()
            data = stream.readframes(count)
        if not count or len(data) != count * 2:
            raise BenchmarkError(f"Empty or truncated recording: {path}")
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    except (OSError, wave.Error, EOFError) as exc:
        raise BenchmarkError(f"Could not read recording {path}: {exc}") from exc


class Corpus:
    def __init__(self, directory: Path, manifest: dict[str, Any]) -> None:
        self.directory = directory
        self.manifest = manifest

    @classmethod
    def create(cls, root: Path, microphone: str | int | None) -> Corpus:
        directory = root / uuid.uuid4().hex
        try:
            directory.mkdir(parents=True)
        except OSError as exc:
            raise BenchmarkError(f"Could not create recording directory: {exc}") from exc
        corpus = cls(directory, {
            "schema": 1, "microphone": microphone, "sample_rate": 16000,
            "prompt_version": 1, "recordings": {},
        })
        corpus.save()
        return corpus

    @classmethod
    def load(cls, directory: Path) -> Corpus:
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BenchmarkError(f"Could not open corpus {directory}: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != 1:
            raise BenchmarkError("Unsupported recording manifest.")
        if manifest.get("sample_rate") != 16000 or manifest.get("prompt_version") != 1:
            raise BenchmarkError("Unsupported sample rate or prompt version.")
        entries = manifest.get("recordings")
        keys = {prompt.key for prompt in PROMPTS}
        if not isinstance(entries, dict) or not set(entries).issubset(keys):
            raise BenchmarkError("Invalid recording entries.")
        for key, entry in entries.items():
            if (
                not isinstance(entry, dict) or entry.get("file") != f"{key}.wav"
                or not isinstance(entry.get("reference"), str)
                or not words(entry["reference"])
                or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                or isinstance(entry.get("duration_seconds"), bool)
                or not isinstance(entry.get("duration_seconds"), (int, float))
                or not math.isfinite(entry["duration_seconds"])
                or entry["duration_seconds"] <= 0
            ):
                raise BenchmarkError(f"Invalid recording entry: {key}")
            path = directory / entry["file"]
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise BenchmarkError(f"Could not verify recording: {exc}") from exc
            if digest != entry["sha256"]:
                raise BenchmarkError(f"Recording changed or is corrupt: {key}")
            if abs(len(read_audio(path)) / 16000 - entry["duration_seconds"]) > 1 / 16000:
                raise BenchmarkError(f"Recording duration does not match manifest: {key}")
        return cls(directory, manifest)

    def save(self) -> None:
        _write_json(self.directory / "manifest.json", self.manifest)

    @classmethod
    def load_latest(cls, root: Path) -> Corpus | None:
        try:
            directories = list(root.iterdir())
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise BenchmarkError(f"Could not find saved recordings: {exc}") from exc
        try:
            directories = [
                directory for directory in directories
                if re.fullmatch(r"[0-9a-f]{32}", directory.name)
                and directory.is_dir() and not directory.is_symlink()
            ]
            directories.sort(
                key=lambda directory: (directory / "manifest.json").stat().st_mtime_ns,
                reverse=True,
            )
            for directory in directories:
                corpus = cls.load(directory)
                if corpus.manifest["recordings"]:
                    return corpus
        except OSError as exc:
            raise BenchmarkError(f"Could not find saved recordings: {exc}") from exc
        return None

    @property
    def identity(self) -> str:
        encoded = json.dumps(self.manifest, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def complete(self) -> bool:
        return len(self.manifest["recordings"]) == len(PROMPTS)

    def accept(
        self, prompt: Prompt, samples: Any, reference: str, *, microphone: Any = ...,
    ) -> None:
        import numpy as np

        if prompt not in PROMPTS or not words(reference):
            raise BenchmarkError("Read or correct the displayed reference before accepting.")
        samples = np.asarray(samples)
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
            raise BenchmarkError("Recording must contain finite mono samples.")
        if np.max(np.abs(samples)) < 0.0001:
            raise BenchmarkError("Recording is silent. Check the microphone and rerecord.")
        path = self.directory / f"{prompt.key}.wav"
        temporary = path.with_suffix(".tmp")
        pcm = (np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2")
        try:
            with wave.open(str(temporary), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(pcm.tobytes())
            temporary.replace(path)
            entry = {
                "file": path.name, "reference": reference.strip(),
                "duration_seconds": len(samples) / 16000,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "microphone": self.manifest["microphone"] if microphone is ... else microphone,
            }
            self.manifest["recordings"][prompt.key] = entry
            self.save()
        except (OSError, wave.Error) as exc:
            raise BenchmarkError(f"Could not save recording: {exc}") from exc
        finally:
            temporary.unlink(missing_ok=True)

    def delete(self, root: Path) -> None:
        # Only generated corpus directories and known files may be removed.
        if (
            self.directory.resolve().parent != root.resolve()
            or not re.fullmatch(r"[0-9a-f]{32}", self.directory.name)
            or self.directory.is_symlink()
        ):
            raise BenchmarkError("Refusing to delete a directory outside benchmark storage.")
        paths = [self.directory / f"{prompt.key}.wav" for prompt in PROMPTS]
        paths += [self.directory / "manifest.json"]
        try:
            unexpected = set(self.directory.iterdir()) - set(paths)
            if unexpected:
                raise BenchmarkError("Corpus contains unexpected files; nothing was deleted.")
            for path in paths:
                path.unlink(missing_ok=True)
            self.directory.rmdir()
        except OSError as exc:
            raise BenchmarkError(f"Could not delete recordings: {exc}") from exc


NUMBER_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    (str(value) for value in range(21)),
))


def words(text: str) -> list[str]:
    tokens = re.findall(r"\w+(?:['\u2019]\w+)*", text.casefold())
    return [NUMBER_WORDS.get(token, token.replace("\u2019", "'")) for token in tokens]


@dataclass(frozen=True)
class Score:
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    errors: tuple[str, ...]

    @property
    def wer(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / self.reference_words


def score(reference: str, transcript: str) -> Score:
    expected, actual = words(reference), words(transcript)
    if not expected:
        raise BenchmarkError("Reference must contain words.")
    matrix = [[0] * (len(actual) + 1) for _ in range(len(expected) + 1)]
    for i in range(len(expected) + 1):
        matrix[i][0] = i
    for j in range(len(actual) + 1):
        matrix[0][j] = j
    for i, left in enumerate(expected, 1):
        for j, right in enumerate(actual, 1):
            matrix[i][j] = min(
                matrix[i - 1][j] + 1, matrix[i][j - 1] + 1,
                matrix[i - 1][j - 1] + (left != right),
            )
    i, j = len(expected), len(actual)
    substitutions = deletions = insertions = 0
    errors = []
    while i or j:
        if i and j and matrix[i][j] == matrix[i - 1][j - 1] + (expected[i - 1] != actual[j - 1]):
            if expected[i - 1] != actual[j - 1]:
                substitutions += 1
                errors.append(f"{expected[i - 1]} -> {actual[j - 1]}")
            i, j = i - 1, j - 1
        elif i and matrix[i][j] == matrix[i - 1][j] + 1:
            deletions += 1
            errors.append(f"missing: {expected[i - 1]}")
            i -= 1
        else:
            insertions += 1
            errors.append(f"extra: {actual[j - 1]}")
            j -= 1
    return Score(substitutions, deletions, insertions, len(expected), tuple(reversed(errors)))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise BenchmarkError("No scored recordings.")
    timings = sorted(value for row in rows for value in row["seconds"])
    commands = [row for row in rows if row["command"]]
    denominator = sum(row["score"]["reference_words"] for row in rows)
    errors = sum(
        row["score"][kind]
        for row in rows for kind in ("substitutions", "deletions", "insertions")
    )
    command_times = [value for row in commands for value in row["seconds"]]
    return {
        "wer": errors / denominator,
        "command_accuracy": (
            sum(row["exact"] for row in commands) / len(commands) if commands else None
        ),
        "median_seconds": statistics.median(timings),
        "p95_seconds": timings[math.ceil(len(timings) * 0.95) - 1],
        "commands_within_two_seconds": (
            sum(value <= 2 for value in command_times) / len(command_times) if command_times else None
        ),
    }


def evaluate(
    corpus: Corpus,
    profiles: list[Any],
    factory: Callable[[str], Any],
    *,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[str], None] = lambda text: None,
    clock: Callable[[], float] = perf_counter,
    repeats: int = 3,
    workers: int = 1,
    quick: bool = False,
) -> dict[str, Any]:
    if not corpus.complete or not profiles or repeats < 1:
        raise BenchmarkError("Accept every prompt and select at least one model before comparing.")
    if workers not in (1, 2) or (not quick and workers != 1):
        raise BenchmarkError("Parallel replay is limited to two workers in quick accuracy mode.")
    if len({profile.key for profile in profiles}) != len(profiles):
        raise BenchmarkError("Select each model profile only once.")
    if quick:
        repeats = 1
    workers = min(workers, len(profiles))
    started_run = perf_counter()
    snapshot = Corpus.load(corpus.directory)
    identity = snapshot.identity
    recordings = [
        (prompt, snapshot.manifest["recordings"][prompt.key],
         read_audio(snapshot.directory / f"{prompt.key}.wav"))
        for prompt in PROMPTS
    ]
    report: dict[str, Any] = {
        "schema": 1, "corpus_identity": identity, "repeats": repeats,
        "prompt_version": snapshot.manifest["prompt_version"], "sample_rate": 16000,
        "recording_microphones": {
            key: entry.get("microphone", snapshot.manifest["microphone"])
            for key, entry in snapshot.manifest["recordings"].items()
        },
        "platform": {
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "normalization": "case/spacing/punctuation; number words zero through twenty -> digits",
        "evaluation_mode": "quick" if quick else "full",
        "workers": workers, "timing_valid": not quick,
        "latency": (
            "Not scored: quick replay may share CPU resources. Raw durations are diagnostic only."
            if quick else
            "warm replay processing to final text; excludes UI polling and keyboard typing"
        ),
        "models": [],
    }

    def check() -> None:
        if cancelled():
            raise BenchmarkCancelled("Benchmark cancelled; incomplete results were discarded.")

    def run_profile(profile: Any) -> dict[str, Any]:
        check()
        adapter = None
        result: dict[str, Any] = {"profile": asdict(profile), "rows": [], "error": None}
        try:
            progress(f"Loading {profile.label}...")
            adapter = factory(profile.key)
            started = clock()
            adapter.load()
            result["load_seconds"] = clock() - started
            check()
            if not quick:
                started = clock()
                adapter.transcribe(recordings[0][2].copy())
                result["warmup_seconds"] = clock() - started
            for number, (prompt, entry, samples) in enumerate(recordings, 1):
                check()
                outputs, timings = [], []
                for replay in range(repeats):
                    check()
                    progress(f"{profile.label}: prompt {number}/{len(recordings)}, replay {replay + 1}/{repeats}")
                    started = clock()
                    text = adapter.transcribe(samples.copy())
                    elapsed = clock() - started
                    if not isinstance(text, str):
                        raise BenchmarkError("Model returned a non-text transcript.")
                    outputs.append(text)
                    timings.append(elapsed)
                    check()
                measured = score(entry["reference"], outputs[0])
                result["rows"].append({
                    "prompt": prompt.key, "command": prompt.command,
                    "reference": entry["reference"], "transcript": outputs[0],
                    "repeated_transcripts": outputs, "seconds": timings,
                    "duration_seconds": entry["duration_seconds"],
                    "score": asdict(measured), "wer": measured.wer,
                    "exact": words(entry["reference"]) == words(outputs[0]),
                })
            result["summary"] = summarize(result["rows"])
            if quick:
                for field in ("median_seconds", "p95_seconds", "commands_within_two_seconds"):
                    result["summary"][field] = None
            result["runtime"] = getattr(adapter, "runtime_info", {})
        except BenchmarkCancelled:
            raise
        except Exception as exc:
            result["error"] = str(exc)
            progress(f"ERROR: {profile.label}: {exc}")
        finally:
            if adapter is not None:
                adapter.close()
        return result

    if workers == 1:
        report["models"] = [run_profile(profile) for profile in profiles]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="benchmark-model") as pool:
            futures = [pool.submit(run_profile, profile) for profile in profiles]
            report["models"] = [future.result() for future in futures]
    check()
    if Corpus.load(corpus.directory).identity != identity:
        raise BenchmarkError("Recordings changed during evaluation; results discarded.")
    report["models"].sort(key=lambda result: (
        result["error"] is not None,
        -(result.get("summary", {}).get("command_accuracy") or 0),
        result.get("summary", {}).get("wer", math.inf),
        result.get("summary", {}).get("median_seconds", math.inf) if not quick else 0,
    ))
    report["elapsed_seconds"] = perf_counter() - started_run
    report["ranking"] = (
        "complete runs: command accuracy, then WER; no latency ranking; failed runs last"
        if quick else
        "complete runs: command accuracy, then WER, then median latency; failed runs last"
    )
    return report


def export_report(path: Path, report: dict[str, Any]) -> None:
    if path.suffix.casefold() == ".json":
        _write_json(path, report)
        return
    if path.suffix.casefold() != ".csv":
        raise BenchmarkError("Choose a .json or .csv report file.")
    fields = ("model", "profile", "runtime", "corpus_identity", "error", "prompt",
              "reference", "transcript", "wer", "substitutions", "deletions", "insertions",
              "seconds", "repeated_transcripts", "evaluation_mode", "workers", "timing_valid")
    try:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for model in report["models"]:
                for row in model["rows"] or [{}]:
                    writer.writerow({
                        "model": model["profile"]["label"],
                        "profile": json.dumps(model["profile"]),
                        "runtime": json.dumps(model.get("runtime", {})),
                        "corpus_identity": report["corpus_identity"],
                        "error": model["error"], "prompt": row.get("prompt", ""),
                        "reference": row.get("reference", ""), "transcript": row.get("transcript", ""),
                        "wer": row.get("wer", ""),
                        **{kind: row.get("score", {}).get(kind, "") for kind in fields[9:12]},
                        "seconds": json.dumps(row.get("seconds", [])),
                        "repeated_transcripts": json.dumps(row.get("repeated_transcripts", [])),
                        "evaluation_mode": report.get("evaluation_mode", "full"),
                        "workers": report.get("workers", 1),
                        "timing_valid": report.get("timing_valid", True),
                    })
    except OSError as exc:
        raise BenchmarkError(f"Could not export report: {exc}") from exc
