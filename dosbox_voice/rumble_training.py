from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np

from dosbox_voice.failure_recordings import FailureRecordingStore


class TrainingError(RuntimeError):
    """A local training candidate could not be prepared or verified."""


_T = TypeVar("_T")


def _retry_windows_file_access(operation: Callable[[], _T]) -> _T:
    attempt = 0
    while True:
        try:
            return operation()
        except OSError as exc:
            # Python's text-file reader can expose CRT EACCES without a winerror.
            sharing_conflict = getattr(exc, "winerror", None) in (5, 32, 33) or (
                os.name == "nt" and isinstance(exc, PermissionError) and exc.errno == errno.EACCES
            )
            if not sharing_conflict or attempt == 19:
                raise
            attempt += 1
            time.sleep(0.025)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(_retry_windows_file_access(lambda: path.read_text(encoding="utf-8")))


def adapter_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "dosbox-voice" / "rumble-adapters"


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _retry_windows_file_access(lambda: temporary.replace(path))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_dependencies() -> None:
    from importlib.metadata import PackageNotFoundError, version
    from dosbox_voice.benchmark_models import _dependency_status, profile_for

    status = _dependency_status(profile_for("rumble"))
    if status:
        raise TrainingError(status)
    try:
        installed = version("peft")
    except PackageNotFoundError as exc:
        raise TrainingError("Training needs PEFT 0.22.0. Explicitly install dosbox-voice[training] or use a training-enabled portable build.") from exc
    if installed != "0.22.0":
        raise TrainingError(f"Training requires tested PEFT 0.22.0; found {installed}.")


def supervised_batch(processor: Any, samples: np.ndarray, reference: str) -> Any:
    import torch

    if not reference.strip() or len(reference) > 1000 or "<|" in reference or "<asr_" in reference:
        raise TrainingError("Training requires plain confirmed transcript text, not model control tokens.")
    prefix = processor.apply_transcription_request(
        audio=samples, language="English", tokenize=False,
    )[0]
    prefix_batch = processor(text=[prefix], audio=[samples.copy()], sampling_rate=16000, return_tensors="pt")
    batch = processor(
        text=[prefix + reference + processor.tokenizer.eos_token],
        audio=[samples.copy()], sampling_rate=16000, return_tensors="pt",
    )
    length = prefix_batch["input_ids"].shape[-1]
    if not torch.equal(batch["input_ids"][:, :length], prefix_batch["input_ids"]):
        raise TrainingError("Native processor changed the prompt boundary while encoding supervised labels.")
    labels = batch["input_ids"].clone()
    labels[:, :length] = -100
    labels[batch["attention_mask"] == 0] = -100
    if not torch.any(labels != -100):
        raise TrainingError("Transcript contains no supervised tokens.")
    batch["labels"] = labels
    return batch


def add_lora(model: Any) -> Any:
    from peft import LoraConfig, get_peft_model

    targets = [
        name for name, _ in model.named_modules()
        if re.fullmatch(r"model\.(audio_tower|language_model)\.layers\.\d+\.self_attn\.(q_proj|v_proj)", name)
    ]
    if not any(".audio_tower." in name for name in targets) or not any(".language_model." in name for name in targets):
        raise TrainingError("Rumble audio/decoder attention modules do not match the verified LoRA layout.")
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, lora_dropout=0.0, bias="none"))


def verify_adapter(adapter_id: str, base_path: Path, *, root: Path | None = None) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", adapter_id):
        raise TrainingError("Invalid trained Rumble identifier.")
    path = (root or adapter_root()) / adapter_id
    if path.is_symlink():
        raise TrainingError("Trained model must not be a symbolic link.")
    try:
        if (path / "candidate.json").stat().st_size > 2_000_000:
            raise TrainingError("Trained model manifest exceeds its size limit.")
        manifest = read_json(path / "candidate.json")
        if (
            manifest["schema"] != 1 or manifest["id"] != adapter_id
            or manifest["state"] != "validated" or manifest["base_path"] != str(base_path.resolve())
            or manifest["evaluation"]["passed"] is not True
            or not isinstance(manifest["files"], dict) or not manifest["files"]
        ):
            raise TrainingError("Candidate is incomplete, incompatible, or failed evaluation.")
        for name, digest in manifest["files"].items():
            file = path / name
            if name not in ("adapter_config.json", "adapter_model.safetensors") or file.is_symlink() or file_hash(file) != digest:
                raise TrainingError("Trained adapter changed or is corrupt.")
        for name, digest in manifest["base_files"].items():
            file = base_path / name
            if Path(name).name != name or file_hash(file) != digest:
                raise TrainingError("Base Rumble weights changed since training.")
        if set(manifest["files"]) != {"adapter_config.json", "adapter_model.safetensors"}:
            raise TrainingError("Adapter files are incomplete.")
        if not any(name.endswith(".safetensors") for name in manifest["base_files"]):
            raise TrainingError("Base weight identity is missing.")
        for rows in manifest["dataset"].values():
            for row in rows:
                read_example(row)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise TrainingError(f"Could not verify trained Rumble: {exc}") from exc
    return path


def split_collection(
    store: FailureRecordingStore, evidence: list[dict[str, Any]], *,
    check_cancel: Callable[[], None] | None = None,
    reserve_evaluation: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    from dosbox_voice.calibration import command_words

    rows: dict[str, dict[str, Any]] = {}
    groups: dict[str, set[str]] = {}
    ambiguous = set()
    for item in evidence:
        if check_cancel is not None:
            check_cancel()
        if not item["eligible"]:
            continue
        recording = store.load(item["key"])
        metadata = store.metadata(item["key"])
        if recording.needs_review or recording.error or recording.reference != item["reference"] or recording.clip.duration_seconds > 12:
            continue
        digest = metadata["sha256"]
        if digest in rows and rows[digest]["reference"] != recording.reference:
            ambiguous.add(digest)
            continue
        rows[digest] = {
            "key": item["key"], "store": str(store.root), "sha256": digest,
            "reference": recording.reference, "source": item["source"], "profile": asdict(recording.profile),
            **({"tempo_condition": recording.tempo.condition} if recording.tempo is not None else {}),
        }
        for group in (" ".join(command_words(item["source"])),
                      " ".join(command_words(recording.reference))):
            groups.setdefault(group, set()).add(digest)
    for digest in ambiguous:
        rows.pop(digest)
    components = [{digest} for digest in rows]
    for members in groups.values():
        if check_cancel is not None:
            check_cancel()
        overlapping = [component for component in components if component & members]
        if overlapping:
            merged = set().union(*overlapping)
            components = [component for component in components if not component & merged] + [merged]
    components.sort(key=lambda group: (
        any("tempo_condition" in rows[digest] for digest in group), len(group), sorted(group),
    ))
    final: list[dict[str, Any]] = []
    if reserve_evaluation:
        reserved: set[str] = set()
        selected: set[str] = set()
        ordered = [digest for component in components for digest in sorted(component)]
        tempo = any("tempo_condition" in row for row in rows.values())
        requirements = [("faster", 2), ("varied", 2), ("broad", 4)] if tempo else [("focused", 4), ("broad", 4)]
        for condition, count in requirements:
            candidates = [
                digest for digest in ordered if digest not in selected and (
                    rows[digest].get("tempo_condition") in (None, "natural") if condition == "broad"
                    else rows[digest].get("tempo_condition") == condition if tempo else True
                )
            ]
            # Keep labelled natural speech in the check, without inventing pace labels for older audio.
            if condition == "broad" and tempo:
                natural = [digest for digest in candidates if rows[digest].get("tempo_condition") == "natural"]
                preferred = [digest for digest in natural if digest in reserved] or natural[:1]
                candidates = (
                    preferred
                    + [digest for digest in candidates if "tempo_condition" not in rows[digest]]
                    + [digest for digest in natural if digest not in preferred]
                )
            for digest in candidates[:count]:
                final.append({**rows[digest], "broad": condition == "broad"})
                selected.add(digest)
                reserved.update(next(component for component in components if digest in component))
            if len(candidates) < count:
                raise TrainingError(f"Not enough saved independent evaluation audio for {condition}: need {count}, found {len(candidates)}.")
        if tempo and not any(row.get("tempo_condition") == "natural" for row in final):
            raise TrainingError("Saved pace evaluation needs at least one confirmed natural-pace recording.")
        components = [component for component in components if not component & reserved]
    development: list[dict[str, Any]] = []
    training: list[dict[str, Any]] = []
    # Prefer existing independent examples for development, not all of a new tempo study.
    for component in components:
        if check_cancel is not None:
            check_cancel()
        target = development if len(development) < 8 else training
        target.extend(rows[digest] for digest in sorted(component))
    if len(training) < 20 or len(development) < 8:
        raise TrainingError(
            f"Need at least 20 independent training and 8 development clips (at most 12 seconds each). "
            f"Available after duplicate/family separation: {len(training)} train, {len(development)} development. "
            + ("Eight saved evaluation clips and their related contexts are held out."
               if reserve_evaluation else "Eight final-test clips are reserved separately.")
        )
    training.sort(key=lambda row: "tempo_condition" not in row)
    return {"train": training[:100], "development": development, **({"final": final} if reserve_evaluation else {})}


def validate_dataset(splits: dict[str, list[dict[str, Any]]], *, tempo: bool, saved: bool) -> None:
    from collections import Counter
    from dosbox_voice.calibration import command_words

    if set(splits) != {"train", "development", "final"} or len(splits["train"]) < 20 or len(splits["development"]) < 8 or len(splits["final"]) != 8:
        raise TrainingError("Dataset readiness requirements are not satisfied.")
    if sum(bool(row.get("broad")) for row in splits["final"]) != 4:
        raise TrainingError("Final comparison needs four reserved broad-coverage clips.")
    if tempo:
        conditions = Counter(row.get("tempo_condition") for row in splits["final"])
        if saved:
            valid = (
                conditions["faster"] == conditions["varied"] == 2 and conditions["natural"] >= 1
                and set(conditions) <= {None, "natural", "faster", "varied"}
                and all(bool(row.get("broad")) == (row.get("tempo_condition") in (None, "natural")) for row in splits["final"])
            )
        else:
            valid = conditions == {"natural": 4, "faster": 2, "varied": 2} and all(
                bool(row.get("broad")) == (row.get("tempo_condition") == "natural") for row in splits["final"]
            )
        if not valid:
            raise TrainingError("Pace evaluation needs natural, two faster and two varied clips, with four broad-coverage clips.")
    hashes = [row["sha256"] for split in splits.values() for row in split]
    if len(hashes) != len(set(hashes)):
        raise TrainingError("Duplicate audio leaked across dataset splits.")
    owners: dict[str, str] = {}
    for name, split in splits.items():
        for row in split:
            for text in (row["reference"], row.get("source", row["reference"])):
                context = " ".join(command_words(text))
                if owners.setdefault(context, name) != name:
                    raise TrainingError("Related command contexts leaked across dataset splits.")
            read_example(row)


def read_example(row: dict[str, Any]) -> Any:
    store = FailureRecordingStore(Path(row["store"]))
    recording = store.load(row["key"])
    if (
        recording.needs_review or recording.error or recording.reference != row["reference"]
        or asdict(recording.profile) != row["profile"] or store.metadata(row["key"])["sha256"] != row["sha256"]
        or row.get("tempo_condition") != (recording.tempo.condition if recording.tempo is not None else None)
    ):
        raise TrainingError("A dataset recording/reference/profile changed after review.")
    if recording.clip.duration_seconds > 12:
        raise TrainingError("Training clips must be at most 12 seconds; rerecord without truncating the reference.")
    audio = recording.clip.samples.copy()
    if recording.clip.sample_rate != 16000:
        import soxr
        audio = soxr.resample(audio, recording.clip.sample_rate, 16000)
    return np.asarray(audio, dtype=np.float32)


def evaluation_gate(current: dict[str, float], base: dict[str, float], candidate: dict[str, float]) -> bool:
    passed = all(
        candidate["wer"] < old["wer"]
        and candidate["correct"] >= old["correct"]
        and candidate["broad_wer"] <= old["broad_wer"]
        and candidate["broad_correct"] >= old["broad_correct"]
        for old in (current, base)
    )
    for condition in ("natural", "faster", "varied"):
        wer, correct = condition + "_wer", condition + "_correct"
        if any(wer in result or correct in result for result in (current, base, candidate)):
            if not all(wer in result and correct in result for result in (current, base, candidate)):
                raise TrainingError("Incomplete pace-specific evaluation metrics.")
            passed = passed and all(
                candidate[wer] <= old[wer] and candidate[correct] >= old[correct]
                for old in (current, base)
            )
    return passed


def run_worker(request_path: Path) -> int:
    import logging
    import math
    import shutil
    from dosbox_voice.benchmark import score
    from dosbox_voice.benchmark_models import RumbleAdapter, profile_for
    from dosbox_voice.calibration import command_words

    run = request_path.parent
    status_path = run / "status.json"

    def status(state: str, message: str) -> None:
        atomic_json(status_path, {"state": state, "message": message})

    def check_cancelled() -> None:
        if (run / "cancel").exists():
            raise TrainingError("Training cancelled. Previous model is unchanged.")

    def evaluate(model: Any, processor: Any, rows: list[dict[str, Any]], device: str) -> dict[str, float]:
        errors = total = correct = broad_errors = broad_total = broad_correct = 0
        model.eval()
        pace: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            check_cancelled()
            audio = read_example(row)
            inputs = processor.apply_transcription_request(
                audio=audio, language="English", processor_kwargs={"sampling_rate": 16000},
            ).to(device, dtype=model.dtype)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            text = processor.decode(output[:, inputs["input_ids"].shape[-1]:], return_format="transcription_only")
            transcript = text if isinstance(text, str) else text[0]
            result = score(row["reference"], transcript)
            misses = result.substitutions + result.deletions + result.insertions
            matched = command_words(row["reference"]) == command_words(transcript)
            errors += misses
            total += result.reference_words
            correct += matched
            if row.get("tempo_condition"):
                values = pace.setdefault(row["tempo_condition"], [0, 0, 0])
                values[0] += misses
                values[1] += result.reference_words
                values[2] += matched
            if row.get("broad", False):
                broad_errors += misses
                broad_total += result.reference_words
                broad_correct += matched
            status("evaluating", f"Raw comparison: {index + 1}/{len(rows)} clips on {device}.")
        metrics = {
            "wer": errors / total, "correct": correct, "count": len(rows),
            "broad_wer": broad_errors / broad_total if broad_total else 0,
            "broad_correct": broad_correct,
        }
        for condition, (misses, count, matches) in pace.items():
            metrics[condition + "_wer"] = misses / count
            metrics[condition + "_correct"] = matches
        return metrics

    try:
        training_dependencies()
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        from peft import PeftModel
        request = read_json(request_path)
        splits = request["dataset"]
        validate_dataset(splits, tempo=bool(request.get("tempo_evaluation")), saved=bool(request.get("saved_evaluation")))
        path = RumbleAdapter(profile_for("rumble"))._resolve(allow_download=False)
        base_files = {
            file.name: file_hash(file) for file in path.iterdir()
            if file.is_file() and file.suffix in (".safetensors", ".json", ".jinja", ".jinja2", ".txt")
        }
        if shutil.disk_usage(run).free < 1024 * 1024 * 1024:
            raise TrainingError("Training requires at least 1 GB of free output space.")
        import psutil
        if psutil.virtual_memory().available < 3 * 1024**3:
            raise TrainingError("Training requires at least 3 GB of available system memory; close other workloads and retry.")
        device = "cpu"
        reason = "CUDA unavailable; CPU fallback can be very slow."
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 1024**3:
            device, reason = "cuda", "Using available local CUDA GPU."
        elif torch.cuda.is_available():
            reason = "Less than 4 GB free GPU memory; CPU fallback selected before training."
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.manual_seed(17)
        status("loading", reason)
        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, dtype=dtype, attn_implementation="eager",
        ).to(device)
        base_result = evaluate(model, processor, splits["final"], device)
        current_result = base_result
        if request["parent"]:
            old_path = verify_adapter(request["parent"], path)
            model = PeftModel.from_pretrained(model, str(old_path), local_files_only=True)
            current_result = evaluate(model, processor, splits["final"], device)
            model = model.unload()
        model = add_lora(model)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-4)
        best = float("inf")
        best_path = run / "best"
        steps = 0
        # Finite personal adaptation; development data alone selects the checkpoint.
        for epoch in range(2):
            model.train()
            for index, row in enumerate(splits["train"]):
                check_cancelled()
                batch = supervised_batch(processor, read_example(row), row["reference"]).to(device, dtype=dtype)
                if index % 4 == 0:
                    optimizer.zero_grad(set_to_none=True)
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise TrainingError("Training produced a non-finite loss.")
                group_size = min(4, len(splits["train"]) - (index // 4) * 4)
                (loss / group_size).backward()
                if index % 4 == 3 or index + 1 == len(splits["train"]):
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    steps += 1
                status("training", f"{reason} Epoch {epoch + 1}/2, clip {index + 1}/{min(100, len(splits['train']))}; loss {loss.item():.4f}.")
            model.eval()
            development_loss = 0.0
            with torch.no_grad():
                for row in splits["development"]:
                    check_cancelled()
                    batch = supervised_batch(processor, read_example(row), row["reference"]).to(device, dtype=dtype)
                    development_loss += float(model(**batch, use_cache=False).loss)
            if not math.isfinite(development_loss):
                raise TrainingError("Development loss was non-finite.")
            if development_loss >= best:
                break
            best = development_loss
            model.save_pretrained(str(best_path), safe_serialization=True)
        model = model.unload()
        model = PeftModel.from_pretrained(model, str(best_path), local_files_only=True).eval()
        candidate = evaluate(model, processor, splits["final"], device)
        passed = evaluation_gate(current_result, base_result, candidate)
        evaluation = {
            "current": current_result, "base": base_result, "candidate": candidate, "passed": passed,
            "device": device, "device_reason": reason,
        }
        atomic_json(run / "evaluation.json", evaluation)
        check_cancelled()
        summary = (
            f"Raw WER base/current/candidate: {base_result['wer']:.1%} / {current_result['wer']:.1%} / {candidate['wer']:.1%}. "
            f"Candidate exact: {candidate['correct']}/8; broad: {candidate['broad_correct']}/4, WER {candidate['broad_wer']:.1%}."
        )
        if request.get("tempo_evaluation"):
            summary += " Pace WER natural/faster/varied: " + " / ".join(
                f"{candidate[condition + '_wer']:.1%}" for condition in ("natural", "faster", "varied")
            ) + "."
        if not passed:
            status("rejected", f"No activation: raw evaluation gate failed. {summary} Full results are saved in evaluation.json.")
            return 0
        destination = adapter_root() / request["id"]
        destination.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(str(destination), safe_serialization=True)
        files = {name: file_hash(destination / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
        atomic_json(destination / "candidate.json", {
            "schema": 1, "id": request["id"], "state": "validated", "base_path": str(path.resolve()),
            "base_files": base_files, "files": files, "evaluation": evaluation, "parent": request["parent"],
            "dataset": splits, "steps": steps, "device": device, "rank": 4, "learning_rate": 1e-4,
            "gradient_accumulation": 4,
        })
        verify_adapter(request["id"], path)
        status("validated", f"{summary} Passed evaluation; confirm activation to use {request['id']}.")
        return 0
    except Exception as exc:
        logging.getLogger(__name__).exception("Local Rumble training failed")
        status("error", f"Training failed: {exc}")
        return 1
