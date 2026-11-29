import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from dosbox_voice.audio import AudioClip
from dosbox_voice.configuration import ConfigError, TranscriptionConfig, validate_transcription_profile
from dosbox_voice.failure_recordings import FailureRecording, FailureRecordingStore
from dosbox_voice.rumble_training import (
    TrainingError, atomic_json, evaluation_gate, read_example, split_collection, verify_adapter,
)


def recording(index, text):
    samples = np.sin(np.arange(8000, dtype=np.float32) * (0.01 + index * 0.001)) * 0.2
    return FailureRecording(AudioClip(samples, 16000, 0.5), text, TranscriptionConfig(model="rumble", compute_type="float32"))


def collection(tmp_path, count=28):
    store = FailureRecordingStore(tmp_path / "recordings")
    evidence = []
    for index in range(count):
        text = f"examine object {index}"
        key = store.save(recording(index, text), text)
        evidence.append({"key": key, "reference": text, "source": text, "eligible": True})
    return store, evidence


def test_dataset_rechecks_labels_excludes_faults_and_separates_audio_and_families(tmp_path):
    store, evidence = collection(tmp_path, 30)
    # Two contexts remain one family, not divided between train and development.
    evidence[1]["source"] = evidence[0]["source"]
    changed = store.load(evidence[-1]["key"])
    store.save(changed, "different words")
    evidence[-2]["eligible"] = False
    splits = split_collection(store, evidence)
    assert len(splits["train"]) >= 20 and len(splits["development"]) >= 8
    membership = {row["key"]: name for name, rows in splits.items() for row in rows}
    assert membership[evidence[0]["key"]] == membership[evidence[1]["key"]]
    assert evidence[-1]["key"] not in membership and evidence[-2]["key"] not in membership
    assert len({row["sha256"] for rows in splits.values() for row in rows}) == sum(map(len, splits.values()))
    row = splits["train"][0]
    store.save(store.load(row["key"]), "edited after review")
    with pytest.raises(TrainingError, match="changed"):
        read_example(row)


def test_identical_audio_and_ambiguous_labels_cannot_make_a_training_set(tmp_path):
    store = FailureRecordingStore(tmp_path / "recordings")
    evidence = []
    for index in range(30):
        text = f"examine object {index}"
        key = store.save(recording(0, text), text)
        evidence.append({"key": key, "reference": text, "source": text, "eligible": True})
    with pytest.raises(TrainingError, match="Available.*0 train, 0 development"):
        split_collection(store, evidence)


@pytest.mark.parametrize("change", [{"wer": 0.3}, {"correct": 4}, {"broad_wer": 0.21}, {"broad_correct": 2}])
def test_activation_requires_raw_improvement_without_command_or_coverage_regression(change):
    old = {"wer": 0.3, "correct": 5, "broad_wer": 0.2, "broad_correct": 3}
    good = {"wer": 0.2, "correct": 6, "broad_wer": 0.1, "broad_correct": 4}
    assert evaluation_gate(old, old, good)
    assert not evaluation_gate(old, old, good | change)


def test_adapter_identity_is_rumble_only_and_incomplete_candidates_are_rejected(tmp_path):
    identifier = "a" * 32
    validate_transcription_profile(TranscriptionConfig(model="rumble", compute_type="float32", rumble_adapter=identifier))
    with pytest.raises(ConfigError, match="Trained Rumble"):
        validate_transcription_profile(TranscriptionConfig(rumble_adapter=identifier))
    with pytest.raises(TrainingError, match="identifier"):
        verify_adapter("..", tmp_path)
    root = tmp_path / "adapters"
    atomic_json(root / identifier / "candidate.json", {"schema": 1, "id": identifier, "state": "training"})
    with pytest.raises(TrainingError, match="incomplete"):
        verify_adapter(identifier, tmp_path, root=root)


def test_rejected_trained_model_keeps_settings_available_and_stops_pending_runtime():
    from dosbox_voice.configuration import AppConfig
    from dosbox_voice.tray import RuntimeController
    config = AppConfig(transcription=TranscriptionConfig(model="rumble", compute_type="float32", rumble_adapter="a" * 32))
    runtime = RuntimeController(config)
    runtime._pending = "run"
    runtime.reject_model(config, "Adapter changed. Restore original Rumble in Model.")
    assert runtime.poll() == ["ERROR: Adapter changed. Restore original Rumble in Model."]
    assert runtime.status == "Error" and not runtime.quitting
    assert runtime.worker is None and runtime.stop_event.is_set()


@pytest.mark.skipif(os.environ.get("DOSBOX_VOICE_REAL_TRAINING_TEST") != "1", reason="Needs explicitly prepared real Rumble weights and training dependencies")
def test_real_rumble_optimizer_step_masked_loss_and_local_adapter_reload(tmp_path):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from peft import PeftModel
    from dosbox_voice.benchmark_models import RumbleAdapter, profile_for
    from dosbox_voice.rumble_training import add_lora, supervised_batch

    path = RumbleAdapter(profile_for("rumble"))._resolve(allow_download=False)
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    base = AutoModelForMultimodalLM.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager",
    )
    model = add_lora(base).train()
    batch = supervised_batch(processor, np.zeros(8000, dtype=np.float32), "look north")
    assert (batch["labels"][0, :10] == -100).all()
    assert (batch["labels"] != -100).sum() >= 3
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    loss = model(**batch, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    for family in ("audio_tower", "language_model"):
        assert any(family in name and p.grad is not None and p.grad.abs().sum() > 0 for name, p in model.named_parameters())
    name, parameter = next((name, p) for name, p in model.named_parameters() if "lora_B" in name and p.grad is not None and p.grad.abs().sum() > 0)
    before = parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(before, parameter)
    expected = parameter.detach().clone()
    model.save_pretrained(str(tmp_path), safe_serialization=True)
    base = model.unload()
    restored = PeftModel.from_pretrained(base, str(tmp_path), local_files_only=True).eval()
    assert torch.equal(dict(restored.named_parameters())[name], expected)
    inputs = processor.apply_transcription_request(audio=np.zeros(8000, dtype=np.float32), language="English")
    with torch.inference_mode():
        output = restored.generate(**inputs, max_new_tokens=4, do_sample=False)
    assert output.shape[-1] > inputs["input_ids"].shape[-1]


@pytest.mark.skipif(
    os.environ.get("DOSBOX_VOICE_REAL_WORKER_TEST") != "1" or os.name != "nt",
    reason="Opt-in real CPU worker integration with local Windows synthesized speech",
)
def test_real_worker_trains_and_evaluates_local_synthesized_speech(tmp_path, monkeypatch):
    import subprocess
    import sys
    import wave
    from uuid import uuid4
    from dosbox_voice.rumble_training import adapter_root
    from dosbox_voice.tempo_diagnostics import TempoLabel

    # Original synthetic test speech; never use or upload a user's recordings.
    nouns = (
        "clasp compass feather key coin lantern flask crystal hatch wallet badge shield chain "
        "chisel chalice shovel torch pouch shelf thread wreath cloth thorn leather tooth scroll "
        "flint spear grate trunk strap crest locket pendant helmet goblet"
    ).split()
    clips = [{"path": str(tmp_path / f"speech-{index}.wav"), "text": f"take the {noun}"} for index, noun in enumerate(nouns)]
    for index, clip in enumerate(clips):
        condition = ("natural", "faster", "varied")[index % 3] if index < 20 else (
            ("faster", "varied")[index % 2] if 28 <= index < 32 else "natural"
        )
        clip["condition"] = condition
        clip["rate"] = 3 if condition == "faster" else 0
        clip["speech"] = (
            f"<rate speed='-2'>take the </rate><rate speed='3'>{nouns[index]}</rate>"
            if condition == "varied" else clip["text"]
        )
    source = tmp_path / "speech.json"
    source.write_text(json.dumps(clips), encoding="utf-8")
    command = (
        "$voice=New-Object -ComObject SAPI.SpVoice; "
        f"$clips=Get-Content -Raw -LiteralPath '{source}' | ConvertFrom-Json; "
        "foreach ($clip in $clips) { $stream=New-Object -ComObject SAPI.SpFileStream; "
        "$stream.Format.Type=18; $stream.Open($clip.path,3); $voice.AudioOutputStream=$stream; "
        "$voice.Rate=$clip.rate; [void]$voice.Speak($clip.speech,8); $stream.Close() }"
    )
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    store = FailureRecordingStore(tmp_path / "recordings")
    rows = []
    profile = TranscriptionConfig(model="rumble", compute_type="float32")
    identifier = uuid4().hex
    for index, clip in enumerate(clips):
        with wave.open(clip["path"], "rb") as stream:
            rate = stream.getframerate()
            samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
        label = TempoLabel(identifier, clip["condition"], clip["text"]) if index < 20 or index >= 28 else None
        key = store.save(FailureRecording(AudioClip(samples, rate, len(samples) / rate), "", profile, tempo=label), clip["text"])
        rows.append({
            "store": str(store.root), "key": key, "reference": clip["text"],
            "profile": asdict(profile), "sha256": store.metadata(key)["sha256"],
            **({"tempo_condition": label.condition} if label is not None else {}),
        })
    for index, row in enumerate(rows[-8:]):
        row["broad"] = index >= 4
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    run = tmp_path / "run"
    atomic_json(run / "request.json", {
        "id": identifier, "parent": "", "tempo_evaluation": True,
        "dataset": {"train": rows[:20], "development": rows[20:28], "final": rows[28:]},
    })
    result = subprocess.run(
        [sys.executable, "-m", "dosbox_voice", "--training-worker", str(run / "request.json")],
        capture_output=True, text=True, timeout=300,
    )
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    assert result.returncode == 0, status["message"] + result.stderr
    evaluation = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["candidate"]["count"] == evaluation["base"]["count"] == 8
    assert evaluation["device"] in ("cpu", "cuda")
    assert all(condition + "_wer" in evaluation["candidate"] for condition in ("natural", "faster", "varied"))
    assert status["state"] in ("validated", "rejected")
    if status["state"] == "rejected":
        assert not (adapter_root() / identifier).exists()
    else:
        from dosbox_voice.benchmark_models import RumbleAdapter, profile_for
        verify_adapter(identifier, RumbleAdapter(profile_for("rumble"))._resolve(allow_download=False))


def test_tempo_gate_rejects_a_pace_regression_even_when_overall_wer_improves():
    old = {"wer": 0.3, "correct": 4, "broad_wer": 0.1, "broad_correct": 3,
           "natural_wer": 0.1, "natural_correct": 3,
           "faster_wer": 0.5, "faster_correct": 0, "varied_wer": 0.3, "varied_correct": 1}
    improved = {**old, "wer": 0.2, "correct": 5, "faster_wer": 0.2, "faster_correct": 1}
    assert evaluation_gate(old, old, improved)
    assert not evaluation_gate(old, old, {**improved, "varied_wer": 0.4})
    assert not evaluation_gate(old, old, {**improved, "varied_correct": 0})
    missing = improved.copy()
    missing.pop("faster_correct")
    with pytest.raises(TrainingError, match="Incomplete pace"):
        evaluation_gate(old, old, missing)


@pytest.mark.parametrize("count", [28, 125])
def test_tempo_variants_stay_in_training_inside_the_cap_and_reviewed_conditions_cannot_change(tmp_path, count):
    from dosbox_voice.tempo_diagnostics import tempo_prompts, prompt_label
    store, evidence = collection(tmp_path, count=count)
    for index, prompt in enumerate(tempo_prompts(set(), set())):
        key = store.save(replace(recording(index + count, prompt["text"]), tempo=prompt_label(prompt)), prompt["text"])
        evidence.append({"key": key, "reference": prompt["text"], "source": prompt["source"], "eligible": True})
    dataset = split_collection(store, evidence)
    train = {row["reference"] for row in dataset["train"]}
    development = {row["reference"] for row in dataset["development"]}
    assert not train & development
    tagged = [row for row in dataset["train"] if "tempo_condition" in row]
    assert len(tagged) == 9
    with pytest.raises(TrainingError, match="changed"):
        read_example({**tagged[0], "tempo_condition": "invalid"})
