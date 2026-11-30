import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from dosbox_voice import gpu_runtime as gpu
from dosbox_voice.gpu_worker import RemoteRumble, receive, send


def wheel_bytes():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("torch/__init__.py", "")
        archive.writestr("nvidia/cublas/bin/cublas64_12.dll", b"dll")
    return stream.getvalue()


@pytest.fixture
def installer(tmp_path, monkeypatch):
    root = tmp_path / "gpu"
    monkeypatch.setattr(gpu, "runtime_root", lambda: root)
    monkeypatch.setattr(gpu.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 1024**3))
    data = wheel_bytes()
    monkeypatch.setattr(gpu, "DOWNLOADS", (("test", "https://example.invalid/test.whl", hashlib.sha256(data).hexdigest()),))

    def download(*args, **kwargs):
        response = io.BytesIO(data)
        response.url = "https://example.invalid/test.whl"
        return response

    monkeypatch.setattr(gpu.urllib.request, "urlopen", download)
    return root


def test_install_verifies_and_atomically_activates_without_models(installer):
    messages = []
    path = gpu.install(messages.append)
    assert gpu.installed_path() == path
    assert (path / "torch" / "__init__.py").is_file()
    assert "installed" in messages[-1]
    assert not (installer / "install.lock").exists()
    assert not list(path.rglob("*.safetensors"))


def test_corrupt_download_preserves_previous_runtime(installer, monkeypatch):
    previous = gpu.install()
    marker = (installer / "installed.json").read_bytes()
    monkeypatch.setattr(gpu, "DOWNLOADS", (("bad", "https://example.invalid/bad.whl", "0" * 64),))
    with pytest.raises(gpu.GpuError, match="Checksum"):
        gpu.install()
    assert (installer / "installed.json").read_bytes() == marker
    assert gpu.installed_path() == previous
    assert list(installer.glob("runtime-*")) == [previous]


@pytest.mark.parametrize("filename", ["../outside.dll", "/outside.dll", "C:/outside.dll", r"..\outside.dll"])
def test_archive_rejects_unsafe_paths(tmp_path, filename):
    wheel = tmp_path / "bad.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(filename, "bad")
    with pytest.raises(gpu.GpuError, match="Unsafe"):
        gpu.extract_wheel(wheel, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_cancellation_never_activates_partial_install(installer):
    with pytest.raises(gpu.GpuError, match="cancelled"):
        gpu.install(cancelled=lambda: True)
    assert gpu.installed_path() is None
    assert not list(installer.glob("runtime-*"))


def test_cpu_choice_never_probes_or_downloads(monkeypatch):
    monkeypatch.setattr(gpu, "activate_whisper", lambda: pytest.fail("explicit CPU must stay offline"))
    assert gpu.whisper_options("cpu", "auto") == ("cpu", "int8")


def test_auto_without_download_keeps_cpu_and_explicit_precision(monkeypatch):
    monkeypatch.setattr(gpu, "activate_whisper", lambda: False)
    assert gpu.whisper_options("auto", "auto") == ("cpu", "int8")
    assert gpu.whisper_options("auto", "float32") == ("cpu", "float32")


def test_supported_whisper_gpu_and_unsupported_precision(monkeypatch):
    import ctranslate2

    monkeypatch.setattr(gpu, "activate_whisper", lambda: True)
    monkeypatch.setattr(gpu, "compatible_nvidia_gpu", lambda: True)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda device: {"int8_float16"})
    assert gpu.whisper_options("auto", "auto") == ("cuda", "int8_float16")
    with pytest.raises(gpu.GpuError, match="unsupported"):
        gpu.whisper_options("cuda", "float16")


def test_old_gpu_auto_uses_cpu_but_explicit_cuda_reports_error(monkeypatch):
    import ctranslate2

    monkeypatch.setattr(gpu, "activate_whisper", lambda: True)
    monkeypatch.setattr(gpu, "compatible_nvidia_gpu", lambda: False)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    assert gpu.whisper_options("auto", "auto") == ("cpu", "int8")
    with pytest.raises(gpu.GpuError, match="Turing"):
        gpu.whisper_options("cuda", "auto")


def test_worker_protocol_surfaces_errors_and_disconnects():
    stream = io.BytesIO()
    send(stream, {"text": "open door"})
    stream.seek(0)
    assert receive(stream) == {"text": "open door"}
    with pytest.raises(gpu.GpuError, match="out of memory"):
        receive(io.BytesIO(b'{"error":"out of memory"}\n'))
    with pytest.raises(gpu.GpuError, match="disconnected"):
        receive(io.BytesIO())


def test_real_worker_loads_external_torch_without_initializing_tray(tmp_path, monkeypatch):
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    root = gpu.runtime_root()
    runtime = root / "runtime-test"
    torch = runtime / "torch"
    torch.mkdir(parents=True)
    (torch / "__init__.py").write_text(
        "from types import SimpleNamespace\ncuda = SimpleNamespace(is_available=lambda: False)\n",
        encoding="utf-8",
    )
    dll = runtime / "nvidia" / "cublas" / "bin" / "cublas64_12.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"test")
    (root / "installed.json").write_text(json.dumps({"revision": gpu.REVISION, "directory": runtime.name}))
    remote = RemoteRumble()
    process = remote.process
    try:
        assert not remote.info["available"]
    finally:
        remote.close()
    assert process.poll() == 0


def test_rumble_gpu_transcription_uses_isolated_worker(tmp_path, monkeypatch):
    from dosbox_voice.benchmark_models import RumbleAdapter, profile_for
    from dosbox_voice import gpu_worker

    calls = []

    class Remote:
        info = {"available": True, "device_name": "Test GPU"}

        def load(self, path, precision, adapter_id, context):
            calls.append((path, precision, adapter_id, context))
            return {"device": "cuda", "precision": "bfloat16"}

        def transcribe(self, audio):
            return "Open door."

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(gpu, "installed_path", lambda: tmp_path)
    monkeypatch.setattr(gpu_worker, "RemoteRumble", Remote)
    adapter = RumbleAdapter(profile_for("rumble"), device="auto", precision="auto")
    adapter._load_path(tmp_path)
    assert adapter._transcribe(np.ones(100, dtype=np.float32)) == "Open door."
    assert adapter.runtime_info["device"] == "cuda"
    assert adapter.runtime_info["precision"] == "bfloat16"
    adapter.close()
    assert calls[-1] == "closed"


def test_rumble_cuda_failure_does_not_retry_cpu(tmp_path, monkeypatch):
    from dosbox_voice.benchmark_models import RumbleAdapter, profile_for
    from dosbox_voice import gpu_worker

    class Remote:
        info = {"available": True}

        def load(self, *args):
            raise gpu.GpuError("CUDA out of memory")

        def close(self):
            pass

    monkeypatch.setattr(gpu, "installed_path", lambda: tmp_path)
    monkeypatch.setattr(gpu_worker, "RemoteRumble", Remote)
    adapter = RumbleAdapter(profile_for("rumble"), device="auto", precision="auto")
    try:
        with pytest.raises(gpu.GpuError, match="out of memory"):
            adapter._load_path(tmp_path)
        assert adapter._model is None
    finally:
        adapter.close()


def test_cli_gpu_download_is_an_explicit_action(monkeypatch):
    from dosbox_voice import cli

    calls = []
    monkeypatch.setattr(gpu, "install", lambda: calls.append("download"))
    assert cli.main(["--install-gpu-runtime"]) == 0
    assert calls == ["download"]
