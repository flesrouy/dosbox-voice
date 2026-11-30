"""Isolate CUDA Torch from Whisper's differently versioned CUDA/cuDNN DLLs."""

from __future__ import annotations

import base64
import importlib.abc
import importlib.machinery
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys

import numpy as np

from dosbox_voice.gpu_runtime import GpuError, installed_path


MAX_MESSAGE = 32 * 1024**2


def send(stream, value: dict) -> None:
    data = json.dumps(value).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE:
        raise GpuError("GPU worker message exceeds the supported recording size.")
    stream.write(data)
    stream.flush()


def receive(stream) -> dict:
    data = stream.readline(MAX_MESSAGE + 1)
    if not data or len(data) > MAX_MESSAGE or not data.endswith(b"\n"):
        raise GpuError("GPU worker disconnected or returned an oversized response.")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise GpuError("GPU worker returned an invalid response.")
    if "error" in result:
        raise GpuError(result["error"])
    return result


class TorchFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root: Path):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            return importlib.machinery.PathFinder.find_spec(
                fullname, [str(self.root)] if path is None else path,
            )
        return None


class RemoteRumble:
    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.connection: socket.socket | None = None
        self.stream = None
        token = secrets.token_hex(32)
        listener = socket.socket()
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(120)
            address = listener.getsockname()
            command = (
                [sys.executable] if getattr(sys, "frozen", False)
                else [sys.executable, "-m", "dosbox_voice.desktop"]
            )
            environment = dict(os.environ, DOSBOX_VOICE_GPU_TOKEN=token)
            self.process = subprocess.Popen(
                [*command, "--gpu-worker", str(address[1])],
                env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.connection, _ = listener.accept()
            self.connection.settimeout(300)
            self.stream = self.connection.makefile("rwb")
            hello = receive(self.stream)
            if not secrets.compare_digest(hello.get("token", ""), token):
                raise GpuError("GPU worker authentication failed.")
            self.info = hello
        except (OSError, ValueError, GpuError):
            self.close()
            raise
        finally:
            listener.close()

    def request(self, operation: str, **values):
        if self.stream is None:
            raise GpuError("GPU worker is not connected.")
        try:
            send(self.stream, {"operation": operation, **values})
            return receive(self.stream)
        except (OSError, ValueError) as exc:
            raise GpuError(f"GPU worker communication failed: {exc}") from exc

    def load(self, path: Path, precision: str, adapter_id: str, context: str) -> dict:
        return self.request(
            "load", path=str(path), precision=precision,
            adapter_id=adapter_id, context=context,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        return self.request("transcribe", audio=base64.b64encode(audio.tobytes()).decode("ascii"))["text"]

    def close(self) -> None:
        if self.connection is not None:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                logging.getLogger(__name__).debug("GPU worker connection already closed.", exc_info=True)
        if self.stream is not None:
            self.stream.close()
        if self.connection is not None:
            self.connection.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # This handle owns only the worker started above, never another app.
                self.process.terminate()
                self.process.wait(timeout=10)
        self.stream = self.connection = self.process = None


def run_worker(port: int) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=120) as connection:
        connection.settimeout(None)
        with connection.makefile("rwb") as stream:
            try:
                path = installed_path()
                if path is None:
                    raise GpuError("GPU Torch runtime is not installed.")
                sys.meta_path.insert(0, TorchFinder(path))
                sys.path.insert(0, str(path))
                # Do not inherit Whisper's CUDA 12 DLL directories in this process.
                os.environ["PATH"] = os.pathsep.join(
                    part for part in os.environ.get("PATH", "").split(os.pathsep)
                    if str(path / "nvidia").lower() not in part.lower()
                )
                import torch

                available = torch.cuda.is_available()
                if available:
                    capability = torch.cuda.get_device_capability()
                    supported = [
                        int(arch.removeprefix("sm_")) for arch in torch.cuda.get_arch_list()
                        if arch.startswith("sm_")
                    ]
                    available = bool(supported) and capability[0] * 10 + capability[1] >= min(supported)
                send(stream, {
                    "token": os.environ.pop("DOSBOX_VOICE_GPU_TOKEN"), "available": available,
                    "device_name": torch.cuda.get_device_name() if available else "CPU (GPU unsupported or unavailable)",
                    "bf16": available and torch.cuda.is_bf16_supported(),
                    "torch_version": getattr(torch, "__version__", "unknown"),
                    "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
                    "cuda_compiled": hasattr(getattr(torch, "_C", None), "_cuda_getDeviceCount"),
                })
                model = processor = None
                while True:
                    line = stream.readline(MAX_MESSAGE + 1)
                    if not line:
                        return 0
                    if len(line) > MAX_MESSAGE:
                        raise GpuError("GPU request exceeds supported recording size.")
                    request = json.loads(line)
                    if request["operation"] == "load":
                        from transformers import AutoModelForMultimodalLM, AutoProcessor

                        precision = request["precision"]
                        if precision == "auto":
                            precision = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
                        dtype = getattr(torch, precision)
                        processor = AutoProcessor.from_pretrained(
                            request["path"], local_files_only=True, trust_remote_code=False,
                        )
                        model = AutoModelForMultimodalLM.from_pretrained(
                            request["path"], local_files_only=True, trust_remote_code=False,
                            dtype=dtype, attn_implementation="eager",
                        ).to("cuda").eval()
                        if request["adapter_id"]:
                            from peft import PeftModel
                            from dosbox_voice.rumble_training import verify_adapter

                            adapter_path = verify_adapter(request["adapter_id"], Path(request["path"]))
                            model = PeftModel.from_pretrained(model, str(adapter_path), local_files_only=True).eval()
                        context = request["context"]
                        send(stream, {"device": "cuda", "precision": precision})
                    elif request["operation"] == "transcribe" and model is not None:
                        audio = np.frombuffer(base64.b64decode(request["audio"], validate=True), dtype=np.float32).copy()
                        inputs = processor.apply_transcription_request(
                            audio=audio, language="English", sampling_rate=16000,
                            **({"prompt": context} if context else {}),
                        ).to("cuda", dtype=model.dtype)
                        with torch.inference_mode():
                            result = model.generate(**inputs, max_new_tokens=512, do_sample=False)
                        text = processor.decode(
                            result[:, inputs["input_ids"].shape[-1]:],
                            return_format="transcription_only",
                        )
                        send(stream, {"text": text if isinstance(text, str) else text[0]})
                    else:
                        raise GpuError("Invalid GPU worker operation or model not loaded.")
            except Exception as exc:
                # This process boundary must report native/import/model failures to the UI.
                logging.getLogger(__name__).exception("GPU worker failed")
                send(stream, {"error": f"Rumble CUDA failed: {exc}. No CPU retry was attempted."})
                return 1
