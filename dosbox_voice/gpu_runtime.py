"""Explicit, checksum-verified GPU runtime installation; never model downloads."""

from __future__ import annotations

import hashlib
import ctypes
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import tempfile
import urllib.request
import uuid
import zipfile
from typing import Callable


REVISION = "cuda-runtime-1"
DOWNLOADS = (
    (
        "torch",
        "https://download-r2.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp312-cp312-win_amd64.whl",
        "14424b1514fc10a8a2352710234869c9af86a9223b582c3767b7512ec038f979",
    ),
    (
        "cublas",
        "https://files.pythonhosted.org/packages/74/65/d9db5b0754559f6ed279c4a6cf1192dbf581f7d01e5d3d2882f577936049/nvidia_cublas_cu12-12.8.5.5-py3-none-win_amd64.whl",
        "1e272895b82946b4db6f592d9080291fb60f78c9fe253a5c71ba5ebb74864c3e",
    ),
    (
        "cudnn",
        "https://files.pythonhosted.org/packages/c7/bd/1d6709d2223e99f04079f16005f8ae6e11a14ee16b5eab6833686cf72fe1/nvidia_cudnn_cu12-9.28.1.4-py3-none-win_amd64.whl",
        "3467aafa9b260e6adf5fbbfc0e21d180133305b42032aa1160be2d3142bb8b09",
    ),
    (
        "cuda_runtime",
        "https://files.pythonhosted.org/packages/30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl",
        "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
    ),
    (
        "cuda_nvrtc",
        "https://files.pythonhosted.org/packages/45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl",
        "7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909",
    ),
    (
        "nvjitlink",
        "https://files.pythonhosted.org/packages/ed/d7/34f02dad2e30c31b10a51f6b04e025e5dd60e5f936af9045a9b858a05383/nvidia_nvjitlink_cu12-12.8.93-py3-none-win_amd64.whl",
        "bd93fbeeee850917903583587f4fc3a4eafa022e34572251368238ab5e6bd67f",
    ),
)
_dll_handles: list[object] = []


class GpuError(RuntimeError):
    """GPU setup or execution failed and requires a visible diagnostic."""


def runtime_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "dosbox-voice" / "gpu"


def installed_path() -> Path | None:
    marker = runtime_root() / "installed.json"
    if not marker.exists():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        name = data["directory"]
        if data["revision"] != REVISION or not isinstance(name, str) or not name.startswith("runtime-") or not name.removeprefix("runtime-").isalnum():
            raise ValueError("Incompatible GPU installation marker")
        path = runtime_root() / name
        if not (path / "torch" / "__init__.py").is_file() or not (path / "nvidia" / "cublas" / "bin" / "cublas64_12.dll").is_file():
            raise ValueError("GPU runtime files are missing")
        return path
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GpuError(f"GPU setup is incomplete. Run Download GPU support again. Details: {exc}") from exc


def extract_wheel(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            relative = PurePosixPath(item.filename)
            if (
                relative.is_absolute() or ".." in relative.parts
                or "\\" in item.filename or ":" in item.filename
                or (item.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise GpuError(f"Unsafe runtime archive entry: {item.filename}")
        target = str(destination.resolve())
        if sys.platform == "win32" and not target.startswith("\\\\?\\"):
            target = "\\\\?\\" + target
        source.extractall(target)


def install(
    output: Callable[[str], None] = print, *,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise GpuError("Automatic GPU setup requires Windows x64 Python 3.12 (the portable release includes it).")
    root = runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 12 * 1024**3:
        raise GpuError("GPU setup needs at least 12 GiB free disk space.")
    lock = root / "install.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise GpuError(f"GPU setup is already running. If an earlier setup crashed, remove {lock} after closing the app.") from exc
    os.close(descriptor)
    destination = root / f"runtime-{uuid.uuid4().hex}"
    activated = False
    try:
        destination.mkdir()
        with tempfile.TemporaryDirectory(prefix="download-", dir=root) as directory:
            for name, url, expected in DOWNLOADS:
                if cancelled():
                    raise GpuError("GPU setup cancelled; the previous installation is unchanged.")
                output(f"Downloading {name} from {urllib.parse.urlparse(url).hostname} (explicit GPU setup)...")
                wheel = Path(directory) / f"{name}.whl"
                digest = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=120) as response, wheel.open("wb") as target:
                    if urllib.parse.urlparse(response.url).scheme != "https":
                        raise GpuError("Refusing an insecure GPU download redirect.")
                    while block := response.read(8 * 1024**2):
                        if cancelled():
                            raise GpuError("GPU setup cancelled; the previous installation is unchanged.")
                        digest.update(block)
                        target.write(block)
                if digest.hexdigest() != expected:
                    raise GpuError(f"Checksum verification failed for {name}; nothing was activated.")
                output(f"Verified {name}; extracting runtime files...")
                extract_wheel(wheel, destination)
                wheel.unlink()
        if cancelled():
            raise GpuError("GPU setup cancelled; the previous installation is unchanged.")
        pending = root / f"installed-{uuid.uuid4().hex}.tmp"
        pending.write_text(json.dumps({
            "revision": REVISION, "directory": destination.name,
            "wheels": {name: digest for name, _, digest in DOWNLOADS},
        }) + "\n", encoding="utf-8")
        pending.replace(root / "installed.json")
        activated = True
        output("GPU libraries installed. Select auto / auto, save, and prepare the saved model. Unsupported GPUs stay on CPU.")
        return destination
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise GpuError(f"GPU download/setup failed: {exc}") from exc
    finally:
        lock.unlink(missing_ok=True)
        if destination.exists() and not activated:
            cleanup = str(destination.resolve())
            if sys.platform == "win32" and not cleanup.startswith("\\\\?\\"):
                cleanup = "\\\\?\\" + cleanup
            shutil.rmtree(cleanup)


def activate_whisper() -> bool:
    path = installed_path()
    if path is None:
        return False
    if not _dll_handles:
        directories = [path / "nvidia" / name / "bin" for name in (
            "cuda_runtime", "cuda_nvrtc", "nvjitlink", "cublas", "cudnn",
        )]
        for directory in directories:
            if not directory.is_dir():
                raise GpuError(f"GPU runtime directory missing: {directory}")
        for directory in directories:
            _dll_handles.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
    return True


def compatible_nvidia_gpu() -> bool:
    try:
        driver = ctypes.WinDLL("nvcuda")
    except OSError:
        return False
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or not count.value:
        return False
    major, minor = ctypes.c_int(), ctypes.c_int()
    if driver.cuDeviceGetAttribute(ctypes.byref(major), 75, 0) or driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0):
        raise GpuError("Could not read NVIDIA GPU compute capability.")
    return major.value * 10 + minor.value >= 75


def whisper_options(device: str, precision: str) -> tuple[str, str]:
    if device == "cpu":
        return "cpu", "int8" if precision == "auto" else precision
    available = activate_whisper()
    if device == "auto" and not available:
        logging.getLogger(__name__).info("Whisper auto: CPU (GPU runtimes not installed).")
        return "cpu", "int8" if precision == "auto" else precision
    import ctranslate2

    count = ctranslate2.get_cuda_device_count()
    if device == "auto" and (count == 0 or (available and not compatible_nvidia_gpu())):
        logging.getLogger(__name__).info("Whisper auto: CPU (no compatible NVIDIA driver/GPU).")
        return "cpu", "int8" if precision == "auto" else precision
    if count == 0:
        raise GpuError("CUDA was requested but no compatible NVIDIA GPU/driver was detected.")
    if available and not compatible_nvidia_gpu():
        raise GpuError("Downloaded GPU runtimes require NVIDIA Turing or newer (compute capability 7.5+).")
    effective = "int8_float16" if precision == "auto" else precision
    supported = ctranslate2.get_supported_compute_types("cuda")
    if effective not in supported:
        raise GpuError(f"CUDA precision {effective!r} is unsupported on this GPU; choose one of {sorted(supported)}.")
    logging.getLogger(__name__).info("Whisper: cuda / %s", effective)
    return "cuda", effective
