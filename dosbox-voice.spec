import importlib.util
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

root = Path(SPECPATH)
datas = []
binaries = []
hiddenimports = ["pystray._win32"]
for package in ("faster_whisper", "ctranslate2", "onnxruntime", "tokenizers"):
    package_datas, package_binaries, package_imports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_imports
datas += collect_data_files("_sounddevice_data")
datas += copy_metadata("faster-whisper", recursive=True)

excludes = ["pytest", "IPython", "matplotlib", "torch", "tensorflow", "transformers", "moonshine_voice"]
# The portable app includes benchmark runtimes, not model weights.
benchmark_runtimes = os.environ.get("DOSBOX_VOICE_BENCHMARK_RUNTIMES", "rumble,moonshine")
requested = {name.strip() for name in benchmark_runtimes.split(",") if name.strip()}
if requested - {"rumble", "moonshine"}:
    raise ValueError("DOSBOX_VOICE_BENCHMARK_RUNTIMES accepts rumble,moonshine only")
optional_packages = []
if "rumble" in requested:
    datas += collect_data_files("huggingface_hub")
    optional_packages += [
        ("torch", "torch"), ("transformers", "transformers"),
        ("soxr", "soxr"), ("jinja2", "Jinja2"),
        ("peft", "peft"), ("accelerate", "accelerate"),
    ]
if "moonshine" in requested:
    optional_packages += [("moonshine_voice", "moonshine-voice")]
for package, distribution in optional_packages:
    if importlib.util.find_spec(package) is None:
        raise RuntimeError(f"Requested benchmark runtime {package} is not installed")
    package_datas, package_binaries, package_imports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_imports
    datas += copy_metadata(distribution, recursive=True)
    if package in excludes:
        excludes.remove(package)

analysis = Analysis(
    [str(root / "dosbox_voice" / "desktop.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="DOSBox Voice",
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
application = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name="DOSBox Voice",
    upx=False,
)
