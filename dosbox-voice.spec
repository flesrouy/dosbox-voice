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

analysis = Analysis(
    [str(root / "dosbox_voice" / "desktop.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "matplotlib", "torch", "tensorflow"],
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="DOSBox Voice",
    console=False,
    disable_windowed_traceback=False,
)
application = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name="DOSBox Voice",
)
