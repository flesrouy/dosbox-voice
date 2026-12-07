"""Version, archive, and extracted-executable checks for Windows releases."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ASSET_LIMIT = 2 * 1024**3
VERSION_PATTERN = r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?"


def version(tag: str = "") -> str:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    value = project["project"]["version"]
    package = (ROOT / "dosbox_voice" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', package, re.MULTILINE)
    if not match or match[1] != value:
        raise ValueError("Project and application versions must agree.")
    if not re.fullmatch(VERSION_PATTERN, value):
        raise ValueError(f"Unsupported release version: {value!r}")
    if tag and tag != f"v{value}":
        raise ValueError(f"Release tag must be v{value}, not {tag!r}.")
    return value


def prepare(tag: str = "") -> str:
    if not tag:
        return version()
    if not re.fullmatch(f"v({VERSION_PATTERN})", tag):
        raise ValueError(f"Unsupported release tag: {tag!r}")
    value = tag[1:]
    project_path = ROOT / "pyproject.toml"
    package_path = ROOT / "dosbox_voice" / "__init__.py"
    project = project_path.read_text(encoding="utf-8")
    package = package_path.read_text(encoding="utf-8")
    section = re.search(r"(?ms)^\[project\][ \t]*\n(.*?)(?=^\[|\Z)", project)
    if section is None:
        raise ValueError("Missing [project] version declaration.")
    updated_section, project_count = re.subn(
        r'(?m)^version[ \t]*=[ \t]*"[^"\n]*"[ \t]*$',
        f'version = "{value}"', section[1],
    )
    updated_package, package_count = re.subn(
        r'^__version__ = "[^"\n]*"$',
        f'__version__ = "{value}"', package, flags=re.MULTILINE,
    )
    if project_count != 1 or package_count != 1:
        raise ValueError("Expected exactly one project and application version declaration.")
    updated_project = project[:section.start(1)] + updated_section + project[section.end(1):]
    if tomllib.loads(updated_project)["project"]["version"] != value:
        raise ValueError("Unable to stamp the project version.")
    project_path.write_text(updated_project, encoding="utf-8")
    package_path.write_text(updated_package, encoding="utf-8")
    return version(tag)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smoke(app: Path, expected: str) -> None:
    executable = app / "DOSBox Voice.exe"
    if not executable.is_file() or not (app / "_internal").is_dir():
        raise ValueError(f"Incomplete portable application: {app}")
    model_card = app / "_internal" / "huggingface_hub" / "templates" / "modelcard_template.md"
    if not model_card.is_file():
        raise ValueError(f"Missing local training model-card template: {model_card}")
    with tempfile.TemporaryDirectory(prefix="dosbox-voice-smoke-") as directory:
        state = Path(directory)
        environment = dict(
            os.environ, APPDATA=str(state / "roaming"),
            LOCALAPPDATA=str(state / "local"), HF_HOME=str(state / "huggingface"),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        )
        log = state / "local" / "dosbox-voice" / "application.log"
        checks = [
            (["--version"], f"dosbox-voice {expected}"),
            (["--config", str(state / "config.toml"), "--check-config"], "Configuration valid:"),
            (["--check-benchmark-runtimes"], "native runtimes verified locally"),
        ]
        for arguments, marker in checks:
            print(f"Starting offline smoke check: {' '.join(arguments)}", flush=True)
            previous = log.read_text(encoding="utf-8") if log.exists() else ""
            try:
                result = subprocess.run(
                    [str(executable), "--console", *arguments], cwd=state,
                    env=environment, timeout=180, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                diagnostics = log.read_text(encoding="utf-8") if log.exists() else "No application log."
                raise RuntimeError(f"Frozen smoke check timed out: {arguments}\n{diagnostics}") from exc
            text = log.read_text(encoding="utf-8") if log.exists() else ""
            if result.returncode or marker not in text[len(previous):]:
                raise RuntimeError(f"Frozen smoke check failed: {arguments}\n{text}")
            print(f"Completed offline smoke check: {' '.join(arguments)}", flush=True)
        if (state / "huggingface").exists() and any(
            path.is_file() for path in (state / "huggingface").rglob("*")
        ):
            raise RuntimeError("Smoke checks unexpectedly created model-cache files.")


def installer(app: Path, value: str, compiler: str) -> Path:
    output = ROOT / "dist" / "release"
    setup = output / f"DOSBox-Voice-{value}-windows-x64-setup.exe"
    setup.unlink(missing_ok=True)
    subprocess.run(
        [
            compiler, "/Q", f"/DAppVersion={value}", f"/DSourceDir={app}",
            f"/DReleaseDir={output}", str(ROOT / "scripts" / "installer.iss"),
        ],
        cwd=ROOT, check=True, timeout=1800,
    )
    if not setup.is_file() or not setup.stat().st_size:
        raise ValueError("Installer compiler did not produce a setup executable.")
    if setup.stat().st_size >= ASSET_LIMIT:
        setup.unlink()
        raise ValueError("Setup executable exceeds GitHub's 2 GiB asset limit.")
    return setup


def package(tag: str = "", compiler: str = "ISCC.exe") -> Path:
    value = version(tag)
    app = ROOT / "dist" / "DOSBox Voice"
    if not (app / "DOSBox Voice.exe").is_file():
        raise ValueError("Build dist\\DOSBox Voice before packaging.")
    if importlib.metadata.version("torch") != "2.15.0+cpu":
        raise ValueError("Releases require the locked CPU Torch wheel.")
    metadata = {
        "version": value, "platform": "windows-x64", "python": sys.version,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        ).strip(),
        "dirty_worktree": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
        ).strip()),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                *sorted((ROOT / "dosbox_voice").glob("*.py")),
                *sorted((ROOT / "scripts").glob("*.py")),
                *sorted((ROOT / "scripts").glob("*.iss")),
                *sorted((ROOT / "scripts").glob("*.ps1")),
                ROOT / "dosbox-voice.spec", ROOT / "pyproject.toml",
            ] if path.is_file()
        },
        "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        "requirements_sha256": sha256(ROOT / "requirements-release.lock"),
        "dependencies": {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
            if dist.metadata["Name"]
        },
        "model_weights": False, "bundled_cuda": False,
    }
    (app / "build-info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(ROOT / "README.md", app / "README.md")
    output = ROOT / "dist" / "release"
    output.mkdir(exist_ok=True)
    archive = output / f"DOSBox-Voice-{value}-windows-x64.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for path in sorted(app.rglob("*")):
            if path.is_file():
                target.write(path, path.relative_to(app.parent))
    if archive.stat().st_size >= ASSET_LIMIT:
        archive.unlink()
        raise ValueError("Portable ZIP exceeds GitHub's 2 GiB asset limit; no release was produced.")
    with tempfile.TemporaryDirectory(prefix="dosbox-voice-extracted-") as directory:
        with zipfile.ZipFile(archive) as source:
            source.extractall(directory)
        smoke(Path(directory) / "DOSBox Voice", value)
    setup = installer(app, value, compiler)
    shutil.copyfile(app / "build-info.json", output / "build-info.json")
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in (archive, setup, output / "build-info.json")),
        encoding="ascii",
    )
    print(f"Verified release: {archive} ({archive.stat().st_size} bytes)")
    print(f"Built installer: {setup} ({setup.stat().st_size} bytes)")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "validate", "package"])
    parser.add_argument("--tag", default="")
    parser.add_argument("--iscc", default="ISCC.exe", help="Inno Setup 6 compiler executable")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.tag))
    elif args.command == "validate":
        print(version(args.tag))
    else:
        package(args.tag, args.iscc)


if __name__ == "__main__":
    main()
