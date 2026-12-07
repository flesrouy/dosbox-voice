import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from scripts import release


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    (tmp_path / "dosbox_voice").mkdir()
    (tmp_path / "dosbox_voice" / "__init__.py").write_text('__version__ = "1.2.3"\n')
    (tmp_path / "pyproject.toml").write_text('[project]\nversion="1.2.3"\n')
    (tmp_path / "README.md").write_text("Portable instructions.")
    (tmp_path / "requirements-release.lock").write_text("locked")
    app = tmp_path / "dist" / "DOSBox Voice"
    (app / "_internal").mkdir(parents=True)
    (app / "DOSBox Voice.exe").write_bytes(b"executable")
    (app / "_internal" / "runtime.dll").write_bytes(b"runtime")
    monkeypatch.setattr(release.importlib.metadata, "version", lambda name: "2.15.0+cpu")
    monkeypatch.setattr(release.subprocess, "check_output", lambda *args, **kwargs: "commit\n")

    def installer(app, value, compiler):
        setup = tmp_path / "dist" / "release" / f"DOSBox-Voice-{value}-windows-x64-setup.exe"
        setup.write_bytes(b"setup")
        return setup

    monkeypatch.setattr(release, "installer", installer)
    return tmp_path


def test_release_versions_must_match_tag_and_package(project):
    assert release.version("v1.2.3") == "1.2.3"
    with pytest.raises(ValueError, match="tag"):
        release.version("v9.9.9")
    (project / "dosbox_voice" / "__init__.py").write_text('__version__ = "1.2.4"\n')
    with pytest.raises(ValueError, match="agree"):
        release.version()


@pytest.mark.parametrize("value", ["2.0.0", "2.0.0a1", "2.0.0b2", "2.0.0rc3"])
def test_prepare_stamps_both_versions_and_preserves_other_sections(project, value):
    (project / "pyproject.toml").write_text(
        '[project]\nname = "dosbox-voice"\nversion="1.2.3"\n'
        '[tool.example]\nversion = "unchanged"\n'
    )
    assert release.prepare(f"v{value}") == value
    assert release.version(f"v{value}") == value
    assert 'version = "unchanged"' in (project / "pyproject.toml").read_text()


@pytest.mark.parametrize("tag", ["1.2.3", "vnope", "v1.2", "v1.2.3\npublish=true", "v1.2.3+local"])
def test_prepare_rejects_invalid_tags_without_changing_files(project, tag):
    paths = [project / "pyproject.toml", project / "dosbox_voice" / "__init__.py"]
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="tag"):
        release.prepare(tag)
    assert [path.read_bytes() for path in paths] == before


def test_prepare_validates_all_declarations_before_writing(project):
    package = project / "dosbox_voice" / "__init__.py"
    package.write_text('"""Missing version."""\n')
    project_path = project / "pyproject.toml"
    before = project_path.read_bytes()
    with pytest.raises(ValueError, match="declaration"):
        release.prepare("v2.0.0")
    assert project_path.read_bytes() == before
    assert package.read_text() == '"""Missing version."""\n'


def test_prepare_without_tag_preserves_source_version(project):
    assert release.prepare() == "1.2.3"


@pytest.mark.parametrize("tag", ["", "v2.0.0rc1"])
def test_package_checks_extracted_drop_and_writes_checksums(project, monkeypatch, tag):
    expected = release.prepare(tag)
    calls = []

    def smoke(app, expected):
        calls.append((app, expected))
        assert app != project / "dist" / "DOSBox Voice"
        assert (app / "_internal" / "runtime.dll").read_bytes() == b"runtime"

    monkeypatch.setattr(release, "smoke", smoke)
    archive = release.package(tag)
    assert calls[0][1] == expected
    assert archive.name == f"DOSBox-Voice-{expected}-windows-x64.zip"
    with zipfile.ZipFile(archive) as source:
        assert "DOSBox Voice/_internal/runtime.dll" in source.namelist()
    metadata = json.loads((archive.parent / "build-info.json").read_text())
    assert metadata["version"] == expected
    assert metadata["bundled_cuda"] is False
    assert f"{release.sha256(archive)}  {archive.name}" in (archive.parent / "SHA256SUMS.txt").read_text()
    setup = archive.parent / f"DOSBox-Voice-{expected}-windows-x64-setup.exe"
    assert f"{release.sha256(setup)}  {setup.name}" in (archive.parent / "SHA256SUMS.txt").read_text()


def test_installer_compiles_complete_drop_and_rejects_stale_output(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    output = tmp_path / "dist" / "release"
    output.mkdir(parents=True)
    setup = output / "DOSBox-Voice-1.2.3-windows-x64-setup.exe"
    setup.write_bytes(b"stale")
    app = tmp_path / "dist" / "DOSBox Voice"
    calls = []

    def compile(arguments, **options):
        assert not setup.exists()
        calls.append((arguments, options))
        setup.write_bytes(b"new setup")

    monkeypatch.setattr(release.subprocess, "run", compile)
    assert release.installer(app, "1.2.3", "compiler with spaces.exe") == setup
    assert calls == [([
        "compiler with spaces.exe", "/Q", "/DAppVersion=1.2.3",
        f"/DSourceDir={app}", f"/DReleaseDir={output}",
        str(tmp_path / "scripts" / "installer.iss"),
    ], {"cwd": tmp_path, "check": True, "timeout": 1800})]
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="did not produce"):
        release.installer(app, "1.2.3", "compiler")
    monkeypatch.setattr(release.subprocess, "run", compile)
    monkeypatch.setattr(release, "ASSET_LIMIT", 1)
    with pytest.raises(ValueError, match="2 GiB"):
        release.installer(app, "1.2.3", "compiler")
    assert not setup.exists()

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "compiler")

    monkeypatch.setattr(release.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        release.installer(app, "1.2.3", "compiler")


def test_default_user_paths_do_not_depend_on_install_or_working_directory(tmp_path, monkeypatch):
    from dosbox_voice.benchmark import benchmark_root
    from dosbox_voice.configuration import default_config_path
    from dosbox_voice.desktop import desktop_log_path
    from dosbox_voice.failure_recordings import FailureRecordingStore
    from dosbox_voice.transcription import default_model_state_path

    local = tmp_path / "local"
    roaming = tmp_path / "roaming"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("APPDATA", str(roaming))
    for directory in (tmp_path / "portable", local / "Programs" / "DOSBox Voice"):
        directory.mkdir(parents=True)
        monkeypatch.chdir(directory)
        assert default_config_path() == roaming / "dosbox-voice" / "config.toml"
        assert FailureRecordingStore().root == local / "dosbox-voice" / "failure-recordings"
        assert benchmark_root() == local / "dosbox-voice" / "benchmarks"
        assert desktop_log_path() == local / "dosbox-voice" / "application.log"
        assert default_model_state_path() == local / "dosbox-voice" / "model-prepared.json"


def test_oversized_zip_fails_instead_of_splitting_or_publishing(project, monkeypatch):
    monkeypatch.setattr(release, "ASSET_LIMIT", 1)
    monkeypatch.setattr(release, "smoke", lambda *args: pytest.fail("must reject size first"))
    with pytest.raises(ValueError, match="2 GiB"):
        release.package()
    assert not list((project / "dist" / "release").glob("*.zip"))


def test_release_rejects_non_cpu_torch(project, monkeypatch):
    monkeypatch.setattr(release.importlib.metadata, "version", lambda name: "2.15.0+cu132")
    with pytest.raises(ValueError, match="CPU Torch"):
        release.package()


def test_smoke_rejects_a_portable_drop_missing_the_local_training_template(project, monkeypatch):
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: pytest.fail("Missing assets must fail before launch"))
    with pytest.raises(ValueError, match="Missing local training model-card template"):
        release.smoke(project / "dist" / "DOSBox Voice", "1.2.3")


@pytest.mark.skipif(sys.platform != "win32", reason="Installer process handling requires Windows")
@pytest.mark.parametrize("gui", [False, True], ids=["console", "gui"])
@pytest.mark.parametrize("mode", ["success", "failure", "timeout", "heartbeat", "reinstall", "launch-failure"])
def test_installer_process_wait_reports_exit_and_terminates_timeouts(tmp_path, mode, gui):
    powershell = shutil.which("pwsh") or shutil.which("powershell.exe")
    if not powershell:
        pytest.skip("PowerShell is required")
    executable = Path(sys.executable).with_name("pythonw.exe") if gui else Path(sys.executable)
    if not executable.is_file():
        pytest.skip("Windowed Python is required for GUI process checks")
    child = tmp_path / "fake installer.py"
    child.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text('installer diagnostic sentinel')\n"
        "Path(sys.argv[2]).write_text(str(os.getpid()))\n"
        "if sys.argv[3] == 'timeout': time.sleep(60)\n"
        "if sys.argv[3] == 'heartbeat': time.sleep(16)\n"
        "sys.exit(7 if sys.argv[3] == 'failure' else 0)\n"
    )
    harness = tmp_path / "check installer.ps1"
    harness.write_text(r'''
param($Source, $Executable, $Child, $Log, $PidFile, $Mode)
$ErrorActionPreference = "Stop"
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Source, [ref]$null, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$definition = $ast.Find({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -eq "Invoke-InstallerProcess"
}, $true)
if (-not $definition) { throw "Missing bounded installer process helper" }
. ([scriptblock]::Create($definition.Extent.Text))
# Simulate an unavailable shell-launch path on a noninteractive runner.
function Start-Process { throw "Shell launch must not be used for installer verification" }
$code = 0
try {
    $limit = if ($Mode -eq "timeout") { 2 } elseif ($Mode -eq "heartbeat") { 25 } else { 10 }
    if ($Mode -eq "launch-failure") { $Executable = "$Child.missing.exe" }
    Invoke-InstallerProcess -Phase "test installer" -FilePath $Executable -LogPath $Log `
        -Arguments @("`"$Child`"", "`"$Log`"", "`"$PidFile`"", $Mode) -TimeoutSeconds $limit
    if ($Mode -eq "reinstall") {
        Invoke-InstallerProcess -Phase "test installer" -FilePath $Executable -LogPath $Log `
            -Arguments @("`"$Child`"", "`"$Log`"", "`"$PidFile`"", $Mode) -TimeoutSeconds $limit
    }
} catch {
    Write-Host $_
    $code = 1
}
if (Test-Path -LiteralPath $PidFile) {
    $childId = [int](Get-Content -LiteralPath $PidFile)
    if (Get-Process -Id $childId -ErrorAction SilentlyContinue) {
        Stop-Process -Id $childId -ErrorAction Stop
        throw "Installer child is still running"
    }
}
exit $code
''')
    result = subprocess.run(
        [
            powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(harness),
            "-Source", str(Path(__file__).resolve().parents[1] / "scripts" / "test-installer.ps1"),
            "-Executable", str(executable), "-Child", str(child),
            "-Log", str(tmp_path / "installer log.txt"),
            "-PidFile", str(tmp_path / "child pid.txt"), "-Mode", mode,
        ],
        capture_output=True, text=True, timeout=40,
    )
    output = result.stdout + result.stderr
    assert "Installer child is still running" not in output
    assert "Shell launch must not be used" not in output
    assert "Starting test installer" in output
    if mode == "launch-failure":
        assert result.returncode != 0, output
        assert "missing.exe" in output or "cannot find the file" in output
        assert "No process is associated" not in output
        assert "Completed test installer" not in output
        return
    assert "Started test installer (PID " in output
    if mode in {"success", "heartbeat", "reinstall"}:
        assert result.returncode == 0, output
        assert "Completed test installer" in output
        if mode == "heartbeat":
            assert output.index("Waiting for test installer") < output.index("Completed test installer")
        if mode == "reinstall":
            assert output.count("Started test installer (PID ") == 2
            assert output.count("Completed test installer") == 2
    else:
        assert result.returncode != 0, output
        expected_error = "timed out after 2s" if mode == "timeout" else "exit code 7"
        assert expected_error in output
        assert "installer diagnostic sentinel" in output
        assert "Completed test installer" not in output
