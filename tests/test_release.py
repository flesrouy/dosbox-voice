import json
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
