"""Exercise the offline release archive, including files used outside the checkout."""

import os
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "aegisrag"


def test_current_source_and_frontend_are_in_release_archives():
    dist = Path(os.environ.get("AEGISRAG_DIST_DIR", ROOT / ".uv-cache" / "phase06-dist-current"))
    if not dist.is_dir():
        pytest.skip("build release archives before running the distribution gate")

    wheel, = dist.glob("aegisrag-*.whl")
    sdist, = dist.glob("aegisrag-*.tar.gz")
    web_assets = {f"{folder}/{name}" for folder in ("web", "studio_web")
                  for name in ("index.html", "app.js", "style.css")}
    web_assets.add("studio_web/dialogue_reports.js")
    for folder in ("web", "studio_web"):
        assert {f"{folder}/{path.name}" for path in (PACKAGE / folder).iterdir()
                if path.is_file()} == {asset for asset in web_assets
                                      if asset.startswith(f"{folder}/")}
    expected = {
        path.relative_to(PACKAGE).as_posix(): path.read_bytes()
        for path in PACKAGE.rglob("*")
        if path.is_file() and (path.suffix == ".py"
                               or path.relative_to(PACKAGE).as_posix() in web_assets
                               or path.relative_to(PACKAGE).as_posix() == "order_rules.txt"
                               or "studio_fixture" in path.relative_to(PACKAGE).parts)
    }
    assert "dialogue.py" in expected
    assert web_assets <= expected.keys()

    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
        shipped = {name.removeprefix("aegisrag/") for name in members
                   if name.startswith("aegisrag/") and not name.endswith("/")}
        assert shipped == expected.keys()
        for name, content in expected.items():
            assert archive.read(f"aegisrag/{name}") == content, name
        assert any(name.endswith(".dist-info/licenses/LICENSE") for name in members)
        assert all(not _is_private(name) for name in members)

    with tarfile.open(sdist, "r:gz") as archive:
        entries = archive.getmembers()
        members = {entry.name for entry in entries}
        prefix = next(name for name in members if name.endswith("/pyproject.toml")).split("/")[0]
        source_prefix = f"{prefix}/src/aegisrag/"
        shipped = {entry.name.removeprefix(source_prefix) for entry in entries
                   if entry.isfile() and entry.name.startswith(source_prefix)}
        assert shipped == expected.keys()
        for name, content in expected.items():
            member = archive.extractfile(f"{prefix}/src/aegisrag/{name}")
            assert member is not None and member.read() == content, name
        assert f"{prefix}/LICENSE" in members
        assert all(not _is_private(name) for name in members)


def _is_private(name):
    parts = Path(name).parts
    return bool({".uv-cache", ".venv", "data", ".env"} & set(parts)) or name.endswith(
        (".gguf", ".pem", ".key")
    )
