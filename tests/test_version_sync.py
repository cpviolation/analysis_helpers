"""The version is declared in pyproject.toml and CMakeLists.txt; keep them in sync."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cmake_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cmake = (ROOT / "CMakeLists.txt").read_text()
    match = re.search(r"project\(\s*analysis_helpers\s+VERSION\s+([0-9][^\s)]*)", cmake)
    assert match, "no project(analysis_helpers VERSION ...) found in CMakeLists.txt"
    assert match.group(1) == pyproject["project"]["version"]


def test_changelog_has_current_version():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert f"## [{version}]" in (ROOT / "CHANGELOG.md").read_text()
