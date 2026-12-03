#!/usr/bin/env python3
"""Prepare a release: bump the version everywhere and roll the changelog.

Usage:
    scripts/bump_version.py patch|minor|major     # compute the next version
    scripts/bump_version.py 0.3.0                 # or give it explicitly
    scripts/bump_version.py 0.3.0 --dry-run       # show what would change
    scripts/bump_version.py --current             # print the current version
    scripts/bump_version.py --notes 0.3.0         # print a changelog section
    scripts/bump_version.py --check-tag v0.3.0    # tag matches the files? (CI)

The version lives in pyproject.toml and CMakeLists.txt (tests/test_version_sync.py
keeps them aligned). The changelog follows Keep a Changelog: the "[Unreleased]"
section is renamed to "[X.Y.Z] - <date>" and a fresh empty "[Unreleased]" is put
above it. Only the standard library is used, so it runs anywhere.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CMAKE = ROOT / "CMakeLists.txt"
CHANGELOG = ROOT / "CHANGELOG.md"

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
PYPROJECT_RE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)
CMAKE_RE = re.compile(r"(project\(\s*hepbox\s+VERSION\s+)([0-9][^\s)]*)")
UNRELEASED_RE = re.compile(r"^## \[Unreleased\][ \t]*\n", re.MULTILINE)
SECTION_RE = re.compile(r"^## \[", re.MULTILINE)


def current_version() -> str:
    match = PYPROJECT_RE.search(PYPROJECT.read_text())
    if not match:
        sys.exit("error: no version found in pyproject.toml")
    return match.group(2)


def next_version(current: str, part: str) -> str:
    major, minor, patch = (int(x) for x in current.split("."))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def changelog_section(version: str, text: str | None = None) -> str:
    """Return the body of the "## [version]" section (without its heading)."""
    text = CHANGELOG.read_text() if text is None else text
    start = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n", text, re.MULTILINE)
    if not start:
        sys.exit(f"error: no '## [{version}]' section in CHANGELOG.md")
    rest = text[start.end():]
    end = SECTION_RE.search(rest)
    return (rest[: end.start()] if end else rest).strip() + "\n"


def roll_changelog(text: str, version: str, date: str) -> str:
    heading = f"## [{version}] - {date}\n"
    match = UNRELEASED_RE.search(text)
    if match:
        body_end = SECTION_RE.search(text, match.end())
        body = text[match.end(): body_end.start() if body_end else len(text)]
        if not body.strip():
            print("warning: the [Unreleased] section is empty", file=sys.stderr)
        return text[: match.start()] + "## [Unreleased]\n\n" + heading + text[match.end():]
    # No [Unreleased] section: insert the new heading before the first release.
    first = SECTION_RE.search(text)
    if not first:
        sys.exit("error: CHANGELOG.md has no '## [' section to insert before")
    print("warning: no [Unreleased] section; added an empty heading to fill in",
          file=sys.stderr)
    return (text[: first.start()] + "## [Unreleased]\n\n" + heading
            + "\n_TODO: describe this release._\n\n" + text[first.start():])


def bump(version: str, date: str, dry_run: bool) -> None:
    old = current_version()
    if version == old:
        sys.exit(f"error: version is already {version}")
    if (CHANGELOG.read_text().find(f"## [{version}]")) != -1:
        sys.exit(f"error: CHANGELOG.md already has a section for {version}")

    edits = {
        PYPROJECT: PYPROJECT_RE.sub(rf"\g<1>{version}\g<3>", PYPROJECT.read_text(), count=1),
        CMAKE: CMAKE_RE.sub(rf"\g<1>{version}", CMAKE.read_text(), count=1),
        CHANGELOG: roll_changelog(CHANGELOG.read_text(), version, date),
    }
    for path, new in edits.items():
        status = "would update" if dry_run else "updated"
        print(f"{status} {path.relative_to(ROOT)}")
        if not dry_run:
            path.write_text(new)
    print(f"{old} -> {version} ({date})")
    if not dry_run:
        print("\nNext: review `git diff`, run the tests, commit as "
              f"'Release {version}', open the PR (see docs/development.md).")


def check_tag(tag: str) -> None:
    version = tag.removeprefix("v")
    problems = []
    if current_version() != version:
        problems.append(f"pyproject.toml has {current_version()}")
    cmake = CMAKE_RE.search(CMAKE.read_text())
    if not cmake or cmake.group(2) != version:
        problems.append(f"CMakeLists.txt has {cmake.group(2) if cmake else 'no version'}")
    if f"## [{version}]" not in CHANGELOG.read_text():
        problems.append("CHANGELOG.md has no section for it")
    elif "_TODO" in changelog_section(version):
        problems.append("its CHANGELOG.md section still has the TODO placeholder")
    if problems:
        sys.exit(f"error: tag {tag} does not match the repository: " + "; ".join(problems))
    print(f"tag {tag} matches pyproject.toml, CMakeLists.txt and CHANGELOG.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("target", nargs="?", help="major, minor, patch or X.Y.Z")
    parser.add_argument("--date", default=dt.date.today().isoformat(),
                        help="release date for the changelog (default: today)")
    parser.add_argument("--dry-run", action="store_true", help="do not write any file")
    parser.add_argument("--current", action="store_true", help="print the current version")
    parser.add_argument("--notes", metavar="X.Y.Z", help="print that changelog section")
    parser.add_argument("--check-tag", metavar="TAG", help="check a tag against the files")
    args = parser.parse_args()

    if args.current:
        print(current_version())
    elif args.notes:
        print(changelog_section(args.notes.removeprefix("v")), end="")
    elif args.check_tag:
        check_tag(args.check_tag)
    elif args.target:
        if args.target in {"major", "minor", "patch"}:
            version = next_version(current_version(), args.target)
        elif SEMVER.match(args.target):
            version = args.target
        else:
            parser.error("target must be major, minor, patch or X.Y.Z")
        bump(version, args.date, args.dry_run)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
