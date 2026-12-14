#!/usr/bin/env python3
"""Version-consistency gate before a release.

Single source of truth: ``flotsam_pipeline/_version.py`` (pyproject.toml reads
it dynamically). This script checks that the surfaces a user actually sees
agree with it:

1. ``CITATION.cff`` version and release date;
2. the version quoted in both READMEs' BibTeX block;
3. a ``## [<version>]`` section exists in CHANGELOG.md;
4. CHANGELOG does not claim a *newer* released version than the package
   (that means a version bump was forgotten). Reported as a warning by
   default; ``--strict`` turns it into an error and is what the release
   workflow uses, so a tag cannot ship an inconsistent changelog;
5. with ``--tag vX.Y.Z``, the git tag matches the package version.

Stdlib only; run it as ``python scripts/check_version.py [--strict] [--tag …]``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / "flotsam_pipeline" / "_version.py"
CITATION = ROOT / "CITATION.cff"
CHANGELOG = ROOT / "CHANGELOG.md"

VERSION_RE = re.compile(r'__version__\s*=\s*"([^"]+)"')


def package_version() -> str:
    m = VERSION_RE.search(VERSION_FILE.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"cannot find __version__ in {VERSION_FILE}")
    return m.group(1)


def citation_version() -> tuple[str, str]:
    text = CITATION.read_text(encoding="utf-8")
    version = re.search(r"^version:\s*(\S+)\s*$", text, re.M)
    released = re.search(r"^date-released:\s*(\S+)\s*$", text, re.M)
    return (
        version.group(1).strip('"') if version else "",
        released.group(1).strip('"') if released else "",
    )


def readme_versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in ("README.md", "README_zh.md"):
        path = ROOT / name
        if not path.exists():
            continue
        m = re.search(r"note\s*=\s*\{Version\s+([0-9][^}]*)\}", path.read_text())
        if m:
            found[name] = m.group(1).strip()
    return found


def changelog_versions() -> list[str]:
    text = CHANGELOG.read_text(encoding="utf-8")
    return re.findall(r"^## \[([^\]]+)\](?:\s*-\s*[0-9-]+)?\s*$", text, re.M)


def _vtuple(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", version))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict", action="store_true", help="warnings become errors")
    ap.add_argument("--tag", default="", help="git tag to match, e.g. v0.3.0")
    args = ap.parse_args(argv)

    version = package_version()
    errors: list[str] = []
    warnings: list[str] = []

    cit_version, cit_date = citation_version()
    if cit_version != version:
        errors.append(f"CITATION.cff version {cit_version!r} != package {version!r}")
    if not cit_date:
        errors.append("CITATION.cff is missing date-released")

    for name, found in readme_versions().items():
        if found != version:
            errors.append(f"{name} BibTeX version {found!r} != package {version!r}")

    released = changelog_versions()
    if version not in released:
        errors.append(f"CHANGELOG.md has no '## [{version}]' section")
    newer = [v for v in released if v != "Unreleased" and _vtuple(v) > _vtuple(version)]
    if newer:
        msg = (
            f"CHANGELOG.md claims released version(s) newer than the package: "
            f"{', '.join(newer)} > {version}; bump _version.py or renumber the "
            "changelog before releasing"
        )
        (errors if args.strict else warnings).append(msg)

    if args.tag:
        tag_version = args.tag.lstrip("vV")
        if tag_version != version:
            errors.append(f"git tag {args.tag!r} != package version {version!r}")

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        print("✗ version check failed:", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(f"✓ version check: {version} consistent (CITATION, READMEs, CHANGELOG)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
