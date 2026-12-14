#!/usr/bin/env python3
"""Docs consistency guard — relative links, same-file anchors, bilingual pairs.

Stdlib only (runs in the lint job and in pre-commit before the package is
installed).  Checks, for every tracked Markdown file:

1. every relative link/image target exists on disk;
2. every ``#anchor`` (bare, or ``file.md#anchor``) matches a real heading;
3. a ``*_zh.md`` translation has its base document, and links back to it;
4. the English and Chinese READMEs exist and reference each other.

Vendored upstream docs (``documentation/``) are exempt: they ship with their
original link targets and are not part of this repository's docs contract.

Exit code 1 on any problem, with ``file:line: message`` lines.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Vendored upstream documentation: kept verbatim, not our link contract.
EXCLUDE_DIRS = ("documentation/",)

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def markdown_files() -> list[Path]:
    """Tracked Markdown files (git), falling back to a filesystem walk."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "*.md"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        files = [ROOT / line for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        files = [
            p
            for ext in ("*.md",)
            for p in ROOT.rglob(ext)
            if ".venv" not in p.parts and "node_modules" not in p.parts
        ]
    return sorted(
        p
        for p in files
        if p.suffix == ".md" and not any(d in p.as_posix() for d in EXCLUDE_DIRS)
    )


def github_slug(heading: str) -> str:
    """GitHub's heading anchor slugger (github-slugger algorithm).

    Lowercase, drop punctuation, then replace each literal space with a hyphen.
    Consecutive spaces are *not* collapsed: "Web demo (FastAPI + Leaflet)"
    becomes "6-web-demo-fastapi--leaflet", which is what GitHub generates.
    """
    text = heading.strip().lower()
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> label
    text = re.sub(r"[`*_~]", "", text)  # emphasis/code markers
    text = re.sub(r"[^\w\s\u4e00-\u9fff-]", "", text)
    return text.replace(" ", "-")


def scan(
    md: Path,
) -> tuple[dict[str, int], list[tuple[int, str]], list[tuple[int, str]]]:
    """Return (anchor->line, links, headings) excluding fenced code blocks."""
    anchors: dict[str, int] = {}
    links: list[tuple[int, str]] = []
    headings: list[tuple[int, str]] = []
    in_fence = False
    fence = ""
    for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            if not in_fence:
                in_fence, fence = True, m.group(1)
            elif line.strip().startswith(fence):
                in_fence = False
            continue
        if in_fence:
            continue
        hm = HEADING_RE.match(line)
        if hm:
            slug = github_slug(hm.group(2))
            if slug:
                anchors.setdefault(slug, lineno)
                headings.append((lineno, hm.group(2)))
        for lm in LINK_RE.finditer(line):
            links.append((lineno, lm.group(1)))
    return anchors, links, headings


def is_external(link: str) -> bool:
    return link.startswith(("http://", "https://", "mailto:", "tel:"))


def check_relative(md: Path, lineno: int, link: str, errors: list[str]) -> None:
    path_part, _, anchor = link.partition("#")
    target = (md.parent / path_part).resolve() if path_part else md.resolve()
    try:
        rel = target.relative_to(ROOT)
    except ValueError:  # outside the repository
        errors.append(f"{md.relative_to(ROOT)}:{lineno}: link escapes repo: {link}")
        return
    if path_part and not target.exists():
        errors.append(f"{md.relative_to(ROOT)}:{lineno}: missing target {rel}")
        return
    if anchor and target.suffix == ".md" and target.exists():
        anchors, _, _ = scan(target)
        if anchor not in anchors:
            errors.append(
                f"{md.relative_to(ROOT)}:{lineno}: unknown anchor '#{anchor}' "
                f"in {rel}"
            )


def check_pairs(files: list[Path], errors: list[str]) -> None:
    by_rel = {p.relative_to(ROOT).as_posix(): p for p in files}
    for rel, path in by_rel.items():
        if not rel.endswith("_zh.md"):
            continue
        base_rel = rel[: -len("_zh.md")] + ".md"
        if base_rel not in by_rel:
            errors.append(f"{rel}: translation without base document {base_rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if base_rel.rsplit("/", 1)[-1] not in text:
            errors.append(f"{rel}: does not link back to {base_rel}")
    for rel in ("README.md", "README_zh.md"):
        if rel not in by_rel:
            errors.append(f"{rel}: missing")
            continue
        other = "README_zh.md" if rel == "README.md" else "README.md"
        if other not in by_rel[rel].read_text(encoding="utf-8"):
            errors.append(f"{rel}: does not reference {other}")


def main() -> int:
    files = markdown_files()
    errors: list[str] = []
    n_links = 0
    for md in files:
        anchors, links, _ = scan(md)
        for lineno, link in links:
            if is_external(link):
                continue
            n_links += 1
            if link.startswith("#"):
                if link[1:] not in anchors:
                    errors.append(
                        f"{md.relative_to(ROOT)}:{lineno}: unknown anchor {link}"
                    )
                continue
            if link.startswith("<") or "://" in link:
                continue
            check_relative(md, lineno, link, errors)
    check_pairs(files, errors)
    if errors:
        print(f"✗ docs check failed ({len(errors)} problem(s)):", file=sys.stderr)
        for err in errors:
            print("  " + err, file=sys.stderr)
        return 1
    print(
        f"✓ docs check: {len(files)} Markdown files, "
        f"{n_links} relative link(s), anchors and bilingual pairs consistent"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
