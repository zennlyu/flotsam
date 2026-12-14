"""Guard the docs checker itself (``scripts/check_docs.py``).

The docs guard runs in the CI lint job and in pre-commit, so its own slugger
and link rules need a regression test: a checker that silently stops matching
would turn the docs gate into decoration.  Loaded by path because ``scripts/``
is not an importable package.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_docs.py"


def _checker():
    spec = importlib.util.spec_from_file_location("flotsam_check_docs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestGithubSlugger:
    def test_removed_punctuation_keeps_double_hyphen(self):
        """GitHub: '6. Web demo (FastAPI + Leaflet)' -> ...fastapi--leaflet."""
        assert (
            _checker().github_slug("6. Web demo (FastAPI + Leaflet)")
            == "6-web-demo-fastapi--leaflet"
        )

    def test_links_use_their_label(self):
        assert _checker().github_slug("See [docs](README.md)") == "see-docs"

    def test_cjk_heading_stays_readable(self):
        """Chinese headings keep their characters (README_zh anchors)."""
        assert _checker().github_slug("8. 引用与许可") == "8-引用与许可"

    def test_code_and_emphasis_markers_are_dropped(self):
        assert _checker().github_slug("`make` and **tests**") == "make-and-tests"


class TestRepositoryDocs:
    def test_repository_docs_are_consistent(self):
        """The same check the lint job runs: links, anchors, bilingual pairs."""
        assert _checker().main() == 0

    def test_checker_script_is_tracked(self):
        assert SCRIPT.is_file(), f"docs checker missing: {SCRIPT}"


def test_markdown_files_discovered():
    files = _checker().markdown_files()
    rels = {p.relative_to(ROOT).as_posix() for p in files}
    assert "README.md" in rels and "README_zh.md" in rels
    assert "docs/DEVELOPMENT.md" in rels
    assert not any(r.startswith("documentation/") for r in rels)


@pytest.mark.parametrize(
    "heading, slug",
    [
        # heading text as passed by the scanner (no leading '#')
        ("1. Introduction", "1-introduction"),
        ("2.1 Drift forecast", "21-drift-forecast"),
        ("Table 1. Capabilities", "table-1-capabilities"),
    ],
)
def test_more_slugs(heading, slug):
    assert _checker().github_slug(heading) == slug
