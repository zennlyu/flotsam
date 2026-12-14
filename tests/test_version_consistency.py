"""Version surfaces stay in sync with the single authority.

``flotsam_pipeline/_version.py`` is the only version definition (pyproject reads
it dynamically). This test pins the user-visible surfaces that must agree with
it, so a release cannot ship with a stale CITATION/README/changelog. The strict
release gate (``--strict``, also used by the release workflow) additionally
rejects changelog headings for versions newer than the package — that is a
release decision, surfaced by ``make release-check`` rather than hidden here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_version.py"


def _checker():
    spec = importlib.util.spec_from_file_location("flotsam_check_version", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_version_format():
    version = _checker().package_version()
    assert version.count(".") >= 1, f"unexpected version {version!r}"


def test_citation_matches_package_version():
    checker = _checker()
    citation, released = checker.citation_version()
    assert citation == checker.package_version()
    assert released, "CITATION.cff must carry date-released"


def test_readmes_quote_package_version():
    checker = _checker()
    versions = checker.readme_versions()
    assert set(versions) == {"README.md", "README_zh.md"}, versions
    assert set(versions.values()) == {checker.package_version()}


def test_changelog_has_current_version_section():
    checker = _checker()
    assert checker.package_version() in checker.changelog_versions()


def test_release_checker_passes_non_strict():
    """The ordinary consistency surface is clean; only the release gate is
    strict about newer changelog headings (documented open release decision)."""
    assert _checker().main([]) == 0


def test_release_checker_rejects_wrong_tag(tmp_path, capsys):
    assert _checker().main(["--tag", "v9.9.9"]) == 1
    err = capsys.readouterr().err
    assert "git tag" in err
