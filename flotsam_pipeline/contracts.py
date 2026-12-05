"""contracts — the one gate for versioned JSON payloads.

Every reader of a versioned contract used to hand-roll the same guard, in two
different idioms: `startswith("flotsam.x/")` plus `version != "v1"` (8 copies,
each with its own pair of Chinese error strings) and plain equality (3 copies).
Both accept the same payloads today, which hides the real divergence: a future
v2 would have two different upgrade stories, and each new contract costs another
eight lines of duplicated validation.

One gate, one story: exact match on the full versioned schema value. Upgrading a
contract means adding an explicit branch here or in its owning module - never
letting a payload slip through because its family name happened to match.
"""

from __future__ import annotations

__all__ = ["require_schema"]


def require_schema(payload, expected: str, label: str = "契约") -> None:
    """Raise `ValueError` unless `payload["schema"]` equals `expected`.

    Args:
        payload: the decoded JSON object.
        expected: full versioned schema value, e.g. `"flotsam.mission-plan/v1"`.
        label: human name of the contract for the error message ("计划", ...).

    Raises:
        ValueError: unknown schema family, or a version other than the supported
            one. Both messages contain "schema"; a version mismatch also names
            the "版本" so callers and tests can tell the two cases apart.
    """
    got = payload.get("schema", "") if isinstance(payload, dict) else ""
    if not isinstance(got, str):
        got = ""
    if got == expected:
        return
    family, _, expected_version = expected.partition("/")
    got_family, _, got_version = got.partition("/")
    if got_family != family:
        raise ValueError(f"{label} schema 未知: {got!r} (期望 {expected})")
    raise ValueError(
        f"{label} schema 版本不支持: {got_version!r} (本模块支持 {expected_version})"
    )
