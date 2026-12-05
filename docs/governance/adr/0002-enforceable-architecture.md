# ADR 0002 - six architecture invariants are enforced by tests

- Status: accepted
- Date: 2026-12-05
- File: `tests/test_architecture_contracts.py`

## Context

The repository's architecture is, today, better than its reputation: the import
graph is acyclic, `models.py` is a pure contract, nothing in the science
packages imports the web layer, and each of the 16 versioned JSON schemas has
exactly one definition. None of that was written down or protected, so it was
one careless import away from being gone - and a 15k-line test file plus 2.4k
line modules show how easily size accumulates when nothing pushes back.

## Decision

Encode the rules as tests, at the exact strictness that holds today (no
aspirational rules that would have to be relaxed immediately):

1. Acyclic internal import graph.
2. `models.py` (both packages) imports nothing from inside its package.
3. Science packages never import `web_console`, `web_demo`, `scripts`, `tests`.
4. Every `flotsam.*` schema value has exactly one definition.
5. `flotsam_watershed` imports `flotsam_pipeline` through a frozen 5-module
   surface (`models`, `numpy_advector`, `beaching`, `eig_planner`,
   `report_pdf`). A new edge is a reviewed decision, not an accident.
6. Line-count ceilings on the 15 largest files, which may only decrease.

## Rationale for a ratchet instead of a limit

Splitting `console.js` or `tests/test_pipeline.py` in one commit is unverifiable.
A ratchet makes every future addition pay for itself (you cannot add to a file
that is at its ceiling without either splitting it or lowering another file's
ceiling), while leaving the decomposition itself to be done in safe steps.

## Consequences

- Any deliberate boundary change now requires editing a constant in the test
  and recording why here. That friction is the point.
- `test_wave_*` numbering, wave-naming and other cosmetic debt is NOT frozen by
  these rules - they can be renamed freely.
- Ceilings must be lowered in the same commit that shrinks a file, otherwise the
  ratchet loses meaning.
