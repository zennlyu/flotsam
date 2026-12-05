# ADR 0001 - flotsam_pipeline is the only drift kernel and wind implementation

- Status: accepted
- Date: 2026-12-05
- Supersedes: the N5 'vendored copy + byte-identity guard' arrangement

## Context

The 2D drift kernel and the two wind providers were written first inside
`web_demo/` (the demo was the product). When the package needed them, they were
copied into `flotsam_pipeline/` and a test asserted the two copies were byte
identical. That test's docstring said it out loud: 'the single source of truth
is still web_demo; when the demo evolves, the copy must be updated by hand'.

Consequences: two place to fix every kernel bug, an invariant that can only be
enforced by re-reading both files, and 15 test files whose import behaviour
depended on `sys.path` order (whichever copy came first won).

## Decision

1. `flotsam_pipeline` owns the kernel (`numpy_advector`) and the wind providers
   (`wind_era5`, `wind_climate`). They exist once, in that package.
2. `web_demo` imports them like any other consumer and puts the repository root
   on `sys.path` (its `PROJECT_ROOT` already existed). It keeps only what is
   specific to a 60-line demo (`run_pipeline.py`, `web/app.py`, the static
   frontend).
3. Tests import the package; no test bootstraps `web_demo` on `sys.path`.
4. The byte-identity guards are replaced by a single guard: no file outside the
   package may define `advect_2d`, `CurrentField2D`, `taylor2_displacement_2d`,
   `climate_wind_u_v` or `make_era5_wind_fn`.

## Alternatives rejected

- *Keep the copies, invert the guard* (package owns it, demo holds a copy): still
  two implementations, still hand-sync, and the demo is the code path nobody
  tests. Rejected: deletion over accumulation.
- *Delete `web_demo/` entirely*: it is a documented, working entry point and its
  removal is a product decision, not an engineering one. Parked in BACKLOG.

## Consequences

- ~990 lines of duplicate implementation removed; one place to fix a kernel bug.
- Editing the kernel now requires the demo to keep importing it correctly -
  covered by the guard plus `web_demo/web/app.py` importing the package.
- `web_demo` can no longer run without the repository root importable (or the
  package installed); its README now states this.
