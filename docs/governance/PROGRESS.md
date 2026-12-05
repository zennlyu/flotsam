# Progress log

One section per working round. Facts only: what was measured, what changed,
what was verified, what was rejected and why.

## Round 1 - 2026-12-05 (baseline + first two batches)

### Baseline (measured, not assumed)

- Full portable suite in the main checkout: 1270 passed, 2 skipped in 483 s.
- Import graph over 104 own modules: acyclic; top in-degree models (34),
  numpy_advector (23); no module-level mutable state in either science
  package; 16 distinct versioned schema values, each defined once.
- Largest modules: web_console/app.py 2434, seasonal_fate.py 2354,
  recovery_validation.py 2190, console.js 3577, tests/test_pipeline.py 15269.

### Batch 1 - kernel single source

Deleted web_demo/numpy_advector.py (646 L), web_demo/web/wind_era5.py (221 L),
web_demo/web/wind_climate.py (123 L): byte-identical copies of the package
modules, kept in sync by a guard test whose own docstring admitted the
transition state. Migrated 11 test files + 3 demo scripts to
flotsam_pipeline.*; removed 15 sys.path.insert(..., 'web_demo') bootstraps;
replaced the two byte-identity guards with one 'no second implementation
anywhere in the repo' guard. Verified: kernel tests 34 passed;
test_pipeline.py -k 'not wave' 687 passed / 1 skipped; web_demo/web/app.py
imports the package; no path still points at the deleted files.

### Batch 2 - enforceable architecture

Added tests/test_architecture_contracts.py encoding six invariants that were
true at measurement time: acyclic imports, models.py purity, no upward imports
into the web layer, one definition per schema value, frozen
watershed->pipeline surface (5 modules), and a size ratchet on 15 oversized
files. Added docs/governance/ (README, ARCHITECTURE, BACKLOG, this log, adr/).

### Audits feeding the backlog

Two independent read-only audits (console frontend; validation/analysis
family) produced backlog items E-01..E-35. Every row carries file:line
evidence. Items needing a product decision were parked under 'Needs a
product decision' instead of being implemented (E-13, E-33, web_demo removal,
tracked pipeline artefacts).

### Batch 3 - one great-circle implementation (E-02)

Deleted 12 haversine implementations (9 in the package, 2 in `web_demo`, 1 in
the demo verifier) and the two diverging argument orders behind them;
`flotsam_pipeline/geo.py` now owns the formula, `EARTH_RADIUS_KM = 6371.0` and
`KM_PER_DEG_LAT = 111.32`. Every call site is migrated to the canonical
longitude-first order in the same commit; `separation_km` keeps its public name
as a documented re-export because three modules and a test import it.

Two compatibility details were discovered by the pinned digest in
`tests/test_wave_bv.py` and are now deliberate:

1. `geo` returns a Python `float` for scalar inputs (an `np.float64` repr
   changes the pinned observation fingerprint even though the value is
   identical).
2. `mission_planner.cluster_targets` swaps the second point's lat/lon. That is
   a **latent bug**, but fixing it moves twin-experiment numbers and therefore
   every report derived from them, so it stays bug-compatible and is recorded
   as E-36 under "Needs a product decision".

Verification: the digest guard (`test_wave_bv`) and the oracle separation tests
are green; full portable suite green twice at this commit (1277 collected, 0
failed; 1273 passed / 4 skipped and 1272 / 5 - the skipped set depends on
network reachability of OSPAR/OpenDrift). A rebuilt tree reproduces the baseline
waypoints and observation set byte for byte.
