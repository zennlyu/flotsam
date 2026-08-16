# Changelog

All notable changes to Flotsam will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Agentic pipeline** (`flotsam_pipeline/`, v0.2.0): the five-layer loop
  *predict → plan → survey → assimilate → report* for regional plastic
  pollution mapping, per `docs/agentic_pipeline_architecture.md`:
  - `probability_field.py` — multi-source particle release → normalized
    72 h drift probability field with per-cell uncertainty.
  - `mission_planner.py` — probability × uncertainty target selection,
    greedy geographic clustering, range-closed drone routes (return fuel
    reserved), wind-window scheduling.
  - `drone_simulator.py` — `SurveyExecutor` protocol + simulator
    implementation; the real-hardware integration point.
  - `assimilation.py` — Gaussian-kernel observation assimilation into a
    posterior distribution field with per-cell confidence.
  - `report.py` — markdown pollution report + CF-conventions NetCDF
    distribution field.
  - `adaptive_loop.py` — multi-round adaptive survey: assimilate round N →
    re-plan round N+1 targeting high-density × low-confidence cells
    (information-gain greedy), stop when confirmed density mass reaches
    the target.
  - `run_pipeline.py` — one-command Yangtze Estuary end-to-end demo
    (`python -m flotsam_pipeline.run_pipeline`, ~0.2 s).
- **Pipeline test suite** (`tests/test_pipeline.py`): 15 tests covering all
  six layers plus an end-to-end smoke test on synthetic currents.
- **RFCs**: `docs/rfcs/0001-weather-data-api.md` (wind provider contract)
  and `docs/rfcs/0002-drone-task-planner-api.md` (planner/executor
  boundary and invariants).
- **Example pipeline output** (`pipeline_output/`): generated pollution
  report and distribution field from the Yangtze Estuary demo.
- **Real ERA5 wind forcing** (`web_demo/web/wind_era5.py`): fetches hourly
  10 m U/V wind from the Open-Meteo Archive API (ECMWF ERA5, 0.25°,
  zero-registration) over a small grid around the release point, with
  bilinear space + linear time interpolation. `/simulate` now accepts
  `wind_source: "climate" | "era5"` and falls back to the climatological
  approximation when the network call fails.
- **Ecosystem evaluation** (`docs/ecosystem_evaluation.md`): assessed
  Parcels, plasticparcels, OpenDrift, PyGNOME, CMEMS/HYCOM/ERA5 data
  sources, and visualization libraries; defined integration priorities
  and license red lines (GPL/AGPL isolation rules).
- **Parcels cross-validation** (`web_demo/verify_against_parcels.py`):
  independent oracle verifying the NumPy kernel against Parcels RK4 —
  uniform flow (0.01 km diff), circular flow radius conservation
  (1.7% drift), and real ECCO 5-day trajectory (0.6 km diff). Run via
  `pip install -e ".[verify]"` then `python web_demo/verify_against_parcels.py`.

### Changed

- Wind function signature in `advect_2d` is now `fn(lat, lon, t)` — the
  time argument enables time-varying (real) wind fields. The climatological
  wind function accepts and ignores `t`.
- Frontend: new wind-source toggle (气候态 / ERA5 真实风) in the control panel.

## [0.1.0] - 2026-08-16

First tagged release of Flotsam — the ADVECT V1.0 science core plus
GPU-free tooling and an interactive demo.

### Added

- **NumPy 2D kernel** (`web_demo/numpy_advector.py`): faithful vectorized
  port of the upstream OpenCL 2D kernel — Taylor-2 advection, eddy diffusion,
  no-beaching boundary handling. Zero GPU/OpenCL dependency.
- **Web demo** (`web_demo/web/`): FastAPI backend + Leaflet/Canvas frontend.
  Click a point on the map → 500 particles × 19-day drift trajectories.
- **ECCO pipeline** (`web_demo/run_pipeline.py`): aligns and time-interpolates
  ECCO EVEL/NVEL surface currents into a single 2D forcing field.
- **Climatological wind approximation** (`web_demo/web/wind_climate.py`):
  analytic trade-wind/westerly/polar-easterly model with 1–5% windage
  (Lebreton et al. 2018) — demos run without downloading wind fields.
- **NumPy kernel test suite** (`tests/test_numpy_advector.py`).
- **CI**: GitHub Actions running lint + non-OpenCL pytest on Python 3.11.
- **Community docs**: bilingual README (EN + ZH), ROADMAP, CONTRIBUTING,
  CODE_OF_CONDUCT, CITATION.cff, issue/PR templates.
- **Open-source strategy** (`docs/open_source_strategy.md`) and science
  library survey (`docs/simulation_libraries.md`).

### Changed

- `pytest` moved from install requirements to the `[test]` extra.
- Version reset to 0.1.0 to mark the start of Flotsam's own release line
  (upstream ADVECT ended at 1.0.1).
- LICENSE updated with modification copyright notice (upstream MIT and
  Boyan Slat attribution preserved).

### Fixed

- Removed hardcoded personal paths from `web_demo/web/app.py` and
  `INTEGRATOR/generate_ECCO_W.py` (now parameterized).
- Fixed stale `src/` path reference in `tests/integration_tests/test_circular_drift.py`.

### Upstream baseline

Everything under `ADVECTOR/`, `INTEGRATOR/`, `documentation/`, and
`tests/src/` is [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
by The Ocean Cleanup (MIT, © 2021 Boyan Slat), unmodified except where noted above.
