# Flotsam Roadmap

Where this project is going. Status as of 2026-08.

**North star**: an agentic full-process system — ocean currents, wind, and
river discharge predict where plastic goes; a drone swarm is automatically
tasked to cruise and confirm; the result is a referenceable, reportable
pollution distribution field for the whole region. Design:
`docs/agentic_pipeline_architecture.md`.

## Phase 1 — Foundation (done ✅)

- [x] GPU-free NumPy port of the ADVECT 2D kernel
- [x] ECCO data alignment pipeline (time-interpolated 2D current fields)
- [x] Interactive web demo (FastAPI + Leaflet, 500-particle click-to-simulate)
- [x] Climatological wind approximation for zero-download demos
- [x] Repository hygiene: git, .gitignore, large-file exclusion
- [x] Community docs: README (EN/ZH), CONTRIBUTING, CODE_OF_CONDUCT, CITATION
- [x] CI: pytest (non-OpenCL) + lint on GitHub Actions

## Phase 2 — Realistic forcing + validation (done ✅)

- [x] **Real ERA5 wind fields** via Open-Meteo (zero-registration), optional
      forcing layer with climatological fallback (RFC 0001)
- [x] **Parcels cross-validation** of the NumPy kernel (0.01–0.6 km agreement)
- [x] River discharge inputs as point sources (Yangtze Estuary / Hangzhou Bay
      demo sources in the pipeline)
- [x] One-command "wow demo": Yangtze Estuary 72-hour drift probability map
      (`python -m flotsam_pipeline.run_pipeline`)
- [ ] **Stokes drift** — wave-induced surface transport via CMEMS GLORYS12
      (VSDX/VSDY); next forcing upgrade
- [ ] Publish to PyPI once the API stabilizes

## Phase 3 — Agentic pipeline (in progress 🚧)

The five-layer loop: **predict → plan → survey → assimilate → report**
(`flotsam_pipeline/`).

- [x] ① Probability field: multi-source particle release → normalized 72 h
      drift probability + uncertainty grid
- [x] ② Mission planner: probability × uncertainty target selection, greedy
      clustering, range-closed routes (return fuel reserved), wind windows
      (RFC 0002)
- [x] ③ Drone simulator implementing the `SurveyExecutor` protocol — the
      real-hardware integration point
- [x] ④ Assimilation: observations → posterior distribution field with
      per-cell confidence
- [x] ⑤ Report: markdown summary + CF-conventions NetCDF distribution field
- [x] ⑥ Multi-round adaptive loop: assimilate round N → re-plan round N+1
      targeting high-density × low-confidence cells, converge on confirmed
      density mass (`adaptive_loop.py`)
- [x] **Real ERA5 wind windows in the planner** + windage forcing in the
      probability field (`wind.py`: ERA5 via Open-Meteo, auto-fallback to
      climatological wind when offline)
- [x] **`MissionPlan` JSON export** (`plan_io.py`, schema
      `flotsam.mission-plan/v1`) for human crews / external flight planners
      (RFC 0002 future work)
- [x] **Peak-normalized assimilation** — bounded observation boost preserves
      unobserved prior mass, so the adaptive loop genuinely needs multiple
      rounds instead of converging in round 1
- [x] **HYCOM ESPC-D-V02 1/12° near-real-time currents** (`hycom_currents.py`):
      replaces ECCO 1° for operational prediction — ~9 km resolution,
      3-hourly, analysis + 8-day forecast, free OpenDAP, region/time
      subsetting + local NetCDF cache, auto-fallback to ECCO offline
- [x] **ERA5 wind for present/future windows** — Open-Meteo endpoint
      auto-selection (Archive for historical, Forecast for the last ~5 days
      and ahead), so near-real-time runs get real wind instead of falling
      back to climatology
- [x] **Plateau detection in the adaptive loop** — stops early when
      re-planning yields no confirmed-mass progress (reports honestly
      instead of burning rounds)
- [x] End-to-end Yangtze Estuary scenario: 3 river sources, 2-drone swarm,
      3-round adaptive convergence (84% → 95% confirmed mass) on real
      HYCOM currents + real ERA5 wind
- [ ] CMEMS GLORYS12 currents (1/12°) as an alternative high-res source
      (requires a Copernicus account)

## Phase 4 — Community & operations (next)

- [ ] First public **benchmark**: standardized drift-prediction test cases
      with reference solutions (community-verifiable)
- [ ] Community hackathon / issue sprint: "generate a drift probability map
      for your own city's estuary"
- [ ] Pilot collaboration with a university lab or NGO
- [ ] Hardware-in-the-loop: a real `SurveyExecutor` adapter (flight control +
      onboard vision detections)
- [ ] Coastal high-resolution hydrodynamics (SCHISM / FVCOM integration for
      estuary-scale prediction)
- [ ] Open Core split enforced in practice: science core stays open;
      operational/deployment systems (customer console, airspace approval,
      SLA services) remain proprietary

---

## Guiding principles

1. **One flow model + one particle tracker end-to-end first** — don't
   integrate everything at once (per `docs/simulation_libraries.md`).
2. **Open science core, closed operations** — the Open Core boundary is
   defined in `docs/open_source_strategy.md` §3.
3. **Reproducibility over features** — every phase ships with tests and
   reference cases.
