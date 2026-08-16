# Flotsam Roadmap

Where this project is going, in four phases. Status as of 2026-08.

## Phase 1 — Foundation (done ✅)

- [x] GPU-free NumPy port of the ADVECT 2D kernel
- [x] ECCO data alignment pipeline (time-interpolated 2D current fields)
- [x] Interactive web demo (FastAPI + Leaflet, 500-particle click-to-simulate)
- [x] Climatological wind approximation for zero-download demos
- [x] Repository hygiene: git, .gitignore, large-file exclusion
- [x] Community docs: README (EN/ZH), CONTRIBUTING, CODE_OF_CONDUCT, CITATION
- [x] CI: pytest (non-OpenCL) + lint on GitHub Actions

## Phase 2 — Realistic forcing (next, ~1–2 months)

- [ ] **ERA5 wind fields** — replace the climatological approximation with
      real 10 m wind (ECMWF open data), as an optional forcing layer
- [ ] **Stokes drift** — wave-induced surface transport (currently missing;
      see `docs/simulation_libraries.md` for SWAN/WaveWatch III options)
- [ ] River discharge inputs (point sources at river mouths)
- [ ] One-command "wow demo": Yangtze Estuary 72-hour drift probability map
- [ ] Publish to PyPI once the API stabilizes

## Phase 3 — Community & validation (~3–6 months)

- [ ] First public **benchmark**: standardized drift-prediction test cases
      with reference solutions (community-verifiable)
- [ ] RFC process for major design decisions
      (`docs/rfcs/0001-weather-data-api.md` planned first)
- [ ] Community hackathon / issue sprint: "generate a drift probability map
      for your own city's estuary"
- [ ] Pilot collaboration with a university lab or NGO
- [ ] Trajectory animation improvements (time scrubbing, probability heatmaps)

## Phase 4 — The bigger vision (6+ months)

- [ ] Coastal high-resolution hydrodynamics (SCHISM / FVCOM / Delft3D
      integration for estuary-scale prediction)
- [ ] Observation data assimilation
- [ ] Drone-survey integration: debris detection models + dataset specs
- [ ] Multi-drone task planning under wind windows (agentic scheduling)
- [ ] Open Core split: science core stays open; operational/deployment
      systems (customer console, airspace approval, SLA services) remain
      proprietary

---

## Guiding principles

1. **One flow model + one particle tracker end-to-end first** — don't
   integrate everything at once (per `docs/simulation_libraries.md`).
2. **Open science core, closed operations** — the Open Core boundary is
   defined in `docs/open_source_strategy.md` §3.
3. **Reproducibility over features** — every phase ships with tests and
   reference cases.
