# Flotsam Agentic Pipeline — Architecture Design

> English version. 中文原文: [agentic_pipeline_architecture_zh.md](agentic_pipeline_architecture_zh.md)
>
> Version: v0.1 ｜ 2026-08-16
> Goal: ocean-current / wind-field / river prediction of plastic drift → automatic drone-swarm survey positioning → regional pollution distribution-field model → reportable

---

## 1. End-to-end closed loop

```
┌─────────────────────────────────────────────────────────────────┐
│                          AGENTIC LOOP                           │
│                                                                 │
│  ① PREDICT           ② PLAN              ③ SURVEY               │
│  drift prob. field → swarm planning  →   drone survey           │
│  (ocean+wind+river)  (constraints+wind)  (real / simulated)     │
│     ▲                                         │                 │
│     │                                         ▼                 │
│  ⑤ REPORT            ④ ASSIMILATE                               │
│  distribution-field  ← observation                              │
│  report                assimilation update                      │
│  (markdown + NC)       (posterior probability field)            │
│                                │                                │
│                                ▼                                │
│                      ⑦ RECOVERY                                 │
│                      confirmed zones → downstream passive       │
│                      interception sites                         │
│                                                                 │
│ Loop: new observations → updated field → next-round             │
│       planning targets high-uncertainty areas                   │
└─────────────────────────────────────────────────────────────────┘
```

Each layer is an independent module, connected through explicit data contracts. v0.2 implements the **full simulation chain**; real hardware integration = replacing the executor in layer ③, leaving the other layers unchanged.

## 2. Five-layer module design

### ① probability_field — drift probability-field prediction

**Input**: release sources (river outlets / accident sites, possibly several), current field, wind field, duration
**Output**: `ProbabilityField` — arrival probability on a regular grid + uncertainty

- Each source releases N particles (default 2000) and uses the existing `advect_2d` kernel
- Particle endpoints land in grid cells → normalized into a probability density (particle count / total particles / cell area)
- Multi-source superposition (weighted by source strength)
- Carries `uncertainty`: the standard deviation of particle arrival time within a cell (larger = more worth confirming in the field)

**Relationship to the existing code**: reuses `numpy_advector.advect_2d` + `CurrentField2D`.
Data sources (all interchangeable, identical signatures):
- **Current field**: HYCOM ESPC-D-V02 1/12° near-real-time (analysis + 8-day forecast, OpenDAP free, `hycom_currents.py`, default); ECCO 1° offline climatology (fallback)
- **Wind field**: ERA5 real wind (Open-Meteo; recent time windows automatically use the Forecast API, historical uses the Archive API); analytic climatological wind (offline fallback)
- **Stokes drift**: Open-Meteo Marine API wave height / period / direction → deep-water Stokes velocity (`stokes_drift.py`), added in the kernel as a direct velocity term (side by side with windage)
- **River input**: precipitation → linear-reservoir runoff → batched particle release + time-varying source strength (`river_forcing.py`), reusing the kernel's per-particle `release_date` mechanism

### ② mission_planner — swarm mission planning

**Input**: probability field, drone-fleet specification, wind window, base position
**Output**: `MissionPlan` — list of legs per drone (waypoints + times)

Planning algorithm (greedy version, replaceable):
1. Rank probability-field cells by "expected finds = probability × cell area" and take the top-K target cells
2. Cluster target cells (distance threshold); assign one drone to each cluster
3. For each drone: base → in-cluster coverage path → base, clipped by endurance
4. Time scheduling: every sortie must fall inside the wind window (wind speed < threshold)

**Coverage path** (v0.3): the default is boustrophedon back-and-forth "lawnmower" survey lines — cells in a cluster are split into rows by latitude, each row gets one east–west line through the cell centres, and rows alternate direction. Compared with the nearest-neighbour hops of v0.2: a line through the cell centre guarantees detection (when swath ≪ cell spacing, nearest-neighbour only samples points), it crosses only longitudes that contain cells and never flies empty cells, and it is the standard pattern for real drone surveying. `path_mode="nearest"` keeps the v0.2 behaviour for comparison.

**Constraint model** (`DroneSpec`): range km, cruise speed m/s, wind-resistance limit m/s, endurance per charge h, observation swath m (the width of the camera field of view projected on the ground).

### ③ drone_simulator — drone survey simulation

**Input**: MissionPlan, "true" plastic distribution (ground truth used by the simulation)
**Output**: list of `Observation`s (time, position, detection count, confidence)

- Advance along each leg at cruise speed, sampling once per dt
- Detection model: ground-truth particles inside the swath on either side of the track, sampled by detection probability p_detect
- Wind effect: periods above the wind-resistance limit are marked `degraded` (observation quality drops)
- **This repository contains simulation only**: `DroneSimulator` and `ReplayExecutor`, which replays uploaded JSON observations. Flight control and onboard vision are not in this open-source version (see `docs/TECHNICAL_ROUTE.md`)

### ④ assimilation — observation assimilation

**Input**: prior probability field, observation list
**Output**: posterior `DistributionField` (updated density field + confidence)

v0.2 uses lightweight kernel-density assimilation:
- Each detection is spread back onto the grid with a Gaussian kernel (σ = observation swath) and accumulated
- Evidence is normalized to [0,1] by its **peak**; posterior = prior probability × (1 + α × evidence), then normalized again
  — an observed cell is lifted by at most (1+α)×, and **the prior mass in unobserved areas is preserved**
  (the old version normalized by the sum and then multiplied by the cell count; sparse observations would suppress all unobserved prior, making the posterior overconfident and the convergence criterion spurious in the first round)
- Unobserved areas keep the prior; uncertainty drops in densely observed areas
- Output `confidence`: observation coverage (cells with observations / high-probability cells)

### ⑤ report — distribution-field report

**Input**: posterior distribution field, mission-execution summary, observation statistics
**Output**:
- `pollution_report.md` — human-readable report (total estimate, top-N hotspots, coverage, recommendations)
- `distribution_field.nc` — machine-readable NetCDF (CF conventions, usable by GIS / downstream modelling)

### ⑥ adaptive_loop — multi-round adaptive closed loop

Closes ②③④ into a genuine agentic loop: `[plan → survey → assimilate] × N rounds`.

- **Replanning policy**: round N+1 ranks target cells by `density × (1 - confidence)`
  (information-gain greedy) — high-density low-confidence cells are confirmed first, and confirmed cells are not flown again
- **Convergence criterion**: `mass_covered` = the fraction of posterior density mass that falls in high-confidence cells
  (confidence ≥ conf_target); stop when mass_target is reached
- **Fallback stops**: zero observations in the current round (flying on brings no gain) or max_rounds reached
- drone_id is globally unique across rounds (observations are inherited; the report counts by id)

### ⑦ recovery — passive recovery planning (North Star stage four)

**Input**: posterior distribution field, current field, advection duration
**Output**: `RecoveryPlan` — list of recovery zones + passive interception sites per zone

Passive recovery principle (aligned with The Ocean Cleanup interceptor model): interception devices do not actively chase plastic; they are deployed in downstream convergence channels so the currents carry floating debris naturally into the collection openings.

1. **Recovery-zone identification**: take only cells with confidence ≥ threshold (default 0.7, confirmed by observation), density-weighted greedy clustering → per-zone centroid / mass share / mean confidence
2. **Interception sites**: each zone centroid is advected forward along **the same current field** for horizon hours (default 24 h, aligned with the reliable forecast window), reusing the `advect_2d` kernel (eddy_diffusivity=0 to guarantee determinism)
3. **Honest boundary**: only planning advice is produced (`recovery_plan.json`, schema `flotsam.recovery-plan/v1`); no real recovery device is controlled; unconfirmed zones receive no recovery resources (confirm by survey first, then talk recovery); interception-site accuracy inherits the prediction subsystem (~15–25 km)

## 3. Data contracts (the only coupling point between modules)

```python
ProbabilityField:  lon, lat, prob (nlat, nlon), uncertainty, meta
MissionPlan:       sorties: [{drone_id, waypoints: [(lon, lat)], t_start, t_end}]
Observation:       t, lon, lat, count, confidence
DistributionField: lon, lat, density (nlat, nlon), confidence, meta
RecoveryPlan:      zones: [{zone_id, lon, lat, mass_fraction, confidence,
                            intercept_lon, intercept_lat, drift_km, horizon_h}]
RecoveryAccounting: zones: [{zone_id, deployed, recovered_mass, note}],
                            recovered_mass, meta   # flotsam.recovery-accounting/v1
```

All contracts are defined in `flotsam_pipeline/models.py`; each layer depends only on the contracts, not on the other layers' implementations. The JSON wire contracts are summarized in `docs/contracts.md`. The flight-control waypoint format is not among them.

## 4. Open-source boundary (aligned with docs/open_source_strategy.md)

| Layer | In this repository | Not in this repository |
|---|---|---|
| ① probability field | Scientific kernel and forcing-field readers | Local operational calibration service |
| ② planning | Greedy mission planning, produces JSON | Airspace approval, operational scheduling |
| ③ survey | Software simulator + observation JSON replay | Flight control, onboard vision |
| ④ assimilation | Bayesian / kernel-density assimilation | — |
| ⑤ report | markdown, NetCDF, PDF, console | Customer SLA |
| ⑥ adaptive loop | Simulated multi-round | Multi-day flight operations |
| ⑦ passive recovery | Siting advice and accounting JSON contracts | Collection-device control |

## 5. Directory structure

```
flotsam_pipeline/
├── __init__.py
├── models.py            # Data contracts (dataclass)
├── probability_field.py # ① multi-source particles → probability field
├── mission_planner.py   # ② probability field + constraints → survey plan
├── drone_simulator.py   # ③ plan + ground truth → observations
├── assimilation.py      # ④ prior + observations → posterior distribution field
├── report.py            # ⑤ posterior → markdown + NetCDF + map
├── adaptive_loop.py     # ⑥ multi-round loop: assimilate → target low-confidence high-density areas → replan
├── wind.py              # Wind-field ingestion: ERA5 preferred, climatology fallback (for ①②③)
├── hycom_currents.py    # Current-field ingestion: HYCOM 1/12° near-real-time preferred, ECCO fallback; GLBy0.08 historical archive (drifter validation)
├── stokes_drift.py      # Stokes drift: Open-Meteo Marine waves → surface transport velocity
├── river_forcing.py     # Dynamic river input: precipitation → runoff → batched release + time-varying source strength
├── benchmark.py         # Forecast-validation benchmark: 6 analytic benchmark cases + scorecard
├── external_validation.py # External validation: real GDP drifters vs forecast (separation distance + skill score)
├── validation_campaign.py # Validation campaign: 6 seas × 75 drifters, pure currents vs with-wind comparison
├── regions.py           # Estuary region registry: bbox + release sources + bases (--region parameterization)
├── preflight.py         # Region preflight: definition validation + data-source availability probe (--check)
├── plan_io.py           # MissionPlan JSON export/reload (schema v1)
├── recovery.py          # ⑦ passive recovery planning: recovery zones → downstream interception sites (schema v1)
├── batch_regions.py     # Batch-run multiple estuaries → archive under pipeline_output/runs/
└── run_pipeline.py      # End-to-end orchestration (any registered region, yangtze default)
tests/
└── test_pipeline.py     # Per-layer unit tests + end-to-end smoke test (125 tests)
```

## 6. Correspondence with ROADMAP

- This pipeline = ROADMAP Phase 2 "river input" (multi-source release) + the "drone mission planning" outpost of Phase 4 + Wow Demo items 1/3 (48 h probability map + swarm wind-window scheduling)
- Done (v0.2.x–v0.3): ERA5 real-wind ingestion (windage + wind window + observation degradation, offline fallback), MissionPlan JSON export (mission files and observation replay), peak-normalized assimilation (multi-round adaptation actually takes effect), Chinese map rendering, **HYCOM 1/12° near-real-time current field** (replacing ECCO 1°, analysis + 8-day forecast), ERA5 recent time windows automatically using the Forecast API, adaptive-loop plateau detection, **Stokes drift** (Open-Meteo Marine), **dynamic river input** (precipitation → runoff → batched release), **forecast-validation benchmark** (6 analytic cases, 6/6 pass), **external-validation framework** (drifter tracks vs forecast, separation distance + skill score, pluggable data sources)
- Next (v0.4): CMEMS GLORYS12 high-resolution current field (alternative source, requires a Copernicus account), planner upgrade (boustrophedon coverage-path planning), real SurveyExecutor adapter (drone-hardware integration point reserved), multi-region generalization (--region parameterization + estuary source registry)
