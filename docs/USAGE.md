# Flotsam — Usage and Operations

This manual covers installing, running, and validating the Flotsam software: Docker demo, local
offline loop, agentic pipeline CLI, Mission Console, web demo, upstream ADVECT/OpenCL route,
validation, data sources, outputs, and boundaries. Academic overview and scores:
[README.md](../README.md).

## Contents

- [1. Requirements and installation](#1-requirements-and-installation)
- [2. One-command demo (Docker, offline, no GPU, no network)](#2-one-command-demo-docker-offline-no-gpu-no-network)
- [3. Local offline run (no Docker)](#3-local-offline-run-no-docker)
- [4. Running the agentic pipeline](#4-running-the-agentic-pipeline)
- [5. Mission Console](#5-mission-console)
- [6. Web demo (FastAPI + Leaflet)](#6-web-demo-fastapi--leaflet)
- [7. Upstream ADVECT / OpenCL path](#7-upstream-advect--opencl-path)
- [8. Validation and reproducible checks](#8-validation-and-reproducible-checks)
- [9. Data sources and offline behavior](#9-data-sources-and-offline-behavior)
- [10. Outputs and artifacts](#10-outputs-and-artifacts)
- [11. Known boundaries](#11-known-boundaries)
- [12. Troubleshooting and FAQ](#12-troubleshooting-and-faq)

## 1. Requirements and installation

- Python >= 3.9 (`requires-python` in [pyproject.toml](../pyproject.toml)); the Docker image uses
  3.11. No GPU for the NumPy kernel path; OpenCL is only for the upstream ADVECT route (section 7).
- Network is only for online forcing (HYCOM, ERA5/Open-Meteo, Stokes, precipitation); every source
  has a fallback (section 9).

```bash
pip install .                               # or: pip install -e .
pip install -r requirements-console.txt     # same stack + fastapi/uvicorn/pydantic
```

Core deps: `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.11`, `xarray>=2024.1`, `netCDF4>=1.6`,
`matplotlib>=3.7`. Optional extras in [setup.cfg](../setup.cfg), exposed via
[pyproject.toml](../pyproject.toml):

| Extra | Adds | When |
|---|---|---|
| `pip install -e ".[web]"` | fastapi, uvicorn, pydantic | Mission Console backend |
| `pip install -e ".[test]"` | pytest | test suite |
| `pip install -e ".[verify]"` | parcels | Parcels kernel cross-validation |
| `pip install -e ".[gpu]"` | pyopencl, dask, tqdm | upstream ADVECT OpenCL route |

Forcing data is not distributed here; use the generated sample field, fetch HYCOM/ERA5, or point at
your own NetCDF (section 9).

## 2. One-command demo (Docker, offline, no GPU, no network)

```bash
docker compose up --build
# → http://localhost:8300   (Mission Console)
```

The build ([Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml)) installs
`requirements-console.txt`, copies `flotsam_pipeline/` and `web_console/`, and generates
`simulation_output/sample_currents.nc` at build time (`python -m flotsam_pipeline.sample_data`).
Runtime `FLOTSAM_OFFLINE=1` makes every console-launched run use `--currents ecco --wind climate
--no-stokes --no-river-dynamic`, so the full loop runs with no network; archives and the HYCOM cache
persist in named volumes. Topbar **新运行 NEW RUN** runs the loop against the sample field in about a
second.

The bundled field is **demo-only synthetic** (0.1° grid, coastal current plus one mesoscale eddy),
not real circulation. For real forcing, remove `FLOTSAM_OFFLINE=1` from `docker-compose.yml` and
restart: console-launched runs then use the online defaults (`--currents hycom --wind era5`, Stokes
and dynamic river on) and need network on a cold cache.

## 3. Local offline run (no Docker)

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data          # → simulation_output/sample_currents.nc
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app                        # → http://127.0.0.1:8300
```

- `sample_data` writes a ~120 kB field to `simulation_output/sample_currents.nc` (or
  `$FLOTSAM_ECCO_NC` if set), leaving the real ECCO file alone.
- Runs archive to `pipeline_output/runs/<region>_<UTC>/` and mirror to the `pipeline_output/` root.
  The console binds `127.0.0.1` (no login; set `FLOTSAM_HOST=0.0.0.0` to expose it); its **NEW RUN**
  stays online unless started offline:
  `FLOTSAM_OFFLINE=1 FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc python -m web_console.app`.

## 4. Running the agentic pipeline

Entry point: `python -m flotsam_pipeline.run_pipeline` (run from the repo root or install the
package); full flag list with `--help`.

### 4.1 Regions

Nine estuaries in `flotsam_pipeline/regions.py`; `yangtze` is the default.

```bash
python -m flotsam_pipeline.run_pipeline --list-regions
```

Keys: `yangtze`, `pearl`, `yellow`, `mekong`, `ganges`, `mississippi`, `nile`, `amazon`, `rhine`. A
new region is one `RegionSpec` entry.

### 4.2 Pre-flight and dry-run

```bash
python -m flotsam_pipeline.run_pipeline --region pearl --check
python -m flotsam_pipeline.run_pipeline --region pearl --dry-run
```

- `--check` validates region geometry and probes HYCOM, ECCO, ERA5, Open-Meteo Marine (Stokes), and
  precipitation; exit 0 requires a valid region and a usable current source. Online probes need
  network; failures are reported as degraded sources.
- `--dry-run` prints the resolved config offline (bbox, sources, grid, forcing, evolution, ensemble,
  fleet, expected artifacts) and writes nothing. With `--observations`/`--prior` it only validates
  the files; a bad file exits 2, and it never prints a `--json` summary.

### 4.3 Full run, tuning, and machine-readable summaries

```bash
python -m flotsam_pipeline.run_pipeline --region pearl
python -m flotsam_pipeline.run_pipeline --region mekong --duration 48 --rounds 3 --drones 4
python -m flotsam_pipeline.run_pipeline --region pearl --json
```

| Flag | Default | Notes |
|---|---|---|
| `--duration` | `48` | forecast hours; reliable window 24–48 h (section 11) |
| `--rounds` | `5` | max plan → simulated survey → assimilate rounds |
| `--drones` | `2` | simulated fleet size |
| `--currents`, `--wind` | `hycom`, `era5` | choices `hycom`/`ecco`/`glorys` and `era5`/`climate`; failure falls back to ECCO/climate |
| `--stokes` / `--no-stokes`, `--stokes-fallback` / `--no-stokes-fallback` | on | wave Stokes drift; fall back to a wind-table approximation (~1.4% of wind) |
| `--river-dynamic` / `--no-river-dynamic` | on | precipitation-driven batched river release |
| `--ensemble N`, `--ensemble-pos-jitter KM`, `--ensemble-time-jitter H` | `4`, `0`, `0` | perturbed-physics members (`0` disables, `1` invalid) and source/time spread |
| `--assimilator`, `--targeter`, `--sim-false-alarm P` | `bayes`, `eig`, `0.0` | `heuristic` only for A/B; inject false alarms with P ∈ [0,1) |
| `--prior-robustness EPS`; `--no-swath-scale-nondetect`, `--no-conserve-kernel-mass` | `0.1`; on | Bayesian robustness and observation-geometry A/B switches |
| `--attribute-source` | off | backtrack confirmed plume → `source_attribution.json` |

`--region` selects one of the nine keys (section 4.1). `--json` prints one `flotsam.run-summary/v1`
object on the last stdout line (`status`, `mode`, `region`, `run_key`, `duration_s`, `artifacts`,
`summary`, `recovery`, plus `source_attribution`); parse with `json.loads(stdout.splitlines()[-1])`.
On failure nothing is printed and the exit code is non-zero; see [docs/contracts.md](contracts.md) §7.

What the closed loop does and its honest status: it fuses HYCOM currents, ERA5 wind, Stokes drift,
and precipitation-driven river runoff into a drift probability field, plans and flies a
`DroneSimulator` survey, assimilates observations with Bayesian log-odds, writes a report, and
derives passive recovery siting advice. On the recovery side the chain beats random nulls by an order
of magnitude; under a moderately misplaced source (Δ ≈ 12 km) it still loses to the prior baseline —
a documented negative result — while under complete misplacement (Δ ≈ 36 km, truth outside the prior
support) exploration escapes blindness and, with a 6-round budget, beats both the prior and the
random null in 6/7 seeds (the historical 3-round budget still fails). Twin experiments, not field
demonstrations; research record in [CHANGELOG.md](../CHANGELOG.md) and
[docs/governance/PROGRESS.md](governance/PROGRESS.md).

### 4.4 Human-in-the-loop observations

Export the plan, fly it with any crew or platform, then replay the uploaded observations
(`flotsam.observations/v1`, [docs/contracts.md](contracts.md) §2):

```bash
# Crew briefing: wind windows, waypoint tables, upload steps
python -m flotsam_pipeline.flight_briefing pipeline_output/mission_plan.json \
    --out briefing.md --run-key <run_key> --prior runs/<run_key>/prior.nc

# Template, validation, and multi-crew merge (--dedupe drops exact duplicates)
python -m flotsam_pipeline.observation_io --template --out obs.json
python -m flotsam_pipeline.observation_io --check obs.json
python -m flotsam_pipeline.observation_io --merge crew_a.json crew_b.json --out obs.json

# Online replay: prediction/planning still run; the upload replaces the survey
python -m flotsam_pipeline.run_pipeline --region yangtze --observations obs.json

# Offline replay: assimilate against the archived prior; prediction is skipped
python -m flotsam_pipeline.run_pipeline --region yangtze \
    --prior pipeline_output/runs/<run_key>/prior.nc --observations obs.json
```

- `--prior` requires `--observations`; offline replay re-fetches nothing, runs one assimilation round,
  produces no `evolution.nc`, and falls back to zone centroids for intercept points.
- `--replay-plan` (default on) loads the adjacent archived `mission_plan.json` as negative evidence;
  `--no-replay-plan` skips it when the crew did not fly the exported plan. `--replay-false-alarm P`
  models the crew sensor false-alarm rate (must satisfy 0 < P < 0.75, the replay detection rate) and
  evidence-annotates recovery zones; default 0.
- `flight_briefing` also takes `--region`; `observation_io` also takes `--out`, `--region`,
  `--plan-ref`.

### 4.5 Batch runs

```bash
python -m flotsam_pipeline.batch_regions --json
python -m flotsam_pipeline.batch_regions --regions yangtze,pearl --rounds 3 --drones 2 --duration 48
```

Each region runs in its own subprocess (600 s timeout); a failure does not stop the batch. The last
stdout line is a `flotsam.batch-summary/v1` object; exit 0 only when every region succeeds.

## 5. Mission Console

### 5.1 Launch

```bash
python -m flotsam_pipeline.run_pipeline --region yangtze   # produce a run
python -m web_console.app                                  # → http://127.0.0.1:8300
```

The console reads `pipeline_output/runs/` and keeps one in-memory job slot: runs and replays cannot
overlap, and job state is lost on restart (archives persist). Docker path: section 2.

### 5.2 UI features

- Blueprint-style density/confidence contour line art, with layer toggles for confidence, ensemble
  spread, and recovery.
- Mission timeline playback with per-drone tracks and observation reveal; hotspot, sortie, and
  wind-window telemetry.
- Passive recovery zones and advected intercept points; decision-trace panel.
- Forecast evolution (t+6 h … t+D h) with toggle, slider, 0.5×/1×/2× playback; multi-run comparison
  for the same region (Δ(B−A) contours and stats).
- Backtrack / source-attribution panel, plus backtrack cone × AIS-track intersection as an
  investigative lead; evidence-chain panel per run.
- Topbar actions: **新运行 NEW RUN**, **上传观测 UPLOAD OBS** (validates and archives, same rules as
  `--check`), **回放观测 REPLAY OBS**; each auto-loads the new run. On-demand long-horizon analytics
  (seasonal/multiyear fate, trends, return-period risk, transport entropy) use the archived currents.

### 5.3 REST API

| Endpoint | Purpose |
|---|---|
| `GET /api/health`, `/api/regions`, `/api/runs` | liveness, region catalog, archived runs |
| `GET /api/run/{key}/manifest`, `/plan`, `/recovery`, `/decision-trace`, `/field`, `/evolution`, `/ensemble` | run artifacts |
| `GET /api/run/{key}/evidence-chain/{zone_id}` | entity graph for one zone |
| `POST /api/run/{key}/backtrack`, `/ais-intersect` | source attribution; cone × user AIS tracks |
| `GET /api/run/{key}/seasonal-fate`, `/multiyear-fate`, `/multiyear-ensemble`, `/trend-fate`, `/trend-slope-map`, `/trend-flux-slope`, `/trend-basin-slope`, `/return-period-risk`, `/transport-entropy`, `/entropy-trend` | long-horizon analytics |
| `GET /api/compare?a=<key>&b=<key>` | same-region comparison |
| `GET /api/run/{key}/report`, `/report.pdf`, `/briefing`, `/upload-template`, `/recovery-template` | exports |
| `POST /api/run/{key}/upload`, `/citizen-upload`, `/recovery-upload` | observations, citizen reports, recovery accounting |
| `POST /api/run/{key}/replay` + `GET /api/replay-status`; `POST /api/pipeline-run` + `GET /api/job-status` | replay and pipeline background jobs with polling |
| `GET /`, `/citizen` | console and citizen-report pages |

The console also serves a watershed sandbox at `/watershed`
(`web_console/watershed_routes.py`, `/api/watershed/*`), outside this manual.

### 5.4 Report PDF export

`GET /api/run/{key}/report.pdf` renders `<run>/report.pdf` on demand, selecting pages from available
artifacts: summary, distribution field, forecast evolution, passive recovery, and (when recovery
records exist) field recovery. Chinese glyphs come from the bundled OFL Noto Sans SC subset, so the
PDF is portable.

## 6. Web demo (FastAPI + Leaflet)

A minimal standalone demo (not the Mission Console, no agentic loop):

```bash
pip install -r web_demo/requirements.txt
python web_demo/run_pipeline.py                 # build the aligned current field
cd web_demo/web
python -m uvicorn app:app --host 0.0.0.0 --port 8000
# → http://localhost:8000
```

Click the ocean to drift 500 particles. Backend: `POST /simulate` (lat/lon, windage,
`wind_source: climate | era5`) and `GET /api/data_info`. The simulation uses the NumPy kernel; the
field-build step reads raw ECCO 2015 `EVEL`/`NVEL` from `ocean data/unmasked/` and runs the upstream
ADVECTOR OpenCL 2D runner, so it needs OpenCL (`pip install -e ".[gpu]"`). Output is cached at
`simulation_output/aligned_currents_2d.nc`.

## 7. Upstream ADVECT / OpenCL path

For the original OpenCL 2D/3D model (GPU or CPU OpenCL driver):

```bash
conda create -n advect && conda activate advect
pip install ".[gpu]"                  # package + pyopencl, dask, tqdm
ADVECTOR_download_sample_data         # prompts for a target dir; needs a NASA Earthdata login
ADVECTOR_examples_2D                  # or ADVECTOR_examples_3D
```

Console scripts are declared in [setup.cfg](../setup.cfg); forcing and source/config/output formats
in [documentation/](../documentation/) and the
[upstream ADVECT repository](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR). The Flotsam
pipeline does not import these kernels.

## 8. Validation and reproducible checks

The validation commands write reports to `pipeline_output/` and are safe to re-run. Network is needed
where noted; repeated runs hit the local caches.

| Check | Command | What it verifies | Report |
|---|---|---|---|
| Drifter skill, one region | `python -m flotsam_pipeline.external_validation --source erddap` | NOAA GDP drifter trajectories vs forecasts (default Kuroshio window; needs network); `--source synthetic` uses synthetic drifters on the loaded current field with no drifter download | [validation_report.md](../pipeline_output/validation_report.md) |
| Full campaign | `python -m flotsam_pipeline.validation_campaign` | 6 regions × 75 drifters, currents-only vs +wind (needs network) | [validation_campaign_report.md](../pipeline_output/validation_campaign_report.md) |
| Lead-time and windage studies | add `--leadtime-study` or `--windage-sweep` to the campaign | 24/48/72 h skill decay; skill at 0/0.5/1/2/3/5% windage | appended report; [windage_sweep_report.md](../pipeline_output/windage_sweep_report.md) |
| Kernel vs Parcels | `python -m flotsam_pipeline.oracle_crossval --out pipeline_output/oracle_crossval_report.md` | implementation agreement on synthetic fields; falls back to dt-convergence without Parcels | [oracle_crossval_report.md](../pipeline_output/oracle_crossval_report.md) |
| Recovery plausibility | `python -m flotsam_pipeline.recovery_validation` | deterministic twin: interception hit rate vs random / centroid / prior-only baselines, plus re-scoring of archived real runs | [recovery_validation_report.md](../pipeline_output/recovery_validation_report.md) |
| Analytic benchmark | `python -m flotsam_pipeline.benchmark` | six closed-form advection/diffusion/Stokes cases | [benchmark_scorecard.md](../pipeline_output/benchmark_scorecard.md) |
| Test suite | `pip install -e ".[test]"` then `python -m pytest tests/ -q --ignore=tests/src` | portable pipeline/console tests (no GPU, no network) | — |

`recovery_validation` defaults to both twin-truth modes plus re-scoring; narrow it with
`--twin-only`, `--rescore-only`, `--mode prior|offset|both`, `--truth-offset DLON DLAT`, `--region`,
`--duration`, `--horizon`, `--out`. `oracle_crossval` also accepts `--particles` and `--seed`; an
OpenDrift comparison exists as `python -m flotsam_pipeline.opendrift_crossval` and needs a separate
OpenDrift interpreter (`FLOTSAM_OPENDRIFT_PYTHON` or `--python`).

Interpretation, dates, and honest null results are collected in [docs/VALIDATION.md](VALIDATION.md).
Short version: 24 h median drifter skill +0.23 (59% beat a no-motion baseline), positive in strong
currents and negative in the California Current, near zero by 72 h in the two largest samples; adding
windage hurts drogued drifters.

## 9. Data sources and offline behavior

| Source | Used for | Offline behavior |
|---|---|---|
| HYCOM 1/12° (ESPC-D-V02, OpenDAP) | currents | needs network on first use; cached in `simulation_output/hycom_cache/`; failure falls back to ECCO |
| ECCO 1° climatology | offline current field | read from `$FLOTSAM_ECCO_NC` or `simulation_output/aligned_currents_2d.nc`; not in the repo, so provide a file or use the generated sample field |
| ERA5 via Open-Meteo | wind | failure falls back to analytic climatological wind; `--wind climate` forces that path |
| Open-Meteo Marine waves | Stokes drift | failure falls back to CMEMS waves, then a wind-table approximation (~1.4% of wind; `--no-stokes-fallback` disables), then off |
| Open-Meteo precipitation | river runoff | failure falls back to constant source strength; `--no-river-dynamic` disables the dynamic path |
| CMEMS GLORYS12 | `--currents glorys` | needs `copernicusmarine` plus credentials; failure falls back to ECCO |

ERA5 wind, Stokes waves, and precipitation are cached per fetch window in
`simulation_output/openmeteo_cache/`; the cache freezes the first fetch, so delete files to refresh.

| Variable | Read by | Effect |
|---|---|---|
| `FLOTSAM_ECCO_NC` | `--currents ecco`, `sample_data`, validation twins | path to the offline U/V current NetCDF (default `simulation_output/aligned_currents_2d.nc`) |
| `FLOTSAM_OPENMETEO_CACHE` | forcing cache | directory for cached ERA5/Stokes/precipitation |
| `FLOTSAM_OFFLINE` | `web_console.app` only | `1` forces console-launched runs to `--currents ecco --wind climate --no-stokes --no-river-dynamic` |
| `FLOTSAM_HOST` | `web_console.app` | bind address, default `127.0.0.1` |
| `FLOTSAM_OPENDRIFT_PYTHON` | `opendrift_crossval` | path to an external OpenDrift interpreter |

## 10. Outputs and artifacts

Each successful run is written to `pipeline_output/runs/<region>_<UTCstamp>/` and mirrored to the
`pipeline_output/` root as the latest run (stale root files are removed, so the root always describes
exactly one run). Runs are built in `pipeline_output/.staging/<region>_<pid>/` and archived only after
they complete; interrupted runs leave no partial root layout.

| Artifact | Content |
|---|---|
| `run_manifest.json` | `flotsam.run-manifest/v1`: region, forcing sources, sources, summary, hotspots, wind windows, sorties, observations |
| `mission_plan.json` | `flotsam.mission-plan/v1`: sorties, waypoints, wind windows; empty sorties in offline replay |
| `recovery_plan.json` | `flotsam.recovery-plan/v1`: zones, mass fractions, advected intercept points |
| `decision_trace.json` | `flotsam.decision-trace/v1`: per-round stats and stop reason |
| `source_attribution.json` | `flotsam.source-attribution/v1`; only with `--attribute-source` and confirmed cells |
| `prior.nc` | prior probability field; input for `--prior` replay |
| `distribution_field.nc`, `evolution.nc`, `ensemble.nc` | posterior density/confidence field (CF NetCDF), t+6 h … t+D h forecast frames, and the perturbed-physics ensemble mean/spread |
| `currents.nc` | archived current field used by the run (enables offline backtrack) |
| `pollution_report.md` | human-readable report |
| `distribution_map.png` | static map; written to the `pipeline_output/` root only |
| `report.pdf` | blueprint-style PDF; rendered on demand by the console |

Contract definitions and JSON examples: [docs/contracts.md](contracts.md). The `--json` artifacts map
uses the same relative paths; the console briefing and report routes read these files directly.

## 11. Known boundaries

- **Software only.** No flight controller, onboard vision/detector, or airspace procedures. Survey
  tracks come from `DroneSimulator`; external observations enter only as `flotsam.observations/v1`
  JSON.
- **Recovery is advice.** `recovery_plan.json` is siting advice; the `RecoveryExecutor` protocol is
  reserved with no implementation, so nothing deploys a boom. Recovery accounting is a two-way
  contract only.
- **Demo data is synthetic.** The Docker/local sample field is for offline demonstration, not real
  ocean circulation.
- **Skill window.** The reliable forecast window is 24–48 h; drifter skill in the two largest samples
  is near zero by 72 h, so the 72 h demo horizon is not a validated planning window. Scored geography
  is limited: the nine registered estuaries are demo configurations, and only the campaign seas plus
  two Pearl/Yangtze box cases have drifter skill scores — see [docs/VALIDATION.md](VALIDATION.md).

## 12. Troubleshooting and FAQ

- **`ModuleNotFoundError: No module named 'numpy'` / `netCDF4` / `xarray`.** Install dependencies
  (`pip install -r requirements-console.txt` or `pip install -e ".[web,test]"`) and use the interpreter
  they were installed in.
- **`RuntimeError: 缺少 ECCO 流场 ...`** (`--currents ecco`). Generate the sample field with
  `python -m flotsam_pipeline.sample_data`, or point `FLOTSAM_ECCO_NC` at any NetCDF with
  `(time, lat, lon)` `U`/`V` variables.
- **No network.** Online sources degrade; `--check` shows what is available locally. For a fully
  offline run use the section 3 flags, or set `FLOTSAM_OFFLINE=1` before starting the console (the CLI
  ignores it; pass the flags explicitly).
- **`--prior` without `--observations`.** The CLI rejects this combination; offline replay always
  replays an observation file.
- **`--replay-false-alarm P` rejected.** It must satisfy 0 < P < 0.75 (the replay detection rate); a
  value ≥ 0.75 fails before assimilation starts.
- **`--ensemble 1`.** An ensemble needs at least two members; the run prints a skip notice and
  continues without `ensemble.nc`. Use `0` to disable explicitly.
- **Console unreachable from another machine.** It binds `127.0.0.1` with no authentication; start it
  with `FLOTSAM_HOST=0.0.0.0` only on a trusted network.
- **`black --check` fails in CI.** CI pins `black==26.1.0` and checks `flotsam_pipeline
  flotsam_watershed web_demo web_console scripts tests` with the repo's 88-column configuration
  ([pyproject.toml](../pyproject.toml)).
- **`python -m flotsam_pipeline.validation_campaign --help` errors.** argparse expands `%` in the
  windage-sweep help string (`5%`) and raises `ValueError: unsupported format character`; run the
  module without `--help` (flags are listed in section 8).

---

See also: [CONTRIBUTING.md](../CONTRIBUTING.md) · [docs/contracts.md](contracts.md) ·
[docs/agentic_pipeline_architecture.md](agentic_pipeline_architecture.md) ·
[docs/VALIDATION.md](VALIDATION.md)
