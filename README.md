<!-- SPDX-License-Identifier: MIT -->

<p align="center">
  <img src="docs/assets/banner.png" alt="Flotsam — predict where marine debris drifts" width="100%">
</p>

<p align="center">
  <a href="https://github.com/zennlyu/flotsam/actions/workflows/ci.yml"><img src="https://github.com/zennlyu/flotsam/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://github.com/zennlyu/flotsam/releases/latest"><img src="https://img.shields.io/github/v/release/zennlyu/flotsam?color=26456E&label=release&style=flat" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-26456E?style=flat" alt="Licence: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.9%2B-26456E?style=flat" alt="Python 3.9+"></a>
  <a href="#8-citation-and-license"><img src="https://img.shields.io/badge/cite-CITATION.cff-A5493A?style=flat" alt="Citation: CITATION.cff"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-README_zh-6F6A5E?style=flat" alt="Chinese documentation: README_zh.md"></a>
</p>

## Abstract

**Flotsam is open-source software that predicts where marine debris drifts, and
that reasons about what to do with it.** A Lagrangian surface-drift kernel is
coupled to a closed software loop: a drift-probability forecast forced by HYCOM
currents, ERA5 wind, Stokes drift, and river runoff; a drone survey planned by
expected information gain and flown by a simulator; Bayesian log-odds
assimilation of the resulting observations; and a regional pollution report with
passive-recovery intercept sites. The forecast is scored against 75 NOAA Global
Drifter Program trajectories, the kernel against analytic solutions and the
independent Parcels implementation, and the decision loop in deterministic twin
experiments that record negative results as carefully as positive ones. The
NumPy kernel needs no GPU, so the entire loop runs on a laptop — offline, with
one command.

**Keywords:** marine debris · ocean plastics · Lagrangian particle tracking ·
drift forecasting · Bayesian data assimilation · survey planning ·
recovery siting · reproducible research software

<p align="center"><sub>
<a href="#1-introduction">1 Introduction</a> ·
<a href="#2-system-overview">2 System overview</a> ·
<a href="#3-evaluation">3 Evaluation</a> ·
<a href="#4-quick-start">4 Quick start</a> ·
<a href="#5-repository-layout">5 Repository layout</a> ·
<a href="#6-documentation">6 Documentation</a> ·
<a href="#7-reproducibility">7 Reproducibility</a> ·
<a href="#8-citation-and-license">8 Citation</a>
</sub></p>

---

## 1. Introduction

Floating litter is a transport problem before it is a cleanup problem: a
prediction of where a patch will drift is what makes a survey, a report, or an
intercept decision possible at all. Operational tools for this exist, but they
generally assume GPU hardware, downloaded forcing fields, and a human analyst
standing between every stage of the workflow.

Flotsam is built on [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
by The Ocean Cleanup (MIT, vendored under `ADVECTOR/`) and extends it in four
directions: a **pure NumPy kernel** that runs anywhere, two web surfaces
(a minimal Leaflet demo and a Mission Console), an **agentic pipeline** that
turns a forecast into a survey plan, an assimilated report, and a
recovery-siting plan, and a **validation record** that states which claims have
been scored against observations and which have not.

**Scope.** This repository is the drift-prediction *software*. It contains no
flight controller, no onboard vision, no airspace procedures, and no
recovery-hardware controllers. Survey tracks come from a software simulator;
outside observations enter only as versioned
[`flotsam.observations/v1`](docs/contracts.md) JSON. Where the software stops is
stated for every capability in Table 1 — a demo that implies a capability absent
from the code is worse than no demo at all.

## 2. System overview

<p align="center">
  <img src="docs/assets/fig_architecture.png" alt="Flotsam architecture: forecast, survey and assimilation, deliverables" width="100%">
</p>

<p align="center"><sub><b>Figure 1.</b> The closed software loop. Forcing fields
drive a 2-D Lagrangian kernel; the ensemble drift-probability field seeds an
EIG-directed survey plan; observations (simulated, or uploaded by a real crew)
are assimilated into a posterior; each round produces a report, a recovery plan,
and a per-round decision trace. Arrows: navy, data flow; teal, the adaptive
round loop.</sub></p>

### 2.1 Drift forecast

Forcing is chosen per run from free, zero-registration sources: **HYCOM
GLBy0.08 (1/12°)** or ECCO currents, **ERA5** or Open-Meteo wind, wave **Stokes
drift**, and precipitation-driven **river runoff**. Every source degrades
gracefully offline; a bundled synthetic sample field makes the whole loop
runnable with no network at all.

The 2-D kernel advects particles with a Taylor-2 scheme, eddy diffusion, and
per-class windage; the vectorised NumPy port
(`flotsam_pipeline/numpy_advector.py`) reproduces the upstream OpenCL 2-D
kernel's scheme and no-beaching boundary. The upstream OpenCL 2-D/3-D kernels
remain available for GPU-scale work, including particles with real size, shape,
and density. On top of the kernel sit probabilistic (mass-conserving) beaching,
seasonal and multi-month fate statistics, one-way coarse→fine nesting, and
4-member ensembles.

### 2.2 Survey, assimilation, and recovery

A **survey planner** selects target cells by expected information gain (EIG) and
assigns waypoints to a fleet under wind windows; the sorties are flown by
`DroneSimulator`. Observations are assimilated as **Bayesian log-odds**, and the
loop repeats until the evidence converges or the round budget ends. When a round
detects nothing, an *exploration* mode advects 48 pre-registered alternative
source hypotheses and searches them rather than re-flying an empty plume.

From the posterior, `plan_recovery` emits **recovery zones restricted to water
cells** (assimilation smears near-coast evidence onto land, so beached mass is
reported instead of sited ashore) and **passive intercept points** advected
forward from the decision time. Every artifact is a versioned, two-way contract
(`flotsam.mission-plan/v1`, `flotsam.recovery-plan/v1`,
`flotsam.observations/v1`); see [docs/contracts.md](docs/contracts.md).

### 2.3 Deliverables

Each run archives a **report** (Markdown, CF NetCDF, and a printable PDF), a
**mission plan**, a **recovery plan**, a **decision trace**, an optional
**source-attribution** file, and the run manifest. The **Mission Console**
(`web_console/`, FastAPI + Leaflet) renders the field as contour line-art,
replays the mission timeline, compares runs, and exports the report PDF.

<p align="center">
  <img src="docs/assets/console.png" alt="Mission Console, intercept step: confirmed patches, suggested passive intercept points, and the evidence chain for one suggestion" width="880">
</p>

<p align="center"><sub><b>Figure 2.</b> The Mission Console at the intercept
step: confirmed patches, suggested passive intercept points, and the evidence
chain behind one suggestion. Forcing is real HYCOM + ERA5; the survey
observations are simulated.</sub></p>

**Table 1. Capabilities and their boundaries.**

| Capability | What you get | Boundary |
|---|---|---|
| Drift prediction | 2-D NumPy kernel (no GPU) and the upstream OpenCL 2-D/3-D model. Forcing: HYCOM, ERA5 wind, Stokes drift, river runoff, or the offline sample field. | Scored skill covers 24–48 h. By 72 h the two largest drifter samples are near zero. |
| Software loop | Mission Console at `http://localhost:8300`: probability field, simulated survey tracks, assimilation, report, intercept-siting advice. One command: `docker compose up --build`. | The survey is `DroneSimulator`. There is no flight controller. |
| Observations in | Upload `flotsam.observations/v1` JSON and replay it against the archived prior. | The file is data. This repository contains no camera and no detector. |
| Reports out | Markdown, CF NetCDF, PDF, mission-plan JSON, recovery-plan JSON, decision trace. | Recovery output is siting advice. Nothing deploys a boom. |
| Scores on record | 75 NOAA GDP drifters on HYCOM, OSPAR North Sea beaches, analytic cases, Parcels and OpenDrift implementation checks. | Numbers, seas, and null results: [docs/VALIDATION.md](docs/VALIDATION.md). |

## 3. Evaluation

### 3.1 Skill against real drifters

The prediction stack is scored against **75 NOAA/AOML Global Drifter Program**
trajectories, using time-coincident HYCOM GLBy0.08 historical currents and the
standard skill definition `1 − separation / actual drift` (0 = predict no
motion, 1 = perfect). At 24 h with currents only, the **median skill is +0.23**,
59 % of drifters beat a no-motion baseline, and the median separation is
22.3 km. Skill is positive in strong coherent jets (Kuroshio Extension,
+0.56) and on the US East Coast shelf (+0.31), and negative in the weak,
eddy-dominated California Current (−0.27). The arithmetic mean is negative
(−0.55): near-stationary drifters have `actual drift → 0` and drive
`skill → −∞`, which is why the median is the quoted number.

**Table 2. Campaign summary** (24 h, six regions, HYCOM, n = 75).

| Configuration | Median skill | Drifters beating no-motion |
|---|---|---|
| Currents only | **+0.225** | 59 % |
| Currents + 2 % windage | +0.006 | 53 % |

<p align="center">
  <img src="docs/assets/fig_validation.png" alt="Median drift skill by sea area and decay with forecast lead time" width="100%">
</p>

<p align="center"><sub><b>Figure 3.</b> (a) Median 24 h skill by sea area; the
dashed line is the pooled median. (b) Skill against lead time: the two largest
samples fall to about zero by 72 h, so the reliable planning window is written
as 24–48 h, not the 72 h used in the demo.</sub></p>

### 3.2 Windage and the drifter-to-plastic gap

Re-scoring the same drifters over six windage levels shows the skill-optimal
value is **0–0.5 %** in five of six seas, and skill falls to about zero from
2 % upward. This is a *drifter-fit* number, not the windage of surface plastic
(literature values are roughly 0.5–5 %): GDP drifters carry a 15 m drogue and
behave nearly as pure-current tracers, so the campaign quantifies a
systematic bias that a dedicated plastic-drift experiment must close.

<p align="center">
  <img src="docs/assets/fig_windage.png" alt="Median skill against windage level for six sea areas and the pooled drifter set" width="100%">
</p>

<p align="center"><sub><b>Figure 4.</b> Median 24 h skill against windage for the
six sea areas and the pooled drifter set. Wind-drift terms consistently hurt
drogued-drifter skill, and the pooled curve falls to zero by 2 %.</sub></p>

### 3.3 Beaching against beach litter (a recorded negative result)

The probabilistic beaching model was scored against real **OSPAR** beach-litter
monitoring (Southern North Sea, 2024, 12 beaches, plastic items per 100 m) using
HYCOM currents: 1200 particles released uniformly offshore, advected 14 days,
assigned to the nearest monitored beach, ranked against observations.
**Spearman ρ = −0.11 (n = 12, p = 0.73, not significant)**, robust across three
release seeds and three release-area variants; a constant-onshore-transport
sweep never reached significance either (best +0.18, p = 0.59; hypothesis-
generating only). The interpretation recorded with the result is a source
mismatch, not a model bug: beach litter in this sea is dominated by local,
riverine, and short-range coastal inputs, which a uniform offshore proxy source
cannot reproduce.

<p align="center">
  <img src="docs/assets/fig_beaching.png" alt="Modelled beached particles against observed beach-litter counts for 12 OSPAR beaches" width="72%">
</p>

<p align="center"><sub><b>Figure 5.</b> Modelled beached-particle counts against
OSPAR plastic items per 100 m for the 12 monitored beaches. The rank correlation
is negative and not significant, so the observed spatial ordering is not
reproduced — reported here as a negative result, with the source-assumption
diagnosis in [docs/VALIDATION.md](docs/VALIDATION.md).</sub></p>

### 3.4 Implementation agreement

Physical skill and implementation correctness are separate questions. The NumPy
kernel is cross-validated against **[Parcels](https://github.com/Parcels-code/Parcels)**
on identical flow fields with identical perturbed release points (12 h drift,
50 particles; Parcels RK4 as reference):

| Synthetic field | Δt | Median separation |
|---|---|---|
| Linear shear | 1800 s | 0.092 km |
| Linear shear | 600 s | 0.025 km |
| Nonlinear sinusoidal | 1800 s | 0.120 km |
| Nonlinear sinusoidal | 600 s | 0.040 km |

The two independent implementations agree to **25–40 m over a 12 h drift** at
the operational time step, and the separation shrinks quadratically as Δt is
refined — the behaviour Taylor-2 theory predicts. Report:
[`pipeline_output/oracle_crossval_report.md`](pipeline_output/oracle_crossval_report.md).

### 3.5 Decision-loop experiments

The pipeline's own decisions are tested in a deterministic twin experiment
(`python -m flotsam_pipeline.recovery_validation`), where truth is generated and
the loop must find it: the chain beats random-null plans by an order of
magnitude, exploration recovers from a completely wrong prior (truth offset
≈36 km; 7/7 seeds find debris when given four or more rounds), parallel
airframes beat sequential ones at matched sortie cost, and a posterior
expected-interception curve supports the "one more boom — how much more do we
catch?" decision. The twin also records where the loop **fails**: at a moderate
misplacement (≈12 km) it still loses to the prior baseline, and false alarms
plus a wrong prior produce a spurious recovery zone that no tested filter can
remove without deleting real pollution; the fix that shipped is an honest
per-zone evidence annotation, not a silent deletion. The full pre-registered
record is in [`pipeline_output/recovery_validation_report.md`](pipeline_output/recovery_validation_report.md)
and [CHANGELOG.md](CHANGELOG.md).

## 4. Quick start

### 4.1 One command (Docker; offline, no GPU)

```bash
docker compose up --build
# → http://localhost:8300   (Mission Console)
```

The image bundles a **synthetic sample current field** and runs in offline mode,
so the closed loop completes in about a second with no network access. The
sample field is demo-only synthetic, not real ocean circulation; remove
`FLOTSAM_OFFLINE=1` from `docker-compose.yml` to use real HYCOM + ERA5 forcing.

### 4.2 Local run (no Docker)

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app        # → http://127.0.0.1:8300
```

### 4.3 Real forcing and validation

```bash
python -m flotsam_pipeline.run_pipeline --region yangtze        # HYCOM + ERA5, needs network
python -m flotsam_pipeline.external_validation --source erddap  # score against NOAA drifters
python -m flotsam_pipeline.validation_campaign                  # the 75-drifter campaign
```

### 4.4 Demo

<p align="center">
  <img src="docs/assets/demo_evolution.gif" alt="48-hour drift-probability field evolution with recovery zones appearing at the end" width="640">
</p>

<p align="center"><sub><b>Figure 6.</b> A 48 h forecast from one demo run
(Yangtze Estuary), advected forward in time; recovery zones fade in at the end.
This is a data-driven animation of a run's `evolution.nc`, not a screen
recording.</sub></p>

### 4.5 Test suite

```bash
# pipeline and console suite (NumPy kernel; offline)
python -m pytest tests/ -q --ignore=tests/src

# upstream ADVECT kernels (opencl tests live under tests/src)
pip install -e ".[test]"
pytest -m "not opencl"
```

Full flag reference, the Mission Console REST API, crew tooling
(`flight_briefing`, `observation_io`), and troubleshooting:
**[docs/USAGE.md](docs/USAGE.md)**. Contributor workflow (`make` targets,
parallel suite, pre-commit, CI parity): **[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)**.

## 5. Repository layout

```
├── ADVECTOR/              upstream ADVECT model core (OpenCL kernels, drivers, I/O)
├── INTEGRATOR/            upstream tool: derive vertical velocity W from U/V
├── flotsam_pipeline/      NumPy kernel, forcing, assimilation, survey, recovery, reports
├── web_console/           Mission Console (FastAPI REST + Leaflet/canvas frontend)
├── web_demo/              minimal standalone Leaflet demo
├── docs/                  validation record, contracts, architecture, governance
├── documentation/         upstream NetCDF forcing-data specifications
├── pipeline_output/       committed validation reports and figures (data files are regenerable)
├── scripts/               figure and demo-asset generation
└── tests/                 pytest suite (portable + OpenCL)
```

## 6. Documentation

| Document | Contents |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | Install, Docker, CLI flags, console API, crew tooling, data sources, artifacts, troubleshooting |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Contributor workflow: setup, make targets, tests, CI debugging, architecture guards |
| [docs/VALIDATION.md](docs/VALIDATION.md) | Every scored sea and dataset, with null results — [中文](docs/VALIDATION_zh.md) |
| [docs/CAPABILITY_AUDIT.md](docs/CAPABILITY_AUDIT.md) | Each capability's level: observation-matched, implementation-checked, or merely runnable — [中文](docs/CAPABILITY_AUDIT_zh.md) |
| [docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md) | What the software will and will not do next — [中文](docs/TECHNICAL_ROUTE_zh.md) |
| [docs/agentic_pipeline_architecture.md](docs/agentic_pipeline_architecture.md) | Pipeline modules and data flow — [中文](docs/agentic_pipeline_architecture_zh.md) |
| [docs/contracts.md](docs/contracts.md) | Versioned wire contracts, single reference — [中文](docs/contracts_zh.md) |
| [docs/WOW_DEMO.md](docs/WOW_DEMO.md) | A five-minute demo path, with honest boundaries |
| [docs/governance/](docs/governance/) | Architecture invariants, ADRs, entropy backlog |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute; [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |

`ROADMAP.md` is the historical checklist; where it disagrees with
`TECHNICAL_ROUTE.md`, the route document wins.

## 7. Reproducibility

- **Tests.** The portable suite runs offline (`pytest tests/ -q --ignore=tests/src`;
  1,315 passed and 2 skipped at the time of writing). CI runs it on Python 3.11
  and 3.12, plus a `verify` job that exercises the Parcels cross-validation and
  a pinned `black` formatting check.
- **Deterministic twins.** The recovery-validation twin pins its synthetic field
  (`_pin_validation_field`) and a guard test pins the offset twin's exact output,
  so a number can only change with a conscious report regeneration.
- **Analysis scripts.** Validation campaigns, the windage sweep, the beaching
  scoring, and the cross-validation runs are all `python -m` entry points whose
  reports are committed under `pipeline_output/`. Figures in this README are
  regenerated by [`scripts/make_figures.py`](scripts/make_figures.py) from the
  numbers in those reports.
- **Data.** Forcing data is not distributed here (size); a synthetic sample
  field is generated on demand, and every online source has an offline fallback.

## 8. Citation and license

If you use Flotsam in academic work, cite it via [CITATION.cff](CITATION.cff)
and cite the upstream ADVECT model as well:

```bibtex
@software{flotsam,
  title  = {Flotsam: marine debris drift prediction built on ADVECT},
  author = {Zenn},
  year   = {2026},
  note   = {Version 0.3.0},
  url    = {https://github.com/zennlyu/flotsam},
  license = {MIT}
}
```

**Attribution.** ADVECT V1.0 (MIT) is vendored under `ADVECTOR/`; Parcels (MIT)
is used only as an external cross-validation oracle; plasticparcels (MIT)
contributed the ported Leeway wind-slip kernel; OpenDrift (GPL-2.0) contributed
ideas only, reimplemented from the published method, with no code copied;
PyGNOME (CC0) is an architecture reference; Delft3D/SCHISM/FVCOM are external
engines that exchange NetCDF across a process boundary. The full provenance
table, including data sources and the literature behind each windage prior, is
in [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md).

Flotsam is released under the [MIT license](LICENSE). The upstream model, its
OpenCL kernels, and its documentation are © 2021 Boyan Slat / The Ocean
Cleanup, MIT licensed.

## References

1. The Ocean Cleanup Algorithms. *ADVECT V1.0* — whole-ocean marine debris
   transport model. <https://github.com/TheOceanCleanupAlgorithms/ADVECTOR>
2. Delandmeter, P. & van Sebille, E. (2019). The Parcels v2.0 Lagrangian
   framework: new field interpolation schemes. *Geoscientific Model
   Development* 12, 3571–3584.
3. Dagestad, K.-F., Röhrs, J., Breivik, Ø. & Ådlandsvik, B. (2018). OpenDrift
   v1.0: a generic framework for trajectory modelling. *Frontiers in Marine
   Science* 5, 246.
4. Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal
   of the Royal Meteorological Society* 146, 1999–2049.
5. NOAA Global Drifter Program / AOML Physical Oceanography Division.
   <https://www.aoml.noaa.gov/phod/gdp/>
6. Chassignet, E. P. et al. (2007). The HYCOM (HYbrid Coordinate Ocean Model)
   data assimilative system. *Journal of Marine Systems* 65, 60–83.
