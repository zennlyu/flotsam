# Flotsam

<!-- SPDX-License-Identifier: MIT -->

**Predict where marine debris drifts.**

This repository is the drift-prediction **software**. It does not include
flight control, onboard vision, airspace procedures, or recovery-hardware
controllers. Survey tracks inside the repo come from a software simulator.
Outside observations enter only as [`flotsam.observations/v1`](docs/contracts.md)
JSON. Seas and datasets already scored: [docs/VALIDATION.md](docs/VALIDATION.md).
What this software does next: [docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md).

## Capabilities

These are the things a clone of this repository can do. Survey aircraft and
recovery hardware are not among them.

| Capability | What you get | Boundary |
|---|---|---|
| Drift prediction | 2D NumPy kernel (no GPU) and the upstream OpenCL 2D/3D model. Forcing: HYCOM, ERA5 wind, Stokes drift, river runoff, or an offline sample field. | Scored skill is for 24–48 h. By 72 h the two largest drifter samples are near zero. |
| Software loop | Mission Console at `http://localhost:8300`: probability field, simulated survey tracks, assimilation, report, intercept-siting advice. One command: `docker compose up --build`. | The survey is `DroneSimulator`. There is no flight controller. |
| Observations in | Upload `flotsam.observations/v1` JSON (CSV lines or the contract) and replay it onto the archived prior. | The file is data. This repo does not include a camera or a detector. |
| Reports out | Markdown, CF NetCDF, PDF, mission-plan JSON, recovery-plan JSON, decision trace. | Recovery output is siting advice. Nothing deploys a boom. |
| Scores on record | 75 NOAA GDP drifters on HYCOM, OSPAR North Sea beaches, analytic cases, Parcels and OpenDrift implementation checks. | Numbers, seas, and null results: [docs/VALIDATION.md](docs/VALIDATION.md). |

![Flotsam hero — drift probability field, survey tracks, and recovery siting for the Yangtze Estuary demo run](docs/assets/hero.png)

![Mission Console — intercept step: confirmed plastic patches, suggested passive intercept points, and the evidence chain for one of them](docs/assets/console.png)

<sub>Mission Console, step 03 Intercept. Real HYCOM + ERA5 forcing; the survey observations are simulated.</sub>

<p align="center">
  <img src="docs/assets/demo_evolution.gif" alt="48-hour drift probability field evolution with recovery zones appearing at the end" width="640">
  <br>
  <sub>48 h forecast evolution from a real demo run (Yangtze Estuary) — probability
  field advected forward in time, recovery zones fade in at the end. Data-driven
  animation of <code>pipeline_output/evolution.nc</code>, not a screen recording.</sub>
</p>

Flotsam is an ocean debris transport modeling project built on top of
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR) by
The Ocean Cleanup. It extends the original GPU-accelerated model with a
**GPU-free NumPy kernel** and an interactive **web demo**, so that drift
prediction can run — and be experimented with — on any machine.

On top of the drift kernel, Flotsam ships a complete **agentic cleanup
pipeline**: predict a drift-probability field → plan a simulated survey →
assimilate observations (Bayesian log-odds) → produce a
pollution report → plan passive recovery — plus backtracking / source
attribution, seasonal drift maps, and long-horizon fate statistics. Three
properties set it apart:

- **Closed loop in software** — drift forecast, simulated survey, assimilation,
  report, and intercept-siting advice, plus a JSON observation upload path.
  The survey step is `DroneSimulator`. No flight controller ships in this repo.
- **Verifiable** — physics modules are checked against analytic solutions, and
  the prediction stack is scored against NOAA drifter trajectories. Skill
  numbers and the seas they cover are in
  [docs/VALIDATION.md](docs/VALIDATION.md).
- **Low barrier** — pure NumPy (no GPU), free zero-registration data sources
  that degrade gracefully offline, and a one-command Docker deploy with a
  bundled sample field.

> 🇨🇳 中文文档见 [README_zh.md](README_zh.md)

---

## What it does

Given ocean surface currents (and optionally wind), Flotsam simulates how
floating debris — plastics, fishing gear, any buoyant litter — moves across
the ocean over days to years. It supports:

- **2D surface drift** — particles advected by surface currents, wind-driven
  drift (windage), and eddy diffusion
- **3D whole-ocean transport** — particles with real size, shape, and density,
  subject to buoyancy, wind-driven vertical mixing, and depth-dependent
  diffusion (upstream ADVECT capability, OpenCL/GPU)
- **Massively parallel execution** — the upstream OpenCL kernels handle
  millions of particles and terabytes of forcing data, chunked to fit any
  memory budget

## What's new in Flotsam (vs. upstream ADVECT)

| | Upstream ADVECT | Flotsam |
|---|---|---|
| 2D kernel | OpenCL (GPU/CPU drivers required) | **+ pure NumPy port** — zero GPU dependency, runs anywhere |
| Web demo | — | **+ FastAPI + Leaflet**: click a point on the map, watch 500 particles drift |
| Data pipeline | Sample data downloader | **+ ECCO alignment pipeline** (time-interpolated 2D current fields) |
| Wind forcing | Requires downloaded wind fields | **+ climatological wind approximation** for quick demos |
| Agentic pipeline | — | **+ predict → simulated survey → assimilate → report → intercept-siting advice**, multi-round adaptive, any registered estuary. No flight controller |
| Data assimilation | — | **+ Bayesian log-odds assimilation + EIG target selection + proper scoring (CRPS/Brier/reliability)** |
| Long-horizon fate | — | **+ probabilistic beaching (mass-conserving), seasonal/monsoon drift maps, multi-month fate & basin-transport statistics, per-class (windage) fate** |
| Multi-scale | — | **+ one-way coarse→fine nesting, multi-class windage particles, ensemble spread** |
| Backtracking | — | **+ reverse integration + source attribution** (console panel) |
| Investigation platform | — | **+ spatio-temporal entity graph**: per-zone evidence chains (run → rounds → attribution → cross-source observations), backtracked-cone × AIS intersection (suspect-transit shortlist — a lead for human review, not legal evidence), sortie-level round provenance, EVIDENCE CHAIN console panel |
| Deployment | — | **+ one-command Docker deploy** with a bundled synthetic sample field (no network, no GPU) |
| Docs | English only | English + 中文 |

The NumPy kernel (`flotsam_pipeline/numpy_advector.py`) is a faithful vectorized port
of the OpenCL 2D kernel: same Taylor-2 advection scheme, same eddy diffusion,
same no-beaching boundary handling.

## Quickstart

### Option 0: One-command deploy (Docker, no network, no GPU)

The fastest way to see the full closed loop. The image bundles a small
**synthetic sample current field** and runs in offline mode (synthetic
currents + climatological wind — no HYCOM/ERA5/Open-Meteo calls), so it
works with zero network access:

```bash
docker compose up --build
# → http://localhost:8300  (Mission Console)
```

In the console, "新运行 NEW RUN" runs the whole agentic loop
(predict → survey → assimilate → report → recovery) against the sample
field in ~1 s, then renders the blueprint distribution map, backtrack /
source-attribution panel, and ensemble-spread layer. Runs and archives
persist in a named volume.

> The bundled field is a **demo-only synthetic** (not real ocean circulation).
> For production, drop `FLOTSAM_OFFLINE=1` from `docker-compose.yml` and the
> container will pull real HYCOM/ERA5 forcing (needs network).

No Docker? Generate the sample field and run the same offline loop locally:

```bash
pip install -r requirements-console.txt
python -m flotsam_pipeline.sample_data          # → simulation_output/sample_currents.nc
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  python -m flotsam_pipeline.run_pipeline --region yangtze \
    --currents ecco --wind climate --no-stokes --no-river-dynamic
python -m web_console.app                        # → http://localhost:8300
```

### Option A: Web demo (no GPU, ~5 minutes)

```bash
# 1. Install dependencies
pip install -r web_demo/requirements.txt

# 2. Prepare the current field (requires ECCO data, see "Data" below)
python web_demo/run_pipeline.py

# 3. Launch the web app
cd web_demo/web
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 — click anywhere on the ocean and watch particles
trace their drift paths.

### Option B: Full ADVECT model (OpenCL, for serious simulations)

```bash
conda create -n advect && conda activate advect
pip install .                          # installs the ADVECTOR package
ADVECTOR_download_sample_data          # fetch ECCO sample data (NASA Earthdata login)
ADVECTOR_examples_2D                   # or ADVECTOR_examples_3D
```

See the [upstream documentation](documentation/) for forcing data and
source/config file specifications.

### Option C: Agentic pipeline (prediction → drone survey → report)

The software loop: HYCOM 1/12° near-real-time currents + ERA5 wind +
wave Stokes drift + precipitation-driven river input → drift
probability field → multi-round adaptive survey **simulated** by
`DroneSimulator` (this repository has no flight controller and no onboard
vision) → observation
assimilation → regional pollution distribution report (markdown + NetCDF +
mission-plan JSON) → **passive recovery plan** (confirmed zones →
down-current intercept points, `recovery_plan.json` — a two-way versioned
contract, `flotsam.recovery-plan/v1`) with a reserved `RecoveryExecutor`
protocol whose result is itself a typed two-way contract
(`flotsam.recovery-accounting/v1`: per-zone deployment status + recovered
mass); no implementation ships, so no recovery capability is implied).
Zones are restricted to water cells (a land mask derived from the current
field — assimilation smears near-coast evidence onto land, and beached
mass is reported in the plan meta instead of siting intercepts ashore),
and intercept points are advected forward from the *decision* time.
Recovery effectiveness is scored by a deterministic twin experiment
(`python -m flotsam_pipeline.recovery_validation` →
`pipeline_output/recovery_validation_report.md`): interception hit rate
on advected truth vs random / centroid / prior-only baselines, plus a
re-scoring of every archived real-data run. Since wave BB the truth can
also be sampled from a *perturbed* source inventory (truth ≠ prior,
`--truth-offset DLON DLAT`, repeatable), which fairly tests whether the
survey loop adds interception value over pure prediction under source
location error; a prior-truth overlap diagnostic self-attests how wrong
the prior is, and verdicts are generated by pre-registered code-driven
rules (a plan beating the prior baseline only counts when it also beats
the random-null P95 — noise-level "wins" are reported as failures).
Since wave BC the loop has an **exploration** mode (`--no-exploration`
disables it for A/B): a round that flies but detects nothing triggers
*source-hypothesis exploration* — 48 pre-registered alternative source
displacements (radii 0.15–0.45° × 12 directions) are advected with the
identical transport physics, and each drone deep-sweeps one surviving
hypothesis's plume patch; surveyed-empty cells falsify hypotheses and
re-weight the next round. Current honest status: the chain beats random
nulls by an order of magnitude. Under moderate misplacement (Δ≈12 km)
the loop finds evidence (44 observations) yet still loses to the prior
baseline at every radius — negative result, unchanged since BB. Under
complete misplacement (Δ≈36 km, truth outside the prior support, where
BB showed total blindness) exploration **escapes blindness** (7/7 truth
seeds detect debris with ≥4 rounds) and, given a 6-round search budget,
beats both the prior baseline and the null P95 at every radius in 6/7
seeds; at the historical 3-round budget it still fails (0/7 wins).
Winning is a coverage lottery at this sensor sparsity — the monotone
dose-response (rounds 3/4/6 → 0/7, 3/7, 6/7 wins) says budget-limited,
not mechanism-limited, and the report carries both Δ≈36 km budgets
side by side to self-document that. Wave BD audited the winning
scenario zone by zone and corrected the attribution: the interception
value was carried largely by a low-confirmed-mass zone sitting on the
truth plume's filament, because the assimilation had dismissed the
sparse detections as false alarms (zero-support priors are too deep for
a detection to overcome). The fix ships as an ε-contaminated robust
prior (`--prior-robustness`, production default 0.1 — "the prior model
may be wrong"), which leaves BA bit-identical, Δ≈12 km neutral, and
strengthens the Δ≈36 km win; a mass-coverage truncation of padding
zones was tried and rejected (it collapsed the win — under sparse
detections, confirmed mass ≠ truth). Wave BE then fixed the remaining
honest boundary at the observation-geometry level, with three
mechanisms (all production-default): **swath-scale negative evidence**
(`--swath-scale-nondetect`) dilutes the non-detection likelihood by the
fraction of each cell the 500 m swath actually crosses (~5%, not the
whole cell the old code assumed) and stops stamping never-swept cells as
"confirmed"; **detection-kernel conservation** (`--conserve-kernel-mass`)
normalizes the narrow detection kernel so an off-center detection no
longer evaporates between coarse grid nodes; and **spread exploration**
re-tools the source-hypothesis explorer to veto by cumulative coverage
and pick patches farthest-first (under honest evidence a single sweep
can't "resolve" a cell, so the old confidence veto went silent and
weight-order greedy clung to the innermost ring). The result: at
Δ≈36 km the loop now escapes blindness in 7/7 seeds, the sparse
detections are *believed* (detection-cell presence 0.97–1.0, vs ~0.015
when they were dismissed as false alarms), the recovery zone lands on a
confirmed detection cell, and the closed loop beats the wrong prior at
every radius — the win is authentic rather than carried by a padding
zone. Honest costs: BA concentrates slightly less (surveyed-empty cells
are no longer falsely confirmed-empty) and false-alarm falsification
becomes a search-geometry problem (a single-line re-flight is weak
evidence; rapid falsification needs a full-coverage re-survey). Wave BF
then put the swarm size itself under test: the twin had hard-coded
`n_drones=2`, so BF parameterizes it and self-attests cost
(`total_sorties`, `total_flight_km`). A matched ~12-sortie dose-response
(2×6 vs 4×3 vs 6×2, Δ≈36 km, 7 seeds) found **parallel beats sequential**:
all three shapes escape blindness and beat the wrong prior, but 4×3 and
6×2 reach an R=15 km interception of ≈0.64–0.66 where 2×6 manages only
≈0.13–0.47, and 6×2 converges early at the lowest flight distance. The
operational reading: if more airframes are available, fly them in
parallel rather than stretching the same sorties across more rounds.
Wave BH then closed the loop on the recovery side of the cost question:
BG had shown the honest lever is *how many* intercepts to deploy, but
production has no ground truth to answer "one more boom — how much more
do we catch?". BH adds an opt-in posterior expected-interception score to
`plan_recovery` (`expected_interception=True`): particles sampled from the
assimilated posterior are advected forward from the decision time and
scored against the first *k* intercept points across a capture-radius
sweep — no ground truth needed. Calibrated in the twin (Δ≈36 km, seeds
1–7): Pearson 0.86 / Spearman 0.84 against truth capture, monotone in
boom count, and conservative at large radius (≈0.3–0.5× truth at
R=15 km). It is therefore shipped as a *relative* cost-vs-interception
tradeoff curve — an operator picks the boom count at the marginal
expected gain — explicitly not as an absolute interception promise.
Wave BP turns that curve into an actual decision. `optimal_asset_count`
takes the BH evidence curve plus a single dimensionless number ρ = V/c —
the value of intercepting the whole confirmed mass divided by the cost of
one asset — and returns the asset count k* that maximizes net benefit
ρ·capture(k) − k, with k=0 (deploy nothing) in the choice set. So the
system can now say "deploy 3 booms" or "not cost-effective here, deploy
none" instead of always filling top_k; only the ratio matters, so no
absolute currency amounts are invented (the operator supplies their own
V/c). `plan_recovery` exposes it via `value_cost_ratio` (default off,
bit-identical), and the report's BH section shows the deployment rule —
recommended k* for each capture radius across a sweep of ρ.
Wave BJ then attacked the biggest remaining false-positive risk: every
earlier twin advected truth and prediction with the *same* current field
— validation against itself. BJ breaks that circularity offline: the
truth's forward advection from decision time uses the nominal field plus
divergence-free synthetic eddies (40–120 km mesoscale, frozen = a
systematic forecast-error scenario), while prediction, assimilation, and
intercepts stay on the nominal field. The pre-registered dose-response
(Δ≈36 km, seeds 1–7, two perturbation realizations) degrades gracefully:
R=10 km interception keeps 85% of baseline at 0.10 m/s transport error
(≈4 km drift over 12 h) and 70% at 0.20 m/s, and still beats the random
null >2× even at 0.40 m/s (~2× the regional RMS current). Robust, not
unaffected — the honest reading is that the capture-radius tier of a
recovery plan should match the error level of the current forecast
feeding it; prediction-stage and time-varying transport errors remain
open work.

Wave BK pushed the same critique one stage deeper: in reality the
current-forecast error also acts on the *prediction window* (truth advected
from source to decision time), so the prior's forecast of where the debris
will be is itself wrong — the more fundamental failure mode, because it
attacks localization, not just recovery geometry. BK applies the same
divergence-free perturbation to both windows and asks whether the agentic
survey can still find the plume from a wrong prior. The pre-registered
result (Δ≈36 km, seeds 1/4/7, matched to BJ): observation counts collapse
(92→43→18 as the error grows to 0.10/0.20 m/s) because the swarm must
re-search, but the alternative-source exploration still drives it onto the
true plume — every detection is fully credited (max posterior presence
p≈1.0) and R=10 km interception keeps ~93% of baseline at 0.10 m/s. The
honest cost: prediction-window error is worse than recovery-only error at
matched amplitude (68% vs 78% at 0.20 m/s) — it spends localization
efficiency first, and that propagates into recovery.

Wave BL then surfaced an **unsolved** false-positive boundary, and states it
plainly rather than papering over it: every earlier recovery twin ran with the
false-alarm injector off (`p_false_alarm=0.0`), and the prior false-alarm
validations (AW/AX) all assumed a *correct* prior, while the wrong-prior
robustness (BB/BC/BK) all assumed *no* false alarms. The intersection — false
alarms **plus** source-localization error, the most common real scenario — had
never been tested. BL turns the injector on with the rate matched across
injection, assimilation, and EIG, and finds a cliff: at the calibrated
false-alarm rate (p_fa=0.05) with a Δ≈36 km wrong prior, R=10 km interception
collapses from 0.499 to 0.000 (3/3 seeds). Two mechanisms reinforce: false
alarms mask the "zero detections" signal that triggers alternative-source
exploration (so the swarm never leaves the wrong prior), and false alarms
landing on the offset prior fabricate confirmations — the system emits a
complete fake pollution map (5 recovery zones, none on the true plume). The
fix direction was pre-registered (posterior-based exploration trigger +
spatial-corroboration confirmation) and had to pass the same dose-response
before shipping.

Wave BM ships the first half of that fix. The key observation is that a real
plume's detections are spatially correlated — they cluster into a dominant
confirmed mass — while false alarms are spatially independent and scatter. On
the BL arms, real-plume confirmed cells give a largest-cluster mass fraction
("dominance") of 0.44–0.56; pure false-alarm confirmations give ≤0.26. False
alarms can forge nonzero observations and scattered confirmations, but they
cannot forge a dominant cluster. BM adds `confirmation_dominance` to the
adaptive loop and makes the exploration trigger a strict superset of the old
one: explore if the round had zero detections **or** the confirmed cells are
spatially scattered (no dominant cluster). At the calibrated false-alarm rate
(p_fa=0.05) with the same Δ≈36 km wrong prior, this restores R=10 km
interception from 0.000 to 0.439 (88% of the no-false-alarm baseline, and above
the random null); p_fa=0.10 stays above the null. The clean baseline is
bit-identical with the fix on or off. Two boundaries are recorded honestly, not
papered over: the extreme dose p_fa=0.20 (4× calibrated) still defeats the
trigger, and false confirmations still add spurious recovery zones even after
the true plume is found.

Wave BN then measures that residual boundary precisely and, in doing so,
**falsifies the obvious fixes** rather than shipping one that quietly breaks the
clean path. After the BM fix, at the calibrated false-alarm rate every seed
still emits exactly one recovery zone that is barely on the truth (<50 truth
particles within 25 km; the no-false-alarm baseline emits none) — about one
misdirected cleanup crew in five. But those residual zones are multi-cell
clusters that get re-detected in later rounds (false alarms keep landing as
drones revisit or transit), and true zones degrade to the same single-count
signature once their particles are consumed on detection. So none of isolation
("drop lone confirmed cells"), recency ("drop zones not seen recently"), or
count ("drop zones with no multi-particle detections") can remove the false
zones without also deleting real ones — BN records this as a negative result
and pre-registers **source attribution / transport consistency** (use the located
plume to infer which source hypothesis is real, then discount zones only a
rejected source could explain) as the fix. Wave BO then pre-validates that
direction *before writing any code* and finds it does not hold: the 49 candidate
source plumes all overlap the confirmed mass at noise level, the best-overlap
hypothesis sits ~17 km from the true source instead of ~36 km, and its plume
actually covers the false zone while missing two real ones — so filtering by it
would keep the false zone and delete truth. The deeper lesson is that false
alarms corrupt the attribution evidence too (they make the wrong-source region
look detected). The residual false zone therefore stays an honestly-documented
open boundary rather than a forced fix; high-false-alarm + large-source-error
plans remain flagged for human review.

Wave BQ closes the *溯源* (source-attribution) half of the goal by going the
other direction BO rejected: instead of advecting candidate source plumes
forward and comparing, it advects the **located, confirmed plume backwards**.
After the loop finds the pollution, the confirmed posterior cells are integrated
back along the current field for the prediction window (same physics as the
forward prior — windage 2% + climate wind) and the endpoints are mass-weight-
matched to the registered source catalog (`backtrack.attribute_confirmed_plume`,
exposed in the twin via `attribute_source=True`, default off). Pre-validation:
true-plume cells backtrack to the true (offset) source at median ≈18 km, and a
realistic-field forward-then-backward round-trip recovers each source to <1 km.
Two honesty points are built in. First, the match radius is 25 km (the
backtracking uncertainty scale), not the legacy 50 km — 50 km would silently
absorb a source mislocated by 36 km. Second, when the catalog is wrong the
backtracked endpoints land *outside* it, so the system reports a large
"unattributed" fraction — "the current catalog cannot explain this pollution" —
rather than hard-assigning to the wrong river. BQ is deliberately **not** a
false-zone filter: with several real sources plus ≈30 km backtracking
uncertainty, genuine zones also sit far from any single source, so a
backtracked-source-consistency test would delete real pollution. It ships the
attribution capability; the residual false zone stays open.

Wave BR then lifts that capability out of the validation twin and into the
production run: `python -m flotsam_pipeline.run_pipeline … --attribute-source`
backtracks the confirmed plume with the *same physics the run used for its
prior* (windage 2% + this run's wind + Stokes) and writes
`source_attribution.json` (contract `flotsam.source-attribution/v1`) into the
archived run and the root latest layout, plus the `--json` summary — so an
operator gets the attribution as a concrete deliverable. It is opt-in (default
off) on purpose: the production forcing regime (ERA5 wind, Stokes, dynamic river
release) still differs from the twin's calibration regime, so it stays a flag
until that bridge is validated rather than silently becoming the default.

Wave BS asks whether the *observation record itself* can remove the residual
false zones now that transport-based filters (BO forward, BQ backtracking) are
ruled out — a false alarm is not real pollution, so its detection evidence is
the last angle. The answer is no, quantified precisely. False alarms land at the
false-alarm rate per sample along the flight path, so a false zone's
effort-normalized detection rate sits exactly at the false-alarm floor
(measured ≈ p_fa = 0.05). But so do 4–5 sparse *true* zones: a thin plume
periphery only marginally exceeds that floor, and its particles are consumed on
detection so it never yields a count≥2 event. An "all detections count=1 →
drop" rule removes all 3 false zones yet wrongly deletes 5–6 of 7–8 true zones;
a detection-rate threshold misdeletes 4–5. Only the 2–4 densest plume cores are
observationally distinct (rate 0.12–0.52 ≫ p_fa). The residual false zone
therefore stays an honest open boundary — flagged for human review rather than
force-filtered — with two genuinely different mechanisms pre-registered: a
per-zone evidence-quality annotation, and breaking the revisit
self-reinforcement loop.

Wave BT ships the first of those two — not as a filter, but as an honest
*annotation*. Every recovery zone now carries `evidence_ratio` = (its detection
events per unit survey effort) / p_false_alarm, written into `recovery_plan.json`
(`meta.zone_evidence`). Because false alarms land at p_fa per sample along the
flight path, a pure-false zone's effort-normalized detection rate sits right at
the false-alarm floor (ratio ≈1), while a dense plume core's rate far exceeds it
(ratio ≫1). Pre-validation (twin p_fa=0.05 + Δ36 km): dense true zones sit at
ratio 4.8–10.3, false and sparse-true zones at 0.76–1.29. So the annotation
cleanly flags the dense cores as reliable and the weak zones as uncertain — a
professional can deprioritize the weak ones instead of being silently
misdirected. It is a mitigation, not a solution: it surfaces the uncertainty for
human judgment and auto-deletes nothing (sparse true zones still sit at the
floor, so no threshold is safe). It is attached only when false alarms are
modeled (i.e. a false-alarm floor exists). The second pre-registered mechanism
— breaking the self-reinforcement loop — is taken up next.

Wave BU then goes after that second pre-registered mechanism — breaking the
self-reinforcement loop — and falsifies the available attack. The false zone
persists because it is re-confirmed every round (Bayesian log-odds accumulate),
so if the re-confirmation came from EIG-directed re-survey of already-confirmed
cells, making the EIG planner skip confirmed cells should starve it. The
intervention has **zero effect** (baseline and intervention both give 假区3/真区12),
because rounds 2–3 are *exploration* rounds — the EIG planner is never called,
so there is nothing to skip. Tracing the actual mechanism on seed 1: the false
zone is overflown in round 1 (2 of its cells surveyed, 5 detections), then in
rounds 2–3 it collects 2 + 12 more detections **with zero surveyed cells** —
the drones reinforce it by *transiting* it en route to exploration targets,
dropping false alarms along the flight path. Breaking this would mean rerouting
exploration flights around the false zone, which the system cannot do safely:
it cannot tell a false zone from a sparse true one (BS), and exploration is
what finds the plume. The loop-breaking direction is therefore closed as a
negative result, and the BT evidence annotation stands as the honest mitigation;
the residual false zone remains an open boundary.

Wave BW closes the loop on the filter approach itself. BU's transit finding
suggested one more candidate — down-weight detections that arrive in *transit*
(off the sortie's survey targets) rather than on a survey leg. Measured on the
pinned synthetic field, that signal does not separate the zones: false zones'
supporting detections are 0.64–0.84 transit, but true zones are 0.69–1.00 transit
(overlapping, and often higher, because exploration rounds detect true zones in
transit too). Down-weighting transit would hurt true zones as much as the false
one. That is the 8th falsified filter direction, and it closes the "filter the
residual false zone out" line comprehensively — under the current observation
contract a residual false zone is inseparable from a sparse true zone, so the
system honestly flags it (BT) instead of force-filtering it.

Wave BV is a reproducibility self-audit rather than a new capability. Regenerating
the validation report produced numbers that did not match the committed one, and
tracing it showed the code is fully deterministic — the drift was the *current
field*: the twin reads the `ecco` source, which silently prefers the gitignored
real-ECCO climatology when it exists locally over the synthetic sample field the
report and the test suite were built on. The fix pins the report twin to the
deterministic synthetic sample field (`_pin_validation_field`, honoring an
explicit `FLOTSAM_ECCO_NC`), and a guard test pins the offset twin's exact output
so any future change that moves those numbers forces a conscious report
regeneration instead of a silent desync. The audit also surfaced that on the
real-ECCO field two of the three Yangtze sources sit on land-masked cells with
weak currents, so offline-`ecco` advection was degenerate — production uses
`--currents hycom` and is unaffected. Wave BZ fixed the degenerate half: in the
production prior, a source that lands on a land-masked (NaN-current) cell is
relocated to the nearest wet cell and the move recorded in `prior.nc`'s
`meta.relocated_sources` (on real ECCO the two dry Yangtze sources move ~43 km
to water and the 24 h prior spreads 10→17 cells instead of collapsing to
point masses on land). The relocation is opt-in (`relocate_dry_sources`, on only
for the `run_pipeline` prior) — the controlled twins keep it off so their offset
ground-truth sources are never moved — and it is a no-op when sources are already
wet, so the synthetic field and HYCOM priors are bit-identical. The remaining
limitation is honest, not a bug: the ECCO climatology's regional currents are
weak (~0.06–0.08 m/s), so offline-`ecco` mobility still spreads slowly.

No drone yet? The loop also runs **human-in-the-loop** (RFC 0002 mode 3):
export the mission-plan JSON, fly it with any crew or external platform,
then replay the uploaded observations (`flotsam.observations/v1`) straight
into assimilation — same report and recovery outputs, no simulation. Crew
tooling: `python -m flotsam_pipeline.flight_briefing mission_plan.json`
renders a readable briefing (wind windows, per-sortie waypoint tables,
upload steps); `python -m flotsam_pipeline.observation_io --template`
generates a ready-to-fill upload file; `--check obs.json` validates it
before replay; `--merge a.json b.json` combines multi-crew batches into
one time-sorted upload. The Mission Console closes the whole loop in the browser:
the topbar "上传观测 UPLOAD OBS" modal validates and archives observations
(`POST /api/run/{key}/upload`, same rules as `--check`), its "回放观测
REPLAY OBS" button runs the offline replay as a background job
(`POST /api/run/{key}/replay` + `GET /api/replay-status` polling), and the
"新运行 NEW RUN" modal starts a full pipeline run
(`POST /api/pipeline-run` + `GET /api/job-status` polling) — each
auto-loads the new run on completion. The terminal commands remain available.
Late uploads replay **offline** against the archived prior that generated the
plan (`--prior runs/<run>/prior.nc`), skipping the prediction stage entirely.
The archived `mission_plan.json` next to the prior is auto-loaded as
non-detection evidence (surveyed-empty cells are pushed down, matching the
online loop); `--no-replay-plan` disables this when the crew did not fly the
exported plan. Since BX, the replay also extends the BT false-positive
mitigation to real crews: pass `--replay-false-alarm <p>` (the crew's sensor
false-alarm rate) and, when the archived plan is loaded, each recovery zone in
`recovery_plan.json` carries `meta.zone_evidence` (effort-normalized
`evidence_ratio` vs the false-alarm floor) so a professional can deprioritize
weak zones instead of being silently misdirected. Since BY the same rate also
drives the replay **assimilation** (it models false alarms at `<p>` instead of
the calibration default 0.05), so the uploaded observations are denoised and
the zones evidence-flagged at one consistent caliber; `<p>` must be below the
replay detection rate (0.75). Default `0` leaves the replay byte-identical.

```bash
pip install xarray netCDF4 matplotlib pandas scipy requests

# List the 9 pre-registered estuaries
python -m flotsam_pipeline.run_pipeline --list-regions

# Pre-flight check: validate a region + probe data sources (no pipeline run)
python -m flotsam_pipeline.run_pipeline --region pearl --check

# Dry-run: preview a run's config/grid/mode/outputs offline (no network, no writes)
python -m flotsam_pipeline.run_pipeline --region pearl --dry-run

# Run the full loop for any registered region (default: yangtze)
python -m flotsam_pipeline.run_pipeline --region pearl

# Tune the run: forecast hours, max survey rounds, fleet size
python -m flotsam_pipeline.run_pipeline --region mekong --duration 48 --rounds 3 --drones 4

# Agentic orchestration: machine-readable summary as the last stdout line
# (json.loads(stdout.splitlines()[-1]) → status/mode/run_key/artifacts/summary/recovery)
python -m flotsam_pipeline.run_pipeline --region pearl --json

# Batch all 9 estuaries with an aggregated machine-readable summary
python -m flotsam_pipeline.batch_regions --json

# Human-in-the-loop: replay uploaded observations instead of simulating
python -m flotsam_pipeline.run_pipeline --region yangtze --observations obs.json

# Crew tooling: flight briefing / upload template / validate / merge uploads
python -m flotsam_pipeline.flight_briefing pipeline_output/mission_plan.json
python -m flotsam_pipeline.observation_io --template --out obs.json
python -m flotsam_pipeline.observation_io --check obs.json
python -m flotsam_pipeline.observation_io --merge crew_a.json crew_b.json --out obs.json

# Offline replay: assimilate a late upload against the archived prior
# (skips prediction — no current/wind re-fetch)
python -m flotsam_pipeline.run_pipeline --region yangtze \
    --prior pipeline_output/runs/<run>/prior.nc --observations obs.json
```

All data sources are free and zero-registration (HYCOM, Open-Meteo
archive/forecast/marine); each degrades gracefully offline. Adding your own
estuary = one `RegionSpec` entry in `flotsam_pipeline/regions.py`.
Architecture: `docs/agentic_pipeline_architecture.md`.
Wire contracts (all versioned JSON, single reference): `docs/contracts.md`.

### Option D: Mission Console (blueprint-style distribution-field viewer)

An interactive web console for the pipeline's output — the regional pollution
distribution field rendered as SpaceX tech-blueprint line art (thin contour
lines, no raster heatmaps), with drone-swarm mission playback:

```bash
# 1. Run the pipeline for a region (produces pipeline_output/ + an archived run)
python -m flotsam_pipeline.run_pipeline --region yangtze

# 2. Launch the console
python -m web_console.app        # → http://localhost:8300
```

Features: density/confidence contour line-art (canvas marching squares),
mission timeline playback with per-drone tracks and observation reveal, layer
toggles, hotspot/sortie/wind-window telemetry, passive recovery zones +
intercept points, adaptive-loop decision-trace panel (stop reason + per-round
stats), forecast evolution (t+6h…t+48h probability-field frames,
toggle + slider + smooth auto-playback with contour cross-dissolve and
0.5×/1×/2× speed tiers), multi-run
comparison (same-region Δ(B−A)
diff contours + numeric change stats), one-click blueprint-styled report PDF
export (`/api/run/{key}/report.pdf` — up to 4 pages: summary / distribution
field / forecast evolution / passive recovery, Chinese rendering via a bundled OFL
Noto Sans SC subset — portable across platforms), **backtrack / source-attribution
panel** (click observation points on the map → reverse-integrate through the
archived current field → per-source attribution bars + dominant source),
**ensemble-spread layer** (runs archive `ensemble.nc` by default — a small
4-member perturbed-physics ensemble, `--ensemble 0` to disable; the console
shows a toggleable spread-contour layer), run history
(`pipeline_output/runs/<region>_<ts>/`).
REST API: `/api/runs`, `/api/run/{key}/{manifest,plan,field,recovery,decision-trace,evolution,report,report.pdf,briefing,upload-template,upload,replay,ensemble,backtrack,citizen-upload}`,
`/api/pipeline-run`, `/api/job-status`, `/api/replay-status`, `/api/compare`,
`/api/regions`.

### Validating the prediction against real drifters

The prediction stack is validated against real NOAA/AOML Global Drifter
Program trajectories, using time-coincident HYCOM GLBy0.08 historical
currents:

```bash
# Single-region quick check (Kuroshio, Jun 2024 by default) — needs network
python -m flotsam_pipeline.external_validation --source erddap

# Full campaign: 6 regions, 75 drifters, currents-only vs +windage
python -m flotsam_pipeline.validation_campaign

# Offline synthetic-twin (no network)
python -m flotsam_pipeline.external_validation --source synthetic
```

**Honest campaign result** (75 drifters, 24 h forecasts): robust median
skill **+0.23**, 59% of drifters beat the no-motion baseline, median
absolute separation ~22 km. Skill is high in strong coherent jets
(Kuroshio median +0.56) and in the coastal US East Shelf (mean +0.28,
73% beat baseline — the closest real proxy for the product's coastal
target scenario); poor in weak/eddy-dominated regions (California Current
−0.27). The arithmetic-mean skill is negative, but that is an artifact of
near-stationary drifters (actual drift → 0 drives skill → −∞). Note GDP
drifters carry a 15 m drogue and are an imperfect proxy for
surface-floating plastic.

**Lead-time finding** (`--leadtime-study`): skill decays toward zero by
72 h in the two largest samples (Gulf Stream n=29: +0.28 → −0.08; US East
Shelf n=11: +0.31 → −0.02 across 24 → 72 h). The reliable planning window
is **24-48 h**, not the 72 h used by the demo.

**Windage sensitivity sweep** (`--windage-sweep`): the same 75 drifters
re-scored at six windage levels (0 / 0.5 / 1 / 2 / 3 / 5 % of wind speed)
with ERA5 10 m winds. Pooled median skill is nearly flat from 0 to 0.5 %
(+0.224 vs +0.225), then falls monotonically: +0.178 at 1 %, +0.003 at
2 %, −0.423 at 5 %. The skill-optimal windage is **0–0.5 %** in 5 of 6
regions (only the North Atlantic drift prefers 1 %; the California Current
is negative at every level). This confirms the drogue effect: GDP drifters
with a 15 m drogue behave almost like pure-current tracers, so adding wind
drag hurts. Honest boundary: this optimal value is a *drifter-fit* number,
not the true windage of surface plastic (expected 0.5–5 % by shape and
freeboard) — it quantifies the drifter→plastic systematic bias that a
dedicated plastic drift experiment must close.

![Windage sensitivity sweep — median skill vs windage for 6 regions × 75 GDP drifters](pipeline_output/windage_sweep_figure.png)

**Beaching vs real beach litter (honest negative result)**: the
probabilistic beaching model was scored against real OSPAR beach-litter
monitoring data (Southern North Sea 2024, 12 beaches, plastic items per
100 m) using HYCOM 1/12° historical currents: 1200 particles released
uniformly offshore, advected 14 days, beached particles assigned to the
nearest monitored beach, ranked against observations with Spearman's ρ.
Result: **ρ = −0.11, p = 0.73 (n = 12, not significant)** — robust across
three release seeds (ρ = −0.11 / −0.01 / −0.23) and release-area variants.
Interpretation: beach litter in this region is dominated by **local,
riverine and short-range coastal sources**, not open-ocean drift, so a
uniform offshore proxy source cannot reproduce its spatial pattern. This
is a source-assumption mismatch, not a model bug — closing it requires
per-segment / per-river source-resolved releases (future work). Full
diagnostics: `pipeline_output/beaching_validation_report.md`.

**Onshore-transport sweep (AL3, third candidate explanation closed —
honest negative)**: Wave AB's negative result could in principle stem from
the model lacking wave-driven onshore transport. A constant-speed coastal
-band parameterization (`onshore_speed_ms`/`onshore_band_km`) was added and
swept over a speed×band grid against the same OSPAR observations (fixed
seed, paired comparison; baseline cells reproduce AB bit-for-bit). Onshore
transport raises the beached fraction from 8% to 27%, but Spearman ρ never
reaches significance at any setting (best +0.175, p=0.59 — hypothesis-
generating only under a pre-registered multiple-comparisons caveat).
Conclusion: onshore transport alone does not explain the ranking; together
with AB (uniform offshore source) and AC probes (river-resolved sources),
this strengthens the source-term dominance conclusion. Report:
`pipeline_output/onshore_sweep_report.md`.

![Beaching prediction vs real OSPAR beach litter — model counts vs observed items/100m](pipeline_output/beaching_validation_figure.png)

## Repository structure

```
├── ADVECTOR/              # Upstream model core (OpenCL kernels, drivers, I/O)
│   ├── kernels/           #   2D/3D OpenCL kernels
│   ├── model_core/        #   physics: advection, buoyancy, diffusion, windage…
│   ├── examples/          #   ECCO examples + sample data downloader
│   └── io_tools/          #   NetCDF readers/writers
├── INTEGRATOR/            # Upstream tool: derive vertical velocity W from U/V
├── web_demo/              # ★ Minimal standalone demo (imports the package)
│   ├── run_pipeline.py    #   ECCO → aligned 2D current field → trajectory
│   └── web/               #   FastAPI backend + Leaflet frontend
├── web_console/           # ★ Mission Console (blueprint-style distribution viewer)
│   ├── app.py             #   FastAPI REST over pipeline_output
│   └── static/            #   Leaflet + canvas contour line-art frontend
├── flotsam_pipeline/      # ★ Agentic pipeline + the ONLY drift kernel & wind impls
│   │                      #   (numpy_advector / wind_era5 / wind_climate)
│   │                      #   (predict → plan → survey → report)
│   │                      #   + Bayesian assimilation / EIG planner / ensemble /
│   │                      #   beaching / seasonal / fate stats / nesting /
│   │                      #   particle classes / per-class fate / satellite & citizen adapters /
│   │                      #   backtrack / recovery siting / sample_data
├── documentation/         # Upstream NetCDF format specifications
├── docs/                  # Project strategy & research notes
└── tests/                 # pytest suite (kernel unit tests + integration)
```

## Data

Forcing data (ocean currents, wind) is **not distributed in this repository**
— it's too large. Two ways to get it:

1. **ECCO sample data** — run `ADVECTOR_download_sample_data` (free NASA
   Earthdata account required).
2. **Your own fields** — any NetCDF matching the
   [forcing data specifications](documentation/forcing_data_specifications.md).

The web demo uses ECCO 2015 surface currents (EVEL/NVEL), aligned and
time-interpolated by `web_demo/run_pipeline.py`.

## Testing

```bash
# Flotsam agentic pipeline + console (NumPy kernel, no GPU, no network)
python -m pytest tests/ -q --ignore=tests/src     # portable suite; OpenCL tests live under tests/src

# Upstream ADVECT kernel tests
pip install -e ".[test]"
pytest -m "not opencl"     # NumPy + pure-Python tests (no GPU needed)
pytest                     # full suite (requires a working OpenCL runtime)
```

The pipeline suite validates every physics/statistics module against analytic
solutions (EIG curve shape, FTLE strain/rotation, beaching mass conservation,
nesting boundary consistency, seasonal monsoon reversal, ensemble round-trip),
plus end-to-end console endpoint tests.

## Validation and route

Seas, datasets, and skill numbers already on record:
[docs/VALIDATION.md](docs/VALIDATION.md).

What this software repository will do next, and what it will not take
(flight control, onboard vision, recovery hardware):
[docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md).

[ROADMAP.md](ROADMAP.md) is the historical checklist. Where it disagrees
with `TECHNICAL_ROUTE.md`, the route document wins.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues include ERA5 wind
integration, Stokes drift, documentation translation, and trajectory
animation improvements.

### Cross-validating the kernel against an independent implementation

Before trusting any model, check that its *implementation* is right. Flotsam
cross-validates its NumPy kernel against **[Parcels](https://github.com/Parcels-code/Parcels)**
(Utrecht University, MIT) — a completely independent particle-tracking
codebase — on identical flow fields with identical perturbed release points:

**Measured agreement (12 h drift, 50 particles, Parcels RK4 as reference):**

| Synthetic field | dt | median separation | max separation |
|---|---|---|---|
| linear shear | 1800 s | 0.092 km | 0.092 km |
| linear shear | 600 s | 0.025 km | 0.025 km |
| nonlinear sinusoidal | 1800 s | 0.120 km | 0.120 km |
| nonlinear sinusoidal | 600 s | **0.040 km** | 0.040 km |

At the operational time step the two independent implementations agree to
**~25–40 metres over a 12-hour drift**, and separation shrinks quadratically
as dt is refined — exactly what Taylor-2 theory predicts. Full report:
[`pipeline_output/oracle_crossval_report.md`](pipeline_output/oracle_crossval_report.md).

Reproduce it yourself:

```bash
pip install parcels    # optional [verify] extra; falls back to offline dt-convergence mode
python -m flotsam_pipeline.oracle_crossval --out pipeline_output/oracle_crossval_report.md
```

Honest boundary: this measures *implementation consistency* (scheme +
interpolation), not physics skill — physical accuracy is scored separately
against 75 real NOAA drifter trajectories above.

## Attribution & technical lineage

Flotsam borrows ideas from several open-source projects with different
licenses. This table records exactly what was borrowed and how, so that
license boundaries stay auditable:

| Project | License | What Flotsam takes | How |
|---|---|---|---|
| [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR) | MIT | 2D/3D OpenCL kernels, data formats, examples | vendored upstream (`ADVECTOR/`) |
| [Parcels](https://github.com/Parcels-code/Parcels) | MIT | independent cross-validation oracle | separate dependency; `oracle_crossval.py` builds a Parcels `FieldSet` from the same grid arrays and compares endpoints (no Parcels code copied into this repo) |
| [plasticparcels](https://github.com/Parcels-code/plasticparcels) | MIT | wind-slippage kernel (`WindageDrift` Leeway form) **ported** as opt-in `wind_slip_form="leeway"` in the NumPy kernel; Stokes/biofouling remain reference reading | direct port with attribution (MIT); vertical-only processes are out of scope for a 2D surface kernel |
| [OpenDrift](https://github.com/OpenDrift/OpenDrift) | **GPL-2.0** | two ideas only: tabularised Stokes drift from wind; Leeway object-class taxonomy | **no code reused** — reimplemented from the published method as closed-form PM approximation ([`stokes_fallback.py`](flotsam_pipeline/stokes_fallback.py)) and literature-value class priors ([`particle_classes.py`](flotsam_pipeline/particle_classes.py)) |
| PyGNOME | CC0 | spill-forecasting architecture reference | ideas only |
| Delft3D / SCHISM / FVCOM | AGPL/mixed | estuary-scale hydrodynamics | external engines only — exchange NetCDF files across a process boundary, never linked or vendored |

Windage priors in `particle_classes.py` cite public literature values:
Allen & Plourde 1999 (USCG leeway database); Breivik et al. 2011 (leeway
method); Novelli et al. 2017 (measured windage of floating plastic items).
The Stokes-from-wind fallback ratio (~1.4%) sits inside the band reported by
Rascle & Ardhuin (2013). All borrowed constants are declared with ranges and
provenance in code, and remain engineering priors. GDP drifters are not
plastic; see [docs/VALIDATION.md](docs/VALIDATION.md) and
[docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md).

## Lineage & credits

Flotsam stands on the shoulders of
[ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
by Doug Klink / The Ocean Cleanup Algorithms. The upstream model, its OpenCL
kernels, and its documentation are © 2021 Boyan Slat, MIT licensed.
Flotsam's additions (NumPy kernel, web demo, pipeline, docs) are released
under the same MIT license.

If you use this software in academic work, see [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
