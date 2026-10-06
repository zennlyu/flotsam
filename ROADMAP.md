# Flotsam Roadmap

> **2026-10-06.** This file is the historical checklist. The open-source
> scope and the forward route are [docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md).
> Seas and datasets already scored are [docs/VALIDATION.md](docs/VALIDATION.md).
> Flight control, onboard vision, and recovery-hardware control are not in
> this repository. Where a checkbox below mentions a hardware adapter, that
> module was removed from the open-source tree.

Where this project is going. Checklist status as of 2026-09, except the
scope note above.

**North star**: an agentic full-process system — ocean currents, wind, and
river discharge predict where plastic goes; a drone swarm is automatically
tasked to cruise and confirm; the result is a referenceable, reportable
pollution distribution field for the whole region. Design:
`docs/agentic_pipeline_architecture.md`. Wire contracts (all versioned
JSON, single reference): `docs/contracts.md`.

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
- [x] **Stokes drift** — wave-induced surface transport via Open-Meteo Marine
      API (zero-registration); CMEMS GLORYS12 VSDX/VSDY remains an optional
      higher-fidelity upgrade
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
- [x] **Stokes drift** (`stokes_drift.py`): wave-induced surface transport
      from Open-Meteo Marine API (wave height/period/direction → deep-water
      Stokes velocity), wired into the advection kernel as a direct velocity
      term alongside windage
- [x] **River dynamic input** (`river_forcing.py`): precipitation → linear-
      reservoir runoff → batched particle release (per-particle `release_date`)
      + time-varying source strength. River plastic input now responds to
      rainfall instead of being constant
- [x] **Prediction benchmark** (`benchmark.py`): 6 analytic-solution standard
      cases (uniform flow, circular flow, pure diffusion, windage, Stokes,
      batched release) with a PASS/FAIL scorecard — community-verifiable
      (`python -m flotsam_pipeline.benchmark`)
- [x] **External validation framework** (`external_validation.py`): validates
      the full prediction stack against drifter trajectories using
      separation distance + skill score (1 − separation/actual-drift).
      Pluggable sources: NOAA/AOML GDP real drifters via ERDDAP and a
      synthetic twin experiment (offline, reproducible) that bounds the
      predictable skill. (`python -m flotsam_pipeline.external_validation`)
- [x] **First real-world validation**: 4 Kuroshio GDP drifters vs 24 h
      forecasts on time-coincident HYCOM GLBy0.08 historical currents —
      mean separation 14.5 km, mean skill 0.552, 100% beat the no-motion
      baseline. (ERDDAP fetch fixed: URL-encoded operators, no-paren
      constraints, seconds-since-1970 time; historical currents via new
      `fetch_hycom_historical`.)
- [x] **Multi-region validation campaign** (`validation_campaign.py`):
      6 regions, 75 drifters, currents-only vs +windage. Honest
      result: robust median skill +0.23 (59% beat no-motion baseline),
      high skill in strong jets (Kuroshio +0.56) and the coastal US East
      Shelf (mean +0.28, 73% beat baseline — closest real proxy for the
      coastal target scenario), poor in weak/eddy regions (California
      −0.27); mean skill negative is an artifact of near-stationary
      drifters. Windage hurts drifter skill (15 m drogue follows
      subsurface flow — imperfect proxy for surface plastic).
- [x] **Lead-time sensitivity** (`--leadtime-study`): skill decays toward
      zero by 72 h in the two largest samples (Gulf Stream n=29: +0.28 →
      −0.08; US East Shelf n=11: +0.31 → −0.02 across 24 → 72 h). Reliable
      planning window is 24-48 h, not the demo's 72 h.
- [x] **Drogue-state windage multi-window campaign** (`drogue_campaign.py`):
      the AL1 natural experiment (drogued vs undrogued GDP segments) scaled
      from one window (n=5/n=12, "not citable") to 7 pre-registered windows
      (3 Kuroshio + Gulf Stream + Agulhas + North Atlantic + US East Shelf)
      with pooled cross-window discrimination, per-segment Δskill
      self-controls, a same-drifter paired diagnostic, and a pre-registered
      citability criterion (both groups pooled n ≥ 20 → citable, including
      sufficiently-powered null results). Wave AR adds a detectable-effect-size
      analysis (`min_detectable_shift`, bootstrap-MW-U): the n=24/54 null
      (p=0.824, observed Δ=+0.118) has minimum detectable Δskill=0.533 at 80%
      power, so it rules out only |Δ|≥0.533 — "sufficiently powered" is now an
      effect-size claim, not just an n≥20 count. Wave AS expands the sample
      (7→13 windows, +Kuroshio 2024-08/09, Gulf Stream 2024-07/08/09, N.
      Atlantic 2024-08) to n=50/150: MDE tightens 0.533→0.370, observed Δ grows
      to +0.323 (p=0.146, still a citable null but now just below the detection
      threshold); paired diagnostic → 2 drifters. A probe found drogue-loss
      transitions rare in 14-day windows (1/171 tracks), so pooled expansion —
      not pairing — is the sample lever.
      `python -m flotsam_pipeline.drogue_campaign`
- [x] **OpenDrift independent-process cross-validation**
      (`opendrift_crossval.py`): the fourth ecosystem integration
      (ecosystem_evaluation P2 item 8). OpenDrift (GPL-2.0) runs as a
      **separate subprocess** (isolated venv, never imported in-process)
      over a CF-NetCDF/JSON file bridge; same field + same jittered release
      points → endpoint separation measures implementation consistency.
      Real result: sub-meter median separation (0.0003–0.0005 km) on the
      standard self-check fields. Interpreter absent → honest
      `available: False`, no fabricated comparison.
      `python -m flotsam_pipeline.opendrift_crossval`
- [x] **OpenDrift masked-field cross-validation** (Wave AO): closes AN's
      honest boundary — coastal field with land NaN; numpy freezes at the
      coast vs OpenDrift (NaN→0 fill) crawls to the coast edge; paired
      endpoint stats. Real result: median separation 2.21 km ≈ half a grid
      cell, the expected O(1 cell) coastal-semantics difference, symmetric
      with the Parcels masked oracle (AI1).
- [x] **Mission Console** (`web_console/`): blueprint-style (SpaceX
      tech-blueprint line-art) web viewer for the pipeline output —
      interactive regional pollution distribution field. FastAPI REST over
      `pipeline_output` + Leaflet/canvas marching-squares contour rendering
      (density + confidence line-art, no raster heatmap), drone-swarm mission
      playback timeline, layer toggles, hotspot/sortie/wind telemetry.
      `report.py` emits `run_manifest.json` (schema
      `flotsam.run-manifest/v1`); each run archived to
      `pipeline_output/runs/<region>_<ts>/` for replay.
      Launch: `python -m web_console.app` → http://localhost:8300.
      All 9 registered estuaries populated via `batch_regions.py`.
- [x] **Passive recovery planning** (`recovery.py`) — the north-star's fourth
      stage (predict → survey → locate → **recover**): confirmed distribution
      field (confidence ≥ 0.7) → density-weighted recovery zones → passive
      intercept points by forward-advecting each zone centroid along the same
      current field (interceptor philosophy: the current delivers plastic to a
      fixed boom). JSON contract `flotsam.recovery-plan/v1`, rendered in the
      Mission Console (zone circles + intercept diamonds + drift vectors).
      Planning advice only — no real recovery hardware yet.
- [x] **Multi-run comparison** (`/api/compare`): compare two runs of the same
      region — Δ(B−A) density diff rendered as contour line-art (cyan solid =
      increase, amber dashed = decrease) + honest numeric change stats
      (Pearson correlation, redistributed-mass fraction Σ|Δρ|/2, top-1 hotspot
      shift in km). Cross-region comparison rejected (no spatial meaning).
      Note: the pipeline is deterministic (fixed seeds + cached currents), so
      identical inputs reproduce identical fields — meaningful diffs require
      different inputs (later near-real-time currents, different parameters).
- [x] **Forecast evolution** (`evolution.py` → `evolution.nc` → console): the
      probability field as a time series instead of a single end-of-window
      frame. One advection pass saves snapshots every 6h (t+6h…t+48h), each
      binned + normalized on the same grid as `build_probability_field` (last
      frame ≡ the single-frame field, verified by test). Archived per run,
      served at `/api/run/{key}/evolution`, and rendered in the Mission
      Console's FORECAST EVOLUTION section: a toggle swaps the density contour
      layer from the posterior field to the selected forecast frame, and a
      slider steps through frames. A play button auto-plays the frames in a
      loop (900 ms/frame at 1×; speed tiers 0.5×/1×/2× apply live). Playback
      is rAF-driven with a contour cross-dissolve between frames: the
      outgoing frame's contours fade out while the incoming frame's fade in
      (masking topological pops where contours are born/die), with per-frame
      contour caches so ticks only update alpha; the readout shows the
      interpolated forecast time. Stopping snaps to the nearest integer
      frame and restores single-layer exact rendering; dragging the slider
      or disabling the layer pauses.
      Honest framing: snapshots are *predictions*
      (Lagrangian particle positions given the current field), not
      observations; old archived runs without `evolution.nc` get a 404 and
      the toggle disables itself.
- [x] **Report PDF export** (`report_pdf.py` → `/api/run/{key}/report.pdf`):
      the "reportable" deliverable as an offline, shareable document —
      blueprint-styled (deep navy, thin cyan contours, mono type) A4
      landscape, up to 4 pages: mission summary (stats/hotspots/sorties/
      recovery/wind windows), posterior distribution field map (density +
      confidence contours, sources/hotspots/recovery markers), forecast
      evolution frame grid, and a dedicated passive-recovery page (zone map
      with centroid→intercept drift arrows over a dimmed density backdrop,
      zone manifest table, confirmed-mass figure; rendered only when the run
      has recovery zones). Pages are conditionally composed with dynamic
      "NN / LABEL" numbering. Rendered on demand with matplotlib `PdfPages`
      (no new runtime deps), cached per run; console topbar link. CJK region
      names render via a bundled OFL Noto Sans SC subset
      (`flotsam_pipeline/fonts/`, 161 KB, covers the full report vocabulary)
      with system-font fallback — portable to machines without CJK fonts.
      Vocab maintenance is scripted: `python -m flotsam_pipeline.font_subset
      --check` (coverage invariant) / `--rebuild` (regenerate subset +
      vocab.txt after adding Chinese copy).
- [x] **Human-in-the-loop observation upload** (RFC 0002 mode 3): the
      no-drone path to a real operations loop. `observation_io.py` defines the
      machine-readable upload contract (`flotsam.observations/v1`, mirroring
      `plan_io.py`: versioned schema, dual unix + ISO-8601 timestamps,
      per-record validation with indexed errors, chronological output).
      `ReplayExecutor` (in `drone_simulator.py`) implements `SurveyExecutor`
      and replays an uploaded batch into `run_adaptive_loop` — one-shot, so
      the same evidence is never double-counted across rounds.
      `run_pipeline.py --observations <file.json>` switches the loop to replay
      mode (skips the synthetic ground-truth simulation, single round). The
      `SurveyExecutor` protocol is refined to declare `execute_plan` (the
      method `run_adaptive_loop` actually calls) and is `@runtime_checkable`.
      Crew-side tooling: `python -m flotsam_pipeline.observation_io
      --template` (ready-to-fill upload file with inline field guide) /
      `--check <file.json>` (standalone validation, exit 0/1) /
      `--merge a.json b.json [--out merged.json] [--dedupe]` (multi-crew
      batches → one time-sorted upload; full per-file validation, opt-in
      exact-duplicate removal, provenance in `meta.merged_from`).
      Flow: export `mission_plan.json` → human/external crew flies it →
      upload observations → replay → assimilation/report/recovery update.
      **Offline replay**: every run archives its prior probability field
      (`prior.nc`); `run_pipeline --prior runs/<run>/prior.nc --observations
      obs.json` assimilates a late upload against the exact prior that
      generated the plan, skipping the prediction stage (no current/wind
      re-fetch). Recovery intercepts fall back to zone centroids (no current
      field); no wind windows / evolution for such runs.
- [x] **Atomic run promotion** (`run_pipeline.py` reliability): artifacts are
      staged in `pipeline_output/.staging/<region>_<pid>/` and promoted to the
      root "latest" layout only after the full run succeeds (archive → promote
      → cleanup). Interrupted runs no longer leave a half-written,
      region-inconsistent root that the console serves; stale staging dirs are
      reclaimed on the next run.
- [x] **Pipeline dry-run** (`run_pipeline --dry-run`, CLI usability): offline
      preview of what a run will do — no current/wind fetch (no network), no
      files written. Prints region/sources, resolved mode (simulation / online
      replay / offline replay), prediction grid dimensions (same `arange`
      formula as `build_probability_field`), forcing choices, evolution frame
      count, fleet config, expected artifacts. `--observations`/`--prior`
      inputs are validated locally (exit 2 on missing/unparseable).
      Complements `--check` (live data-source probe) as the zero-side-effect
      preview.
- [x] **Machine-readable run summary** (`run_pipeline --json`, agentic
      orchestration): on success the pipeline prints a one-line JSON summary
      as the last stdout line, so an orchestrating agent can
      `json.loads(stdout.splitlines()[-1])` instead of parsing Chinese
      progress text. Payload: status/mode (`simulation` | `replay` |
      `offline-replay`)/region/run_key/duration, artifact paths (all real,
      relative to repo root), key numbers (rounds/sorties/observations/
      detected/distance/estimated total/coverage — cross-consistent with
      `run_manifest.json`), and recovery zone count + confirmed mass
      fraction. Failure prints nothing (non-zero exit is the signal);
      `--dry-run --json` prints no summary. Human-readable output unchanged.
      `batch_regions --json` extends the same contract to multi-region
      batches: each child runs with `--json` and its summary is aggregated
      into one last-line batch payload (`status: ok|partial`, per-region
      `run_key`/summary/recovery or `error`).
- [x] **Adaptive-loop decision trace** (`decision_trace.py`,
      `flotsam.decision-trace/v1`): the multi-round loop's decision process
      is archived with each run — per-round stats plus why the loop stopped
      (`converged` | `plateau` | `max_rounds`), previously stdout-only.
      `decision_trace.json` ships through staging → archived run → root
      latest; console `GET /api/run/{key}/decision-trace` (404 for old
      runs) + a sidebar DECISION TRACE panel (stop reason + per-round
      stats) and a foot link to the raw contract; `run-summary`
      cross-references it (`summary.termination` +
      `artifacts.decision_trace`). Honest boundary: records the
      simulation/replay loop's decisions, not a real flight log.
- [x] **Flight briefing** (`flotsam_pipeline/flight_briefing.py`): the mode-3
      crew's readable counterpart to `mission_plan.json` — restrained Markdown
      with wind windows, per-sortie waypoint tables (lat/lon/ETA,
      takeoff/return-base tags), and the post-flight upload steps. The
      planner's no-wind sentinel renders as "无风约束"; runs with an archived
      `prior.nc` get a pre-filled `--prior` offline-replay command. CLI
      `python -m flotsam_pipeline.flight_briefing <mission_plan.json>` +
      console `GET /api/run/{key}/briefing` (topbar "飞行简报 FLIGHT
      BRIEFING", `--prior` auto-wired).
- [x] **Web observation upload** (console, mode 3): browser path for the
      `flotsam.observations/v1` contract — topbar "上传观测 UPLOAD OBS" opens a
      blueprint modal accepting CSV lines or pasted contract JSON;
      `POST /api/run/{key}/upload` validates with the same rules as
      `observation_io --check`, archives to `runs/<key>/uploaded_obs.json`,
      and returns the exact replay command (`--prior` auto-wired). No
      auto-replay — replay is an explicit second step (the "回放观测" button
      below, or the terminal command).
- [x] **Browser replay** (console, mode 3): the loop closes in the browser —
      the modal's "回放观测 REPLAY OBS" button triggers an offline replay
      (`POST /api/run/{key}/replay` spawns `run_pipeline --prior … --observations …`
      as a detached subprocess; `GET /api/replay-status` polls running/done/
      failed/idle and reports the new run key). Single-task lock serializes
      replays (they rewrite the root layout); job state in-memory. On
      completion the console auto-loads the new run. Offline replay is
      network-free + seconds-fast, so it is safe from the console.
- [x] **Console-triggered pipeline runs** (console): the whole agentic loop
      (predict → survey → assimilate → report → recovery) starts from the
      browser. Topbar "新运行 NEW RUN" modal (region dropdown from the
      registry, duration/drones/rounds) → `POST /api/pipeline-run` spawns
      `run_pipeline` detached; `GET /api/job-status` polls (unified for
      replay + pipeline jobs, `kind` field; `/api/replay-status` kept as a
      compat alias). Shared single job slot serializes both (both rewrite the
      root layout). Region validated against the registry, numeric params
      bounded (422 on violations). On completion the console auto-loads the
      new run. Cold starts fetch HYCOM/ERA5 (network); cache hits are
      seconds-fast (noted in the modal).
- [x] End-to-end Yangtze Estuary scenario: 3 river sources, 2-drone swarm,
      3-round adaptive convergence on real HYCOM currents + real ERA5 wind
      + Stokes drift + precipitation-driven river input
- [x] **False-alarm hardening + production Bayesian wiring** (Wave AW): the
      agentic loop now defaults to Bayesian log-odds assimilation (W5) +
      EIG next-best-view targeting (W6) — previously it ran on the
      multiplicative heuristic with no false-alarm modeling, so a single
      misidentified detection (crew upload / future satellite feed) flowed
      straight into a recovery zone. False alarms are now falsifiable
      (owning-sortie attribution replaces the 3σ evidence shield; detection
      evidence capped), `DroneSpec.p_false_alarm` / `--sim-false-alarm P`
      injects realistic false detections for closed-loop robustness, and
      `--assimilator/--targeter` keep the heuristic for A/B. 15 new tests.
- [x] **Real-ocean false-alarm robustness** (Wave AX): closes AW's
      remaining "validated only on offline synthetic fields" boundary.
      Injects 15% false alarms into a REAL-data closed loop (HYCOM 1/12°
      + ERA5, Yangtze Estuary) — the bayes+eig fix keeps false-alarm
      share of confirmed mass at 0.13% with zero recovery zones on
      no-truth cells, while the old heuristic (same prior, same
      observation stream) confirms ~31× more false-alarm mass and
      clusters a recovery zone onto a false alarm. Also makes run
      artifacts self-attest their loop config (`loop_config` in manifest
      + decision trace) after the interrupted campaign had to
      fingerprint the injected rate. `pipeline_output/false_alarm_real.md`,
      `scripts/score_false_alarm_real.py`, 6 new tests.
- [x] CMEMS GLORYS12 currents (1/12°) as an alternative high-res source
      (requires a Copernicus account) — loaders shipped in `cmems_currents.py`
      (AJ2), dataset ID migrated + real-credential validated (AU1), wired into
      the production CLI as `--currents glorys` with ECCO fallback (CB3)

## Phase 4 — Community & operations (next)

- [x] First public **benchmark**: standardized drift-prediction test cases
      with reference solutions (community-verifiable) —
      `python -m flotsam_pipeline.benchmark` (6/6 analytic cases) +
      `python -m flotsam_pipeline.external_validation` (drifter-based skill)
- [x] **Multi-region generalization** (`flotsam_pipeline/regions.py`):
      estuary source registry — 9 global estuaries pre-registered;
      `python -m flotsam_pipeline.run_pipeline --region <key>` runs the
      full agentic loop for any registered region; adding a region =
      one registry entry
- [ ] Community hackathon / issue sprint: "generate a drift probability map
      for your own city's estuary"
- [ ] Pilot collaboration with a university lab or NGO
- [x] **Hardware adapter removed from this open-source tree** (2026-10-06).
      Flight control and onboard vision are outside this repository. In-repo
      survey is `DroneSimulator`. External observations use
      `flotsam.observations/v1`.
- [ ] Hardware-in-the-loop — out of scope for this repository. Do not add a
      flight controller or an onboard vision model here.
- [x] **Recovery contract stack** (`recovery.py`, north-star stage 4): made
      the recovery stage symmetric with the survey stage's contract stack —
      `recovery_plan.json` is now a **two-way** versioned contract
      (`recovery_from_dict`/`recovery_from_json` with per-zone validation,
      schema `flotsam.recovery-plan/v1`), and the execution result is a
      typed two-way contract too: `RecoveryExecutor.execute(plan)` returns
      `RecoveryAccounting` (schema `flotsam.recovery-accounting/v1`,
      per-zone deployment/mass/note with strict validation, serializable via
      `accounting_to_json`/`accounting_from_json`). Honest boundary: the
      protocol is reserved only — no implementation ships (not even
      simulated), so no recovery capability is fabricated.
- [ ] Hardware-in-the-loop: a real Recovery Executor adapter consuming
      `recovery_plan.json` (interceptor/boom deployment) and reporting back
      via `flotsam.recovery-accounting/v1` — implement the reserved
      `RecoveryExecutor` protocol
- [x] **SCHISM/FVCOM unstructured-grid ingestion** (`unstructured_io.py`):
      the locally-completable half of the coastal high-res item — thin
      parsers for the documented SCHISM (`hvel`/node coords) and FVCOM
      (`lonc/latc` element centers) layouts → `UnstructuredVelocity` →
      barycentric (scipy Delaunay) interpolation onto a regular lon-lat
      grid → `CurrentField2D`, feeding `build_nested_field` (W15) as the
      reserved local high-res fine field. Linear fields reproduced to
      <1e-9; outside the convex hull → NaN (nesting falls back to coarse).
      `python -c "from flotsam_pipeline.unstructured_io import load_unstructured_nc"`
- [x] Coastal high-resolution hydrodynamics — real **FVCOM** output
      end-to-end validation (Wave AQ): NOAA CO-OPS NGOFS2 (northern Gulf
      of Mexico) surface currents over THREDDS/OpenDAP → `fvcom_coops.py`
      bbox subset → AP adapter → `CurrentField2D` → `advect_2d`. Live:
      83% grid coverage, mean surface speed 0.18 m/s, 6 h drift 4.3 km,
      exit codes all 0. Also fixed a real-data robustness bug (netCDF4
      masked arrays → NaN before Delaunay).
- [ ] Coastal high-resolution hydrodynamics — real **SCHISM** output
      end-to-end validation (no public SCHISM output file located yet;
      the ingestion adapter parses the documented SCHISM `hvel` layout and
      is tested on synthetic fields — needs a real file to close)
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
