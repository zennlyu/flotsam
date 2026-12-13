# Flotsam Data Contract Reference (wire contracts)

> English version. 中文原文: [contracts_zh.md](contracts_zh.md)
>
> The single reference document for agentic orchestrators and external integrators.
> All contracts are **versioned JSON**: the top-level `schema` field identifies the contract name and version;
> consumers should validate `schema` before reading fields. These contracts are the only coupling point between modules
> (see `docs/agentic_pipeline_architecture.md` §3).

## Contract overview

| Contract | Direction | Carrier | Defining module |
|---|---|---|---|
| `flotsam.mission-plan/v1` | Outbound (planning → mission file / replay) | `mission_plan.json` | `plan_io.py` |
| `flotsam.observations/v1` | Inbound (external records → assimilation layer) | uploaded JSON | `observation_io.py` |
| `flotsam.waypoints/v1` | Not in this open-source version | — | Flight-control waypoint format removed |
| `flotsam.recovery-plan/v1` | Outbound (locating → recovery executor) | `recovery_plan.json` | `recovery.py` |
| `flotsam.recovery-accounting/v1` | Inbound (recovery executor → reporting) | accounting JSON | `recovery.py` |
| `flotsam.decision-trace/v1` | Outbound (adaptive loop → orchestrator retrospective) | `decision_trace.json` | `decision_trace.py` |
| `flotsam.run-manifest/v1` | Outbound (pipeline → console / PDF) | `run_manifest.json` | `report.py` |
| `flotsam.run-summary/v1` | Outbound (CLI → orchestrator) | last line of stdout | `run_pipeline.py` |
| `flotsam.batch-summary/v1` | Outbound (CLI → orchestrator) | last line of stdout | `batch_regions.py` |
| `flotsam.source-attribution/v1` | Outbound (source attribution → report / audit) | `source_attribution.json` | `backtrack.py` |
| `flotsam.entity-model/v1` | Outbound (entity graph → investigation workbench) | exported JSON / SQLite | `entity_graph.py` |
| `flotsam.ais-intersection/v1` | Outbound (source-attribution cone × AIS → investigation list) | `ais_intersect.py` stdout / JSON | `ais_intersect.py` |

## 1. flotsam.mission-plan/v1 (mission plan)

A planning-layer artifact, for reading, archiving, and observation replay (RFC 0002 mode 1 and mode 3).
This repository does not contain flight control. This JSON is not a flight-control command.

```json
{
  "schema": "flotsam.mission-plan/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_sorties": 2,
  "total_distance_km": 228.6,
  "wind_windows": [
    {"t_start": 1755388800.0, "t_end": 1755399600.0,
     "start_iso": "...", "end_iso": "...", "max_wind_ms": 5.0}
  ],
  "sorties": [
    {"drone_id": 0, "t_start": 1755388800.0, "t_end": 1755392400.0,
     "start_iso": "...", "end_iso": "...", "duration_h": 1.0,
     "distance_km": 120.0, "target_cells": 5, "round": 1,
     "waypoints": [{"lon": 122.0, "lat": 31.5}, ...]}
  ],
  "meta": {"n_rounds": 3, "wind_source": "era5", "current_source": "hycom",
           "region": "yangtze"}
}
```

- **round (CA4 optional field)**: sortie-level adaptive-round attribution (`Sortie.round`, serialized by
  `plan_to_dict`; `None` → the key does not appear, old artifacts stay bit-for-bit unchanged). Consumers:
  the entity graph builds sortie→round edges from it (when missing, attached to the run + data_gap recorded honestly).
- Bidirectional: `plan_to_json` / `plan_from_json` (`plan_io.py`).
- Without wind constraints, `wind_windows` contains a sentinel window (`max_wind_ms=0.0`, whole period);
  consumers see the `_is_no_wind_sentinel` handling in `flight_briefing.py`.
- Offline replay mode produces an **empty plan** (`sorties: []`) — observations come from real flights,
  with no simulated sorties; the console depends on the file existing in order to load the run.

## 2. flotsam.observations/v1 (observation upload)

Observation batches returned by crews / external platforms, entering the assimilation layer.

```json
{
  "schema": "flotsam.observations/v1",
  "uploaded_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "mission_plan_ref": "<所履行的计划标识, 可选>",
  "n_observations": 3,
  "observations": [
    {"t": 1755390000.0, "t_iso": "2025-08-16T23:00:00Z",
     "lon": 122.1, "lat": 31.4,
     "count": 12, "confidence": 0.8, "drone_id": 0}
  ]
}
```

- Bidirectional + strict validation: `observations_to_json` / `observations_from_json`
  (`observation_io.py`); per-record validation of t/lon/lat/count/confidence
  (numeric, finite, range), booleans rejected as numbers.
- `drone_id` semantics (what CA3 consumers must know): ≥0 = drone (globally unique across
  rounds, round = drone_id // perRound + 1); `SATELLITE_SOURCE_ID` (−100) = satellite
  (W11 adapter); other negative values (including the default −1) = unattributed. The entity graph uses this to
  classify observation sources (`entity_graph.observation_source`).
- Tooling: `python -m flotsam_pipeline.observation_io --template/--check/--merge`
  (`--merge` merges multi-crew batches into a single chronological upload, fully validating every file,
  with optional `--dedupe` to drop exact duplicates, `meta.merged_from` for provenance);
  web upload `POST /api/run/{key}/upload` (same rules).
- Consumption: `run_pipeline --observations` (online replay) or
  `--prior <prior.nc> --observations` (offline replay).

## 3. Flight control and onboard vision (not in this version)

This open-source version does not include flight-control drivers, onboard vision, or the waypoint upload format `flotsam.waypoints/v1`.
The path by which observations enter this software is `flotsam.observations/v1` from the previous section.
Surveying inside the repository is only the software simulator `DroneSimulator`.

## 4. flotsam.recovery-plan/v1 (passive recovery plan)

Output of the locating layer → recovery executor.

```json
{
  "schema": "flotsam.recovery-plan/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_zones": 2,
  "confirmed_mass_fraction": 0.7,
  "zones": [
    {"zone_id": 0, "lon": 122.0, "lat": 32.0, "mass_fraction": 0.7,
     "confidence": 0.8, "n_cells": 3, "intercept_lon": 122.3,
     "intercept_lat": 32.0, "drift_km": 15.0, "horizon_h": 24.0}
  ],
  "meta": {"horizon_h": 24.0, "conf_threshold": 0.7}
}
```

- Bidirectional + per-zone validation: `recovery_to_json` / `recovery_from_json`.
- An interception site = the recovery-zone centroid advected forward along **the same current field** for horizon hours;
  in offline replay (no current field) the interception site falls back to the centroid (honestly annotated).
- Only confirmed cells with confidence ≥ threshold participate (confirm by survey first, then talk recovery).

## 5. flotsam.recovery-accounting/v1 (recovery accounting)

The typed return value of `RecoveryExecutor.execute(plan)` (reserved protocol, no implementation ships).

```json
{
  "schema": "flotsam.recovery-accounting/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "n_zones_attempted": 2,
  "n_zones_deployed": 1,
  "recovered_mass": 12.5,
  "zones": [
    {"zone_id": 0, "deployed": true, "recovered_mass": 12.5, "note": "布设成功"},
    {"zone_id": 1, "deployed": false, "recovered_mass": 0.0, "note": "海况超限"}
  ],
  "meta": {}
}
```

- Bidirectional + strict validation: `accounting_to_json` / `accounting_from_json`
  (deployed strictly boolean, mass non-negative and finite, booleans rejected as numbers).
- Per-zone attribution and the total figure are **independent** (no forced summation): a weighed total may legitimately ≠ the per-zone sum.

## 6. flotsam.run-manifest/v1 (run manifest)

The data contract from the pipeline → console / PDF (generated by `report.py`, archived with the run).

```json
{
  "schema": "flotsam.run-manifest/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": {"key": "yangtze", "name": "长江口", "bbox": [121, 124, 30, 33]},
  "forcing": {"current_source": "hycom", "wind_source": "era5",
              "stokes_source": "marine", "river_source": "dynamic"},
  "sources": [{"label": "长江口", "lon": 122.0, "lat": 31.0,
               "strength": 1.0, "n_particles": 1200}],
  "summary": {"total_estimated": 240.0, "total_detected": 240,
              "n_observations": 64, "n_sorties": 2, "n_drones": 2,
              "total_distance_km": 228.6, "coverage_percent": 100.0,
              "n_rounds": 1},
  "hotspots": [{"rank": 1, "lon": 122.1, "lat": 31.4,
                "density": 0.4, "confidence": 0.8}],
  "wind_windows": [{"t_start": 1755388800.0, "t_end": 1755392400.0,
     "start_iso": "2025-08-17T00:00:00Z", "end_iso": "2025-08-17T01:00:00Z",
     "max_wind_ms": 12.0}], "sorties": [{"drone_id": 0, "t_start": 1755388800.0, "t_end": 1755392400.0,
     "duration_h": 1.0, "distance_km": 120.5, "n_waypoints": 4,
     "n_observations": 12}], "observations": [{"t": 1755390000.0, "t_iso": "2025-08-17T01:00:00Z",
     "lon": 122.1, "lat": 31.4, "count": 12, "confidence": 0.8,
     "drone_id": 0}]
}
```

- Consumers: `web_console` (`/api/run/{key}/manifest`), `report_pdf.py`.

## 7. flotsam.run-summary/v1 (CLI run summary)

`run_pipeline --json`: on success, a single-line JSON on the **last line** of stdout.
Orchestrator convention: `json.loads(stdout.splitlines()[-1])`.

```json
{
  "schema": "flotsam.run-summary/v1",
  "status": "ok",
  "mode": "simulation | replay | offline-replay",
  "region": "yangtze",
  "run_key": "yangtze_20260817T063909Z",
  "duration_s": 2.1,
  "artifacts": {
    "run_dir": "pipeline_output/runs/<run_key>",
    "manifest": ".../run_manifest.json",
    "report_md": ".../pollution_report.md",
    "field_nc": ".../distribution_field.nc",
    "evolution_nc": ".../evolution.nc",
    "mission_plan": ".../mission_plan.json",
    "recovery_plan": ".../recovery_plan.json",
    "decision_trace": ".../decision_trace.json",
    "prior": ".../prior.nc",
    "ensemble": ".../ensemble.nc"
  },
  "summary": {"n_rounds": 5, "n_sorties": 10, "n_observations": 64,
              "total_detected": 240, "total_distance_km": 228.6,
              "total_estimated": 240.0, "coverage_percent": 100.0,
              "termination": "converged",
              "assimilator": "bayes", "targeter": "eig"},
  "recovery": {"n_zones": 2, "confirmed_mass_fraction": 0.7}
}
```

- Artifact paths are relative to the repository root and really exist; `summary` cross-agrees with
  `run_manifest.json` (single source of truth).
- `summary.assimilator` / `summary.targeter` (AX): self-attestation of the closed-loop configuration
  for that run (`bayes|heuristic` / `eig|heuristic`), archived so it can be audited;
  `artifacts.ensemble`: ensemble-uncertainty artifact (`--ensemble` is on by default, so usually present;
  absent in offline replay).
- Offline replay mode has no `evolution_nc` field; the failure path **prints nothing**
  (a non-zero exit code is the signal); `--dry-run --json` prints no summary.

## 8. flotsam.batch-summary/v1 (CLI batch summary)

`batch_regions --json`: a batch summary aggregating each child process's `run-summary`,
also printed as the last line of stdout.

```json
{
  "schema": "flotsam.batch-summary/v1",
  "status": "ok | partial",
  "n_ok": 9, "n_total": 9,
  "duration_s": 120.5,
  "runs": [
    {"region": "yangtze", "ok": true, "duration_s": 2.1,
     "run_key": "yangtze_...", "summary": {...}, "recovery": {...}},
    {"region": "nile", "ok": false, "duration_s": 3.0,
     "error": "<stderr 尾行或 timeout>"}
  ]
}
```

- Exit-code semantics unchanged: 0 = all succeeded, 1 = any failure / timeout.

## 9. flotsam.decision-trace/v1 (adaptive closed-loop decision trace)

Archive of the **decision process** of the multi-round adaptive loop: per-round statistics + why the loop stopped.
Previously this was printed only to stdout, so an archived run could not answer "why did this loop stop?".

```json
{
  "schema": "flotsam.decision-trace/v1",
  "generated_at": "<ISO8601 UTC>",
  "region": "<区域名>",
  "mode": "simulation | replay",
  "n_rounds": 2,
  "termination": "converged | plateau | max_rounds",
  "rounds": [
    {"round": 1, "n_sorties": 2, "distance_km": 120.5,
     "n_observations": 12, "n_detected": 8, "mass_covered": 0.4,
     "converged": false, "plateau": false},
    {"round": 2, "n_sorties": 2, "distance_km": 90.0,
     "n_observations": 10, "n_detected": 6, "mass_covered": 0.8,
     "converged": true, "plateau": false}
  ],
  "meta": {}
}
```

- Bidirectional + strict validation: `trace_to_json` / `trace_from_json`
  (`decision_trace.py`); per-round validation that numbers are finite / non-negative, `mass_covered ∈ [0,1]`,
  booleans strict, `termination` enumerated.
- Stop-reason semantics: `converged` = the last round met the target (confidence / mass goal);
  `plateau` = early stop after consecutive rounds without substantial progress; `max_rounds` = round cap reached.
- Archived with the run (`runs/<key>/decision_trace.json` + the root latest layout);
  console `GET /api/run/{key}/decision-trace` (404 for older runs) + sidebar
  DECISION TRACE panel (stop reason + per-round statistics) + bottom "decision trace JSON" link;
  `run-summary`'s `summary.termination` and `artifacts.decision_trace` cross-agree with it.
- Honest boundary: what is recorded is the decision of the **simulation / replay** closed loop, not a real flight log.

- Bidirectional (CA8): `attribution_to_dict` / `attribution_from_dict`
  (`backtrack.py`); unknown schema / unknown version / missing critical field /
  fractions+unattributed not normalized → ValueError. `duration_h` / `t_end` /
  `transport` are writer-side audit context and do not participate in the body round-trip (the reader re-declares
  its own convention when reserializing).

## 10. flotsam.entity-model/v1 (spatiotemporal entity-graph export)

The **ontology layer** of the pollution source-investigation platform (the "Palantir of environmental protection" direction): load an archived run's contract artifacts as a local SQLite evidence-chain graph, which can then be exported as a unified view. It changes no existing pipeline — post-hoc loading (`entity_graph.py`, an independent CLI, not connected to run_pipeline by default).

```json
{
  "schema": "flotsam.entity-model/v1",
  "n_vertices": 18,
  "n_edges": 17,
  "vertices": [
    {"kind": "run",  "key": "yangtze_20260825T010429Z", "data": {…run_manifest 摘要…}},
    {"kind": "source", "key": "长江口", "data": {…manifest 源清单…}},
    {"kind": "round", "key": "<run_key>#<n>", "data": {…decision-trace 轮次…}},
    {"kind": "sortie", "key": "<run_key>#sortie<i>", "data": {…mission-plan 出动…}},
    {"kind": "zone", "key": "<run_key>#z<zone_id>", "data": {…recovery-plan 区…}},
    {"kind": "attribution", "key": "<run_key>#attr", "data": {…source-attribution…}},
    {"kind": "observation", "key": "<run_key>#obs<i>", "data": {…observations/v1…}}
  ],
  "edges": [
    {"kind": "EMITTED_BY",   "src": "<source id>",      "dst": "<run id>"},
    {"kind": "ROUND_OF",     "src": "<round id>",       "dst": "<run id>"},
    {"kind": "SORTIE_OF",    "src": "<sortie id>",      "dst": "<run id>"},
    {"kind": "ZONE_OF",      "src": "<zone id>",        "dst": "<run id>"},
    {"kind": "ATTRIBUTED_BY","src": "<attribution id>", "dst": "<run id>"},
    {"kind": "OBSERVED_AT",  "src": "<observation id>", "dst": "<run id>"}
  ]
}
```

- Loading (`EntityGraph.load_run`): a run directory missing `run_manifest.json` or with an invalid one
  → `status=error`; other artifacts missing → `status=ok` + `data_gaps` recorded honestly
  (`observations` = neither the manifest nor the uploaded file has observation detail (old layout;
  the manifest written by report.py already archives observations record by record, so a normally archived run is not missing it);
  `source_attribution` = the run did not enable `--attribute-source`;
  `sortie_round_link` = the mission plan has no round field, so sortie edges attach to the run without guessing rounds).
- Observation-source classification (CA3): manifest / uploaded observations are split by `drone_id` — ≥0 = `drone`,
  `SATELLITE_SOURCE_ID` (−100) = `satellite`, other negative values = `unattributed`;
  stored in the vertex `data.source`; `zone_evidence_chain` returns the
  `observation_sources` composition (evidence "who provided it", which the investigation platform requires).
- Idempotent: reloading the same run produces no duplicate vertices (`UNIQUE(kind,key)` + check-then-insert).
- Single-query evidence chain: `zone_evidence_chain(zone_id, run_key)` → zone + run +
  per-round decisions + source attribution + observation-source composition (missing parts are `None`, never fabricated).
- Honest boundary: attribution is at **whole-run granularity** (that is the contract), and zone-level
  attribution is not fabricated; observation detail is not written to disk by simulation runs and can only be passed explicitly as an upload file.

- Bidirectional (CA8): `export_model` / `entity_model_from_dict`
  (`EntityModel.to_dict()` reserialized bit-for-bit identical); a vertex missing kind/key,
  or n_vertices/n_edges inconsistent with reality → ValueError.

## 11. flotsam.ais-intersection/v1 (source-attribution cone × AIS track intersection)

An enforcement-grade investigation use case (Wave CA2): confirmed pollution → `backtrack_2d_trajectory`
reverse-time cone → spatiotemporal intersection with AIS vessel tracks → candidate list of suspect passing vessels (**an investigation lead,
not legal evidence**). Offline, zero network: the caller converts AIS data from any source (GFW /
MarineCadastre / commercial API) into the unified JSON and feeds it in.

```json
{
  "schema": "flotsam.ais-intersection/v1",
  "verdict": "contact | no_contact",
  "n_ships_input": 12,
  "n_ships": 1,
  "proximity_km": 5.0,
  "t_window": [1420761600.0, 1420848000.0],
  "ships": [
    {"mmsi": 412556688, "n_contacts": 7,
     "proximity_score": 0.69, "min_distance_km": 0.58,
     "mean_speed_ms": 0.32,
     "first_contact_t": 1420812000.0, "last_contact_t": 1420833600.0}
  ]
}
```

- Input format: AIS `[{"mmsi": int, "track": [{"t", "lon", "lat"}, …]}, …]`;
  cone `{points, times, lons, lats}` (`_traj_from_json` shape self-recovery).
- Contribution score: `proximity_score` = Σ Gaussian distance weight (σ = proximity_km) × speed
  factor (stationary platforms down-weighted ×0.1, not zeroed — an anchored vessel may still discharge, which is left to human judgement).
- Honest boundary: the cone has no diffusion term (a narrow cone); proximity_km is a loose contact radius; AIS records with
  adjacent gaps > max_gap_h (default 3 h) are not interpolated across the gap (do not fabricate a vessel's continuous presence);
  vessels with zero contacts do not enter the list (`verdict="no_contact"`, an empty list is returned honestly).

- Bidirectional (CA8): `intersection_to_dict` / `intersection_from_dict`;
  verdict not enumerated / vessel record missing mmsi or other critical fields → ValueError.

## Versioning conventions

- Contract names have the form `flotsam.<name>/v<N>`; **breaking changes must bump the version**
  (adding an optional field does not count as breaking).
- Consumers encountering an unknown version should error rather than guess fields (every `*_from_dict` already does this).
- Timestamps are uniformly Unix seconds (`t_start`/`t_end`) + redundant ISO8601 fields (`*_iso`).
- Mass / density are all in **relative units** (the system does not convert to absolute tonnage — an honest boundary).
