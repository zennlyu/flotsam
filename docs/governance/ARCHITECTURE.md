# Architecture

Measured 2026-12-05 on branch `governance/arch-hardening`.
Every statement below is checkable with the commands in "Provenance".

## 1. What the system is

Two science packages plus adapters:

```
flotsam_pipeline/     ocean drift prediction: probability field -> drone survey
                      plan -> simulated observations -> assimilation -> report,
                      plus recovery planning and an evaluation family
flotsam_watershed/    land-river-lake cleanup planning: source priors, river
                      retention/release, lake circulation, cleanup siting,
                      plus its own versioned contracts
web_console/          FastAPI + vanilla-JS mission console over pipeline_output
web_demo/             minimal standalone demo (imports the package; no copies)
scripts/              one-off scoring entry points
ADVECTOR/, INTEGRATOR/, documentation/   vendored upstream (OpenCL route)
tests/                pytest suite (portable, no OpenCL by default)
```

## 2. Layer model and dependency direction

```
L6 adapters        web_console/, web_demo/, scripts/
                   ^ may import anything below
L5 watershed       flotsam_watershed/ (own contracts + models)
                   ^ may import only the frozen pipeline surface (rule 5)
L4 evaluation      *_validation, *_crossval, *_campaign, experiment_analysis,
                   benchmark, onshore_sweep
                   ^ read L1-L3 outputs, never the reverse
L3 orchestration   run_pipeline, adaptive_loop, decision_trace, entity_graph,
                   report, report_pdf, flight_briefing, recovery*, batch_regions
L2 forcing & IO    hycom_currents, cmems_currents, fvcom_coops, unstructured_io,
                   wind*, stokes_*, forcing_cache, observation_io, plan_io,
                   satellite_io, citizen_io, beach_litter_io, river_*
L1 kernel/physics  numpy_advector, beaching, ensemble, particle_classes,
                   seasonal_fate, class_fate, fate_stats, dynamic_basins, nesting
L0 primitives      geo.py (great-circle distance, km-per-degree) and
                   models.py (both packages) — the only modules every layer
                   may import, and they import nothing internal
```

Measured facts (see rule 1-3): the internal import graph has **no cycles**, both
`models.py` files import **nothing** internally, and **no** science module
imports the web layer.

## 3. Module inventory (by responsibility)

`flotsam_pipeline` — 74 modules, ~31k lines. The numbering in the docstrings
(`①`…`㉑`) is the original five-layer pipeline numbering and is still the best
quick orientation.

| Responsibility | Modules |
|---|---|
| Contracts & serialisation | models, plan_io, observation_io, recovery_records, decision_trace |
| Shared primitives | geo (haversine, km-per-degree — the only distance implementation) |
| Kernel & physics | numpy_advector, beaching, ensemble, particle_classes, fate_stats, class_fate, dynamic_basins, nesting |
| Seasonal fate products | seasonal_fate (scenarios + climatology), seasonal_fate_maps (spatial products), seasonal_fate_transport (transport matrix, entropy, ensembles) |
| Forcing & data sources | hycom_currents, cmems_currents, fvcom_coops, unstructured_io, wind, wind_era5, wind_climate, stokes_drift, stokes_cmems, stokes_fallback, river_forcing, river_flux, forcing_cache, sample_data |
| Observation adapters | satellite_io, citizen_io, beach_litter_io, observation_io |
| Pipeline stages | probability_field, evolution, mission_planner, vrp_planner, flight_briefing, drone_simulator, assimilation, bayes_assimilation, eig_planner, exploration, adaptive_loop, report, report_pdf, font_subset |
| Recovery | recovery, recovery_siting, recovery_records |
| Investigation | entity_graph, backtrack, ais_intersect, crosssource_loop |
| Evaluation | external_validation, beaching_validation, beaching_trajectory_validation, recovery_validation (experiment) + recovery_validation_report (markdown rendering), source_crossval, opendrift_crossval, oracle_crossval, validation_campaign, drogue_campaign, drogue_windage, windage_field_experiment, experiment_analysis, benchmark, onshore_sweep. (The proper scoring rules live in `ensemble` — they score its implied probabilities; the seasonal-reversal validation lives in `seasonal` next to the model it validates.) |
| Orchestration & CLI | run_pipeline (orchestration), run_cli (argparse, 31 flags), run_replay (offline replay / dry-run preview / --json summary), run_store (staging → runs/ → root-latest layout), batch_regions, entity_graph CLI, preflight, emulator, ais_intersect |

`flotsam_watershed` — 18 modules, ~9k lines: contracts, models, land_prior,
land_mobilization, river_network, river_calibration, lake_circulation,
watershed_simulator, synthetic_watershed, cleanup_optimizer, usv_planner,
site_assimilation, geo_importer, autonomy_bridge, run_sandbox, report_pdf,
stress_benchmark.

## 4. Contract registry (one definition each)

| Schema value | Owner constant | Module |
|---|---|---|
| `flotsam.mission-plan/v1` | `SCHEMA` | plan_io |
| `flotsam.observations/v1` | `SCHEMA` | observation_io |
| `flotsam.decision-trace/v1` | `DECISION_TRACE_SCHEMA` | decision_trace |
| `flotsam.run-summary/v1` | `RUN_SUMMARY_SCHEMA` | run_replay |
| `flotsam.recovery-plan/v1` | `RECOVERY_SCHEMA` | recovery |
| `flotsam.recovery-accounting/v1` | `ACCOUNTING_SCHEMA` | recovery |
| `flotsam.recovery-records/v1` | `SCHEMA` | recovery_records |
| `flotsam.source-attribution/v1` | `SOURCE_ATTRIBUTION_SCHEMA` | backtrack |
| `flotsam.ais-intersection/v1` | `AIS_INTERSECTION_SCHEMA` | ais_intersect |
| `flotsam.entity-model/v1` | `ENTITY_MODEL_SCHEMA` | entity_graph |
| `flotsam.experiment-package/v1` | `SCHEMA` | experiment_analysis |
| `flotsam.batch-summary/v1` | `BATCH_SUMMARY_SCHEMA` | batch_regions |
| `flotsam.watershed-graph/v1` | `WATERSHED_GRAPH_SCHEMA` | watershed/models |
| `flotsam.site-observations/v1` | `SITE_OBSERVATIONS_SCHEMA` | watershed/models |
| `flotsam.cleanup-plan/v1` | `CLEANUP_PLAN_SCHEMA` | watershed/models |
| `flotsam.cleanup-verification/v1` | `CLEANUP_VERIFICATION_SCHEMA` | watershed/models |

Consumer-facing contract documentation lives in `docs/contracts.md`; the
constants above are authoritative and `tests/test_contract_docs_sync.py` keeps the doc
anchored to them. `flotsam.currents/v1` is still an inline dict literal in
`hycom_currents.py` (tracked as backlog E-09).

## 5. State ownership

- **No module-level mutable state** in either science package (verified by AST
  scan): configuration lives in dataclasses, results are returned, not stored.
- `web_console` owns exactly two module-level singletons: `app` (FastAPI) and
  `router` (APIRouter in watershed_routes).
- The pipeline's on-disk state of record is `pipeline_output/` — one directory
  per run, promoted from `.staging/` only on success (`run_pipeline.promote_run_to_root`),
  plus `pipeline_output/runs/` archives. The console is a **read-only** view of
  that directory (it serves files; it does not mutate runs).
- Forcing caches (`simulation_output/*_cache/`) are regenerable and gitignored;
  they are never the source of truth for a published result.

## 6. Entry points

| Entry point | Purpose |
|---|---|
| `python -m flotsam_pipeline.run_pipeline` | full agentic run, 31 CLI flags, writes `pipeline_output/` |
| `python -m flotsam_pipeline.batch_regions` | all registered regions -> `pipeline_output/runs/` |
| `uvicorn web_console.app:app` | mission console (38 routes) + watershed router (12 routes) |
| `python -m flotsam_watershed.run_sandbox` | watershed sandbox orchestration |
| `python -m flotsam_pipeline.<module>` | most evaluation modules ship a `main()` CLI |

## 7. Adding things (recipes)

**A new run artefact the console must show.** Today: add a route in
`web_console/app.py` (~40 lines), a `describeX`/`renderX` pair in
`console.js` (~80 lines), and a panel in `index.html`. That is 3 files for one
feature — tracked as backlog E-01/E-02; until the console renderer is
generalised, follow the existing pattern and keep the payload schema-versioned.

**A new forcing source.** Implement `fn(lat, lon, t) -> (u, v)` in an
`flotsam_pipeline/<source>.py`, wire the choice in `wind.py` or
`resolve_stokes`, add the cache key through `forcing_cache`, and let
`run_pipeline` record the source string in `plan.meta`/`run_manifest`.

**Touching the PDF reports.** Both builders share `report_pdf.blueprint_rc()`
(palette + page geometry + font policy) and import the same palette. Note that
`font_subset.collect_vocab()` scans **every** CJK character in
`report_pdf.py` and `regions.py` to check that the bundled Noto subset still
covers the report vocabulary — so new Chinese prose in those two files (even in
comments) fails a CI guard unless the subset is rebuilt. Write such prose in
ASCII, or rebuild the subset with `python -m flotsam_pipeline.font_subset --rebuild`.

**A new versioned contract.** Define the constant in the module that owns the
domain, add `*_to_dict`/`*_from_dict` + schema validation next to it, register
it in this table and in `docs/contracts.md`. The architecture test will refuse
a second definition of the same value.

## 8. Provenance

```bash
pytest -q tests/test_architecture_contracts.py            # rules 1-6
pytest -q tests/test_pipeline.py -k Packaging             # single-implementation rule
python /tmp/arch_scan.py                                 # ad-hoc: cycles, in/out degree
grep -rn "^def \|^class " flotsam_pipeline | wc -l
```
