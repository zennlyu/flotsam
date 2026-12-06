# Progress log

One section per working round. Facts only: what was measured, what changed,
what was verified, what was rejected and why.

## Round 1 - 2026-12-05 (baseline + first two batches)

### Baseline (measured, not assumed)

- Full portable suite in the main checkout: 1270 passed, 2 skipped in 483 s.
- Import graph over 104 own modules: acyclic; top in-degree models (34),
  numpy_advector (23); no module-level mutable state in either science
  package; 16 distinct versioned schema values, each defined once.
- Largest modules: web_console/app.py 2434, seasonal_fate.py 2354,
  recovery_validation.py 2190, console.js 3577, tests/test_pipeline.py 15269.

### Batch 1 - kernel single source

Deleted web_demo/numpy_advector.py (646 L), web_demo/web/wind_era5.py (221 L),
web_demo/web/wind_climate.py (123 L): byte-identical copies of the package
modules, kept in sync by a guard test whose own docstring admitted the
transition state. Migrated 11 test files + 3 demo scripts to
flotsam_pipeline.*; removed 15 sys.path.insert(..., 'web_demo') bootstraps;
replaced the two byte-identity guards with one 'no second implementation
anywhere in the repo' guard. Verified: kernel tests 34 passed;
test_pipeline.py -k 'not wave' 687 passed / 1 skipped; web_demo/web/app.py
imports the package; no path still points at the deleted files.

### Batch 2 - enforceable architecture

Added tests/test_architecture_contracts.py encoding six invariants that were
true at measurement time: acyclic imports, models.py purity, no upward imports
into the web layer, one definition per schema value, frozen
watershed->pipeline surface (5 modules), and a size ratchet on 15 oversized
files. Added docs/governance/ (README, ARCHITECTURE, BACKLOG, this log, adr/).

### Audits feeding the backlog

Two independent read-only audits (console frontend; validation/analysis
family) produced backlog items E-01..E-35. Every row carries file:line
evidence. Items needing a product decision were parked under 'Needs a
product decision' instead of being implemented (E-13, E-33, web_demo removal,
tracked pipeline artefacts).

### Batch 3 - one great-circle implementation (E-02)

Deleted 12 haversine implementations (9 in the package, 2 in `web_demo`, 1 in
the demo verifier) and the two diverging argument orders behind them;
`flotsam_pipeline/geo.py` now owns the formula, `EARTH_RADIUS_KM = 6371.0` and
`KM_PER_DEG_LAT = 111.32`. Every call site is migrated to the canonical
longitude-first order in the same commit; `separation_km` keeps its public name
as a documented re-export because three modules and a test import it.

Two compatibility details were discovered by the pinned digest in
`tests/test_twin_pin_determinism.py` and are now deliberate:

1. `geo` returns a Python `float` for scalar inputs (an `np.float64` repr
   changes the pinned observation fingerprint even though the value is
   identical).
2. `mission_planner.cluster_targets` swaps the second point's lat/lon. That is
   a **latent bug**, but fixing it moves twin-experiment numbers and therefore
   every report derived from them, so it stays bug-compatible and is recorded
   as E-36 under "Needs a product decision".

Verification: the digest guard (`test_wave_bv`) and the oracle separation tests
are green; full portable suite green twice at this commit (1277 collected, 0
failed; 1273 passed / 4 skipped and 1272 / 5 - the skipped set depends on
network reachability of OSPAR/OpenDrift). A rebuilt tree reproduces the baseline
waypoints and observation set byte for byte.

### Batch 4 - transport primitives (E-03/E-04/E-05)

`flotsam_pipeline/transport.py` now owns the three primitives the recovery,
siting and validation paths had each re-grown: `advect_particles` (the only
`advect_2d(dt=1800, zero diffusion)` driver), `last_finite` (beached/NaN
fallback) and `sample_density` (density-weighted sampling + half-cell jitter).
`recovery.capture_fraction` absorbed the byte-identical
`recovery_validation.interception_hit_rate`. Private helpers that now have
multiple callers were promoted (`capture_fraction`, `advect_endpoints`).
Verified: 1273 passed / 4 skipped, including the pinned twin digest that pins
the exact observation set produced by sampling + advection.

### Batch 5 - the lint gate can finally pass (E-30)

The CI lint job installed whatever black was newest, so it drifted: black 26.1
wanted to reformat 53 of 183 owned files, i.e. the gate was red by construction
and nobody could trust it. Pinned `black==26.1.0`, declared the same knobs in
`[tool.black]`, and reformatted the owned tree in a single dedicated commit
(no logic touched). The size ratchet was re-baselined once for this reformat
and `beaching_validation.py`'s ceiling is now 879 (was 874) with the reason
recorded inline; it may only decrease from here.


### Batch 6 - statistical primitives (E-06)

`flotsam_pipeline/stats.py` owns `rankdata` (average ranks with ties), `corr`
(Pearson with an explicit zero-variance fallback) and `spearman`. The two
rank-transform copies and the four correlation guards are gone; the 0.0-vs-NaN
drift is now an argument at each call site (`undefined=0.0` where "no ordering
information" is the honest answer, default NaN where the value must not be
compared).

While consolidating, the copy that lived in `recovery_validation` turned out to
compute **wrong average ranks** whenever ties exist: it indexed
`cum[dense - 1]` instead of `cumcount[dense]`, so every group after the first
was shifted down by the size of the preceding groups. With tie-free input the
bug is inert, which is why it survived a year of use. `stats.rankdata` matches
`scipy.stats.rankdata(method="average")` on tie-heavy inputs, and
`tests/test_stats.py` pins that (including the exact regression case).
Behaviour change is limited to tie-containing inputs; the pinned twin digest
and every existing Spearman assertion still pass unchanged.


### Batch 7 - console fate endpoints share one input builder (E-21)

Ten analysis endpoints (seasonal-fate, multiyear-fate, multiyear-ensemble,
trend-fate, trend-slope-map, trend-flux-slope, trend-basin-slope,
return-period-risk, transport-entropy, entropy-trend) each opened with the same
~50 lines: currents 404, manifest 404, month parsing, horizon range, manifest
parse, per-source particle cap, field load. Two of those blocks were 53/54
lines identical.

`_fate_inputs()` + `FateInputs` (NamedTuple) now do that once, parameterised by
the only three things that actually differed: the endpoint's Chinese name (error
messages), the per-source particle cap (150/100/60), and whether the endpoint
needs the region bbox (a manifest without `region` stays valid for the
endpoints that never read it). Each endpoint keeps its own request-parameter
validation and its algorithm. `web_console/app.py` 2434 -> 2206 lines.

Verified: 96 console tests (every fate endpoint's 200/404/422 paths), the two
node logic suites, and the full pytest suite green; the ratchet ceiling for
app.py was lowered in the same commit.


### Batch 9 - one contour level builder (E-22)

Seven places built `[{level, segs: contourSegments(...), major}]` by hand, each
with its own main/secondary rule (`i === 2`, `i % 2 === 1`, `i === n - 1`,
`lv === 0.5`). `buildLevels(lon, lat, values, levels, isMajor)` takes that rule
as a callback, so the shape is written once and the painted output is
unchanged. `contourSegments(` now appears twice in console.js: its definition
and the builder.

Verified: both node logic suites pass (`refineField.isolines` is asserted
directly); console pytest subset green.


### Batch 10 - analysis panels share one skeleton (E-20, partial)

The two halves of E-20 are now: the Python preamble (done in batch 7) and the
JS side (this batch). Ten panels each hand-built the same four pieces of markup
and each repeated a 15-line fetch/status/finally body.

`panelHead` / `panelRow` (optional progress bar + optional extra cell) /
`panelSummary` / `panelConserved` / `panelNote` / `fillPanel` now own the markup,
and `runPanel({btn, status, path, render, busy})` owns the fetch lifecycle - the
only things that ever differed. Each panel still composes its own sections
because the summaries and extra blocks genuinely differ; the deliberately
un-unified pieces are the two-column comparison row in trend-slope-map and the
per-panel summary prose.

`console.js` 3577 -> 3475 lines (ratchet lowered), and a new panel now costs a
mapper plus ~8 lines instead of ~45. `tests` gained a skeleton section that pins
the emitted markup (head/row/bar/extra/note/summary/conserved).

Remaining for E-20: the ten near-identical `index.html` panel blocks and an
optional declarative `PAYLOAD_SPECS` table.


### Batch 11 - one registry for the analysis panels (E-20, closing)

After batch 10 the markup and the fetch lifecycle were shared, but each panel's
button was still wired by hand (`$("sf-run").onclick = runSeasonalFate`) and the
same id was written in three places (button wiring, `runPanel` call, body id).

`ANALYSIS_PANELS` is now a ten-row table (`key`, `path`, `busy`) and
`wireAnalysisPanels()` binds every button by convention (`<key>-run`,
`<key>-status`); the ten `runX` functions are gone. Adding a panel is one table
row plus one `renderX`. Key→renderer mapping is an explicit map so a missing
renderer is visible in one place.

`console.js` 3473 -> 3414 lines. The mjs suite gained a wiring section
(all ten buttons bound, every panel has its status + body elements).

Deliberately rejected: generating the ten `index.html` blocks from JS. They are
4 declarative lines each and hold the panel titles; moving them into JS would
make the page skeleton depend on script and move content, not remove it.


### Batch 12 - provenance is shipped, not re-derived (E-25)

`console.js` re-derived two facts the pipeline already knew: an observation's
round (`floor(drone_id / perRound) + 1`, with `perRound` computed in a second
place from `n_drones / n_rounds`) and its source (`drone_id === -100` vs
`entity_graph.observation_source`). The audit had already found the arithmetic
drifting between the two sites.

`report._write_manifest` now annotates every observation with `round` (= the
owning sortie's `sortie.round`, CA4) and `source` (= `observation_source`).
`obsRoundClass(obs, perRound)` prefers those fields; the id convention survives
only as a documented fallback for archives written before the annotation
existed, and that fallback now lives in exactly one place.

New guard: `tests/test_manifest_provenance.py` pins the writer side (drone round
labels, satellite = null round, unattributed = null rather than a guess).

Ratchet: `console.js` 3414 -> 3418 (+4 lines of shipped-fact handling and the
fallback comment), recorded as a deliberate one-off in the ceiling comment.


### Batch 13 - one 'fetch the historical field for these tracks' (E-08)

Four places grew the same block: concatenate every track's lon/lat, pad the bbox
by 1.5 deg, take the window `[min(t_start), max(t_start) + (forecast_h + 6h)]`,
call `fetch_hycom_historical`, wrap in `CurrentField2D`. `validation_campaign`
had three of them on three different paths (campaign, lead-time sweep, windage
sweep), each recomputing the bbox.

`hycom_currents.field_for_tracks()` returns a `TrackField(field, bbox, t0, t1)`
NamedTuple: callers that also need the covering window for the same-period ERA5
wind no longer recompute it (and can no longer disagree with the field window).
The `fetch` parameter keeps the existing monkeypatch seams working
(`vc.fetch_hycom_historical`, `drogue_campaign.fetch_field_fn`).

Net: `validation_campaign` -60 lines, `drogue_campaign` -16, `drogue_windage` -13;
the 1.5-degree margin and +6h tail are now written once.


### Batch 14 - the test monolith is split by domain (E-31)

`tests/test_pipeline.py` was 15,278 lines in one module - 121 classes and 49% of
the whole suite - so two contributors editing tests collided, and a red run said
only "test_pipeline failed".

It is now nine domain files plus `tests/pipeline_helpers.py` (the synthetic
current/probability-field constructors and `START_S`, single-sourced):

| file | domain |
|---|---|
| `test_pipeline_core.py` | five-layer pipeline + its contracts |
| `test_analysis_planners.py` | ensemble / bayes / EIG / VRP / backtrack / adapters |
| `test_seasonal_fate.py` | seasonal, interannual, trend, entropy products |
| `test_console_api.py` | console REST + PDF endpoints |
| `test_cli.py` | --dry-run / --json / reproducibility / packaging |
| `test_forcing.py` | wind / currents / stokes / river + NetCDF round-trip |
| `test_beaching.py` | beaching model + OSPAR + windage calibration |
| `test_recovery.py` | recovery planning/siting/records/accounting |
| `test_validation.py` | NOAA drifter + campaign statistics |

The split is class-preserving: 1291 collected before and after, 1286 passed /
5 skipped. The two cross-file imports that reached into `tests.test_pipeline`
now import from `tests.pipeline_helpers`; the size ratchet pins each part.

An unused `md_table`/`fmt_opt` pair started for E-10 was reverted rather than
committed as speculative API: E-10 will land as one complete batch.


### Batch 15 - one policy for a missing value in a report (E-10)

Reports wrote "missing" three ways depending on which renderer you hit: the em
dash, the string `nan` (from formatting a NaN float), or an empty cell. The NaN
case is the harmful one - `nan%` / `nan km` reads like a computation bug and
cannot be told apart from "not measured".

`report.fmt_opt(value, spec, scale=, suffix=, missing="—")` is now the single
entry point and is adopted by every renderer that can reach a missing value:
`onshore_sweep` (its `_fmt_rho`/`_fmt_p` now delegate), `beaching_validation`
(observation counts, ρ), `experiment_analysis` (prior/median/IQR/deviation),
`recovery_validation` (capture tables and `_hit_table`), `drogue_campaign` and
`drogue_windage` (per-group medians, MDE), and the three crossval reports.

Enforcement: `tests/test_report_formatting.py` pins the helper semantics and
renders two real report tables from NaN-bearing data, asserting that no "nan"
reaches the output.

Deliberately rejected: a shared `md_table(headers, rows)`. The 41 literal
header/separator pairs cost two lines each and their content is per-report; the
deletion test says removing that helper would not spread complexity, and
rewriting 41 snapshot-tested renderers for it is churn, not simplification.


### Batch 16 - one layer registry (E-24)

A layer's name lived in four places: the `S.layers` slot map, the `S.visible`
defaults, the per-mode maps inside `MODES`, and the nine checkbox labels in
`index.html`. They had already drifted - `compare` had no toggle at all, and
`grid`/`ensemble` appeared in no mode's map.

`LAYERS` is now a ten-row table (key, label, default, per-mode visibility,
optional row id / hidden flag): `layerSlots()` feeds `S.layers`,
`layerDefaults()` feeds `S.visible`, `layerModeVisibility(mode)` builds each
`MODES[mode].layers` (null when no layer declares that mode, so switching to
OUTLOOK/REPORT still leaves layers alone), and `renderLayerToggles()` generates
the panel that `index.html` used to spell out.

`console.js` grows 3418 -> 3506 lines: the registry is declarative and the four
parallel lists it replaces were shorter, but they were also the thing that
drifted. The ratchet note records that trade explicitly. `index.html` loses its
nine hand-written toggles.

Enforcement: the mjs suite now pins the registry (state keys == registry keys,
panel contains exactly the labelled layers, `compare` stays internal, and the
derived forecast/verify/intercept maps identical to the old hand-written ones).


### Batch 17 - one run-directory scanner (E-27)

Both consoles listed runs with their own copy of the same loop: iterate the runs
directory, read the bundle, skip corrupt ones, assemble `{key, generated_at,
layout}`, sort newest-first, append a `latest` pseudo-entry for the old flat
layout.

`web_console/run_index.scan_runs(runs_dir, filename=, describe=, latest=)` owns
that loop; each console keeps only what is genuinely its own - the bundle file
name, how a bundle maps to display fields (`_describe_ocean_run` /
`_describe_watershed_run`), and the optional latest-entry producer. Corruption
handling and ordering are identical by construction rather than by imitation.

`watershed_routes.py` 444 -> 429 lines; a 48-line module carries the shared rule.
Five unit tests pin it (newest-first with key tie-break, corrupt bundle skipped,
directory without a bundle is not a run, latest appended last, no latest when the
probe returns None).


### Batch 18 - modal/status UI through helpers (E-23)

Thirty-five UI mutations were hand-written: `el.style.display = "flex"/"none"`
to open and close modals, `el.className = "upload-status err"` to set a status
tone, and play/pause icon pairs toggled with two assignments each. Every site
re-decided the same three-state contract.

`openModal` / `closeModal` / `showEl` / `showIcon` / `setStatus(el, msg, kind)` /
`setPlayIcons(play, pause, playing)` now own those states in `console.js`,
replacing all 21 display sites and 14 class-name sites. `watershed.js` is a
separate page bundle with no module system (its page does not load console.js),
so it carries its own three-line `setModal` for nine sites - documented rather
than pretended away.

`console.js` 3506 -> 3535, `watershed.js` 1149 -> 1156: the helpers cost more
lines than the mutations they replace, but they are the only place the state
machine is written. Ratchet notes record the trade. Twelve mjs assertions pin
every state (flex/none, restored default display, three status tones, icon pair).


### Batch 19 - the seasonal fate god module split by domain (E-40)

`flotsam_pipeline/seasonal_fate.py` was 2,354 lines with 32 top-level functions
spanning three unrelated jobs: the scenario/climatology engine, spatial map
products, and basin-transport / entropy metrics - plus their markdown
formatters. Any change to one of them put the other two at risk of a merge
conflict.

It is now three modules with one shared helper:

| module | contents | lines |
|---|---|---|
| `seasonal_fate.py` | scenarios, aggregation, climatology, risk, flux, ensembles | 1,275 |
| `seasonal_fate_maps.py` | beach-risk maps, hotspots, slope maps, map diffs | 424 |
| `seasonal_fate_transport.py` | transport matrix, entropy, subbasins, dynamic transport | 713 |

The dependency direction is one-way (`maps`/`transport` import the shared
`_centered_year_slope` from core, core imports `seasonal_basin_transport` only
inside `_demo`). Every importer was migrated in the same commit: 51 import
statements in `tests/test_seasonal_fate.py` and 4 in `web_console/app.py` now
name the module that owns the function.


### Batch 20 - validation code merged into the module it validates (E-35)

Two modules had no production caller - only their own tests: `prob_validation`
(proper scoring rules) and `seasonal_validation` (monsoon signal vs real drifter
observations). The former scored `ensemble.crps_grid` while importing it through
a *private* name (`from .ensemble import _haversine_km, crps_grid`): a module
boundary pointing the wrong way.

`prob_validation` now lives in `ensemble.py` (the module whose probability
forecasts it scores), `seasonal_validation` in `seasonal.py` (next to
`seasonal_factor` and the drifter-density validation it complements). Both
deleted; the 17 test import statements that named them were migrated in the same
commit. `experiment_analysis` stays - it is a real orchestrator with a CLI.

`ensemble.py` 569 -> 772 lines, `seasonal.py` 312 -> 544; two modules fewer and no
private-name import across a module boundary. Ratchet pins both.


### Batch 21 - one blueprint style contract for both PDF reports (E-41)

The ocean and watershed PDF generators each built their own matplotlib
`rcParams` dict from the same palette (which the watershed module already
imported from the ocean one). Any new key - a title colour, an axis tick
setting - had to be added twice, and the two had already drifted in font
policy.

`report_pdf.blueprint_rc(mono=, bundled_first=)` is now the single builder. The
two genuine differences became explicit parameters: whether monospace gets a CJK
fallback chain, and whether the bundled Noto *subset* is preferred (the ocean
report prefers it for cross-platform consistency; the watershed vocabulary
exceeds the subset, so it must prefer system fonts or matplotlib emits
missing-glyph warnings).

Both PDF suites (13 ocean + 6 watershed cases, including the zero-warning test)
pass with the shared builder.

Learned the hard way and written into ARCHITECTURE.md:
`font_subset.collect_vocab()` scans *every* CJK character in `report_pdf.py`,
so new Chinese prose there - even in a comment - fails the bundled-font coverage
guard unless the subset is rebuilt. The new docstrings are ASCII for that reason.


### Batch 22 - the run-manifest shape lives in one language (E-26)

`console.js` carried `synthesizeManifest` — a 30-line JavaScript copy of the
`run-manifest` contract — used only when `/api/run/{key}/manifest` returned 404
for an old archive. The server owns that contract everywhere else.

The endpoint now falls back to `report.manifest_from_plan(plan)`: a
manifest-shaped view built from `mission_plan.json`, marked
`"synthesized": true`, with observation/hotspot/coverage fields explicitly
`None` (not 0) so a reader cannot mistake them for measurements. The JS copy is
deleted; `console.js` 3535 -> 3505 lines and drops out of the contract business
entirely.

Three focused tests pin the fallback: only-plan → synthesized manifest, a real
manifest still wins, and neither artifact → 404.

Also in this batch: the orphan `id="ws-anim-bar"` (a container no JS reads) is
gone.

Left parked (needs a wording decision): the two *static* status chips in
`watershed.html` — `ws-conn` reads "OFFLINE READY" and `ws-maturity-chip` reads
"B/C · 物理守恒已核对"; both are hardcoded marketing copy styled as live status
and no JS ever updates them. Deleting or wiring them is a product call.


### Batch 23 - one gridded-field sampler, one advection call (E-42, E-43)

A fresh duplicate scan after the earlier batches found two survivors:

1. `wind_era5.Era5WindGrid.sample` and `stokes_drift.StokesDriftGrid.sample`
   were 35 identical lines (bilinear in space, linear in time, clamped, with the
   same nested `_interp`/`bilinear` closures), and `_build_grid_coords` existed
   twice. They serve *different* forcing paths (wind vs waves) - exactly the
   shape where someone changes one and forgets the other.
2. `recovery._advect_trajectories` and `recovery_validation.advect_truth` were
   identical wrappers over the same `transport.advect_particles(...)` call.

`flotsam_pipeline/gridding.py` now owns `sample_series()` and
`build_grid_coords()`; both grid classes delegate and their local copies are
gone. Both advection wrappers are deleted - call sites call transport directly.

`wind_era5.py` 221 -> 183, `stokes_drift.py` 255 -> 219, `recovery.py`
1082 -> 1049, `recovery_validation.py` 2124 -> 2085; ceilings lowered.


### Batch 24 - one masked-array conversion, one coast-field fixture (E-44)

Two more survivors from the duplicate scan:

1. `unstructured_io._to_float64` and `fvcom_coops._filled` were the same 12-line
   "masked array → NaN-filled float64" conversion - the exact trap the docstring
   warns about (`np.asarray` strips the mask). `unstructured_io.to_float64` is
   now public and `fvcom_coops` imports it.
2. `tests/test_analysis_planners.py` (assembled from the old monolith) carried
   **five** identical `_coast_field` fixtures, one per test class. A single
   `CoastFieldMixin` plus `pipeline_helpers.coast_field()` replaced them.

The fixture merge exposed a trap worth recording: two of the four classes
defaulted to `u_const=0.0` while the other two used `0.05`, and a body-only
duplicate scan cannot see a differing *default*. The suite caught it (a
wind-driven ensemble test collapsed to zero spread); the fix shares the builder
but keeps each class's default explicit.

`test_fvcom_coops.py`'s two unit tests for that helper now call `fcoops.to_float64`.

`test_analysis_planners.py` 2597 -> 2542, `fvcom_coops.py` 338 -> 328.


### Batch 25 - one coast-field fixture for every class that needs it (E-45)

The last large fixture duplication: 17 classes across `test_seasonal_fate.py`,
`test_beaching.py` and `test_analysis_planners.py` each carried their own
`_coast_field` (plus a `_slow_coast_field`), all building the same 51x51 field
with `lon>123` as land.

A per-file `CoastFieldMixin` delegates to the shared
`pipeline_helpers.coast_field()`; only the per-class *default current* stayed
explicit, because it genuinely differs: 0.0 for the wind-driven seasonal
classes, 0.03 for the slow trend/entropy classes, 0.05 for the planner classes,
1.5 for beaching.

That difference is exactly what a body-only duplicate scan cannot see: the first
pass gave every class the 0.0 default and three trend tests failed (a basin
destination flipped from 'outside' to 'north_sea'). The suite caught it; the
defaults are now explicit with a comment naming the trap.

`test_seasonal_fate.py` 3251 -> 2999, `test_beaching.py` 1131 -> 1120,
`test_analysis_planners.py` 2542 -> 2530.


### Batch 26 - the duplicate scan now returns zero (E-46)

All remaining fixture duplication in the legacy `test_wave_*.py` files is gone.
Shared constructors live in `tests/pipeline_helpers.py` (`uniform_field`,
`distribution_field`, `validation_result`, `recovery_twin_kwargs`,
`sample_current_field`, `patch_targets`); the wave files import them instead of
re-declaring them: `_uniform_field` x3, `_make_prob_field`/`_prior` x4,
`_make_current_field` x2, `_common` x2, `_vr` x2, `_make_dist` x2,
`_sample_field`/`_load_field` x2, `setup`/`patch_setup` x2.

Two tests were re-implementing *production* fixtures; those helpers are now
public in their owning module (`oracle_crossval.selfcheck_field`,
`opendrift_crossval.coast_field`) and the tests import them, so a change to the
selfcheck field can no longer leave a test on a stale copy.

**The AST duplicate scan (>=8-line identical bodies across files) now reports
zero groups**, down from 16 when this pass began.

`pipeline_helpers.py` 198 -> 298 lines; the eleven wave files shrink by ~180.


### Batch 27 - the scored horizon has one owner (E-25)

The "we scored skill out to 48 h" claim existed as a bare `const
SCORED_HORIZON_H = 48` inside `console.js`, with the same number restated in
README prose and `index.html`, and nothing tying the console's wording
("已评分窗口 ≤48H", "48 小时之后是外推") to the validation work behind it.

`external_validation.SCORED_HORIZON_H = 48.0` is now the authority (documented as
the longest horizon with drifter-validated skill). `report._write_manifest` ships
it as `summary.scored_horizon_h`, and `console.js` reads
`scoredHorizonH(manifest)` with a 48 fallback for archives written before the
field existed. Changing the number is now a one-line edit in Python.

Tests: `test_manifest_provenance` asserts the manifest carries the authority's
value; three mjs assertions pin `scoredHorizonH()` for a shipped value, a missing
field, and a missing manifest (the function takes an optional manifest because
the vm sandbox cannot see the const `S`).


### 收敛 (round 16)

全部高价值治理任务已闭环，其余事项要么需要产品决策、要么是纯观感 churn。
逐项证据写在 `docs/governance/AUDIT.md`（基线 → 现在的实测对比、七项属性的
落点、验证命令、残余的诚实说明）。

最终验证：全量 **1304 passed / 4 skipped / 0 failed**；导入环 0；重复实现 0 组；
16 个 schema 值各 1 处定义；6 条架构不变式 + 3 个领域守卫全绿；
`black --check` 174 文件通过。

待产品决策（未擅自实施）：E-36 / E-13 / E-33 / E-47 / E-32。


### Batch 28 - merged into `main`, and the merge exposed two dishonest guards

`governance/arch-hardening` fast-forwarded into `main` (182 files). Running the
suite **in the main checkout** — not the worktree — surfaced two guards that were
green for the wrong reason:

1. `test_cli.TestPackaging::test_single_kernel_and_wind_implementation` compared
   excluded directories against *absolute* path components. Inside a
   `.worktrees/<name>` checkout every file carries `.worktrees`, so the scan
   matched nothing and the test passed vacuously for the entire refactor. It also
   flagged its own source (which contains the symbol literals). Fixed: exclusions
   are relative to the checkout root, the checker excludes itself, and the scan
   asserts it covered >50 files (161 today).
2. Two OpenDrift end-to-end tests were skipped in the worktree (no interpreter
   there) and so never exercised the batch-26 renames; with OpenDrift available
   they failed on `_selfcheck_field` / `_coast_field`. Updated to the public
   names.

### Batch 29 - guards cannot pass on an empty corpus

Every repo-wide scan now asserts a plausible corpus before asserting absence:
import graph >90 modules (97), kernel/wind duplicates >50 files (161),
`sys.path`→`web_demo` >50 modules (79), pipeline→watershed >50 modules (79),
heavy geo/solver imports >10 modules (18), live-class date guard >50 test files
(74). Rule written into `docs/governance/README.md`.

### Batch 30 - "one implementation per concept" is now invariant 7

The duplicate scan lived in a throwaway script that each round ran by hand. It is
now `test_no_duplicate_implementations`: >=8-line function bodies compared by
docstring-insensitive AST fingerprint across `flotsam_pipeline`,
`flotsam_watershed`, `web_console`, `web_demo`, `scripts` and `tests`; any body
appearing in two files fails the build. Current state: 0 groups (16 when this
pass began).

Known blind spot, documented in the test: it compares bodies, not signatures —
the four classes that differed only in a default current parameter were invisible
to it, which is how three tests broke when the fixtures were merged.

Also fixed: `tests/test_ci_verify_job_guard.py` had a docstring with `\w` in it, emitting a
`SyntaxWarning` on every parse; it is a raw string now.


### Batch 37 - recovery validation split: experiment vs report (E-48)

`recovery_validation.py` was 2,085 lines mixing the twin experiment with ~875
lines of markdown rendering. The nine report functions (`render_report`, the
`_b*_section` renderers, `_hit_table`, `_interpret_offset`) were a clean seam:
they referenced nothing else in the module except one constant (`_CN_NUM`),
which moved with them.

| module | lines | role |
|---|---|---|
| `recovery_validation.py` | 1,178 | perturbation, twin experiment, rescoring, CLI |
| `recovery_validation_report.py` | 931 | markdown sections + `render_report` |

Three test files and the in-module call site migrated in the same commit, so the
report module is now the only place a twin report is rendered.


### Batch 38 - run_pipeline split into store / replay / cli (E-49)

`run_pipeline.py` was 1,447 lines doing four unrelated jobs: the run-directory
lifecycle (staging cleanup, archiving, root-latest promotion), offline replay,
dry-run preview, and a 271-line argparse definition, all mixed with the closed
loop orchestrator.

| module | lines | role |
|---|---|---|
| `run_pipeline.py` | 731 | the closed loop (was 1,447) |
| `run_replay.py` | 399 | offline replay, dry-run preview, `--json` summary |
| `run_cli.py` | 290 | argparse definition |
| `run_store.py` | 98 | staging → runs/ → root-latest layout |

Left one schema value in one place: `RUN_SUMMARY_SCHEMA` moved with the code that
emits it (`run_replay`), which the contract test caught immediately when the
first cut left a copy behind.

