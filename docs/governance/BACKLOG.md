# Entropy backlog

Task pool for the architecture-hardening pass. Each item is a *measured* finding
(file:line evidence), not a suspicion. Status: todo / in-progress / done
(see PROGRESS.md for the commit) / blocked:decision.

Priority is payoff/risk: items that delete duplicated logic with provable
behavioural equivalence come first.

## Kernel, tables and contracts

| id | finding | evidence | status |
|---|---|---|---|
| E-01 | Drift kernel + both wind providers existed twice (package copy + web_demo copy), held together by a byte-identical guard | web_demo/numpy_advector.py 646 L, web_demo/web/wind_era5.py 221 L, wind_climate.py 123 L, guard tests/test_pipeline.py:9468 | done (batch 1) |
| E-02 | Great-circle distance implemented 12x (9 in the package, 2 in web_demo, 1 in the demo verifier), in TWO argument orders, with TWO Earth radii (6371.0 vs 6371.0088); 5 of 9 omit the clip(0,1) so antipodal pairs yield NaN | mission_planner.py:33, external_validation.py:87, drone_simulator.py:265, recovery_siting.py:199, backtrack.py:273, ensemble.py:344, beaching_validation.py:342, beaching_trajectory_validation.py:149, windage_field_experiment.py:199, oracle_crossval.py:88, web_demo/web/app.py:257, web_demo/verify_against_parcels.py:242 | done (batch 3) |
| E-03 | capture_fraction and interception_hit_rate are BYTE-IDENTICAL bodies (30 L) - the statistical kernel exists twice | recovery.py:521-543 vs recovery_validation.py:55-85 | todo |
| E-04 | Deterministic point-set advection over a CurrentField2D implemented 3x (differ only in return shape) | recovery.py:382, recovery_siting.py:45, recovery_validation.py:88 | todo |
| E-05 | Posterior-density -> particle ensemble sampling implemented 2x (same rng.choice + divmod + jitter) | recovery.py:449 vs drone_simulator.py:70 | todo |
| E-06 | Spearman average-rank transform 2x (different algorithms) and correlation-with-undefined-guard 4x with TWO different fallbacks (0.0 vs NaN) | beaching_validation.py:428,548; recovery_validation.py:1099,1166; source_crossval.py:117; seasonal_validation.py:198 | done (batch 6: `stats.py`; found a wrong-rank bug in the copy that was in recovery_validation) |
| E-07 | OSPAR campaign orchestration copied verbatim (~65 L, incl. the same monkeypatch seams) | beaching_validation.py:663-727 vs onshore_sweep.py:193-254 | todo |
| E-08 | Grow-bbox-from-track-extent + fetch-HYCOM-archive copied 4x (validation_campaign had three of them) with identical magic numbers (1.5 deg margin, +6h tail) | validation_campaign.py:184/294/450, drogue_campaign.py:462, drogue_windage.py:260 (pre-refactor) | done (batch 13: `hycom_currents.field_for_tracks` -> `TrackField(field, bbox, t0, t1)`) |
| E-09 | Schema-check idiom split: startswith(name+'/') + version!='v1' (8x) vs exact != SCHEMA (3x) - same discipline, two upgrade semantics. Also flotsam.currents/v1 is an inline literal with no constant | plan_io.py:92, decision_trace.py:165, recovery_records.py:110, experiment_analysis.py:68, hycom_currents.py:198 | todo |
| E-10 | Markdown report scaffold re-implemented in 15 renderers (41 hand-written table separators); the missing-value placeholder drifted between em-dash, 'nan' and float('nan') | external_validation.py:451, drogue_campaign.py:783+, recovery_validation.py:905/1092, seasonal_fate.py:642, ... | done (batch 15: **fmt_opt** adopted everywhere a report can hit a missing/NaN value, plus a "no nan in rendered reports" guard. The 41 table separators stay hand-written: **rejected** — deleting an `md_table` helper would not spread complexity, each site spends 2 lines on a literal header+separator whose content is per-report, and 41 snapshot-tested renderers are not worth the churn. The substantive defect was the missing-value policy, which is now single-sourced) |
| E-11 | _MASKED_HONEST_BOUNDARY duplicated, differs only by backend name. (separation_km, the other oracle_crossval/opendrift_crossval clone, was removed in e6b2b1f) | oracle_crossval.py:415 vs opendrift_crossval.py:345 | todo |
| E-12 | Naming drift for one concept: KM_PER_DEG / M_PER_DEG_LAT / inline 111.32; REPO_ROOT two spellings; hit_rate / hit_rates / prior_hit_box70 / coverage_{level}. Distance + km-per-degree done in batch 3 (models.py keeps its literal on purpose: it is a zero-dependency contract); hit-rate naming still open | models.py:70, ensemble.py:453, recovery_records.py:252 | in-progress |
| E-36 | **Latent defect found during E-02**: `cluster_targets` passes the second point's longitude as `lat2` and latitude as `lon2` (a lat/lon swap). Fixing it changes clustering, and therefore twin-experiment numbers and every report generated from them — the pinned digest in `test_wave_bv` proves the change is observable. Kept **bug-compatible** on purpose; needs a science/product decision (regenerate reports vs keep history) | `mission_planner.py:78-88` (`min_d` computation) | blocked:decision |
| E-13 | Campaign window registry drift: us_east_shelf days=30 in one registry, days=14 in the other - a LIVE inconsistency, not just duplication | validation_campaign.py:105 vs drogue_campaign.py:308 | blocked:decision |

| E-40 | `seasonal_fate.py` had grown to 2,354 lines / 32 top-level functions spanning scenarios, climatology, spatial maps, basin transport, entropy, ensembles and markdown formatters — the last god module | flotsam_pipeline/seasonal_fate.py (pre-refactor) | done (batch 19: split into seasonal_fate (core scenarios/climatology, 1275) + seasonal_fate_maps (424) + seasonal_fate_transport (713); shared `_centered_year_slope` stays in core) |

| E-42 | Gridded-field sampling implemented twice (`wind_era5.Era5WindGrid.sample` and `stokes_drift.StokesDriftGrid.sample`, 35 identical lines incl. the nested `_interp`/`bilinear`), and `_build_grid_coords` twice | wind_era5.py:52, stokes_drift.py:74 (pre-refactor) | done (batch 23: `gridding.sample_series` + `gridding.build_grid_coords`) |
| E-43 | Two identical advection wrappers (`recovery._advect_trajectories` and `recovery_validation.advect_truth`) on top of the same `transport.advect_particles` call | recovery.py:427, recovery_validation.py:65 (pre-refactor) | done (batch 23: both deleted, call sites call transport directly) |

## Console / web layer

| id | finding | evidence | status |
|---|---|---|---|
| E-20 | Ten analysis panels = ten hand-written describeX/renderX/runX triples (766 JS L, 21% of the file) + 10 identical HTML blocks + a 510-L Python preamble copy - one responsibility implemented 30x | console.js:1105-1870, index.html:348-387, app.py:588-1818 | done (Python preamble: E-21/batch 7; JS markup + fetch: batch 10; panel registry + derived wiring: batch 11. Deliberately NOT done: the 10 index.html blocks stay declarative - generating them from JS would only move the panel titles into JS and make the page depend on script for its skeleton) |
| E-21 | Fate endpoint preamble (404 checks, month parsing, source list, six kwargs) duplicated across 10 routes; two of them were 53/54 lines identical | app.py:1246-1299 vs app.py:1377-1430 (pre-refactor) | done (batch 7: `_fate_inputs` + FateInputs; app.py 2434 -> 2206) |
| E-22 | Contour level-building .map() block copied 7x with different 'major' rules | console.js:376,2052,2214,2224,2475,2515,2533 (pre-refactor) | done (batch 9: `buildLevels(lon, lat, values, levels, isMajor)`) |
| E-23 | Imperative modal/status layer: 21 .style.display sites, 14 hand-typed className = 'upload-status ...' | console.js:3119-3357, watershed.js:814-1119 (pre-refactor) | done (batch 18: openModal/closeModal/showEl/showIcon/setStatus/setPlayIcons + watershed's setModal; 12 mjs assertions pin the states) |
| E-24 | Map-layer registry declared in 4 places (S.layers, S.visible, MODES, index.html) and already drifted (compare has no toggle; grid/ensemble missing from every MODES.layers) | console.js:35-58,3366; index.html:92-100 (pre-refactor) | done (batch 16: one `LAYERS` table derives slots, defaults, per-mode maps and the generated toggle panel; tests pin the derived maps to the old literals) |
| E-25 | JS keeps oracle copies of Python rules that have drifted: observation validation, -100 satellite sentinel, drone->round formula, 48 h scored horizon | console.js:996,3049,3467,2611 vs observation_io.py:106, satellite_io.py:46, adaptive_loop.py:276 | in-progress (round/source now shipped in run_manifest - batch 12. Remaining: the 48 h scored horizon is a product claim duplicated in README/index.html/console.js and needs one owner; client-side observation validation stays a documented pre-check) |
| E-26 | Dead code / zombie data: describeReplayStatus (deleted, batch 8), `synthesizeManifest` (a JS copy of the run-manifest contract — deleted, batch 22; the endpoint now falls back to `report.manifest_from_plan`), orphan `ws-anim-bar` container id (removed), 2 static-status chips in watershed.html (`ws-conn` "OFFLINE READY", `ws-maturity-chip` "B/C · 物理守恒已核对" render hardcoded claims and are never updated) | watershed.html:209-221 | done except the two static chips, which need a wording/product decision |
| E-27 | Run-directory scanner duplicated between the two routers | app.py:135-164 vs watershed_routes.py:96-145 (pre-refactor) | done (batch 17: `web_console/run_index.scan_runs` + per-console `describe`/`latest` callbacks; 5 unit tests pin the shared semantics) |

## Tooling, tests, repo

| id | finding | evidence | status |
|---|---|---|---|
| E-30 | CI lint is not reproducible: 'pip install black' was unpinned - black 26.1 wanted to reformat 53 files, so the lint job could not be green | .github/workflows/ci.yml lint job | done (batch 5: pinned black==26.1.0, one repo-wide reformat) |
| E-31 | tests/test_pipeline.py was a 15.3k-line monolith (49% of the test suite); dead `web_demo` sys.path bootstraps are gone (batches 1, 4) | tests/test_pipeline.py (pre-refactor); grep -l 'sys.path.insert' tests/*.py | done (batch 14: split into 9 domain files + `tests/pipeline_helpers.py`; ratchet now pins each part) |
| E-32 | pipeline_output/*.{json,md,png} are tracked AND rewritten by every run - generated artifacts churn every commit and can serve stale truth | git status after any pipeline run | todo |
| E-33 | Three version tracks coexist: ADVECTOR 0.1.0 (distribution), flotsam_pipeline 0.2.0, flotsam_watershed 0.1.0 | setup.cfg, flotsam_pipeline/__init__.py:209, flotsam_watershed/__init__.py:112 | blocked:decision |
| E-34 | Historical naming: 56 tests named after internal 'waves' (test_wave_xx), no mapping to behaviour | ls tests/test_wave_*.py | todo |
| E-35 | Modules with no production caller (test-only): prob_validation, seasonal_validation, experiment_analysis - merge targets, not deletions | grep across web_console/, scripts/, run_pipeline.py | done (batch 20: prob_validation -> ensemble, seasonal_validation -> seasonal; experiment_analysis stays - it is a real orchestrator with a CLI) |

| E-41 | Two `rcParams` builders (`report_pdf._rc` / `watershed.report_pdf._watershed_rc`) held the same blueprint style dict; any new matplotlib key had to be added twice | flotsam_pipeline/report_pdf.py:79, flotsam_watershed/report_pdf.py:48 (pre-refactor) | done (batch 21: `report_pdf.blueprint_rc(mono=, bundled_first=)`; the font-preference axis is explicit and documented) |

| E-44 | `_to_float64` (unstructured_io) and `_filled` (fvcom_coops) were the same 12-line masked→NaN conversion; test files also carried 5 identical `_coast_field` fixtures in one module | unstructured_io.py:47, fvcom_coops.py:145, test_analysis_planners.py:1837/2078/2243/2409 (pre-refactor) | done (batch 24: `unstructured_io.to_float64` public + shared `pipeline_helpers.coast_field`; per-class defaults preserved explicitly) |

| E-45 | 17 test classes across three domain files each carried their own `_coast_field` / `_slow_coast_field` builder, identical except for the default background current | test_seasonal_fate.py (15 copies), test_beaching.py, test_analysis_planners.py (pre-refactor) | done (batch 25: per-file `CoastFieldMixin` -> `pipeline_helpers.coast_field`; per-class defaults explicit) |
| E-46 | Legacy `test_wave_*.py` files carried their own fixtures: `_uniform_field` x3, `_make_prob_field`/`_prior` x4, `_make_current_field` x2, `_common` x2, `_vr` x2, `_make_dist` x2, `_sample_field`/`_load_field` x2, `setup`/`patch_setup` x2, and two that re-implemented production helpers | tests/test_wave_*.py (pre-refactor) | done (batch 26: all in `pipeline_helpers`; the two production fixtures are now public in their owning modules. **AST duplicate scan: 16 -> 0 groups**) |
| E-47 | Two static status chips in `watershed.html` render hardcoded claims ("OFFLINE READY", "B/C · 物理守恒已核对") styled as live status; no JS ever updates them | watershed.html:209-221 | blocked:decision |

## Needs a product decision (do not act unilaterally)

1. E-13 - which 'days' value is correct for us_east_shelf (30 or 14)?
2. E-36 - fix the lat/lon swap in `cluster_targets` (correct science) and
   regenerate the pinned twin digest + affected reports, or keep the current
   numbers for continuity with published results?
3. E-33 - one version track: rename the distribution, align versions, or keep
   the three tracks deliberately (the PyPI name 'flotsam' is taken).
4. web_demo/ - keep as a minimal demo (current state: de-duplicated, imports
   the package) or remove it once the console covers the same story.
5. E-32 - are the root pipeline_output/ artifacts part of the published
   contract (docs link to them), or should only pipeline_output/runs/<ref>/
   stay tracked?
