> **Versioning note (2026-12-14).** The repository's only earlier git tag is
> `v0.1.0`. The `0.2.0` / `0.2.1` sections record development milestones that
> were never separately tagged; `0.3.0` is the first version whose surfaces
> (`flotsam_pipeline/_version.py`, `CITATION.cff`, both READMEs, the banner)
> are aligned and which the release workflow can build. Installable
> distribution: `flotsam-drift` (PyPI publication still pending trusted
> publishing).

## [Unreleased]

### Added

- **Investigation-platform layer (Wave CA): a spatio-temporal entity graph turns
  archived runs into a queryable evidence chain — "where did this recovery zone
  come from" becomes a single graph query, not file-by-file archaeology.** (CA1):
  `entity_graph.py` (stdlib sqlite3, zero new dependencies) loads a run's
  existing versioned artifacts (run-manifest / decision-trace / mission-plan /
  recovery-plan / source-attribution) into a local SQLite property graph —
  sources, rounds, sorties, zones, attributions and observations become
  vertices; edges (`EMITTED_BY`, `ROUND_OF`, `SORTIE_OF`, `ZONE_OF`,
  `ATTRIBUTED_BY`, `OBSERVED_AT`) tie them to the run. Loading is post-hoc and
  idempotent, zero changes to the pipeline; missing artifacts are recorded as
  `data_gaps` honestly, never fabricated. New contract `flotsam.entity-model/v1`.
- **Suspect-transit shortlist: backtracked cone × AIS ship-track intersection —
  an enforcement-grade investigative lead (not legal evidence)** (CA2):
  `backtrack_2d_trajectory` exposes the backtrack's per-step time series (same
  physics, same no-beaching boundary, bitwise-identical endpoints — BQ/BR
  contracts intact), and `ais_intersect.py` intersects it with caller-provided
  AIS tracks (`{mmsi, track:[{t,lon,lat}]}`, source-agnostic: GFW /
  MarineCadastre / commercial exports). Per-ship contact scoring = Gaussian
  distance weight × speed factor (stationary platforms down-weighted, not
  zeroed — an anchored vessel can still be a discharger); ships with zero
  contacts stay off the list, `verdict: no_contact` returned honestly. New
  contract `flotsam.ais-intersection/v1`. Honest boundaries: the cone has no
  diffusion term; AIS gaps > `max_gap_h` (default 3 h) are never interpolated
  across (a ship's continuous presence between fixes is not fabricated);
  proximity is an investigative lead for human review, not proof of anything.
- **Cross-source evidence chains: archived observations are loaded into the
  entity graph and classified by source (drone ≥0 / satellite −100 per the W11
  adapter / unattributed <0)** (CA3): CA1 had conservatively (and wrongly)
  treated observations as upload-only inputs — in fact `run_manifest.json`
  archives every observation; the loader now ingests them directly (a real
  3-round run loads all 191) and `zone_evidence_chain` reports the
  observation-source composition ("who gave us this evidence").
- **Round-level provenance: sorties carry the adaptive-loop round they flew**
  (CA4): optional `Sortie.round` (None → key omitted, bit-identical old
  artifacts) stamped by the loop, serialized in mission-plan/v1, consumed by
  the entity graph (sortie→round edges close the last data gap); new runs
  stamp `[1,1,2,2]` and the gap disappears.
- **EVIDENCE CHAIN console panel (CA5) + suspect-transit panel (CA6)**: click a
  recovery-zone row → map focus + full evidence chain (zone, run, per-round
  decisions with sortie counts, attribution honestly marked "未溯源" when the
  run didn't enable `--attribute-source`, observation-source composition);
  the BACKTRACK panel gains an AIS box — paste tracks, intersect with the
  backtracked cone, ships render in-line. Verified by node assertions only
  (no-image rule).
- **Timeline playback round annotation (CA9)**: observation markers are colored
  by round/source (r1–r4 band / satellite ring / unattributed gray) and the
  timeline gains per-round span bars. Round inference
  (`drone_id // (n_drones/n_rounds) + 1`) was validated to match the decision
  trace's per-round counts exactly (79/68/44 on the real 3-round run) — an
  inference, not a guess. Also fixed a real wiring bug: `summary.n_drones` is
  the *total* fleet, not the per-round count.
- **Contract read-back for the CA-layer contracts (CA8)**: source-attribution /
  entity-model / ais-intersection gained strict `*_from_dict` readers (unknown
  schema / version / missing fields / normalization → ValueError), closing the
  contracts.md rule that "parsers reject unknown versions" — until now these
  three had no parser at all, so a future v2 would have been swallowed silently.
- **Release readiness (CB1–CB3)**: the PyPI preconditions audited and fixed —
  wheels no longer bundle `tests/` (a stale 3.4 GB `advector-0.1.0/` build
  residue and a stale `build/lib/` copy were masking every packaging fix; both
  removed after a full-tree audit showed zero divergence), MANIFEST.in no longer
  glob-swallows the 2.3 GB ocean-data `.nc` files (sdist build used to time out
  at 600 s), fonts are packaged (`*.otf` was missing from package_data),
  dependencies split (pyopencl/dask/tqdm → new `gpu` extra — `import
  flotsam_pipeline` loads zero ADVECTOR modules, verified and guarded by test;
  ghost `wget` dependency removed; core deps gained lower bounds), and
  `--currents glorys` reaches the production CLI (loader was AJ2/AU1-validated
  but unreachable; ECCO fallback shares the hycom semantics). See
  `docs/RELEASE_READINESS.md` for the full ready/blocked/decision checklist.

- **BT's evidence-quality annotation now covers the human-in-the-loop offline
  replay path — real crews who fly the plan and upload observations get the same
  weak-zone flag as the simulation paths (capability, default-off)** (Wave BX):
  BT wired `evidence_ratio` into the twin and the production *simulation* path,
  but the offline replay (RFC 0002 mode 3: a real crew flies the exported
  `mission_plan.json` and later uploads observations) was left out — yet uploaded
  observations carry the same sensor false alarms, so the residual-false-zone
  risk applies to real crews too. BX closes the gap: `_run_offline_replay` now
  passes the evidence params to `plan_recovery` when `--replay-false-alarm>0`
  and the archived plan is loaded (`--replay-plan`, i.e. the crew actually flew
  it), so `recovery_plan.json` carries `meta.zone_evidence` with effort computed
  from the archived flight track. Default `--replay-false-alarm=0` = no
  annotation, bit-identical; `--no-replay-plan` (no track → no effort) also
  skips it. Honest boundary: the replay assimilation still models false alarms at
  a fixed p_fa=0.05; aligning it with the operator-supplied
  `--replay-false-alarm` is pre-registered follow-up. Validation
  (`tests/test_replay_zone_evidence.py`, 3 tests): annotation present when enabled+plan,
  absent by default, absent without plan. 1100 passed.

- **The 8th residual-false-zone filter direction is falsified — weighting
  detections by survey-vs-transit does not separate false from true zones; the
  "filter the false zone out" line is now comprehensively closed (NEGATIVE
  RESULT, no code shipped)** (Wave BW): BU diagnosed that the residual false zone
  is reinforced by transit false alarms, which suggested a candidate fix:
  classify each detection as on-target (survey — its grid cell is in the
  detecting sortie's `target_cells`) vs off-target (transit), and down-weight
  transit detections in assimilation. The pre-registered discriminator is
  falsified on the pinned synthetic field (p_fa=0.05 + Δ36 km, seeds 1/4/7): the
  false zones' supporting detections are 0.64–0.84 transit, but the *true* zones'
  are 0.69–1.00 transit — overlapping, and true zones are often MORE
  transit-dominated (exploration rounds detect true zones in transit too).
  Down-weighting transit would therefore hurt true zones as much as or more than
  the false one; no safe threshold exists. This is the 8th falsified direction
  (after isolation, recency, per-detection count, forward source-overlap,
  backtracked-source consistency, zone count-magnitude, effort-normalized rate),
  and it closes the filter line comprehensively: under the current observation
  contract the residual false zone is inseparable from a sparse true zone. BT's
  evidence-quality annotation (human down-weighting) remains the mitigation; the
  boundary stays open. Honest-boundary item 6 updated.

- **The residual false zone's self-reinforcement is transit-driven, not
  re-survey-driven — breaking the loop via EIG retargeting is falsified; the BT
  evidence annotation remains the honest mitigation (NEGATIVE RESULT, no code
  shipped)** (Wave BU): BS closed the observation-level filter surface and BT
  shipped the mitigation; BU pre-registered the next attack: the false zone
  persists because it gets *re-confirmed* each round (Bayesian log-odds
  accumulate), so if the reinforcement came from EIG-directed re-survey of
  already-confirmed cells, making the EIG planner skip confirmed cells
  (conf≥0.7) should starve it. The intervention experiment (twin p_fa=0.05 +
  Δ36 km, seeds 1/4/7) shows **zero effect** — baseline and intervention both
  yield 假区3/真区12 — and instrumentation reveals why: rounds 2–3 are
  *exploration* rounds (`explore_fn`), so `select_eig_targets` is never called
  and the EIG-skip is a no-op by construction. The real mechanism, traced on
  seed 1: the false zone's 6 cells are overflown in round 1 (2 cells in
  `target_cells`, 5 detection events), then in rounds 2–3 they receive 2 + 12
  further detection events **with zero `target_cells` hits** — i.e. the drones
  reinforce the false zone by *transiting* it en route to exploration targets,
  dropping false alarms along the flight path. `target_cells` only records
  survey legs, so the reinforcement is invisible to target accounting but
  unambiguous in the per-round observation record. Breaking this would require
  rerouting exploration flights around the false zone — which the system cannot
  do safely, because (per BS) it cannot distinguish a false zone from a sparse
  true zone, and exploration is what locates the plume in the first place. The
  loop-breaking direction is closed; the residual false zone stays an open
  boundary with BT's evidence-quality annotation as the current mitigation.
  Honest-boundary item 6 updated with the mechanism; no production behavior
  changes.

- **Evidence-quality annotation on recovery zones — the residual false zone is now
  honestly *flagged* for operators instead of silently risked; the mitigation BS
  pre-registered (not a solution, and labeled as such)** (Wave BT): BS proved no
  observation-level filter can safely remove the residual false zones (sparse true
  zones sit at the same false-alarm floor as false zones). BT ships the
  genuinely-different mechanism BS pre-registered: instead of deleting zones,
  annotate each with how strongly its detection evidence exceeds the false-alarm
  floor, so a professional operator can deprioritize weak zones rather than be
  silently misdirected (~1 of 5 zones at the calibrated rate).
  - **The metric**: `evidence_ratio = (zone detection events / survey effort) /
    p_false_alarm`. False alarms land at p_fa per sample along the flight path, so a
    pure-false zone's effort-normalized detection rate sits at the floor (ratio ≈1);
    a dense plume core's rate far exceeds it (ratio ≫1). Survey effort replicates the
    drone simulator's sampling exactly (same haversine R=6371, sample interval,
    cruise speed), so the floor is physically meaningful.
  - **Pre-validation** (twin p_fa=0.05 + Δ36 km, seeds 1/4/7): dense true zones sit
    at ratio 4.8–10.3, while false zones and sparse true zones both sit at
    0.76–1.29. The annotation cleanly flags the dense cores as reliable and the weak
    zones as uncertain — but (inheriting BS) it cannot separate sparse-true from
    false. This is a mitigation (surface uncertainty for human judgment), not a
    solution (no auto-deletion); the honest-boundary text says so explicitly.
  - **What ships**: `recovery.compute_zone_evidence` (metric + effort model);
    `plan_recovery` gains opt-in evidence params (`evidence_observations` /
    `evidence_plans` / `evidence_p_fa`, default None = bit-identical) that attach
    `meta["zone_evidence"]` (per-zone n_events/tot_count/effort/detection_rate/
    evidence_ratio + the p_fa floor + an operator note). Wired into the twin
    (`run_twin_experiment`, attached when `sensor_false_alarm>0`, exposed as
    `out["zone_evidence"]`) and the production simulation path (`run_pipeline`,
    attached when `--sim-false-alarm>0`) so `recovery_plan.json` carries it for
    operators. Absent when no false alarms are modeled (no floor → nothing to
    flag). Offline-replay mode (uploaded observations, no flight track) cannot
    compute effort — pre-registered follow-up.
  - **Validation** (`tests/test_recovery_zone_evidence.py`, 8 tests): metric formula + guards
    (effort=0→ratio 0, p_fa=0 raises); plan_recovery integration (present when
    enabled, absent by default = bit-identity); twin wiring (present at p_fa>0,
    absent at 0); capability pin (some zone exceeds the floor in every seed).

- **Residual false zones are observationally inseparable from sparse true zones —
  two more filter candidates falsified at the detection-evidence level; the
  boundary stays open (NEGATIVE RESULT, no filter shipped)** (Wave BS): BQ
  established that transport-based filters cannot remove the residual false zones
  (forward overlap BO, backtracked-source consistency). BS tests whether the
  *observation record* can — a false alarm is not real pollution and has no
  transport history, so the detection evidence itself is the only remaining attack
  surface. Two pre-registered discriminators are falsified:
  - **Count magnitude (zone level)**: false alarms are injected with count=1, so
    a zone whose supporting detections are *all* count=1 looks like a pure
    false-alarm cluster. But the confusion matrix (p_fa=0.05, seeds 1/4/7,
    confirmed cells clustered at 15 km) shows "all supporting detections count=1 →
    drop" removes all 3 false zones yet **wrongly deletes 5–6 of 7–8 true zones** —
    sparse plume cells also only ever produce count=1 (particles are consumed on
    detection and the plume periphery is thin). A filter that deletes more true
    zones than false ones is not viable.
  - **Effort-normalized detection rate**: false alarms land at p_fa per sample
    point along the flight path, so a false zone's detection rate per unit survey
    effort should sit at the false-alarm floor. Measured exactly that: false zones
    cluster at rate ≈ p_fa = 0.05 (0.04–0.10 across seeds). But 4–5 sparse true
    zones occupy the same band (0.02–0.08) — sparse plastic yields a detection
    rate only slightly above the false-alarm floor. Only the 2–4 densest
    plume-core zones stand clearly above (0.12–0.52). A rate-threshold filter
    still misdeletes 4–5 of 7–8 true zones.
  - **The unifying root cause**: a sparse true cell's detection rate is only
    marginally above the false-alarm rate, so at the observation level it is
    indistinguishable from a false zone; only the dense plume core is
    observationally distinct. Seven filter directions are now falsified (isolation,
    recency, per-detection count, forward overlap, backtracked-source consistency,
    zone count-magnitude, effort-normalized rate). The residual false zone stays an
    open boundary, honestly flagged for human review.
  - **What ships**: diagnosis only. `run_twin_experiment._artifacts` gains `plans`
    (the per-round mission plans; the hook stays default-off — bit-identical when
    `return_artifacts=False`) so survey effort can be computed; the report's
    honest-boundary item 6 records both falsifications. No filter code is added.
    A genuinely different mechanism is pre-registered but not shipped unvalidated:
    (a) an evidence-quality annotation on recovery zones (surface each zone's
    detection-rate-vs-floor so an operator can deprioritize weak zones rather than
    auto-delete), and (b) breaking the revisit self-reinforcement loop.

- **Source attribution (溯源) wired into the production pipeline — the BQ
  capability becomes a real artifact for operators, not just a twin diagnostic**
  (Wave BR): BQ validated and shipped `attribute_confirmed_plume`, but only into
  the validation twin (`run_twin_experiment.attribute_source`). BR wires it into
  the production `run_pipeline` so a government/professional user actually gets a
  source-attribution deliverable:
  - **`--attribute-source` (default off)**: after the agentic loop locates the
    plume, the confirmed posterior cells (confidence ≥ 0.7) are integrated
    backwards along the current field for the prediction window using the *same
    physics as the forward prior* (windage 0.02 + this run's wind field +
    Stokes), and the endpoints are mass-weight-matched to the region's registered
    source catalog within 25 km. The result is written to
    `source_attribution.json` (new versioned contract
    `flotsam.source-attribution/v1`, via `backtrack.attribution_to_dict`),
    archived into `runs/<key>/`, promoted into the root latest layout, and
    surfaced in the `--json` run summary (top-level `source_attribution` +
    artifact path). The dry-run preview lists the artifact when the flag is set.
  - **Why default off (honest boundary)**: the production regime — ERA5 wind,
    Stokes drift, and dynamic river release (release times spread over the
    window) — differs from the twin's calibration regime (climate wind, static
    release). BQ validated the numerics and the twin regime; shipping the
    production regime as the default before validating that bridge would be the
    self-congratulation the project guards against. The capability is one flag
    away; making it default is pre-registered pending production-regime
    validation. When off, no artifact is produced and every existing artifact is
    bit-identical (`source_attribution.json` was added to `LATEST_ARTIFACTS`,
    which both archive and promote copy only `if src.exists()` and stale-delete,
    so an off run correctly leaves it absent).
  - **Validation** (`tests/test_source_attribution_pipeline.py`, 5 tests): `attribution_to_dict`
    contract (None→None, full fields, optional context omitted); an end-to-end
    offline production run with `--attribute-source` writes a schema-correct
    artifact whose fractions + unattributed sum to 1 and appears in the `--json`
    summary; a default run produces no artifact (bit-identity).

- **Automatic source attribution (溯源) via reverse-advection backtracking — the
  located plume is traced back to its release sources; BO's forward-overlap
  direction stays dead, and backtracking is validated as a capability but
  explicitly NOT shipped as a false-zone filter** (Wave BQ): the user goal asks
  for "自动定位溯源" — not just finding the pollution but attributing it to its
  origin. BO (Wave BO) falsified the forward plume-overlap approach (24 h
  advection disperses plumes into noise-level overlap; false alarms poison the
  attribution evidence). BQ pre-validates and ships the *reverse* direction:
  - **Method**: after the agentic loop locates the plume, take the confirmed
    posterior cells (confidence ≥ 0.7), integrate them **backwards** along the
    current field for the prediction window (same physics as the forward prior:
    windage 0.02 + climate wind), and mass-weight-match the backtracked endpoints
    against the registered source catalog. This is the inverse of "plume drifts
    from source to decision time," so the endpoints return to the release
    location. New `backtrack.attribute_confirmed_plume(dist, field, sources,
    t_end, duration_h, …)` does this one-stop; `attribute_sources` gains an
    optional `weights` argument so attribution fractions are **mass-weighted**
    (weight = posterior density), i.e. "what fraction of the pollution *mass*
    came from each source" (weights=None reproduces the old equal-per-point
    behavior bit-for-bit).
  - **Pre-validation (the evidence, not vibes)**: in the offset-source twin
    (Δ≈36 km, p_fa=0.05), true-plume confirmed cells backtrack to the *true*
    (offset) source at median ≈18 km (13/18 within 25 km). A realistic-field
    round-trip (forward 24 h with windage → backward 24 h) recovers each yangtze
    source to <1 km — the backward midpoint integrator exactly inverts the
    forward advection, confirming the windage physics pairing and land-mask
    boundary.
  - **Catalog-error honesty**: attribution radius is 25 km (matched to the
    backtracking uncertainty), not the legacy 50 km — 50 km would wrongly absorb
    a source offset by 36 km into the nominal catalog (misattribution). With the
    correct catalog the twin attributes cleanly (≈0% unattributed, multi-source
    split reported, no forced single dominant); with the catalog offset 36 km the
    backtracked endpoints localize the true sources *outside* the catalog →
    ~60% unattributed. The system thus reports "the current catalog cannot
    explain this pollution" — a genuine catalog-error / missing-source signal —
    instead of hard-assigning to the wrong source.
  - **Wiring**: `run_twin_experiment` gains `attribute_source` (default False =
    bit-identical, no key emitted). When on, it records `source_attribution`
    (per-source mass fractions, unattributed, dominant source, backtracked-cell
    count) in the output and meta. The report gains a BQ section (both catalog
    regimes) and honest-boundary item 6 is updated.
  - **Honest boundary (pre-registered, NOT shipped)**: cell-level backtracking
    separates true plume from false alarms, but a zone-level "backtracked-source
    consistency" filter is **not viable** — with multiple real sources plus
    ≈30 km backtracking uncertainty, true zones also sit far from any given
    source (baseline true zones backtrack to *different* sources 89–96 km apart),
    so a consistency criterion would delete real zones. BQ therefore delivers the
    溯源 capability only; the residual false zone remains an open boundary
    awaiting a different mechanism.
  - **Validation** (`tests/test_source_attribution.py`, 10 tests): mass-weighting
    correctness + weights=None backward-compat + shape-mismatch raise +
    all-zero-weights honesty; `attribute_confirmed_plume` attributes a confirmed
    blob to its upstream source (not a distant one) and returns None with no
    confirmed cells; realistic-field windage round-trip <1 km; twin integration
    (key present when on, absent by default, otherwise bit-identical).

- **Cost-model optimal asset count: turns the BH evidence curve into an actual
  deployment decision — the system can now say "deploy k booms" or "not worth
  it, deploy none" instead of always filling top_k** (Wave BP): BH (Wave BH)
  delivered a truth-free evidence curve — for each asset count k, the expected
  capture fraction `capture(k)` — and calibrated it as a reliable *relative*
  proxy (Pearson 0.86). But it stopped at the curve; nothing turned it into a
  decision. BP closes that gap, delivering the "low-cost" half of the
  passive-recovery goal:
  - **Method**: `recovery.optimal_asset_count(tradeoff, radius_km,
    value_cost_ratio)` computes the net benefit `net(k) = ρ·capture(k) − k` for
    k = 0..K (k=0 = deploy nothing, net=0) and returns `k* = argmax net(k)`.
    `ρ = V/c` is the single **dimensionless** value-to-cost ratio — the value of
    intercepting the whole confirmed mass divided by the cost of one asset. Only
    the ratio matters for the decision, so BP takes one user-supplied number and
    invents no absolute currency amounts (avoiding an arbitrary-economics
    false-positive). Ties break to the smaller k (same net benefit, lower cost —
    the conservative/low-cost choice). Also returned: the full net-benefit curve
    and the marginal net benefit `ρ·Δcapture − 1` per asset (for a concave curve
    k* is exactly where the marginal crosses zero).
  - **Why k=0 matters**: a cleanup planner that always deploys top_k wastes
    assets where interception isn't economical. With k=0 in the choice set, the
    recommendation honestly reports "not cost-effective here" when even the first
    asset's expected interception value is below its cost.
  - **Wiring**: `plan_recovery` gains `value_cost_ratio` (default None =
    bit-identical). When set with `expected_interception=True`, it records
    `meta["asset_recommendation"]` (per-radius k*). `run_twin_experiment` threads
    the parameter and self-attests it in meta. The report's BH section gains a
    "部署决策 (BP)" table: for each capture radius R and a sweep of ρ, the
    recommended k* — the deployment rule, shown without presuming any absolute
    costs (the operator reads off their own ρ).
  - **Validation** (`tests/test_recovery_asset_count.py`, 13 tests): argmax correctness on a
    hand-computed concave curve; k* non-decreasing in ρ; boundaries (tiny/zero ρ
    → k*=0, huge ρ → k*=K, empty tradeoff or missing radius → k*=0, negative ρ
    raises); concave-curve k* equals the marginal crossing; tie-break to smaller
    k; and plan_recovery integration (recommendation present when the ratio is
    set, absent — meta unchanged — when it is not).

- **Source attribution via forward plume-overlap fails pre-implementation
  validation — the BN pre-registered fix direction is not viable as-is; the
  residual false zone stays an open boundary (NEGATIVE RESULT, nothing
  shipped)** (Wave BO): BN pre-registered source attribution / transport
  consistency as the mechanism to remove the residual false zones. Before
  writing any production code, BO validates the core assumption offline and
  finds it does not hold:
  - **The test**: for the p_fa=0.05 + Δ≈36 km arm (BM fix on, seed 1), build the
    decision-time plume of each of 49 source hypotheses (the nominal source at
    offset 0 plus the exploration offset ring), and score each by its overlap
    (dot product) with the confirmed posterior mass. If attribution worked, the
    argmax would sit near the true source offset (+0.3,−0.2, ≈36 km) and its
    plume would cover the true zones but not the false one.
  - **Measured**: all 49 overlaps are noise-level (0.0076–0.0098) and poorly
    separated; the argmax is offset (−0.00,−0.15) (≈17 km), far from the true
    source, which is not even in the top 5. Worse, the argmax hypothesis's plume
    gives the **false zone high mass (0.037) while two true zones get zero** —
    filtering zones by the attributed source would *keep* the false zone and
    *delete* real ones. Shipping this would have been the exact false-positive
    trap the project guards against; the pre-check caught it.
  - **Why it fails (the deeper lesson)**: forward plume footprints from nearby
    candidate sources are diffuse and overlapping after 24 h of advection, so a
    single decision-time snapshot cannot sharply attribute the source. And false
    alarms corrupt the attribution evidence itself — they make the wrong-prior
    (nominal-source) region look "detected," so the nominal hypothesis is never
    falsified. Reverse-advection backtracking is a remaining candidate but is
    unvalidated and likely insufficient (the false zone back-tracks to the
    nominal source, which is a legitimate catalog entry).
  - **What ships**: only a correction — the report's honest-boundary item 6 is
    updated to record the failed pre-validation and keep the residual false zone
    an open boundary pending a different mechanism. No attribution code is added,
    so there is nothing to regression-test; the evidence is preserved here and in
    the boundary text so the naive approach is not re-attempted.

- **Residual false zones after the BM fix cannot be removed by any local
  zone/cell statistic — diagnosis falsifies three candidate fixes and
  re-registers source attribution as the correct mechanism (NEGATIVE RESULT,
  no removal logic shipped)** (Wave BN): BM restored *finding* the true plume
  under false alarms (R10 0→0.439 at the calibrated rate), but left an open
  boundary — recovery plans still mix in spurious zones. BN measures that
  boundary precisely (fixed seeds) instead of guessing at a fix, and finds the
  simple fixes don't work:
  - **The measured boundary**: at the calibrated false-alarm rate p_fa=0.05 with
    the Δ≈36 km wrong prior and the BM fix on, **every seed (1/4/7) emits exactly
    one recovery zone with <50 truth particles within 25 km** (seed 1: 0 truth;
    seed 4: 16; seed 7: 21) while the no-false-alarm baseline emits zero. So the
    residual false-positive rate at the calibrated rate is one misdirected zone
    per run — not catastrophic like pre-BM (all zones false), but real: ~1 of 5
    cleanup crews would be sent to near-empty water.
  - **Three candidate local discriminators, each falsified by evidence**:
    1. *Isolation* — the residual zones are multi-cell clusters (4–7 confirmed
       cells), not isolated single cells, so "drop isolated confirmed cells"
       (the BL pre-registered direction) cannot touch them.
    2. *Recency / round timing* — the residual zones are re-detected in rounds
       2–3, not abandoned round-1 fossils; false alarms keep landing as drones
       revisit or transit, so the zones self-reinforce rather than decay.
    3. *Count signature* — false alarms are always count=1 while dense-plume
       detections can be count≥2, but truth particles are consumed on detection,
       so true zones also degrade to count=1 on revisit; a "no count≥2 → drop"
       rule would wrongly delete real zones (measured: true zones with 146 and
       2263 nearby truth particles had zero count≥2 observations).
    The assimilation already weights count correctly per detection
    (`eff_count=min(count,5)`); the failure is accumulation of many count=1
    false alarms on revisited cells, which per-detection discounting cannot
    defeat.
  - **What ships (diagnosis infrastructure, not a fix)**: `run_twin_experiment`
    gains `return_artifacts` (default False = bit-identical). When True it
    attaches `_artifacts` = {posterior `dist`, per-zone `zones_raw`
    (n_cells/mass_fraction/confidence), decision-time truth coords, and the full
    observation list} — the shared substrate for this diagnosis and the next wave.
    The report's honest-boundary item 6 is rewritten to record the residual
    boundary and to **correct the fix direction**.
  - **Corrected pre-registered fix direction (NOT shipped this wave)**: source
    attribution / transport consistency — use the located (dominant) plume
    cluster to infer the winning source hypothesis, then discount recovery zones
    that are only explained by rejected source hypotheses. This is precisely the
    溯源 (source-tracing) capability the project goal requests, so the next wave
    delivers a core feature and the false-zone cleanup together. Until it lands,
    the honest-boundary section keeps high-false-alarm + large-source-error
    recovery plans flagged for human review.
  - **Wiring**: tests `tests/test_residual_false_zone_shape.py` (4 tests) pin the artifacts
    contract (default-off, field presence) and pin the residual boundary as
    current behavior — baseline emits zero off-truth zones, calibrated p_fa
    emits ≥1 per seed, and every residual zone is multi-cell (so isolation is
    provably useless). Written so a future source-attribution wave must
    explicitly invert the residual-zone assertion to close it.

- **False-alarm-robust exploration trigger: spatial concentration is the one
  signal false alarms cannot forge — restores localization under the BL
  catastrophic false-positive regime** (Wave BM): BL (previous wave) found that
  false alarms × a wrong prior collapse R10 from 0.499 to 0.000 and fabricate a
  complete fake pollution map, and pre-registered the fix direction (make the
  exploration trigger posterior/spatial rather than a raw detection count). BM
  ships that fix and validates it against the same dose-response:
  - **The discriminator**: a real plume's detections are spatially correlated —
    they cluster into a dominant confirmed mass. False alarms are spatially
    independent — they scatter. Measured on the BL arms: real-plume confirmed
    cells give largest-cluster mass fraction (dominance) 0.44–0.56; pure
    false-alarm confirmations give ≤0.26. False alarms can forge "nonzero
    observations" and even "scattered confirmations", but they cannot forge a
    dominant cluster. That asymmetry is the fix's physical basis.
  - **Method**: `adaptive_loop` gains `confirmation_dominance(dist, conf_target,
    cluster_radius_km)` — greedy distance-clusters the confirmed cells
    (`confidence ≥ conf_target`, same clustering as `recovery.identify_recovery_zones`)
    and returns (largest-cluster mass / total confirmed mass, n_confirmed).
    `run_adaptive_loop` gains `explore_false_alarm_robust` (default False = BC
    behavior, bit-identical) and `dominance_min` (default 0.35). When enabled,
    the exploration trigger becomes a **strict superset** of the old one: explore
    if this round had zero detections **OR** the confirmed cells are spatially
    scattered (dominance < dominance_min, i.e. no dominant cluster → "true plume
    not found"). `dominance_min=0.35` is the midpoint between the measured real
    (0.44) and false (0.26) bands with ~0.09 margin on each side — not a free
    knob. Production (`run_pipeline`, bayes+eig) enables it.
  - **Pre-registered criterion and measured values** (same BL arms: Δ≈36 km
    offset source, 4×3 swarm, seeds 1/4/7, BE production flags): H1 — at the
    calibrated rate p_fa=0.05, R10 restored to ≥70% of baseline and above the
    random null. **Measured 0.439 = 88% of baseline (0.499), > null 0.135 —
    PASSES.** p_fa=0.10: R10 0.292, above null. p_fa=0.20 (=4× calibrated):
    R10 0.001, still below null — **fails, and is recorded as an honest
    boundary, not papered over.** Baseline (p_fa=0.0) is bit-identical with the
    flag on vs off (strict-superset guarantee; the clean path is untouched).
  - **Honest remaining boundaries (NOT closed this wave)**: (a) the extreme dose
    p_fa=0.20 still defeats the trigger — the fix is calibrated-rate-robust, not
    arbitrary-dose-robust; (b) mechanism-2 false-zone cleanup is only partially
    addressed — the true plume is now found, but scattered false confirmations
    still add spurious recovery zones (at p_fa=0.05 the true zone carries only
    ~8% of confirmed mass across 5 zones). Closing (b) needs the second
    pre-registered half: spatial-corroboration confirmation (an isolated single
    count=1 observation may not confirm a cell alone). Both stay in the report's
    honest-boundary section.
  - **Wiring**: validation report gains a BM section (before/after comparison
    against the matched BL arms; `--no-bm` disables). Tests:
    `tests/test_false_alarm_exploration_fix.py` (5 tests) — unit-pin `confirmation_dominance`
    (no confirmed cells → 0; one concentrated cluster → ≈1; four isolated cells
    → 0.25), end-to-end **invert the BL vulnerability test** (same Δ36 km +
    p_fa=0.05 + seed=1: with the fix, exploration fires, true detections >0, and
    R10 beats the random null), and pin baseline bit-identity (p_fa=0.0 on vs
    off). The BL test that asserted the blindness remains as the regression
    record of the pre-fix behavior.

- **False-alarm × wrong-prior intersection is a catastrophic false-positive
  failure — the system fabricates a complete fake pollution map (NEGATIVE
  RESULT, not fixed this wave)** (Wave BL): every recovery twin from BA to BK
  ran with `DroneSpec.p_false_alarm=0.0` — the Wave-AW false-alarm injector
  was never enabled in recovery validation, even though the assimilation layer
  *assumes* `p_fa=0.05` and the EIG planner hardcodes `0.05`. More importantly,
  the prior false-alarm validations (AW/AX) all ran with a **correct prior**
  (real-data loop, prior overlaps truth — "all 5 recovery zones sit on truth
  cells"), and the wrong-prior robustness (BB/BC/BK) all ran with **no false
  alarms**. The **intersection** — false alarms + source-localization error —
  was never tested, yet it is the most common real scenario. BL closes that gap
  offline and finds a cliff, not a slope:
  - **Method**: `run_twin_experiment` gains `sensor_false_alarm` (default 0.0 =
    bit-identical to all historical waves). When >0 it sets the false-alarm rate
    on all three layers at once — simulator injection (`DroneSpec.p_false_alarm`),
    assimilation model (`p_false_alarm`), and EIG planner (`p_false_alarm`) — so
    the system is calibrated to its own injected rate (clean test of the Bayesian
    false-alarm model). `DroneSimulator` gains an `n_false_alarms` counter
    (diagnostic self-attestation; false alarms remain indistinguishable in the
    Observation contract, as they must). Meta self-attests
    `{sensor_p_detect, sensor_false_alarm, sensor_false_alarm_assimilated,
    n_false_alarms_injected}`.
  - **Pre-registered dose-response and measured values** (Δ≈36 km offset source,
    4×3 swarm, twin seeds 1/4/7, BE production flags — matched to BJ/BK):
    | p_fa | obs | false alarms | true detections | credited cells p≥0.5 | zones | R10 | vs baseline |
    |---|---|---|---|---|---|---|---|
    | 0.00 | 92 | 0 | 92 | 8 | 2.3 | 0.499 | 100% |
    | 0.05 | 113 | 113 | 0 | 26 | 5.0 | 0.000 | 0% |
    | 0.10 | 294 | 294 | 0 | 45 | 5.0 | 0.000 | 0% |
    | 0.20 | 600 | 600 | 0 | 47 | 5.0 | 0.000 | 0% |
    Criteria (fixed before running): H1 — at the calibrated rate p_fa=0.05, R10
    ≥70% of baseline and detections still credited in ≥2/3 seeds; H2 — every
    dose stays above the random null. **Both FAIL at the first dose.** R10 falls
    off a cliff from 0.499 to 0.000 the moment false alarms reach the calibrated
    rate, and stays at 0.000 for all higher doses (3/3 seeds each).
  - **Mechanism (two reinforcing failures)**:
    1. *Exploration is blinded.* BC's escape-from-blindness trigger is "this
       round had zero detections" (`sum(o.count)==0` in `adaptive_loop`). False
       alarms make every round non-zero, so exploration never fires and the swarm
       stays parked on the wrong prior, 36 km from the true plume — true
       detections stay at 0 for the whole run.
    2. *False confirmations are fabricated.* False alarms land on the offset
       prior's support, where a single detection pushes an already-nonzero cell to
       p≈1.0. At p_fa=0.05, 26 of 36 detection cells are "credited" (p≥0.5), all
       in the wrong region; the recovery planner then emits 5 zones, none on the
       true plume. The system doesn't fail to find the plume — it **fabricates a
       complete fake pollution map** and would send cleanup crews to empty water.
  - **Why the Bayesian false-alarm model didn't save it**: the assimilation layer
    discounts each individual detection by `p_fa=0.05` correctly, but (a) the
    exploration trigger reads the raw detection count, not the posterior, and
    (b) EIG re-flies the same high-information cells, so false alarms accumulate
    on fixed cells and cross the confirmation threshold. Per-detection likelihood
    discounting cannot defeat the combination of false alarms + revisit feedback +
    a wrong prior.
  - **Relationship to AW/AX (complement, not contradiction)**: AW/AX proved
    false alarms are suppressed **when the prior is correct** (false-alarm share
    of confirmed mass 0.13%); BL proves they are fatal **when the prior is
    wrong**. All prior false-alarm validation assumed a correct prior and never
    superposed source-localization error — two individually survivable stressors
    produce a catastrophic false positive together.
  - **Pre-registered fix direction (NOT shipped this wave; to be validated in
    BM)**: make the exploration trigger posterior-based (surveyed region failed
    to form a concentrated confirmation → treat as "true plume not found" →
    explore), and/or require spatial corroboration for confirmation (an isolated
    single count=1 observation may not confirm a cell alone). The fix must pass
    this same dose-response — at p_fa=0.05, R10 restored to ≥70% of baseline and
    recovery zones back on the true plume — before it ships. Until then, the
    report's honest-boundary section states plainly that passive-recovery plans
    are **not credible** in the realistic regime of source-localization error +
    sensor false alarms.
  - **Wiring**: validation report gains a BL section (default dose-response
    p_fa=0/0.05/0.10/0.20 × seeds 1/4/7; `--no-bl` disables). Tests:
    `tests/test_false_alarm_prior_interaction.py` (4 tests) pin the infrastructure (default-off
    bit-identity, injection + counter, three-layer meta self-attestation) and pin
    the failure mechanism as the current behavior — the vulnerability test asserts
    the blindness (exploration never fires, true detections collapse to 0) and is
    written to be **inverted by the BM fix**, so that fix's landing is an explicit,
    reviewable test change.

- **Prediction-window transport error tested: the agentic survey still
  localizes the plume even when the prior itself is wrong — but it is the
  more fundamental stress, costing observation efficiency and hit rate**
  (Wave BK): BJ broke the circular-twin critique for the *recovery* stage
  (truth advected with the perturbed field only from decision time, so the
  prior and the localization stayed perfect). But in reality the same
  current-forecast error also acts on the *prediction window* — the truth's
  advection from source to decision time — which means the prior's forecast
  of the decision-time distribution is itself wrong. This is the more
  fundamental failure mode: it attacks localization directly (wrong prior →
  the swarm must re-search), not just the recovery geometry. BK closes it
  offline with the same perturbation machinery:
  - **Method**: `run_twin_experiment` gains `truth_transport_error_prediction`
    (default False = BJ regime). When True and `truth_transport_error_ms`>0,
    BOTH the truth generation (source→decision time) and the recovery
    advection (decision time→horizon) use the same perturbed transport field;
    prediction, assimilation, and intercept advection stay nominal. The only
    variable vs the matched BJ arm is whether the prediction window is
    perturbed. Meta self-attests the flag (forced False when amplitude=0).
  - **Pre-registered dose-response and measured values** (Δ≈36 km offset
    source, 4×3 swarm, twin seeds 1/4/7, single perturbation realization
    seed 101, BE production flags — matched to BJ for direct comparison):
    | arm | obs mean | max detection p | R10 mean | vs baseline |
    |---|---|---|---|---|
    | baseline A=0.00 | 92 | 1.00 | 0.499 | 100% |
    | BJ recovery A=0.10 | 92 | 1.00 | 0.453 | 91% |
    | BJ recovery A=0.20 | 92 | 1.00 | 0.390 | 78% |
    | BK full A=0.10 | 43 | 1.00 | 0.463 | 93% |
    | BK full A=0.20 | 18 | 1.00 | 0.338 | 68% |
    Criterion (fixed before running): at A=0.10, BK must escape blindness
    (detections fully credited, max posterior presence p≥0.5) in ≥2/3 seeds
    and keep R10 ≥50% of baseline — **passed (maxp=1.00 in 3/3 seeds, R10
    93%)**. At A=0.20 R10 falls to 68% (still far above the random null —
    not blind).
  - **Honest reading**: the prior misalignment collapses observation counts
    (92→43→18) because the survey must re-search from a wrong prior — but
    the agentic exploration (BC's alternative-source hypotheses) still drives
    the swarm onto the true plume and every detection is fully credited
    (maxp≈1.0): localization is robust. The cost is real, and BK is *worse*
    than recovery-only BJ at matched amplitude (68% vs 78% at A=0.20):
    prediction-window error hurts localization efficiency, which then
    propagates into recovery. Robust ≠ unaffected.
  - **Boundaries**: the perturbation is a frozen systematic-error scenario
    (not random time-varying); BK applies the same truth-transport error to
    both windows (the realistic case), but true cross-source transport
    (GLORYS vs HYCOM) and stochastic time-varying error still need online
    data.
  - **Wiring**: the BJ report section now renders both tables (BJ
    recovery-only and BK full-pipeline) with a joint interpretation;
    `main()` runs the BK arms (A=0.10/0.20 × seeds 1/4/7,
    `truth_transport_error_prediction=True`; `--no-bk` disables). Tests:
    `tests/test_twin_prediction_window.py` (3 tests) pin the isolation self-attestation
    (prediction flag changes truth generation → observation counts differ
    from the matched BJ arm; flag inert at amplitude=0) and the localization
    robustness floor (A=0.10 wrong prior still escapes blindness and beats
    the random null).

- **Cross-transport robustness validated: the recovery mobility prediction
  degrades gracefully under realistic current-forecast error — the
  circular-twin critique is now broken for the recovery stage** (Wave BJ):
  every twin from BA through BH advected truth and prediction with the
  *same* current field — the system had never been tested under transport-
  model error, the single largest false-positive risk (a system validated
  only against itself). The report's own honest-boundary section flagged
  this as open work requiring online data. BJ closes it offline:
  - **Method**: `perturb_transport_field` builds "nominal field +
    divergence-free synthetic eddies" (streamfunction construction —
    ∇·(u,v)≡0, so no artificial convergence/divergence; 3 random modes,
    40–120 km mesoscale wavelengths, frozen in time = systematic
    forecast-error scenario; normalized to a target RMS amplitude; NaN
    land mask preserved). `run_twin_experiment` gains
    `truth_transport_error_ms` / `truth_transport_error_seed` (default 0 =
    bit-identical to all historical waves): when >0, ONLY the truth's
    forward advection from decision time uses the perturbed field —
    prediction, assimilation, and intercept advection stay on the nominal
    field. Survey observations are bit-identical across arms (truth is
    frozen at decision time), so the experiment isolates the recovery
    mobility-prediction stage.
  - **Pre-registered dose-response and measured values** (Δ≈36 km offset
    source, 4×3 swarm, twin seeds 1/4/7 × 2 perturbation realizations,
    BE production flags; plume-band RMS current ≈0.22 m/s; 12 h drift
    error = A × 43.2 km per m/s):
    | A (m/s) | drift error | R10 mean | vs baseline |
    |---|---|---|---|
    | 0.00 | 0 km | 0.499 | 100% |
    | 0.05 | ≈2 km | 0.464 | 93% |
    | 0.10 | ≈4 km | 0.426 | 85% |
    | 0.20 | ≈9 km | 0.347 | 70% |
    | 0.40 | ≈17 km | 0.249 | 50% |
    Criteria (fixed before running): at A=0.10, R10 ≥70% of baseline —
    **passed (85%)**; at A=0.20, ≥50% of baseline and above the random
    null — **passed (70%, ~4× null P95 0.082)**. Even at A=0.40 (~2× the
    regional RMS current — an extreme error), R10 remains >2× the random
    null: no collapse, the operational tolerance limit is not reached at
    realistic error magnitudes.
  - **Honest reading**: robust ≠ unaffected. Degradation is real,
    monotone, and approximately linear in A (no cliff); R=15 km absorbs
    more drift error than R=10 km (geometric). Operational implication,
    stated in the report: the capture-radius tier of a recovery plan
    should match the error level of the current forecast feeding it.
  - **Boundaries**: only recovery-stage (mobility-prediction) transport
    error is tested; prediction-stage transport error, time-varying error
    (the perturbation is frozen), and true cross-source transport
    (GLORYS vs HYCOM) remain open — the latter still needs online data.
  - **Wiring**: validation report gains a BJ section (default compact
    matrix A=0/0.10/0.20 × seeds 1/4/7; `--no-bj` disables); the full
    5-amplitude curve above is the pre-registered record. Tests:
    `tests/test_twin_transport_robustness.py` (6 tests) pin the perturbation-field
    properties (amplitude normalization, divergence-free, NaN
    preservation, determinism), the isolation self-attestation
    (observations unchanged, interception changed), and the robustness
    floor (A=0.10 still beats the random null).

- **Coverage-aware "re-concentration" (BE candidate c) investigated and
  REJECTED — the late-round track overlap is concentrated plume
  re-sampling, not wasted redundancy; offsetting revisit lines to cover
  "new water" moves the sensor off the plume and hurts interception**
  (Wave BI): BE had pre-registered candidate (c) — a coverage-aware
  exploitation signal to recover the posterior concentration that BA lost
  when whole-cell non-detections were honestly diluted — "without
  re-introducing the fiction." BI ran the diagnosis and the pre-registered
  cost-controlled counterfactual, and settled it the honest way:
  - **Diagnosis 1 (where the mass went)**: after a Δ≈36 km, 4×3 twin, the
    posterior mass decomposes as ~45% on detection cells (p≥0.5), only
    ~7% on searched-empty cells (already pushed down, median p≈0.01), and
    ~46% on never-searched cells. So the "lost concentration" is NOT
    searched-empty cells retaining mass (the honest negative evidence is
    working) — it is prior residual on cells the survey has not reached.
    There is nothing to re-weight.
  - **Diagnosis 2 (cell selection is not the lever)**: the EIG targeter
    still scores under the whole-cell observation model, but a
    coverage-aware EIG (expected new coverage discounted by accumulated
    swath) ranks the targets almost identically — Spearman 0.994, top-20
    overlap 20/20 across seeds — because accumulated coverage is only
    ~5–15%. Coverage-aware target *selection* changes nothing.
  - **Diagnosis 3 (the overlap is real but concentrated)**: rasterizing
    the actual tracks at 250 m shows cross-round overlap of 6.6% in round
    2 but 29.8–62.5% in round 3 — later rounds partly re-fly earlier
    lines. The tempting reading: "wasted redundancy, offset the lines to
    cover new water."
  - **Pre-registered counterfactual (the decisive test)**: H_geometry —
    offsetting already-flown latitude rows by one swath width (0.5 km)
    increases new coverage ≥20% and improves R=10 km interception in ≥5/7
    seeds with no seed regressing >2pp; H_null_geometry — no change.
    Cost-controlled by construction (same 4×3=12 sorties, same line
    lengths, same flight km). Measured (Δ≈36 km, seeds 1–7): **0/7 seeds
    improved ≥3pp; 3/7 regressed >2pp** (R=10 km e.g. 0.486→0.340,
    0.480→0.341, 0.511→0.376), and total new coverage actually fell
    ~2.4%. H_geometry rejected.
  - **Mechanism (why it backfired)**: 100% of the revisited EIG targets
    (cov_cum>0) sit in "confirmation rows" — a ±1 latitude band containing
    a p≥0.5 detection cell. Late-round revisits are not redundant search
    of empty water; they are concentrated re-sampling of the known plume,
    which is exactly what localizes it. Offsetting the lines moves the
    swath off the high-posterior cells, detections collapse (observations
    e.g. 110→59, 63→57, 58→48), and interception follows.
  - **Verdict (anti-false-positive)**: do NOT ship coverage-aware line
    offset, and do NOT attempt to "recover" BA's concentration by
    amplifying negative evidence — that concentration was partly built on
    the whole-cell overconfidence BE removed. The honest residual
    diffuseness is prior mass on un-searched cells, addressable only by
    more survey effort (BF's parallel swarms) or more intercepts (BH's
    tradeoff curve), not by re-weighting. A secondary finding, documented
    but not fixed: overlapping passes are accumulated as independent in
    `cov_cum`/negative evidence (union would be exact), but the effect is
    ≤0.036 nat per cell — 0.26% of the detection-evidence cap — negligible.
    No code change to the planning or assimilation layer; this entry
    exists so the "offset the lines to cover new water" improvement is
    not re-discovered and shipped later.

- **Posterior expected interception: a ground-truth-free, production-usable
  cost-vs-interception proxy — validated, not assumed** (Wave BH): BG
  rejected sub-cell localization and identified *intercept count* as the
  honest lever for recovery. But count raises the operationally decisive
  question — "how much more do we intercept if we deploy one more boom?" —
  which the twin hit rate cannot answer in production, because production
  has no ground truth. BH makes it answerable, and then proves the answer
  is trustworthy before shipping it:
  - **Implementation** (`recovery.py`): `_sample_posterior` draws particles
    from the assimilated posterior density (same sampling protocol as
    `GroundTruthField.from_probability_field`: cell-density-weighted choice
    + ±half-cell jitter; grid resolution read from the field, not
    hard-coded); `_advect_trajectories` advects them forward from the
    decision time along the same current field (full trajectories,
    deterministic, windage matched to the intercept points);
    `expected_interception_tradeoff` advects ONCE and then scores the
    expected capture fraction for the first *k* intercept points × a
    capture-radius sweep. `plan_recovery` gains an opt-in
    `expected_interception` flag (default **False** → production pays no
    extra advection cost) storing the curve in
    `meta["expected_interception_tradeoff"]` with JSON-safe string radius
    keys (round-trip through `recovery_to_json`/`recovery_from_json`
    verified).
  - **Twin wiring** (`recovery_validation.py`):
    `run_twin_experiment(expected_interception=True)` additionally records
    the truth-side capture for the same (k, R) pairs
    (`expected_interception_truth`), so the proxy is calibrated against
    reality inside the twin; the validation report gains a BH section with
    the cost-vs-interception table and the calibration statistics.
  - **Pre-registered calibration criterion and measured values**
    (deterministic, offline; Δ≈36 km offset source, seeds 1–7,
    R=5/10/15 km, n=21 pooled (k, R) samples): Pearson(posterior, truth) =
    **0.86**, Spearman = **0.84** — above the ≥0.7 bar, so the posterior
    expectation is a valid RELATIVE ranking / cost-tradeoff proxy.
    Expected capture is **monotone non-decreasing in boom count k** across
    seeds 2/4/7 (the tradeoff curve is well-behaved: an operator can pick
    the boom count at the marginal expected gain). The proxy is
    **conservative at large radius** (≈0.3–0.5× truth at R=15 km — the
    safe direction: it under-promises interception rather than overselling)
    and **noisy at small radius** (0.4×–7× at R=5 km). Hence the honest
    positioning, stated in-code and in the report: a tool for relative
    comparison and cost tradeoff, NOT an absolute interception promise.
  - **Why conservative**: the assimilated posterior is a smoother, more
    diffuse object than the ground-truth filament; spreading the same mass
    over more cells lowers the fraction that passes close to any single
    intercept. The correlation survives because the posterior still sits on
    the right transport pathway.
  - **Tests**: `tests/test_twin_expected_interception.py` (9 tests) pins the robust structural
    facts, not single-seed lucky values: capture fraction is monotone in
    the intercept set (union argument); posterior sampling is confined to
    the density support, deterministic, and empty-posterior-safe;
    `plan_recovery` default stays tradeoff-free (cost protection) and the
    opt-in curve is structurally sound and monotone in k; JSON round-trip
    preserves the curve; and an end-to-end Δ36 km twin asserts (k, R)
    alignment, large-radius conservatism, and Spearman ≥ 0.7.

- **Sub-cell recovery-zone localization tested and REJECTED — the apparent
  gain was an intercept-count confound; centroid placement validated as
  near-optimal at low boom counts** (Wave BG): BE had pre-registered
  candidate (b) — recovery zones sit on 10 km cell-centers while detections
  are known to sub-km, so anchoring zones on the actual detection points
  "should" sharpen interception at small capture radii. A geometric audit
  confirmed the premise is real (detections sit 1.3–4.9 km off cell-center,
  median, across seeds 1–7 at Δ≈36 km), but two pre-registered
  counterfactuals then settled the question the honest way:
  - **Uncontrolled counterfactual**: replacing the 1–2 zone intercepts with
    the full set of advected detection points (5–25 intercepts) lifted
    R=10 km from ~0.03–0.23 to ~0.13–0.33 and R=15 km from ~0.13–0.47 to
    ~0.27–0.56. A real lift — but it is *more booms in the water*, not
    better placement. The naive "sub-cell precision = better recovery"
    reading would have mis-attributed a cost increase as a localization
    win.
  - **Cost-controlled counterfactual (the decisive test)**: keeping the
    intercept COUNT fixed (one per zone) and re-anchoring each zone on its
    count-weighted detection centroid changed nothing meaningful —
    R=2.5/5/10/15 km moved within ±0.01–0.03 across seeds, and was
    *slightly worse* on several. The zone mass-centroid is already the
    near-optimal single-point placement for a diffuse plume: a 1.3–4.9 km
    sub-cell nudge lands inside the shallow local-density gradient and buys
    no capture.
  - **Verdict (anti-false-positive)**: do NOT ship sub-cell detection
    anchoring — it would add complexity for zero cost-controlled benefit.
    No code change to the recovery layer; this entry exists so the
    confounded version of this "improvement" is not re-discovered and
    shipped later. The honest lever the investigation surfaced is
    *intercept count*, not placement precision: interception is limited by
    deploying 1–2 booms against a filament that has spread over tens of km.
  - **Pre-registered next candidate (BH)**: a posterior-based
    expected-interception score — posterior mass within R of each advected
    intercept. It is computable WITHOUT ground truth (unlike the twin hit
    rate), so it works in production, and it exposes the cost-vs-interception
    tradeoff so an operator can choose the boom count with evidence instead
    of a fixed `top_k`. **Delivered and calibrated in Wave BH (see entry
    above): Pearson 0.86 / Spearman 0.84 vs truth, monotone in boom count,
    conservative at large radius.**

- **Swarm-size dose-response at matched sortie budget: parallel beats
  sequential** (Wave BF): the production twin hard-coded `n_drones=2` —
  an unexamined assumption with no evidence behind it. Since the goal is
  *low-cost* passive recovery, the operationally decisive question is:
  given a fixed sortie budget, spend it as **many drones × few rounds**
  (parallel search) or **few drones × many rounds** (sequential
  confirmation)? BF makes this testable and then measures it:
  - **`n_drones` parameter** on `run_twin_experiment` (default 2 = the
    production baseline, fully backward compatible), threaded into
    `DroneSpec.n_drones`; `n_drones < 1` raises `ValueError` before any
    field is loaded.
  - **Cost self-attestation**: the twin result now carries
    `total_sorties` (Σ per-round sorties) and `total_flight_km` (Σ
    per-round flight distance), and `meta` records `n_drones` — the
    dose-response cost basis is reported by the system, not reconstructed
    externally.
  - **Pre-registered competing hypotheses**: *H_parallel* — a larger
    swarm tests more hypotheses per round, reaching first contact faster
    and gathering richer evidence per assimilation cycle; *H_sequential*
    — the confirmation loop needs sequential rounds (detect → revisit →
    confirm), so a 6×2 shape with only 2 rounds should be handicapped.
  - **Measured (deterministic, offline; Δ≈36 km offset source, matched
    ~12-sortie budget, seeds 1–7, BE production flags on)**: 2×6, 4×3
    and 6×2 **all** escape blindness 7/7, believe their detections 7/7
    (max detection-cell presence ≥ 0.5), and beat the wrong prior at
    R=15 km 7/7 — but interception diverges sharply: **4×3 and 6×2 reach
    R=15 km plan ≈ 0.64–0.66 while 2×6 manages only ≈ 0.13–0.47**. 6×2
    even converges early (10 sorties actually flown, mean flight distance
    1615 km vs ~1859 km for 2×6) — the most cost-efficient shape. Fixed-
    rounds corroboration (Δ≈36 km, seed 7, 3 rounds): 2/4/6 drones yield
    3/58/104 detections — parallel coverage directly multiplies per-round
    evidence, the mechanistic root of the hit-rate split. **H_parallel is
    supported; H_sequential is not** (2 rounds suffice when each round is
    information-rich).
  - **Honest reading**: this is a twin-experiment finding under the
    synthetic-field / offset-source regime, not yet a field-validated
    fleet policy; the production default stays `n_drones=2` (the assumed
    platform), and the parameter + self-attested cost are shipped so an
    operator with more airframes can make the parallel case with their
    own budget. The recommendation the evidence supports: *if you have
    more drones, fly them in parallel rather than stretching the same
    sorties across more sequential rounds* — better interception at equal
    or lower flight distance.
  - **Tests** (`tests/test_swarm_size_dose_response.py`, 3): `n_drones<1` guard; fixed-
    rounds parallel-coverage advantage (4 drones strictly more detections
    than 2 at equal rounds) with cost self-attestation consistency
    (`total_sorties ≤ n_drones×rounds`, `total_flight_km > 0`, `meta`
    records `n_drones`); matched-budget end-to-end (4×3 R=15 km plan
    strictly beats 2×6, both escape blindness / believe detections /
    beat the wrong prior). Only robust directions are pinned — no single-
    seed lucky hit-rate values.
  - **Fixed (discovered while making the suite green): river forcing
    mutated the shared region registry.** Running the full suite made the
    four blind-regime twin E2E tests (BC/BD/BE/BF) fail with
    `n_observations == 0` — yet each passed in isolation. Bisection traced
    the pollution to `run_pipeline.main()`: `sources = region.sources`
    held references to the very `ReleaseSource` objects stored in the
    module-level `REGIONS` dict, and the river-dynamic branch then wrote
    `src.release_times = ...` and `src.strength *= mult` **in place**.
    Because `get_region` returns those same objects, every later consumer
    in the process inherited staggered release times and a scaled strength
    (measured 1.0 → 0.7808), which changed the twin's prior (18 → 22
    non-zero cells) and silently blinded exploration. This is not just a
    test-isolation nuisance: the web console runs pipelines in-process, so
    repeated runs would compound `strength *= mult`. Fix: `main()` now
    takes a defensive `dataclasses.replace` copy of `region.sources`
    before the river branch mutates them. Pinned by a regression test
    (`TestReplayPipelineCLI.test_river_forcing_does_not_mutate_shared_
    region_sources`) that mocks precipitation to force the river path and
    asserts the registry's strength/release_times are untouched — it fails
    without the fix and passes with it. Full suite: 1020 passed, 2
    skipped (pre-existing environment skips), 0 failed.

- **Observation-geometry honesty: swath-scale negative evidence,
  detection-kernel conservation, and spread exploration** (Wave BE):
  the BD honest boundary — "even at ε=0.1 the detection cells' presence
  probability only reaches ~0.1; later sorties' non-detections still
  erode detection cores" — was traced to three independent observation-
  geometry fictions, each fixed and each pre-registered before
  evaluation:
  - **Swath-scale negative evidence (`swath_scale_nondetect`)**: the
    non-detection likelihood assumed a *whole-cell* observation
    (−ln((1−p_d)/(1−p_fa)) ≈ −1.34 nat per sortie) and `surveyed_mask`
    stamped every waypoint ±1 cell (9 cells, ~900 km²) as "surveyed" —
    while a 500 m swath crossing a 10 km cell actually observes ~5%.
    Negative evidence was over-issued by ~2 orders of magnitude: later
    unrelated sorties eroded detection cores, and never-swept cells were
    falsely "confirmed". Fix: `swath_coverage` computes the per-cell
    covered fraction *f* from actual track geometry (segments sampled at
    ~swath spacing; a lone waypoint contributes one sensor frame); the
    non-detection LLR is diluted to ln((1−p_d·f)/(1−p_fa·f)) (f=1
    recovers the whole-cell formula exactly); the surveyed mask tightens
    to cells the footprint actually crosses; and the confidence gate is
    coverage-weighted (update_count += f), so a 5% look no longer counts
    as a full confirmation. **Honest semantic change**: false-alarm
    falsification becomes a *search-geometry* problem — a single-point or
    single-line re-flight carries only ~f·(p_d−p_fa) nat; rapid
    falsification requires a lawn-mower full-coverage re-survey. AW's
    "10 single-point re-flights refute a count-5 false alarm" rested on
    the whole-cell fiction and is honestly weaker under BE (pinned by
    test: 4 full-coverage sweeps refute to p<0.5; 10 single-point passes
    leave p>0.9).
  - **Detection-kernel conservation (`conserve_kernel_mass`)**: the
    detection Gaussian kernel (σ≈1 km) on the coarse 10 km grid lost
    evidence whenever a detection fell off cell-center — twin measurement
    showed detections offset 1.9–3.2 km depositing only exp(−d²/2σ²)≪1 of
    their log-odds at the nearest node, so detection-cell posteriors
    depended on sub-cell position (a discretization artifact; the BD
    "detections dismissed" reading was partly this). Fix: normalize the
    kernel over its window (Σ weights = 1), conserving total evidence at
    the nearest node; a detection exactly at cell-center is a no-op, so
    the legacy result is bit-identical there (pinned by test).
  - **Spread exploration + coverage veto**: under BE the confidence gate
    is coverage-weighted, so a single sweep never reaches the "resolved"
    band and the explorer's old confidence-based hypothesis veto went
    silent — weight-order greedy then degenerated to *ring-order
    clumping* (all budget on the innermost hypothesis ring; Δ≈36 km
    permanently blind, measured 0 obs). Fix: when the posterior carries
    `swath_coverage_cumulative`, the explorer vetoes hypotheses by
    cumulative coverage (≥ threshold) ∧ low presence, and selects patches
    farthest-first (maximin over swept ∪ chosen anchors) — under weak
    evidence the optimal parallel-search policy is spatial spread, not
    clumping. Legacy posteriors (no coverage field) keep the old greedy
    path bit-for-bit.
  - **Measured (deterministic, offline; ε=0.1, both BE flags on)**:
    Δ≈36 km@6 — **7/7 seeds escape blindness** (n_obs 5–25), detection
    cells reach posterior presence **0.97–1.0** (BD boundary was ~0.015;
    pre-registered criterion p≥0.5 met), the single recovery zone sits on
    a count-3 confirmed detection cell, and the closed loop beats the
    (wrong) prior at every radius; R=15 km beats the random-P95 null in
    6/7 seeds on the synthetic field (the BC-era win was 3/7 and carried
    by a 0.1%-mass padding zone — the BE win is authentic and more
    robust). Δ≈12 km: detections now believed (p 0.99–1.0 vs 0.09–0.12),
    verdict unchanged (prior still wins — honest negative result stands).
    **BA cost (honest)**: diluting non-detections means surveyed-empty
    cells are no longer falsely confirmed-empty, so BA concentrates less
    (R=10 km plan 0.612→0.530 on the archived field; R=15 km robust
    0.657→0.652); BA also acquires a small bounded ε-sensitivity (the
    weak negative evidence no longer washes out the prior-floor
    difference) — the BD bit-identity guardrail is replaced by a
    bounded-effect guardrail. This is the price of removing the
    whole-cell overconfidence BA partly relied on; the blind regime (the
    source-attribution goal) needs the dilution.
  - **Production wiring**: `run_pipeline --swath-scale-nondetect /
    --conserve-kernel-mass` (both default-on, bayes + replay paths),
    self-attested in `loop_config` (AX/AZ contract tests updated); twin
    defaults aligned on. New self-attestation: per-detection-cell
    posterior presence (`detection_cell_presence`) in the twin result and
    report, and explorer `selection_mode` / `cov_falsify_threshold`.
  - **Pre-registered next-wave candidates**: (a) swarm-size dose-response
    (matched total-sortie budget 2×6 vs 4×3 vs 6×2 across seeds) — the
    deferred BD item, directly serves the low-cost swarm goal — **done in
    Wave BF (parallel beats sequential at matched budget)**; (b)
    sub-cell detection localization (a detection currently spreads over
    the whole cell; concentrating it along the swept footprint would
    sharpen recovery-zone placement) — **tested in Wave BG and REJECTED:
    at fixed intercept count the centroid is already near-optimal, and the
    uncontrolled gain was an intercept-count confound**; (c) BA
    re-concentration under honest evidence (a coverage-aware exploitation
    signal to recover BA's lost concentration without re-introducing the
    fiction) — **tested in Wave BI and REJECTED: the posterior is already
    concentrated on detection cells, the late-round track overlap is
    concentrated plume re-sampling (100% of revisits are confirmation
    rows), and a cost-controlled line-offset counterfactual improved 0/7
    seeds and regressed 3/7**. All three BE candidates are now closed with
    evidence.

- **Anti-false-positive audit of the BC win, recovery truncation tried
  and rejected, and ε-contaminated robust priors** (Wave BD): a
  per-zone attribution audit of the BC Δ≈36 km winning scenario —
  exactly the self-congratulation check the BC result demanded — found
  the win was not what the BC narrative claimed, traced the defect to
  the assimilation, and shipped a principled fix:
  - **BC win attribution corrected**: zone-level hit decomposition
    showed zone #4 — carrying **0.1% of confirmed mass** — alone
    contributed 19.8/28.0/32.5 of the 19.9/28.5/37.0 pp at R=5/10/15 km;
    the exploration-confirmed zones contributed ~nothing to
    interception. The 2 detections landed on the truth plume's
    *northern filament* (truth centroid lat 30.76, plume spanning
    29.75–31.75), and the detection cells' posterior presence
    probability was ≈0.0000: the assimilation **dismissed the real
    detections as false alarms** (zero-support prior odds floor 1e-4 =
    −9.2 nat vs +2.7 nat per detection, then further eroded by later
    sorties' non-detections). Recovery zones were built on survey
    confidence (conf ≥ 0.7), not presence — "survey evidence pulled the
    posterior toward truth" (BC CHANGELOG) was false; the verdict's
    numbers stood, but the causal story did not. Escaping blindness
    (n_obs > 0) remains robust and real.
  - **Recovery truncation tried and rejected (negative result)**: BB's
    pre-registered hypothesis "near-zero-mass padding zones waste
    intercept slots" was implemented (`plan_recovery(mass_coverage=)`:
    keep zones by descending mass until cumulative confirmed-mass
    coverage ≥ target or top_k; self-attested in meta via
    n_zones_available/n_zones_kept/mass_coverage_achieved) and
    measured: at Δ≈36 km@6 rounds the truncation **collapsed the win**
    (R=15 km: 37.0% → 4.5%, verdict WIN → blind-regime failure) — the
    padding zones carried the interception because one sat on the truth
    filament; BA lost 6.3 pp at R=5 km; Δ≈12 km neutral. Pre-registered
    decision rule (ship only if no scenario worsens) not met → default
    stays 1.0 (legacy behavior); the parameter ships tested for
    explicit operator use. Revised mechanism: under sparse detections,
    confirmed mass ≠ truth distribution, and low-mass zones provide
    spatial diversity the sparse evidence cannot.
  - **ε-contaminated robust prior (`prior_robustness`)**: the dismissal
    defect fixed at its root. The prior field is a model output (source
    inventory × transport) and can be wrong — exactly the offset
    scenarios. Pure model priors assign zero-support cells odds 1e-4,
    so detections contradicting the prior are mathematically discarded
    as false alarms — losing precisely the most valuable evidence when
    the model is wrong. Fix: odds = (1−ε)·odds_model + ε·baseline_odds
    ("with probability ε the model is wrong overall"), a standard
    ε-contamination robustification; ε=0 is bit-for-bit the old
    behavior. Measured (deterministic, offline): **BA bit-identical**
    at ε=0.1 (detections there sit on high-prior cells); Δ≈12 km
    neutral (≤0.2 pp drift, negative verdict unchanged); Δ≈36 km@6
    win improves monotonically in ε (R=15 km plan: 37.0/39.7/41.8/45.1%
    at ε=0/0.05/0.1/0.2) and the truncation collapse disappears at
    ε≥0.05 (confirmed mass now follows detection evidence). Production
    wiring: `run_pipeline --prior-robustness` (default 0.1, bayes +
    replay paths), self-attested in `loop_config` (AX/AZ contract
    tests updated); twin default aligned to 0.1.
  - **AW false-alarm guarantees preserved**: they were designed at
    ε=0, which stays the assimilation default parameter; a new test
    pins falsifiability *at* ε=0.1 (a false-alarm cell is still pushed
    back below p<0.05 by five independent zero-detection re-flights).
  - **Honest boundary (pre-registered next wave)**: even at ε=0.1 the
    detection cells' presence probability only reaches ~0.1 — later
    sorties' non-detections still erode detection cores, because the
    non-detection likelihood assumes a whole-cell observation while a
    swath pass observes ~5% of a 10 km cell. Swath-scale negative
    evidence (diluted non-detection likelihood) is the pre-registered
    follow-up; until then the Δ≈36 km win is strengthened but still
    partly carried by filament geometry rather than fully
    evidence-confirmed zones.
  - Tests: 13 new (`tests/test_recovery_truncation_prior_robustness.py`) — truncation policy
    contract + plan_recovery meta self-attestation, ε-contamination
    bit-compat/zero-support lift/detection-not-dismissed regression/
    validation guards/false-alarm falsifiability at ε>0, and twin E2E
    pre-registrations (ε=0.1 win survives truncation; BA bit-identical
    under ε). AX/AZ loop_config contracts updated for the new
    self-attested key; AZ replay bit-parity re-anchored to the
    production ε.

- **Source-hypothesis exploration: escaping the blind regime** (Wave
  BC): BB proved the pure-exploit loop is *totally blind* when truth
  sits outside the prior support (Δ≈36 km: 0 observations, blind-regime
  failure). Root cause is mathematical, not incidental: EIG → 0 as
  p → 0, so any exploit-only criterion can never reach truth outside
  the prior's support, and the loop broke on the first zero-observation
  round. BC adds the agentic source-attribution behavior the project
  exists for: "the prior said mass should be here, but we found
  nothing → generate and test alternative source hypotheses":
  - **Pre-registered hypothesis space** (`exploration.py`): candidate
    source misplacements discretized isotropically in km space — radii
    {0.15, 0.25, 0.35, 0.45}° (≈14–50 km) × 12 directions = 48
    hypotheses, longitude steps cos(lat)-corrected. Radii are a prior
    over *plausible systematic source error*, not tuned to any truth.
    Each hypothesis advects the whole shifted source inventory with the
    **identical transport physics** of the prediction (same current
    field, windage 2%, climate wind) to the decision time.
  - **Patch-based deep-sweep targeting** (`_select_patch_targets`):
    search-operations doctrine instead of cell sampling — each sortie
    sweeps one hypothesis's plume footprint as a contiguous patch (top
    cells by mass), patches separated ≥20 km so the swarm covers
    distinct hypotheses, resolved/land cells excluded. Rationale found
    by iteration (recorded below): a single survey line covers ~5% of a
    10 km cell, so scattered cell sampling has almost no detection
    depth; a deep sweep either hits with dozens of detections or
    constitutes strong falsification of that hypothesis.
  - **Hypothesis falsification weighting**: surveyed-empty cells
    (confidence ≥ 0.5 with low posterior presence probability) are veto
    evidence; a hypothesis's weight = (1 − vetoed mass fraction)^4 —
    one line through an occupied plume cell expects ~10+ detections, so
    zero detections there is near-exclusionary. Exploration focus
    converges round by round onto hypotheses compatible with all
    negative evidence; if every hypothesis is vetoed the explorer
    degrades honestly to uniform union search. Degrades gracefully with
    assimilators lacking `posterior_presence_prob` (no falsification).
  - **Loop integration** (`run_adaptive_loop(explore_fn=...)`): a round
    that *flew but detected nothing* (observation contradicts prior)
    switches the next round to exploration targets instead of stopping;
    the loop now stops only on convergence, plateau (exploration rounds
    exempt — their value is hypothesis elimination, not immediate mass
    gain), or exhausted exploration targets. `explore_fn=None` keeps
    the old behavior bit-for-bit. RoundStats gains `explored`;
    production wiring (`run_pipeline`) auto-enables exploration for the
    bayes+eig simulation mode and self-attests it in `loop_config`
    (`"exploration": "source_hypothesis" | "none"`); heuristic A/B arms
    and replay mode keep the old behavior for historical comparability.
  - **Honest results (deterministic, offline sample field, Δ≈36 km
    blind regime, 2 drones × 500 m swath)** — pre-registered bar was
    "escape blindness: n_observations > 0"; seed sweep (7 truth
    sampling seeds) and budget scaling:
    - rounds=3 (BA/BB budget): 4/7 seeds escape blindness with 1–2
      observations; **0/7 beat the random null P95** — exploration
      finds debris but too little, too late for interception.
    - rounds=4: 7/7 escape; 3/7 win at every radius (e.g. seed 7: plan
      19.9/28.5/37.0% vs null P95 0.6/5.8/16.5% at R=5/10/15 km,
      prior_top ≈ 0).
    - rounds=6: 7/7 escape; **6/7 win at every radius** (seed 11 the
      exception: 1 detection at the plume edge, R=5/10 below null).
    - Interpretation: escaping blindness is robust; *winning* is a
      coverage lottery at this sensor sparsity — ~17 plume cells inside
      a ~48-hypothesis union footprint, 2 deep sweeps per round. The
      monotone dose-response (0/7 → 3/7 → 6/7 wins) is the evidence it
      is budget-limited, not mechanism-limited. Rule-v2 verdict for the
      committed Δ≈36 km@6-round scenario: **closed-loop win** — first
      positive agentic increment under truth ≠ prior; the @3-round
      scenario stays a pre-registered blind-regime failure in the same
      report so the budget dependence is self-documenting. *(Wave BD
      later audited this win zone-by-zone and corrected the causal
      attribution — the interception value was carried largely by a
      low-mass zone on the truth filament, not the detection-confirmed
      zones; see the BD entry. The verdict's numbers stand.)*
  - **Backward compatibility verified bit-for-bit**: BA and Δ≈12 km
    twins produce identical observations/hit rates with exploration on
    or off (round 1 detects there → exploration never triggers); BA is
    also identical at rounds=6 (early break). Δ≈12 km keeps its
    negative result (loses to prior_top at every radius) — BC does not
    change it and does not claim to.
  - **Design iteration recorded (anti-self-congratulation)**: the
    first BC design used cell-level maximin spreading over the union
    mass — results bounced at noise (1–2 detections, hit rates below
    null P95 at all radii across all seeds). Diagnosis: shallow
    sampling gives neither detection depth nor decisive falsification.
    The patch redesign came from search geometry, not parameter tuning
    (patch size = top_k/n_drones; separation = cluster radius + cell
    size); patch_size/min_separation were never adjusted to fit the
    twin. Known boundary found en route: hypotheses whose sources are
    pushed outside the current-field domain produce boundary-clamped
    footprints (advector clamps out-of-range particles), so ring radii
    must stay plausible; the falsification mechanism eliminates such
    hypotheses once their edge cells are surveyed.
  - **Report/interpretation** (`recovery_validation`): verdict wording
    refined (rule unchanged) — blind-regime failure now distinguishes
    0 observations (total blindness) from detections insufficient for
    interception; win branches attribute to exploration with
    falsification counts; scenario headers self-attest round budget and
    exploration state; result dict gains `max_rounds`. CLI: `--rounds`,
    `--no-exploration`; default offset scenarios now
    (0.1,−0.07)@3, (0.3,−0.2)@3, (0.3,−0.2)@6 — the paired Δ≈36 km
    entries show the dose-response inside the report.
  - Tests: 24 new (`tests/test_source_hypothesis_exploration.py`) — offset-ring isotropy,
    hypothesis-mass union/effective-count/empty-source honesty,
    exploration-target masking/ordering/shape guards, patch selector
    weight order/separation/zero-weight/resolved exclusion, explorer
    falsification + meta self-attestation + graceful degradation, loop
    injection contract (zero-detection trigger, detection → exploit,
    empty-targets break, `explore_fn=None` backward compat), and the
    pre-registered E2E: Δ≈36 km escapes blindness with exploration and
    reproduces total blindness without it. BB's blind-regime verdict
    test updated for the refined wording (both sub-branches covered).

- **Fair test of survey-loop recovery value with truth ≠ prior** (Wave
  BB): the BA twin experiment sampled truth from the prediction prior
  itself, so the "prior top-k, no survey" baseline held a god's-eye
  advantage and the loop's incremental value could not be fairly
  claimed (pre-registered in BA as the next wave). BB builds the fair
  test machinery and reports the honest outcome:
  - **Perturbed-source truth mode**: `run_twin_experiment` gains
    `truth_source_offset_deg` — truth is sampled from a prior built
    with the whole source inventory shifted by Δ (simulated source
    location error; transport physics identical to the nominal prior).
    `perturb_sources` validates shifted sources stay in-region
    (out-of-bbox → explicit ValueError). New
    `prior_truth_overlap` diagnostic self-attests fairness: fraction
    of truth inside the nominal prior's 70%/90% mass boxes.
  - **Dose-response design**: a quick overlap scan showed the yangtze
    prior support is compact (18 non-zero cells) and the overlap
    collapses steeply — Δ≈12 km leaves 20.6% overlap, Δ≥18 km leaves
    ~0%. The default CLI therefore runs two scenarios: moderate
    (0.1°, −0.07°) and complete (0.3°, −0.2°) misplacement.
  - **Honest results (deterministic, offline sample field)**:
    - Δ≈12 km (overlap 20.6%): the loop *does* find evidence (44
      observations, 3 rounds) and the plan beats the random null by an
      order of magnitude at every radius — but **loses to pure
      prediction at every radius** (R=5 km: 20.8% vs 28.8%; R=10 km:
      47.2% vs 68.5%). Negative result: no claim of agentic
      incremental value yet.
    - Δ≈36 km (overlap 0.0%): **total blindness** — 0 observations,
      loop stops after round 1, plan and all baselines at noise level.
      The system cannot recover from a wholly wrong prior.
  - **Mechanisms identified (pre-registered as next-wave targets)**:
    (1) the EIG targeter is exploit-only (posterior density ×
    information gain) and the loop breaks on a zero-observation round —
    no systematic exploration component; (2) recovery `top_k` pads
    with near-zero-mass zones when fewer meaningful clusters exist
    (BA's recorded wart — 3 of 5 zones carrying ~0% mass — now shown
    to cost hit rate directly: wasted intercept slots vs the prior
    baseline's 5 mass-weighted peaks).
  - **Interpretation rule v2 (anti-false-positive fix)**: the first BB
    run exposed a flaw in the pre-registered rule itself — at Δ≈36 km
    it would have declared "partial win" from 0.5% vs 0.0% (both at
    noise level). Rule revised: beating the prior baseline only counts
    when the plan also exceeds the random null P95; when the plan is
    at noise level everywhere, the verdict is "blind-regime failure",
    never a win. All branch logic is code-driven (numbers choose the
    wording) and unit-tested, including the new failure branch.
  - Report: `recovery_validation_report.md` now carries one section
    per scenario with self-attested overlap + rule-driven verdicts.
    CLI: `--mode prior|offset|both`, repeatable `--truth-offset`.
  - Tests: 15 new (`tests/test_twin_source_offset.py`) — perturb_sources
    construction/bbox guard, perturbed-prior centroid shift, overlap
    diagnostic discriminability, offset-mode E2E structure + meta,
    prior-mode meta backward compatibility, and all five report
    verdict branches.

- **Recovery interception effectiveness validation + land mask +
  decision-time advection** (Wave BA): an evidence-driven audit of the
  recovery layer (previously tested only for geometry: intercepts
  down-current of centroids, JSON round-trips) found two real defects no
  existing test covered, fixed both, and built the validation
  infrastructure to keep the fixes honest:
  - **Defect 1 — recovery zones on land**: 14 of 43 zones (33%) across
    all 13 archived real-data runs sat on land cells (HYCOM NaN cells,
    intercept drift 0.0 km). Mechanism: the assimilation Gaussian kernel
    smears near-coast detection evidence onto land cells; one run had
    13 of 23 confirmed cells on land holding 47.7% of confirmed mass at
    conf 0.89–0.90. Fix: `plan_recovery` builds a water mask from the
    current field (all-times-NaN = land) and excludes land cells from
    zone clustering; the beached mass is self-attested in
    `meta.beached_mass_fraction` (23–48% of confirmed mass in real runs)
    + `meta.n_land_cells_excluded`. No-field callers (replay) keep the
    old contract (no mask keys). Shoreline cleanup of beached mass is a
    different operation and stays out of the water-interception contract.
  - **Defect 2 — intercept advection window offset by `duration`**:
    production advected zone centroids from `t_start=start_unix`, but the
    posterior is the distribution at t0+duration (the prior is an
    endpoint distribution) — the intercept answered "where would this
    debris have drifted in the past window" instead of "where will it
    drift next". Fix: `run_pipeline` now passes the decision time
    `start_unix + duration×3600`. Real-data re-scoring: intercepts move
    2.5–10.2 km under time-varying HYCOM currents; the error scales with
    current speed (weak-flow zone measured 1.3 km; a 0.6 m/s site drifts
    ~27 km in 12 h). The offline sample field is steady, which is why
    the offset never surfaced in offline tests.
  - `recovery_validation.py`: (1) twin experiment — production loop
    (bayes+eig) on the offline sample field → recovery plan → truth
    particles advected forward from the decision time → interception hit
    rate vs baselines: random water points (null distribution), zone
    centroids (value of the advection step), advected prior top-k cells
    (value of the survey loop); (2) archived real-run re-scoring.
    CLI: `python -m flotsam_pipeline.recovery_validation`; report:
    `pipeline_output/recovery_validation_report.md`.
  - **Honest twin result** (yangtze sample field, 24 h forecast, 12 h
    recovery horizon, n=8000 truth, seeded/deterministic): plan
    intercepts hit 31.9% of truth trajectories at R=5 km vs random-null
    mean 0.5% / P95 3.9% — the recovery chain sits on real transport
    paths, not chance; advection beats plain centroids (+12 pp at R=5 km,
    vanishing at R=15 km as the radius swallows the ~10–14 km drift).
    BUT the advected-prior-top-k baseline scores higher (46.5% at R=5 km)
    — in this twin the truth is sampled from the prior, so that baseline
    is privileged; per the pre-registered reading this experiment
    **cannot claim the survey loop adds recovery value over pure
    prediction**. A fair test needs truth ≠ prior (cross-source transport
    or perturbed release) — recorded as the next wave.
  - Known wart observed (not fixed this wave, recorded in the report):
    3 of 5 twin zones carry <0.05% of confirmed mass — trace-density
    confirmed cells still cluster into zones; a minimum-mass cutoff is a
    candidate follow-up.
  - New `tests/test_recovery_hit_rate.py` (13 tests, all offline: hit-rate
    geometry, water mask, land exclusion + beached meta, decision-time
    wiring, twin E2E vs random null).

- **Bit-reproducible real-data forcing + forcing-source self-attestation**
  (Wave AY): closes AX's remaining reproducibility boundary — the prior
  depended on three live-fetched Open-Meteo streams (ERA5 wind, wave
  Stokes, precipitation) that were never archived, so the prior drifted
  across time (two AX re-fetches correlated only 0.61) and real-data A/B
  comparisons could not share one prior. AY:
  - `forcing_cache.py`: per-fetch-window NetCDF archive cache for all
    three streams (grid u/v for wind & Stokes, hourly mm/h series for
    precipitation). Same window → cache hit → bit-identical result without
    touching the network; missing/corrupt cache degrades to live fetch.
    `FLOTSAM_OPENMETEO_CACHE` overrides the default directory
    (`simulation_output/openmeteo_cache/`, gitignored like hycom_cache).
  - `run_pipeline` wires the cache into wind / Stokes / precipitation
    fetches, records `river_source` in `pf.meta` and `stokes_source` /
    `river_source` in the aggregated plan meta; the manifest forcing block
    falls back to plan meta — archived runs now self-attest all four
    forcing sources (stokes/river were previously always empty).
  - Cache logic lives in the in-package `wind.py`, not the vendored
    `wind_era5.py` (which must stay byte-identical to the web_demo copy).
  - Honest boundary: the cache freezes the FIRST fetch of each window —
    a reproducibility tool, not an "always latest" mechanism;
    `use_cache=False` or deleting the file forces a refresh.
  - New `tests/test_forcing_cache_provenance.py` (10 tests, all offline: round-trips,
    cache-hit-no-network via urlopen poisoning, manifest self-attestation).

- **Offline replay recovers non-detection evidence from the archived plan**
  (Wave AZ): the post-AW false-positive audit found the offline replay path
  (crew-upload, RFC 0002 mode 3) called Bayesian assimilation without a plan
  — detection-only updates, so cells the crew surveyed and found empty were
  never pushed down, diverging from the online closed loop's semantics. AZ
  closes the gap:
  - `_run_offline_replay` now auto-loads the archived `mission_plan.json`
    sitting next to `--prior .../prior.nc` — that plan aggregates every
    sortie flown by the run that produced the prior (exactly what a mode-3
    crew exported and flew), and passes it to `assimilate_bayesian` so
    surveyed-empty cells receive negative log-odds. New `--replay-plan` /
    `--no-replay-plan` switch (default on); turn it off when the crew did
    not fly the exported plan, else un-flown planned tracks would be
    misread as "surveyed, found empty" and push down real accumulation.
  - Replay artifacts self-attest: `loop_config` gains `replay_plan` (bool,
    always present in replay manifests — AX's assimilator-only contract is
    extended, legacy archived runs keep their old shape).
  - Graceful degradation: missing / corrupt / zero-sortie sibling plans
    fall back to detection-only (old behavior) with a printed warning;
    heuristic replay ignores the plan (no non-detection channel — honest
    boundary, tested).
  - Honest boundary: uploaded observations own no attributable sortie, so
    their detection cores stay conservatively masked against all plans —
    an uploaded false alarm is not directly falsified by this change
    (shared with the satellite/citizen surface); what AZ restores is the
    negative evidence on the rest of the flown track.
  - New `tests/test_replay_plan_negative_evidence.py` (8 tests, all offline); AX's replay
    contract assertion updated for the extended `loop_config`.

- **Real-ocean false-alarm robustness** (Wave AX): closes Wave AW's
  remaining boundary — the false-positive fix (refutable false alarms +
  Bayesian/EIG production wiring) had only been validated on offline
  synthetic fields. AX injects 15% false alarms into a REAL-data closed
  loop (HYCOM 1/12° currents + ERA5 wind, Yangtze Estuary, 24 h) and
  verifies the fix holds under real ocean conditions:
  - Production loop (bayes+eig, `--sim-false-alarm 0.15`): 482
    observations incl. 180 false alarms across 25 no-truth cells, yet
    false-alarm share of confirmed mass (conf≥0.7, the recovery input)
    stays at **0.13%** and all 5 recovery zones sit on truth cells.
    Convergence slows (0.808 vs 0.978 baseline at round 3) — robustness
    traded for speed, not a localization collapse.
  - Same-prior same-observation-stream A/B (offline bayes re-assimilation
    reproduces the pipeline posterior bit-exactly): bayes confirms
    **0.13%** false-alarm mass vs heuristic **4.02%** (~31×), and the
    heuristic clusters a recovery zone onto a false-alarm cell — the
    exact "single misidentification flows into a recovery zone" failure
    mode AW audited, now reproduced quantitatively under real ocean
    conditions. Report: `pipeline_output/false_alarm_real.md`; scoring:
    `scripts/score_false_alarm_real.py`.
  - **Run artifacts self-attest their loop config**: the campaign was
    interrupted mid-flight and the injected false-alarm rate had to be
    recovered by fingerprinting (fixed-seed truth rebuild + observation
    stream replay → p_fa=0.15). `run_pipeline` now records
    `{assimilator, targeter, sim_false_alarm}` in
    `decision_trace.meta.loop_config` and `run_manifest.loop_config`
    (offline replay records the active assimilator only); absent for
    legacy callers (backward-compatible). New `tests/test_false_alarm_reproducibility.py`
    (6 tests, all offline). Honest boundary: river-dynamic input uses a
    live precipitation fetch (not archived), so the prior is not
    bit-reproducible across time — the A/B therefore replays one
    observation stream on one prior instead of comparing two independent
    pipeline runs.

- **False-alarm hardening + production Bayesian wiring** (Wave AW): a
  false-positive audit found the production agentic loop ran on the
  multiplicative heuristic assimilator — no false-alarm modeling, evidence
  cells hardcoded to confidence 0.8, so a single misidentified detection
  (crew upload, future satellite feed) flowed straight into a recovery
  zone. Fixes + wiring:
  - `run_pipeline.py` now defaults to **Bayesian log-odds assimilation
    (W5) + EIG next-best-view targeter (W6)** — the two components that
    model the false-alarm rate explicitly were implemented and tested but
    never wired into production. `--assimilator {bayes,heuristic}` /
    `--targeter {eig,heuristic}` keep the heuristic for A/B; `--json`
    summary and `--dry-run` report the active configuration. The offline
    replay (crew-upload path) honors the switch too.
  - **Simulator false-alarm injection**: `DroneSpec.p_false_alarm`
    (default 0 = bit-identical old behavior); `run_pipeline
    --sim-false-alarm P` generates false detections indistinguishable
    from real ones along the survey track — the data-side injection point
    for closed-loop false-positive robustness (new `tests/test_false_alarm_falsifiability.py`,
    15 tests: falsifiability, A/B suppression under a 30% false-alarm
    rate, pipeline wiring). Test baseline 894 → 909.
- **Cross-source closed-loop experiment** (`crosssource_loop.py`, Wave AV):
  breaks the self-circular proof in the agentic loop demo — the simulated
  ground truth was previously sampled from the prediction's own probability
  field, so "assimilation improves confidence" was a tautology. AV instead
  transports the SAME release with GLORYS (Europe) as an independent truth
  while HYCOM (US) builds the prediction and plans the survey. First
  non-circular convergence evidence (East China Sea, Jun 2024, 48 h):
  truth-inside-prediction-mass-box rises **0.59 → 0.88** after one survey +
  assimilation round; search area needed to cover 80% of truth halves
  (6 → 3 cells). Honest boundary: GLORYS is an independent model, not
  reality — this quantifies convergence at inter-system disagreement level,
  not real-ocean validation. CLI:
  `python -m flotsam_pipeline.crosssource_loop`.
- **CMEMS real-credential activation** (Wave AU): with a free Copernicus
  account the two live tests now execute for real, and the first real run
  caught four issues invisible to offline fixtures — outdated dataset IDs
  (GLORYS12 → `cmems_mod_glo_phy_my_0.083deg_P1D-m` total currents; wave
  Stokes → `cmems_mod_glo_wav_anfc_0.083deg_PT3H-i`; the new
  `cmems_obs-mob_*` ugo/vgo variables are geostrophic-only and documented
  as a trap), CF dimension names (latitude/longitude) in
  `normalize_glorys`, a `load_pair` routing bug that fetched HYCOM's
  near-real-time window for historical starts (time axes disjoint →
  clamped-to-edge constant fields), and a lat/lon swap in
  `compare_fields_stats` that silently sampled the northern boundary row.
  First citable dual-source evidence (East China Sea, Jun 2024, 48 h):
  U corr 0.367 / V corr 0.617, RMSE ≈0.075 m/s, trajectory separation
  median 7.2 km — `pipeline_output/source_crossval_real.md`.
- **Drogue-campaign robustness diagnostics** (`drogue_campaign.py`, Wave AT):
  the near-threshold pooled effect from Wave AS (observed Δ≈+0.35 vs
  MDE 0.36, p≈0.11) is now checked for robustness — outlier exclusion
  (|skill|>3) leaves Δ essentially unchanged (+0.319) with direction
  stable (not outlier-driven), and 8/11 windows agree in sign with the
  pooled direction (not single-region driven). The citable null result
  therefore carries structure: a reproducible, geographically consistent
  near-threshold effect whose direction is *opposite* to naive Leeway
  expectation — recorded honestly, not overinterpreted. Report section:
  "稳健性 / 异质性诊断 (AT)".
- **Drogue-campaign sample expansion** (`drogue_campaign.py`, Wave AS):
  grows the AR detectable-effect-size analysis from a sample-size ceiling
  into real statistical power by enlarging the pooled sample. A cheap
  ERDDAP probe first established that drogue-loss *transitions* inside
  14-day windows are rare (1 of 171 tracks across 8 candidate windows), so
  the paired diagnostic cannot be the main lever; pooled-sample expansion
  is. Added 6 high-yield 2024 windows (Kuroshio 2024-08/09, Gulf Stream
  2024-07/08/09, North Atlantic 2024-08) to `DROGUE_WINDOWS` (7→13), all
  inside the GLBy0.08 archive. Re-run result (12 windows contributed;
  North-Atlantic-2024-08 honestly skipped on a HYCOM GLBy0.08 OpenDAP 500
  error): pooled **n=50 drogued / 150 undrogued** (was 24/54),
  **MDE tightened 0.533 → 0.370** at 80% power, observed Δ grew
  **+0.118 → +0.323** (undrogued median skill +0.184 vs drogued −0.140),
  MW-U **p=0.146** (was 0.824), still ≥ 0.05 → **citable null**, but the
  observed effect is now just below the detection threshold. Paired
  diagnostic doubled to 2 drifters (the new Gulf-Stream pair shows the same
  undrogued>drogued direction as the pooled trend). The honest direction
  (undrogued buoy-hull segments out-score drogued ones under a
  pure-current model) remains opposite to naive Leeway expectation and is
  reported as-is. Honest boundaries: one window lost to a transient HYCOM
  server error (recorded, not backfilled); pooled n still overstates
  effective sample size (same-drifter segments not independent); MDE is
  post-hoc. 7 new offline tests (window-definition validity), 874 passed.

- **Drogue-campaign detectable effect size (MDE)** (`drogue_campaign.py`,
  Wave AR): turns the pre-registered citability criterion's
  "sufficiently powered" from a sample-size claim (n≥20) into an
  **effect-size claim**. New `min_detectable_shift(skills_a, skills_b)`
  uses bootstrap Mann-Whitney-U (seeded, deterministic) to estimate the
  minimum constant shift δ on group B detectable at 80% power / α=0.05,
  given the observed sample sizes and empirical distributions; wired into
  `pool_campaign_results` (attached to the windage=0 primary level),
  `assess_citability` (returned as `mde`/`observed_delta` and appended to
  the null-result reason), and the campaign report (new "可检测效应量"
  line). Re-run on the real AM campaign (n=24/54, reproducible
  p=0.824, observed Δ=+0.118): **minimum detectable Δskill=0.533 at 80%
  power**, so the citable null now reads as "rules out only |Δ|≥0.533,
  cannot assert no effect" — a materially more honest statement than
  "sufficiently powered null". Honest boundaries: MDE is a post-hoc
  estimate from the observed distribution, used for interpretation, not a
  change to the pre-registered criterion; bootstrap-MW-U detects location
  shifts, so it is conservative against pure shape differences. 13 new
  offline tests (synthetic skills, no network), 867 passed.

- **Real FVCOM end-to-end validation via NOAA CO-OPS** (`fvcom_coops.py`,
  Wave AQ): closes Wave AP's stated honest boundary ("parsers not yet
  end-to-end validated against real model output files") and the ROADMAP
  Phase 4 item "Coastal high-resolution hydrodynamics — real SCHISM /
  FVCOM output". New module ingests **real, registration-free,
  near-real-time NOAA CO-OPS operational forecast system (OFS) FVCOM
  output** (validated on NGOFS2, northern Gulf of Mexico) over
  THREDDS/OpenDAP: day-catalog discovery (`list_coops_field_urls`,
  forecast/nowcast + cycle filtering, hour-sorted), surface-layer
  (siglay=0) bbox subset fetched with netCDF4 whole-layer reads +
  in-memory masking (strided OpenDAP index reads are prohibitively slow),
  longitude normalized [0,360)→[-180,180), multi-file time stacking,
  local NetCDF cache, and one-stop `fetch_fvcom_coops_field` →
  `CurrentField2D`. Real-data probe exposed and fixed a robustness bug in
  the AP adapter: netCDF4 returns **masked arrays**, which scipy Delaunay
  rejects — `UnstructuredVelocity.__post_init__` now normalizes masked
  input to NaN-filled float64 (check `isMaskedArray` *before* `asarray`,
  which strips the mask), and `unstructured_to_regular_grid` drops
  non-finite scatter points before triangulation. Live validation
  (NGOFS2 2026-08-03 t21z, Mississippi delta sub-domain 1.5°×1°, 0.02°
  grid, 3 forecast steps): ~38.7k elements subset in ~11 s (1.4 s cached),
  83% grid coverage inside the convex hull, surface speeds mean 0.18 m/s
  (max 0.65), 20 particles advected 6 h → mean drift 4.3 km, all exit
  codes 0. Honest boundaries: surface layer only; OFS files have limited
  retention (near-real-time validation, not historical reanalysis);
  element-center scatter interpolation remains first-order (inherited
  from AP). 19 new tests (offline mocks + live end-to-end with
  network-unreachable auto-skip), 854 passed.

- **SCHISM/FVCOM unstructured-grid current ingestion**
  (`unstructured_io.py`, Wave AP): the locally-completable part of the
  ROADMAP Phase 4 item "Coastal high-resolution hydrodynamics (SCHISM /
  FVCOM integration)". Estuary/coastal high-res models output on
  **unstructured triangular grids**, while Flotsam's `advect_2d` /
  `build_nested_field` consume regular lon-lat grids — this module fills
  that seam and lands the "local high-resolution model interface" that
  `nesting.py` (W15) reserved. Pipeline: SCHISM/FVCOM NetCDF → thin
  parser → `UnstructuredVelocity` (node/element-center scatter) →
  barycentric interpolation (scipy Delaunay) → regular-grid
  `xr.Dataset` → `CurrentField2D` → `build_nested_field` → `advect_2d`.
  Parsers cover the documented standard layouts (SCHISM
  `SCHISM_hgrid_node_x/y` + `hvel(time,sigma,node,2)` surface, or simple
  `u/v(time,node)`; FVCOM `lonc/latc` element centers +
  `u/v(time,siglay,nele)` surface), with auto-detection by variable name
  and clear errors on layout mismatch. Honest boundaries: barycentric is
  a first-order (linear) reconstruction, fine for point-velocity
  advection but not a conservative remap; FVCOM element-center velocities
  are treated as scatter points (first-order); queries outside the convex
  hull → NaN (no extrapolation — nesting falls back to the coarse field);
  parsers are implemented against documented layouts (end-to-end
  validation against real model output landed in Wave AQ).
  Analytic validation: barycentric interpolation reproduces linear
  velocity fields to <1e-9 inside the hull. 20 new tests (offline,
  synthetic unstructured fields), 835 passed.

- **OpenDrift masked-field cross-validation** (`opendrift_crossval.py`,
  Wave AO): closes AN's stated honest boundary ("real masked-field
  comparison is future work") and mirrors the Parcels masked oracle
  (AI1). On a coastal field with land NaN cells, the two implementations
  have different coast semantics by design: the numpy kernel **freezes**
  a particle when its nearest grid cell is land, while OpenDrift —
  exported with land NaN→0 fill (probe finding: with raw NaN the
  OpenDrift reader extrapolates and particles unrealistically cross the
  coast; with the fill they crawl to the coast edge and stop, matching
  the AI1 Parcels "crawl into zero-filled coast" semantics) — **crawls**
  into the zero-filled coast. Only pairwise-finite endpoints are
  compared; exclusions reported honestly. `export_field_for_opendrift`
  and `opendrift_endpoints` gain `fill_nan`; new
  `run_opendrift_crossval_masked` (paired stats: n_compared /
  n_excluded_numpy / n_excluded_opendrift); the self-check benchmark
  gains a `coastal-masked` case and the report a pairing-stats line.
  Real result (OpenDrift v1.14.10, coast field 0.05° grid, 40 h,
  50 particles): median separation **2.21 km ≈ half a grid cell**
  (numpy freezes ~122.972 vs OpenDrift crawls to ~122.996) — the
  expected O(1 grid cell) coastal-semantics difference, symmetric with
  the AI1 Parcels masked conclusion. 9 new tests (offline mock + real
  end-to-end auto-skipped), 815 passed.

- **OpenDrift independent-process cross-validation**
  (`opendrift_crossval.py`, Wave AN): the fourth open-source ecosystem
  integration (after Parcels/plasticparcels/CMEMS) and the landing of
  `docs/ecosystem_evaluation.md` P2 item 8. OpenDrift (Norwegian Met
  Institute, **GPL-2.0**) is used as a second independent particle-tracker
  implementation: same flow field, same jittered release points, endpoint
  separation = implementation consistency (scheme + interpolation),
  complementing the Parcels oracle (`oracle_crossval.py`). **GPL isolation
  red line enforced by construction**: OpenDrift is never imported into the
  Flotsam process — the bridge exports the flow field as CF NetCDF, writes a
  runner script + release JSON, and invokes OpenDrift in a **separate
  subprocess** (isolated venv outside the repo,
  `../.opendrift_venv/bin/python`, auto-discovered or via
  `FLOTSAM_OPENDRIFT_PYTHON`); endpoints come back as JSON. Pure-current
  comparison: `seed:wind_drift_factor=0`, horizontal diffusivity 0, auto
  landmask off (synthetic land-free fields). Interpreter not found →
  `available: False` reported honestly (no fabricated comparison). Real
  end-to-end result (OpenDrift v1.14.10, 12 h, 50 particles, dt=1800 s):
  median separation **0.0003 km** (linear shear) / **0.0005 km**
  (nonlinear sinusoidal) — sub-meter agreement between the two independent
  implementations on smooth fields. CLI:
  `python -m flotsam_pipeline.opendrift_crossval --out
  pipeline_output/opendrift_crossval_report.md`. 16 new tests (offline
  mock-runner + real end-to-end auto-skipped when OpenDrift absent),
  806 passed.

- **Drogue-state windage multi-window campaign** (`drogue_campaign.py`,
  Wave AM): the AL1 natural windage experiment (drogued vs undrogued GDP
  drifter segments) is upgraded from a single window (Kuroshio 2024-06,
  n=5/n=12, marked "not citable") to a **multi-window × multi-region
  campaign**. Seven pre-registered windows (3 Kuroshio + Gulf Stream +
  Agulhas + North Atlantic + US East Shelf, all inside the GLBy0.08
  archive span) each run the AL1 experiment independently; segments are
  then **pooled** into a cross-window group discrimination statistic with
  three sample-expansion paths: (1) same-region multi-window, (2)
  cross-region generalization, (3) per-segment Δskill = skill(w) − skill(0)
  so each segment is its own control (strips the confound of the local
  flow field's skill, isolating the windage marginal effect). A
  **pre-registered citability criterion** (both groups pooled n ≥ 20 at
  the windage=0 level, fixed before running) gates the verdict:
  `citable_directional_evidence` / `citable_null_result` /
  `hypothesis_generating` — a sufficiently-powered null result is citable
  too. Same-drifter paired diagnostic (a drifter that lost its drogue
  inside a window with both segments long enough) is reported honestly
  (not fabricated when absent). Per-window wind source (era5/climate)
  recorded in meta. CLI: `python -m flotsam_pipeline.drogue_campaign
  [--only <key>] [--out report.md]`. Honest boundaries: undrogued
  segments carry the buoy hull's windage (not plastic); segments from the
  same drifter are not independent (pooled n slightly overstates the
  effective sample size); multiple windows × levels = multiple
  comparisons. 21 new tests (offline, injection-based), 790 passed.
  **Real campaign result** (7 windows, 2024-05~07, HYCOM GLBy0.08 + ERA5,
  all era5 wind): 95 drifter tracks → pooled **drogued n=24 / undrogued
  n=54** (~5× the AL1 single window). All windage levels MW-U p ≥ 0.51
  (non-significant); at windage=0 drogued +0.187 vs undrogued +0.305
  (undrogued slightly *higher*, opposite to the Leeway expectation).
  Per-segment Δskill: drogued Δ declines monotonically with windage
  (−0.026/−0.064/−0.137) while undrogued is mildly positive at 0.5%/1%
  (+0.019/+0.024) — directionally consistent with "undrogued buoys are
  wind-pushed" but tiny and non-significant (p ≥ 0.44). One same-drifter
  pair (Kuroshio 2024-07) shows the undrogued segment far *worse*
  (−3.6~−4.4 vs +0.2~+0.6), opposite to expectation but n=1. **Verdict:
  citable_null_result** — both groups n ≥ 20, p=0.824. At the buoy-hull
  (~0.4 m sphere) scale, drogue loss produces no detectable windage skill
  gain: a sufficiently-powered null result that lifts AL1's "not citable"
  flag. Honest reading: either the buoy-hull effective windage is far
  smaller than plastic's (bias direction holds but below this experiment's
  resolution), or current-field error dominates within the 24 h window.
  Real closure still requires the deployment experiment
  (FIELD_EXPERIMENT_PROPOSAL §3.2).

- **Onshore-transport parameterization sweep** (`onshore_sweep.py`, Wave AL3):
  the probabilistic beaching model gains a constant-speed onshore transport
  parameterization (`advect_with_beaching(onshore_speed_ms, onshore_band_km)`,
  default off = bit-identical legacy), and a speed×band grid sweep scored
  against real OSPAR beach litter. Baseline cells reproduce the Wave AB
  campaign bit-for-bit (96/1200 beached, ρ=−0.113); onshore transport raises
  beaching fraction 8%→27% but **ρ never reaches significance anywhere**
  (best +0.175, p=0.586 — hypothesis-generating only under the pre-registered
  multiple-comparisons caveat). Honest negative result: constant-speed
  onshore transport does not explain Southern North Sea beach-litter ranking;
  with AB (uniform offshore source) and AC (river-resolved sources) this
  closes the third candidate explanation and strengthens the source-term
  dominance conclusion. CLI: `python -m flotsam_pipeline.onshore_sweep`.
  Report: `pipeline_output/onshore_sweep_report.md`.
- **Drogue-state natural windage experiment** (`drogue_windage.py`, Wave AL1):
  GDP drifters' `drogue_lost_date` splits each track into drogued vs
  undrogued segments — a free natural experiment for the drifter-vs-plastic
  windage bias. First window (Kuroshio, Jun 2024) is **inconclusive**
  (n=5/n=12, all MW-U p>0.5; undrogued skill negative at every windage —
  direction contrary to Leeway expectation); report explicitly marked
  not-citable until sample is expanded.
- **Onshore wiring through the validation stack**: `beaching_validation`
  four-layer API (segment / beach / run_beaching_validation /
  run_ospar_beaching_campaign) accepts and records the onshore parameters.

- **Multi-file observation merge** (`observation_io --merge`, mode-3 crew
  tooling): multi-crew / multi-sortie operations produce several observation
  files, but `run_pipeline --observations` takes one. Now
  `python -m flotsam_pipeline.observation_io --merge a.json b.json
  [--out merged.json] [--dedupe]` validates every input with the full
  `flotsam.observations/v1` rules (errors carry the offending filename),
  merges into one time-sorted batch, and records provenance
  (`meta.merged_from` + duplicate count). Dedupe is opt-in and only
  removes *exact* duplicates (same t/lon/lat/count/confidence/drone_id —
  typically a re-upload); by default nothing is silently dropped. Region /
  plan-ref are kept only when all inputs agree; conflicts leave the field
  blank with an honest `meta.region_conflict` flag. Stdout carries pure
  JSON when piping (human summary goes to stderr); the merged file passes
  `--check` (self-consistent). Library entry: `merge_observation_files`.
- **Console decision-trace panel** (web console): the adaptive loop's
  decision process is now visible in the blueprint console — a DECISION
  TRACE sidebar panel (stop reason + round count + final confirmed mass,
  per-round rows with sorties/distance/observations/detections/mass/
  status) and a "决策轨迹 JSON DECISION TRACE" foot link to the raw
  contract. Old runs without a trace show a placeholder (same graceful
  pattern as recovery/evolution). The formatter is a pure function
  (`describeDecisionTrace`) covered by the vm test suite (now 115
  assertions); unknown termination values pass through verbatim.
- **Adaptive-loop decision trace** (`flotsam_pipeline/decision_trace.py`,
  `flotsam.decision-trace/v1`): the multi-round adaptive loop's decision
  process is now archived with each run — per-round stats (sorties/
  distance/observations/detections/mass covered) plus why the loop stopped
  (`converged` | `plateau` | `max_rounds`), which previously lived only in
  stdout. Written to `decision_trace.json` (staging → archived run → root
  latest layout), exposed via `GET /api/run/{key}/decision-trace` (404 for
  old runs), and cross-referenced by `run-summary` (`summary.termination`
  + `artifacts.decision_trace`). Two-way contract with strict validation;
  honest boundary: it records the simulation/replay loop's decisions, not a
  real flight log.
- **Contracts reference + versioned CLI summaries** (docs / agentic
  orchestration): `docs/contracts.md` is now the single reference for all
  nine wire contracts (`mission-plan` / `observations` / `waypoints` /
  `recovery-plan` / `recovery-accounting` / `decision-trace` /
  `run-manifest` / `run-summary` / `batch-summary`), each with shape
  examples, direction, validation rules, and a versioning policy (breaking
  change ⇒ version bump; unknown versions must be rejected). The two CLI
  summary payloads gain `schema` identifiers to match every other contract:
  `flotsam.run-summary/v1` (`run_pipeline --json`) and
  `flotsam.batch-summary/v1` (`batch_regions --json`).
- **Passive-recovery PDF page** (`report_pdf.py`): the blueprint report now
  dedicates a page to north-star stage 4 — a zone map (recovery-zone circles
  with R-labels, centroid→intercept drift arrows over a dimmed density
  backdrop, estuary source markers), a zone-manifest table (centroid/mass/
  confidence/drift), and a confirmed-mass figure, plus the honest-boundary
  note (planning advice only, no real recovery hardware). The page renders
  only when the run has recovery zones; page composition is now a data-driven
  sequence with dynamic "NN / LABEL" numbering (full run = 4 pages:
  summary/field/evolution/recovery). Bundled CJK subset rebuilt for the new
  vocabulary (161 KB, 420 CJK chars, `font_subset --check` green).
- **Machine-readable batch summary** (`batch_regions --json`, agentic
  orchestration): the multi-region batch driver now passes `--json` to each
  child `run_pipeline` and aggregates their last-line summaries into one
  batch summary, printed as the last stdout line: `status` (`ok` |
  `partial`), `n_ok`/`n_total`, total duration, and per-region entries
  (`ok`/`duration_s`/`run_key`/`summary`/`recovery`, or `error` on
  failure/timeout). Exit code semantics unchanged (0 = all ok, 1 = any
  failure). Human-readable progress lines show `run_key=<key>` instead of
  raw JSON when `--json` is on.
- **Machine-readable run summary** (`run_pipeline --json`, CLI usability /
  agentic orchestration): on success the pipeline prints a one-line JSON
  summary as the **last stdout line** — an orchestrating agent takes
  `stdout.splitlines()[-1]` and `json.loads` it, no Chinese progress-text
  parsing needed. Payload: `status`/`mode` (`simulation` | `replay` |
  `offline-replay`)/`region`/`run_key`/`duration_s`, `artifacts` (run dir +
  manifest/report/field/evolution/plan/recovery/prior paths, all real and
  relative to the repo root), `summary` (rounds/sorties/observations/
  detected/distance/estimated total/coverage — cross-consistent with
  `run_manifest.json`), and `recovery` (zone count + confirmed mass
  fraction). Failure paths print nothing (non-zero exit is the signal);
  `--dry-run --json` prints no summary (no run happens). Human-readable
  progress lines are unchanged.
- **Recovery accounting contract** (`flotsam_pipeline/recovery.py`): the
  recovery stage's execution result is now a typed, versioned, two-way
  contract `flotsam.recovery-accounting/v1`, completing the recovery
  contract stack symmetrically with the survey stage (plan in →
  accounting out):
  - `RecoveryAccounting` / `ZoneAccounting` dataclasses — per-zone
    deployment status + recovered mass + note, plus totals and
    `n_zones_attempted` / `n_zones_deployed` properties.
  - `accounting_to_dict` / `accounting_to_json` / `accounting_from_dict` /
    `accounting_from_json` with strict validation (schema version check,
    per-zone `zone_id`/`deployed`/`recovered_mass`/`note` checks, bools
    rejected as numbers, non-negative finite masses). Per-zone attribution
    and total mass stay independent figures (no forced summing — a weighed
    total may legitimately differ from the per-zone sum).
  - `RecoveryExecutor.execute()` now returns `RecoveryAccounting` instead
    of an untyped dict. Honest boundary unchanged: the protocol is reserved
    only — no implementation ships, so no recovery capability is fabricated.
- **Console-triggered pipeline runs** (console): the whole agentic loop
  (predict → survey → assimilate → report → recovery) can now be started
  from the browser. Topbar "新运行 NEW RUN" opens a blueprint modal
  (region dropdown from the registry, duration/drones/rounds inputs);
  the run executes as a background subprocess and the console polls to
  completion, then auto-loads the new run.
  - `POST /api/pipeline-run` — body `{region, duration, drones, rounds}`
    (all optional, defaults yangtze/48/2/5); region validated against the
    registry, numeric params bounded (duration 6-120 h, drones 1-10, rounds
    1-10; 422 on violations). Spawns `run_pipeline` detached (log →
    `.staging/pipeline_<region>.log`).
  - `GET /api/job-status` — unified status for background jobs
    (`kind: replay | pipeline`, running/done/failed/idle, new run key on
    success). `/api/replay-status` kept as a compatibility alias.
  - The replay job manager was generalized to a single shared job slot
    (`_JOB`): replays and pipeline runs both rewrite the root "latest"
    layout, so they serialize; job state remains in-memory.
  - Honest note surfaced in the modal: cold starts fetch HYCOM/ERA5
    (network); cache hits complete in seconds.
  - Tests: +8 Python (defaults, custom params, unknown-region/bad-param 422s,
    shared single-slot lock with replay, job-status kind + run key, idle,
    replay-status compat) and +5 JS assertions (`describeJobStatus` +
    compat wrapper). Suites now **250 passed** / 101 JS assertions. Live E2E:
    console-triggered pearl run completed in 11.2 s → new run archived,
    console-loadable, root latest mirrored.
- **Pipeline dry-run** (`run_pipeline --dry-run`, CLI usability): preview
  what a run will do **offline** — no current/wind fetch (no network), no
  files written. Prints region/sources, the resolved mode (simulation /
  online replay / offline replay), prediction grid dimensions (computed with
  the same `arange` formula as `build_probability_field`, so the preview
  matches the real run), forcing choices, evolution frame count, fleet
  config, and the expected artifact list. When `--observations`/`--prior`
  are given, the input files are validated locally (existence + parse;
  exit 2 on missing/unparseable, `--prior` without `--observations` exit 2).
  Complements `--check` (which probes live data sources): `--dry-run` is the
  zero-network, zero-side-effect preview.
  - Tests: +7 (online preview + no-fetch/no-write assertions, offline preview
    with input summary, prior-without-observations / missing-obs /
    missing-prior / malformed-obs exit codes, grid-dimension parity with the
    real builder). Suite now **242 passed**.
- **Recovery contract stack** (`flotsam_pipeline/recovery.py`, north-star
  stage 4): the recovery stage was the only stage without the contract stack
  the survey stage has — it had writers but no reader and no executor
  boundary. Now symmetric with `plan_io` / `observation_io` / `SurveyExecutor`:
  - **Two-way contract** — `recovery_from_dict` / `recovery_from_json` read
    `recovery_plan.json` back with per-zone validation (indexed `ValueError`s:
    missing fields, non-numeric/non-finite, `lat` outside `[-90, 90]`,
    `mass_fraction`/`confidence` outside `[0, 1]`, negative `n_cells`,
    booleans-as-numbers). Schema `flotsam.recovery-plan/v1` versioned.
  - **`RecoveryExecutor` protocol** (boundary reservation, symmetric with
    `SurveyExecutor`): `execute(plan) -> dict` returning recovery accounting
    (`n_zones_attempted` / `recovered_mass` / per-zone results). Honest
    boundary: the protocol is **reserved only** — the repo ships no
    implementation (not even a simulated one), fabricating no recovery
    capability; real interceptor/boom deployment is future hardware work.
  - Exports: `RECOVERY_SCHEMA`, `RecoveryPlan`, `RecoveryZone`,
    `RecoveryExecutor`, `recovery_to_dict/json`, `recovery_from_dict/json`.
  - Tests: +7 (round-trip, schema versioning/rejection, per-zone validation,
    empty-zones legal, archived-run round-trip, protocol runtime-checkable +
    non-conformance). Suite now **235 passed**.
- **Hardware adapter translation layer** (`flotsam_pipeline/hardware_adapter.py`,
  RFC 0002 mode 2): pre-standardizes the two translation seams every real
  flight-control adapter must cross, so a concrete driver (MavLink / DJI
  Cloud API / in-house) implements only one method.
  - **Outbound** — `waypoints_to_dict(plan, spec, region)` → flight-controller
    wire format (`flotsam.waypoints/v1`): per-sortie lon/lat/ETA waypoints,
    dual unix + ISO-8601 timestamps, fleet params (cruise speed/swath/base).
    `waypoints_from_dict` round-trips with schema/structure validation.
  - **Inbound** — `detections_to_observations(raw)` validates raw onboard
    detections with the **same** rules as `observation_io._validate_observation`,
    so hardware observations enter assimilation under identical constraints.
  - `HardwareSurveyExecutor` (abstract) implements the full `SurveyExecutor`
    protocol; a subclass implements only `fly_mission(waypoints) -> list[dict]`.
    `validate_executor` runtime-checks the protocol before `run_adaptive_loop`.
  - Honest boundary: **no concrete driver, no fabricated hardware capability**
    — `fly_mission` is abstract. The loop still runs via `DroneSimulator`
    (mode 1) or `ReplayExecutor` (mode 3); this only pre-builds and tests the
    translation code a future adapter needs.
  - Tests: +10 (wire-format schema/structure/round-trip/rejection, detection
    validation reuse + rejection, drop-in protocol conformance, single-sortie,
    abstractness, in-adaptive-loop). Suite now **228 passed**.
- **Browser replay** (console, RFC 0002 mode 3): the mode-3 loop now closes
  entirely in the browser — no terminal needed. After archiving observations,
  the modal's "回放观测 REPLAY OBS" button triggers an offline replay and
  polls to completion, then auto-loads the new run.
  - `POST /api/run/{key}/replay` — requires `uploaded_obs.json` + `prior.nc`;
    spawns `run_pipeline --region <key> --prior … --observations …` as a
    detached subprocess (log → `.staging/replay_<region>.log`).
  - `GET /api/replay-status` — `running`/`done`/`failed`/`idle`; on success
    reports the new run key (detected by diffing `runs/` before/after).
  - Single-task lock serializes replays (they rewrite the root "latest"
    layout); job state is in-memory (server restart drops it, archived runs
    unaffected). Offline replay is network-free and seconds-fast, so it is
    safe from the console; the terminal command remains available.
  - Tests: +8 Python (missing obs/prior, job start + command, single-task
    lock, done→new-run-key, failed→exit-code, idle, latest-409; fake Popen)
    and +7 JS assertions (`describeReplayStatus`). Suites now **218 passed**
    / 96 JS assertions. Live E2E verified: upload 3 obs → replay 6.1 s →
    new run assimilated + console-loadable + root latest mirrored.
- **Web observation upload** (console, RFC 0002 mode 3): a browser path for
  the same `flotsam.observations/v1` contract the CLI uses — no shell access
  needed to validate and archive a crew's observations.
  - `GET /api/run/{key}/upload-template` — template pre-filled with the run's
    region name + plan reference.
  - `POST /api/run/{key}/upload` — validates with the same
    `observations_from_dict` rules as `observation_io --check`, archives to
    `runs/<key>/uploaded_obs.json`, returns a summary + the exact replay
    command (`--prior` auto-wired when the run archived `prior.nc`).
    Validation failure → 422 with the indexed error; `latest` flat-layout
    pseudo-run rejected (409, no archive dir).
  - Blueprint-styled modal (topbar "上传观测 UPLOAD OBS"): accepts CSV lines
    (`time, lon, lat, count, confidence`; ISO or unix time; blank/`#` lines
    skipped) or pasted contract JSON; empty batch (no-detections flight) is
    legal. **No auto-replay** — replay rewrites the root layout, so it is an
    explicit second step (the "回放观测" button, see Browser replay above, or
    the terminal command shown in the modal).
  - Tests: +9 Python (template prefill, valid/invalid/bad-schema/malformed
    uploads, empty batch, prior auto-wiring, latest-409, unknown-run-404) and
    +24 JS assertions (`parseObservationLines` CSV/JSON/error paths,
    `buildObservationPayload`). Suites now **210 passed** / 89 JS assertions.
- **Flight briefing** (`flotsam_pipeline/flight_briefing.py`): the mode-3
  crew's readable counterpart to the machine-readable `mission_plan.json`.
  Renders restrained Markdown: wind windows, per-sortie waypoint tables
  (index / lat / lon / ETA with takeoff/return-base tags), and the
  post-flight observation-upload steps (template → check → replay).
  - Honesty details: the planner's no-wind sentinel (single full-horizon
    window, `max_wind_ms=0.0`) is rendered as "无风约束" instead of a fake
    window; if the run archived `prior.nc`, the replay command is pre-filled
    with `--prior <run>/prior.nc` (offline replay), else the online
    `--observations` form.
  - Entry points: CLI `python -m flotsam_pipeline.flight_briefing
    <mission_plan.json> [--out/--region/--run-key/--prior]`; console
    `GET /api/run/{key}/briefing` (on-demand render, `--prior` auto-wired
    when the run dir has `prior.nc`) + topbar link "飞行简报 FLIGHT
    BRIEFING".
  - Tests: +17 (waypoint table, sentinel vs real wind windows, hemisphere
    formatting, offline/online replay commands, empty-plan offline mode,
    honest boundaries, region inference, CLI exit codes, `python -m`
    invocation, console endpoint incl. prior auto-wiring and 404s). Suite
    now **201 passed**.
- **Offline observation replay** (`run_pipeline --prior <prior.nc>
  --observations <obs.json>`): the mode-3 crew's real workflow. A crew flies
  a plan and uploads observations hours/days later — by then the currents
  have changed, so re-running prediction would assimilate against a
  *different* prior. This flag loads the **archived prior** that generated
  the plan and assimilates the uploaded observations against it, skipping the
  entire prediction stage (no current/wind re-fetch). Honest boundaries: no
  current field → recovery intercept points fall back to zone centroids (no
  forward advection); no wind windows; no `evolution.nc` (console disables
  the evolution toggle). The run still archives + promotes like any other.
  - **Prior persistence** (`probability_field.py`): `save_probability_field_nc`
    / `load_probability_field_nc` round-trip the prior probability field to
    `prior.nc` (CF NetCDF, meta as JSON attr). Every online run now archives
    `prior.nc` (step 1a) so later uploads can replay against it.
  - `promote_run_to_root` now **mirrors** the run exactly (deletes stale root
    artifacts before copying), so an offline run with no `evolution.nc` can't
    leave a previous run's file in the root.
  - Tests: +6 (prior round-trip, `_local_spread` shape regression, offline
    replay E2E, `--prior`-without-`--observations` error, missing-prior error).
    Suite now **184 passed**.

- **Observation upload CLI** (`python -m flotsam_pipeline.observation_io`):
  crew-side tooling for the human-in-the-loop contract. `--template`
  generates a ready-to-fill upload file (empty observations + inline field
  guide + the exact validate/replay commands); `--check <file.json>`
  validates an upload standalone (schema/fields/bounds, exit 0/1) with a
  summary (count, total detections, crew ids, time range) and the replay
  command — so crews catch schema errors before running the pipeline.
  Tests: +7 (template self-consistency, stdout mode, valid/invalid/missing/
  malformed checks, `python -m` invocation). Suite now **177 passed**.
- **Human-in-the-loop observation upload** (RFC 0002 mode 3) — the no-drone
  path to a real operations loop. A planner exports `mission_plan.json`; a
  human crew (or external flight platform) flies it; observations come back
  through a versioned JSON contract and are replayed into the same
  assimilation/report/recovery layers the simulator feeds.
  - `flotsam_pipeline/observation_io.py`: the upload contract
    (`flotsam.observations/v1`), mirroring `plan_io.py` — versioned schema,
    dual unix (authoritative) + ISO-8601 (display) timestamps, and
    per-record validation with indexed `ValueError`s (missing fields,
    non-numeric/non-finite values, `lat` outside `[-90, 90]`, negative or
    non-integer `count`, `confidence` outside `[0, 1]`, booleans rejected as
    numbers). Output is chronological; an empty batch (a "no detections"
    flight) is legal.
  - `ReplayExecutor` (`drone_simulator.py`): a `SurveyExecutor` that replays
    an uploaded batch. `execute_plan` is **one-shot** (first call returns the
    batch, later calls return `[]`) so `run_adaptive_loop` never
    double-counts the same evidence across rounds. Uploaded observations are
    not spatially clipped to the planned route — a crew may legitimately
    deviate, and the uploader owns the positions.
  - `run_pipeline.py --observations <file.json>`: replay mode — skips the
    synthetic ground-truth simulation and forces a single round (an uploaded
    batch is a one-time delivery). Verified end-to-end: replayed observations
    shift the posterior and re-center the passive-recovery zones on the
    uploaded positions.
  - `SurveyExecutor` protocol refined: now declares `execute_plan` (the
    method `run_adaptive_loop` actually drives) alongside `execute`, and is
    `@runtime_checkable` so executors can be validated at the boundary.
  - Docs: RFC 0002 gains an "Observation upload contract (mode 3)" section
    and marks mode 3 implemented.
  - Tests: +20 (round-trip, schema versioning, ISO fields, empty batch,
    schema/field/bounds validation, one-shot replay semantics, protocol
    conformance, replay-in-adaptive-loop no-double-count, CLI replay mode).
    Suite now **170 passed**.
- **Report vocab tooling** (`flotsam_pipeline/font_subset.py`): the CJK
  subset rebuild procedure, scripted and tested. `collect_vocab()` gathers
  every character the report needs (CJK from `report_pdf.py` +
  `regions.py`, ASCII, symbols); `--check` verifies the bundled subset
  covers it (exit 1 on gaps — CI-ready invariant); `--rebuild --source
  <full font>` regenerates the subset via pyftsubset and writes
  `fonts/vocab.txt`. The first `--check` run caught a real gap (`∈`
  added by recent comments) and the rebuild closed it. Tests: +5. Suite
  now **150 passed**.
- **Report PDF export** (`flotsam_pipeline/report_pdf.py`): the
  "referenceable, reportable" distribution field as an offline, shareable
  blueprint-styled PDF — A4 landscape, deep navy + thin cyan line-art (same
  palette as the Mission Console), mono type, no raster heatmaps.
  - Up to 3 pages: (1) mission summary — stats blocks, hotspots, sorties,
    passive recovery zones, wind windows; (2) posterior distribution field
    map — log-spaced density contours + dashed confidence contours +
    source/hotspot/recovery markers; (3) forecast evolution frame grid
    (t+6h…t+48h). Pages degrade gracefully when `distribution_field.nc` or
    `evolution.nc` is absent.
  - Console: `/api/run/{key}/report.pdf` renders on demand (matplotlib
    `PdfPages`, no new runtime deps) and caches to `runs/<key>/report.pdf`;
    topbar link "汇报 PDF REPORT PDF". CJK region names render via system
    font fallback (Arial Unicode MS / Heiti TC); glyph-fallback warnings
    suppressed in the render scope.
  - matplotlib 3.10 compat: per-level contour widths via `linewidths=[...]`
    (`QuadContourSet.collections` was removed).
  - CJK portability: an OFL-licensed Noto Sans SC subset (157 KB, covering
    every CJK character used by the report + region registry) ships in
    `flotsam_pipeline/fonts/` and is registered at render time, so Chinese
    region names render identically on machines without system CJK fonts
    (e.g. Linux servers). Tests assert the subset covers the full report
    vocabulary and that the PDF text layer contains the Chinese strings.
  - Tests: +9 (3/2/1-page renders, missing-manifest error, endpoint 200 +
    cache + `%PDF` magic, 404, font validity/vocab/registration/CJK
    extraction). Suite now **145 passed**.
- **Forecast evolution** (`flotsam_pipeline/evolution.py`): the drift
  probability field as a time series. `build_evolution()` runs the same
  `advect_2d` pass once with `save_every` = slice interval and bins each
  snapshot onto the probability grid — one advection yields all frames
  (t+6h…t+48h at 6h spacing by default), each per-snapshot normalized
  (sum=1). Same grid/spread/seed as `build_probability_field`, so the last
  frame is bit-identical to the single-frame field (test-verified).
  - Wired into `run_pipeline.py` (step 1b) → `evolution.nc` (CF NetCDF,
    time × lat × lon), archived per run by `archive_run`.
  - Console: `/api/run/{key}/evolution` endpoint + FORECAST EVOLUTION
    section — a toggle swaps the density contour layer from the posterior
    distribution field to the selected forecast frame; a slider steps
    through frames with a `t+NNh` readout; a play button auto-plays the
    frames in a loop (900 ms/frame at 1×, wraps to the first frame; speed
    tiers 0.5×/1×/2× apply live). Playback is rAF-driven with a contour
    cross-dissolve between frames (`ContourLayer.setAlpha`): the outgoing
    frame's contours fade out while the incoming frame's fade in, masking
    topological pops where contours are born/die; per-frame contour caches
    mean ticks only update alpha (no marching-squares or DOM churn per
    tick). The readout shows the interpolated forecast time; stopping snaps
    to the nearest integer frame and restores single-layer exact rendering.
    Dragging the slider or disabling the layer pauses playback. Old runs
    without `evolution.nc` return 404 and the controls disable themselves
    ("无演化数据").
  - Honest framing: snapshots are predictions (particle positions given the
    current field), not observations; accuracy inherits the prediction
    subsystem (~15-25 km regional scale, 24-48h reliable window).
  - NetCDF gotcha fixed: time coordinate uses plain `units: "hours"` (not
    `"hours since forecast start"`, which xarray tries to CF-decode as a
    date) + `decode_times=False` on read.
  - Tests: +7 (shape/normalization, last-frame ≡ single field,
    determinism, spreading support, save/load roundtrip, endpoint, 404).
    Suite now **136 passed**.
- **Multi-run comparison** (`web_console` `/api/compare?a=&b=`): compare two
  runs of the same region — Δ(B−A) density diff rendered as contour line-art
  (cyan solid = increase, amber dashed = decrease) plus honest numeric change
  stats: Pearson correlation, redistributed-mass fraction (Σ|Δρ|/2), and
  top-1 hotspot shift in km. Cross-region comparison is rejected (no spatial
  meaning). Note: the pipeline is deterministic (fixed seeds + cached
  currents), so identical inputs reproduce identical fields — meaningful
  diffs require different inputs. Tests: +4. Suite now **129 passed**.
- **Passive recovery planning** (`flotsam_pipeline/recovery.py`) — the
  north-star's fourth stage (predict → survey → locate → **recover**):
  - Confirmed distribution field (cells with confidence ≥ 0.7) →
    density-weighted recovery zones → **passive intercept points** computed by
    forward-advecting each zone centroid along the same current field
    (interceptor philosophy: a fixed boom doesn't chase plastic — the current
    delivers it). JSON contract `flotsam.recovery-plan/v1`.
  - Wired into `run_pipeline.py` (step 6b) and archived per run; the Mission
    Console renders zones (dashed circles), intercept points (diamonds), and
    drift vectors, with a PASSIVE RECOVERY telemetry section and
    `/api/run/{key}/recovery` endpoint.
  - Honest framing: planning advice only, no real recovery hardware; only
    observation-confirmed mass is committed to recovery.
  - Tests: +8. Suite now **125 passed**.
- **Mission Console** (`web_console/`): a blueprint-style web viewer for the
  agentic pipeline's output — the "referenceable, reportable regional
  pollution distribution field" made interactive. SpaceX tech-blueprint
  line-art aesthetic (deep navy, thin cyan contours, mono type, no heavy
  shadows).
  - `report.py` now emits `run_manifest.json` (schema
    `flotsam.run-manifest/v1`) carrying region/forcing/sources/summary/
    hotspots/wind-windows/sorties/per-observation coordinates.
  - `run_pipeline.py` passes `sources`+`bbox` to the report and archives each
    run to `pipeline_output/runs/<region>_<UTC ts>/` for console replay.
  - Backend: FastAPI REST over `pipeline_output` (`/api/runs`,
    `/api/run/{key}/{manifest,plan,field,report}`, `/api/regions`,
    `/api/health`); NetCDF → JSON for the field.
  - Frontend: Leaflet + a canvas **marching-squares contour renderer** for the
    density/confidence fields (pure line-art, no raster heatmap), drone-swarm
    mission playback timeline, layer toggles, hotspot/sortie/wind telemetry.
  - `web_console/test_console_logic.mjs`: Node `vm` smoke test — 27 numerical
    assertions on contour generation, playback interpolation, field sampling,
    and formatters (no image reading, per project constraint).
  - Launch: `python -m web_console.app` → http://localhost:8300.
  - Tests: +16 (run-manifest schema/consistency, console API endpoints,
    `archive_run`). Suite now **117 passed**.

- **Validation campaign** (`flotsam_pipeline/validation_campaign.py`):
  statistically meaningful multi-region, multi-period validation —
  6 regions (Kuroshio, Gulf Stream, North Atlantic Drift, Agulhas,
  California Current, US East Shelf), 75 real GDP drifters, comparing
  currents-only vs currents+2%-windage. Run via
  `python -m flotsam_pipeline.validation_campaign`.
  **Honest headline result**: mean skill is negative (−0.55) but this is a
  statistical artifact of near-stationary drifters (actual drift → 0 makes
  skill → −∞); the robust **median skill is +0.23** and 59% of drifters
  beat the no-motion baseline. Skill is high in strong coherent jets
  (Kuroshio median +0.56, Gulf Stream +0.28) and in the **coastal US East
  Shelf (mean +0.28, median +0.31, 73% beat baseline — the closest real
  proxy for the product's coastal target scenario)**; poor in weak/
  eddy-dominated regions (California Current −0.27). Median absolute
  separation ~22 km/24h. Windage *hurts* drifter skill (as expected: GDP
  drifters carry a 15 m drogue and follow subsurface flow, so they are an
  imperfect proxy for surface-floating plastic).
- **Lead-time sensitivity study** (`run_leadtime_study`,
  `--leadtime-study`): skill vs forecast lead time (24/48/72 h) on the same
  drifters. **Key operational finding**: skill decays toward zero by 72 h in
  the two largest samples — Gulf Stream (n=29): median skill +0.28 → +0.13
  → −0.08; US East Shelf (n=11): +0.31 → +0.08 → −0.02. The reliable
  planning window is **24-48 h, not the 72 h used by the demo**. (Kuroshio
  n=4 stays positive to 72 h but the sample is too small to generalize.)
- **Target-estuary self-check** (`run_estuary_selfcheck`,
  `--estuary-selfcheck`): synthetic-twin consistency check for the target
  estuaries (Yangtze/Pearl), which have **no real GDP drifters** (GDP is an
  open-ocean program). Explicitly labeled as a pipeline-consistency check,
  NOT real-world skill — the "truth" is generated by the same advection
  kernel with an independent seed + diffusion, so separations are small
  (2-3.5 km) and not comparable to real-drifter skill.
- **Real-drifter validation now works end-to-end**
  (`python -m flotsam_pipeline.external_validation --source erddap`):
  historical GDP drifters (NOAA/AOML ERDDAP) matched against
  time-coincident HYCOM GLBy0.08 1/12° historical analysis currents.
  First real-world result: 4 Kuroshio drifters, 24 h forecasts, mean
  separation 14.5 km, **mean skill 0.552, 100% beat the no-motion
  baseline** — the prediction stack's first validation against real
  ground truth (previously only synthetic-twin).
- **Historical HYCOM currents** (`fetch_hycom_historical`): GLBy0.08
  GOFS 3.1 global 1/12° analysis archive (2018-12 to 2024-09, 3-hourly)
  via OPeNDAP, with the same region/time subsetting and NetCDF caching as
  the near-real-time fetcher. Required for validating against historical
  drifters.
- **Region pre-flight check** (`flotsam_pipeline/preflight.py`):
  `run_pipeline --region <key> --check` validates the region definition
  (bbox/source/base geometry) and probes every data source (HYCOM, ECCO,
  ERA5, Marine waves, precipitation) with lightweight fetches, reporting
  per-source availability before committing to a full run. Exit code 0/1
  for scripting.
- **Tunable pipeline parameters**: `run_pipeline` gains `--duration`
  (forecast hours, default 72), `--rounds` (max adaptive rounds, default 5),
  and `--drones` (fleet size, default 2); Stokes/precipitation fetch windows
  now scale with the forecast duration.
- **Boustrophedon coverage paths** (`mission_planner.py`): the planner now
  flies lawnmower-style survey lines by default — cluster cells are grouped
  into latitude rows, each row becomes an east-west line through the cell
  centers, and lines alternate direction. This is the standard real-drone
  mapping pattern and guarantees detection when swath width ≪ cell size
  (nearest-neighbor hopping only samples points). `path_mode="nearest"`
  keeps the v0.2 behavior. Threaded through `plan_mission`,
  `run_adaptive_loop`, and `_plan_from_targets`.
- **Multi-region generalization** (`flotsam_pipeline/regions.py`): estuary
  source registry decoupled from pipeline code. 9 global estuaries
  pre-registered (Yangtze, Pearl River, Yellow River, Mekong, Ganges,
  Mississippi, Nile, Amazon, Rhine), each defining bbox, release sources
  (estuary positions + relative strengths), and drone base location.
  `run_pipeline` gains `--region <key>` (default `yangtze`) and
  `--list-regions`; the hardcoded Yangtze bbox/sources/base are now
  region-driven. Adding a new estuary = one `RegionSpec` entry.
- **Stokes drift forcing** (`flotsam_pipeline/stokes_drift.py`): wave-induced
  surface transport from the Open-Meteo Marine API (zero-registration).
  Deep-water Stokes velocity `u_s = 4π³H²/(gT³)` from hourly wave
  height/period/direction, gridded fetch with bilinear space + linear time
  interpolation, and automatic Forecast/Historical endpoint selection.
  Wired into the advection kernel as a direct velocity term
  (`advect_2d(..., stokes_uv_fn=...)`) alongside windage, and threaded
  through `build_probability_field`.
- **River dynamic input** (`flotsam_pipeline/river_forcing.py`):
  precipitation → linear-reservoir runoff → batched particle release +
  time-varying source strength. River plastic input now responds to
  rainfall: particles are released over time following the runoff
  hydrograph (per-particle `release_date`, already supported by the kernel),
  and source strength scales with window-mean runoff vs baseline.
  `ReleaseSource` gains an optional `release_times` field.
- **Prediction benchmark** (`flotsam_pipeline/benchmark.py`): 6
  analytic-solution standard cases — uniform flow, circular flow (radius
  conservation), pure diffusion (σ² = 2KT), windage drift, Stokes drift,
  batched release — each scored PASS/FAIL against a threshold, with a
  markdown scorecard. Run via `python -m flotsam_pipeline.benchmark`.
  Current result: 6/6 (advection error < 40 m over 24 h, radius drift 0.3%,
  diffusion σ error 0.2%).
- **External validation framework** (`flotsam_pipeline/external_validation.py`):
  validates the full prediction stack against drifter trajectories —
  deterministic single-particle forecast from the release point, scored by
  separation distance and skill (1 − separation/actual-drift, the standard
  drift-forecast metric). Pluggable `DrifterTrack` sources:
  `fetch_gdp_drifters` (NOAA/AOML Global Drifter Program 6-hourly QC data
  via ERDDAP, when the endpoint is reachable) and `make_synthetic_drifters`
  (offline twin experiment: same kernel, independent RNG seed + sub-grid
  diffusion, bounding the predictable skill). Run via
  `python -m flotsam_pipeline.external_validation [--source synthetic|erddap]`.
- **Pipeline tests** for Stokes (physics, compass→uv, grid interpolation),
  river forcing (runoff recession, batched release window/distribution,
  strength bounds, probability-field integration), the benchmark,
  external validation (scoring, twin generation, report rendering),
  the region registry, boustrophedon coverage paths, cross-process
  reproducibility, GDP drifter fetch, historical HYCOM currents, the
  validation campaign, the estuary self-check, and the lead-time study —
  suite now 78 tests.

### Changed

- **Published GitHub Release v0.3.0; protected `main`; repository metadata**
  (REL). Release notes plus the CI-built wheel/sdist are attached to
  `v0.3.0`; `main` now requires the four PR checks (strict, up to date), a
  pull request, and blocks force pushes/deletions (`enforce_admins=false`, so
  the maintainer can still push directly). Repository description and topics
  set. PyPI remains unpublished by decision.

- **Test lanes, coverage gate, release automation and a version-surface gate**
  (DX2). The portable suite now has opt-out `slow` / `network` markers (twin and
  residual-zone E2E experiments, live ERDDAP/FVCOM tests) and
  `make test-fast` runs the remaining ~1,220 tests in ~1 min; the full suite
  remains the PR gate. `pytest-timeout` puts a 600 s ceiling on every test so a
  dead URL fails instead of hanging CI. Coverage is measured with
  `pytest-cov` (88 % baseline) and gated at 86 % in a `coverage` CI job that
  runs on main pushes only and uploads `coverage.xml`; `make coverage` is the
  local form. `scripts/check_version.py` pins the version surfaces
  (`_version.py` / `CITATION.cff` / README BibTeX / CHANGELOG) and is wired into
  `make lint`, the lint job and pre-commit; its strict mode (`make
  release-check`, release workflow) additionally rejects changelog headings
  newer than the package. `.github/workflows/release.yml` builds and
  `twine check`s sdist+wheel on `v*` tags (PyPI publishing left to a deliberate
  trusted-publishing step; `make build` is marked phony because the repo
  already contains a `build/` directory that would shadow the target).
  **Open decision surfaced by the gate:** CHANGELOG
  has `[0.3.0]`/`[0.2.1]` headings while the package is `0.2.0`; a release tag
  is blocked until they are reconciled.

- **Developer workflow: one-command entry points, local CI parity, and faster
  CI** (DX). `make` now exposes `install-dev`, `lint`, `format`, `docs-check`,
  `test`, `test-serial`, `test-verify`, `ci`, `figures` and `demo` targets;
  [`scripts/ci_local.sh`](scripts/ci_local.sh) mirrors the GitHub workflow
  step by step. `scripts/check_docs.py` guards relative links, GitHub heading
  anchors and bilingual pairs — it is wired into the lint job, pre-commit and
  `make lint`. Building it exposed GitHub's slugger nuance (removed punctuation
  such as `+` keeps its surrounding spaces as a double hyphen); its first run
  therefore flagged two `docs/USAGE.md` anchors that were actually correct —
  the checker now matches github-slugger and those anchors verify.
  New [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) documents setup, test layout,
  architecture guards, landing changes and CI debugging. Added
  `.pre-commit-config.yaml` (black 26.1.0, yaml/toml/large-file hygiene, docs
  and font gates) and `.editorconfig`; the `test` extra now carries
  `pytest-xdist` and the portable suite runs with `-n 4 --dist loadfile`
  (local full suite 6m53s -> 3m39s). CI gained pip caching, concurrency
  cancellation, explicit job timeouts, `fail-fast: false` for the Python
  matrix, and Node-24 action versions (`actions/checkout@v7`,
  `actions/setup-python@v7`), which also clears the Node-20 deprecation
  annotation. `.github/dependabot.yml` keeps those actions current (grouped
  weekly PR), and the pull-request checklist now asks for `make lint`,
  `make test` and `make ci` before review.

- **Documentation rewritten in academic form; long-form operating detail moved
  out of the README** (docs). The README (English and Chinese) is now a concise
  paper-style overview — abstract, keywords, numbered sections, captioned
  figures and tables, references — at roughly half its previous length. The
  ~360-line inline run narrative moved to `docs/USAGE.md` (new operating
  manual); `docs/ATTRIBUTION.md` (new) carries the licence/provenance audit that
  used to sit in the README; `docs/README.md` (new) is the documentation map.
  Figures are generated by `scripts/make_figures.py` (banner, system
  architecture, validation, windage, beaching) from numbers in the committed
  reports, and the README uses them in place of the single hand-made hero image.
  The design documents are now English-canonical with the Chinese originals kept
  as `*_zh.md` translations (`VALIDATION`, `CAPABILITY_AUDIT`,
  `TECHNICAL_ROUTE`, `agentic_pipeline_architecture`, `contracts`). No code,
  contract, or reported number changed.

- **Test files renamed from wave numbers to domains** (E-34). All 56
  `tests/test_wave_*.py` files were named after the internal hardening pass that
  produced them (`test_wave_bv.py`), so finding the tests for a module meant
  opening docstrings. They are now named after what they test —
  `test_twin_pin_determinism.py`, `test_opendrift_crossval.py`,
  `test_contract_docs_sync.py` — with every reference updated in the same commit
  (CI's verify job, the oracle-file guard, docs, and one real cross-file import).
  No test body changed: 1315 passed / 2 skipped before and after.

- **Distribution renamed to `flotsam-drift`** (E-33, continued). The wheel used to
  be called `ADVECTOR` after the vendored upstream package, which named the
  product after its ancestry. PyPI's `flotsam` is taken by an unrelated project,
  so the distribution is `flotsam-drift`; version comes from
  `flotsam_pipeline/_version.py`. Import package names are unchanged —
  `flotsam_pipeline`, `flotsam_watershed`, and the vendored `ADVECTOR` package
  (kept as lineage, no longer the distribution name).

- **One version authority** (E-33): `pyproject.toml` now reads its version from
  `flotsam_pipeline/_version.py`; `flotsam_pipeline` and `flotsam_watershed`
  report that same number (one wheel, one track). The vendored snapshot
  `ADVECTOR/_version.py` (0.1.0) stays as upstream lineage and is documented as
  *not* the product version.
- **Declared, guarded window divergence** (E-13): the two campaign registries
  (`validation_campaign.CAMPAIGNS`, `drogue_campaign.DROGUE_WINDOWS`) shared
  regions with silently different windows — `us_east_shelf` is 30 days in the
  validation campaign (the window the published n=11 drifter sample came from)
  and 14 days in the drogue campaign (which reports 0 drifters there). Both
  values are kept;
  the difference is now explicit and machine-checked in
  `tests/test_validation.py::TestCampaignWindowConsistency`.
- **Root run products are no longer version-controlled** (E-32):
  `decision_trace.json`, `mission_plan.json`, `recovery_plan.json`,
  `run_manifest.json`, `pollution_report.md` and `distribution_map.png` are
  rewritten by every `run_pipeline` invocation, so tracking them left the working
  tree dirty after any run and let the committed copy drift from the code that
  produced it. Curated evidence (`*_report.md`, `*_figure.png`, campaign JSONs,
  `pipeline_output/runs/`) is still tracked.

- **Default forecast duration 72 h → 48 h** (`run_pipeline --duration`,
  `build_probability_field(duration_h=)`): the lead-time study shows skill
  decays toward zero by 72 h, so the demo default now sits inside the
  validated 24-48 h planning window. Docs/docstrings updated to match.

- `run_pipeline.py`: `--stokes/--no-stokes` and
  `--river-dynamic/--no-river-dynamic` flags (both default on); the demo now
  runs HYCOM currents + ERA5 wind + Stokes drift + precipitation-driven
  river input end-to-end.

### Removed

- The dead, hard-coded maturity chip in the watershed console
  (`ws-maturity-chip`, "B/C · 物理守恒已核对"): a static claim with no handler,
  duplicating the live `/api/watershed/calibration-check` badge that already
  reports the real self-check. The header connection state now stays silent until
  a request actually succeeds or fails (E-47).
- Flight-control translation layer (`flotsam_pipeline/hardware_adapter.py`)
  and the field-experiment partnership proposal. This open-source tree is
  the drift software only. See `docs/TECHNICAL_ROUTE.md` and
  `docs/VALIDATION.md`.

### Fixed

- **CI was red for environment reasons, not code: five job-level fixes**
  (CI). All of them were already failing on the 2026-12-06 run; the academic
  docs commit did not change any test input.
  1. Python 3.12 virtualenvs no longer bundle `setuptools`, so the nine
     dependency-guard tests that parse `setup.cfg` died with
     `ModuleNotFoundError`. `setuptools` is now a `[test]` extra (and the guard
     test asserts it stays one).
  2. The emulator tests hard-failed without scikit-learn even though their
     docstring promised to skip. They now skip when the optional dependency is
     absent, and `scikit-learn` is in `[test]` so CI still exercises the
     emulator instead of only skipping it.
  3. The watershed report preferred system CJK fonts; on Linux CI (no CJK
     fonts) matplotlib fell back to DejaVu, emitted missing-glyph warnings,
     and the "zero warnings" acceptance test failed. The bundled Noto subset
     vocabulary now includes `flotsam_watershed/report_pdf.py` and the modules
     that generate the report's dynamic site/scenario names; the subset was
     rebuilt (442 -> 870 CJK chars, 166 -> 268 KB) and the watershed report now
     prefers the bundled font like the ocean report. Verified by rendering with
     the system CJK fallback list emptied: zero glyph warnings.
  4. The verify job installed `parcels>=3.0`, which resolved to Parcels 4.x;
     Parcels 4 is a rewrite whose `FieldSet` no longer has
     `from_xarray_dataset`, so the oracle suite failed on the API. The
     `[verify]` extra now pins `parcels>=3.0,<4` — the cross-validation
     coefficients in `docs/VALIDATION.md` were calibrated on Parcels 3.1.4.
  5. The Python 3.11 job additionally hit a pre-existing exact-value pin in
     `test_twin_pin_determinism`: on Linux 3.11 one detection sits on a
     numerical knife-edge (23 observations vs 22 on the reference environment;
     CPython 3.12 switched builtin `sum()` to compensated summation and libm/
     scipy last-bit differences act on the same boundary). The test now pins
     both documented variants and keeps the in-process bit-reproducibility
     assertion; a third variant still fails and requires a deliberate verdict.
  Verified in clean venvs matching CI: the previously failing portable tests
  23 passed; the verify suite 69 passed / 2 skipped; the full portable suite
  1308 passed / 9 skipped.

- **`mission_planner.cluster_targets` mis-ordered its seed selection: the second
  point's longitude and latitude reached `haversine_km` swapped** (E-36). The bug
  had been preserved bit-for-bit through an earlier refactor because fixing it
  moves published numbers; it is fixed now, and the twin digest pinned in
  `tests/test_twin_pin_determinism.py` was regenerated deliberately: recovery zones 2
  (unchanged), detections 23 → 22, overlap70 0.209 (unchanged) on the synthetic
  offset scenario.

- **Offline-ecco priors no longer collapse to point masses on land — a source
  that falls on a land-masked (NaN-current) cell can now be relocated to the
  nearest wet cell, closing the BV pre-registration (sub-grid correction,
  opt-in; default stays bit-identical)** (Wave BZ): BV's secondary finding
  showed that on the real-ECCO 1° climatology, 2 of the 3 Yangtze sources
  (苏北口, 杭州湾) sit on land-masked cells, so their released particles never
  move (NaN currents + tiny eddy diffusion) and each collapses into a stationary
  point mass *on land* — re-measured here: per-source prior = 1 cell each, full
  24 h prior = 10 cells (168 h: 15). BZ adds
  `probability_field._relocate_dry_sources_to_water`, which detects any source
  whose nearest field cell has U/V NaN at all times and moves it to the nearest
  wet-cell center (equirectangular distance, longitude wrap-aware), recording the
  move in `meta.relocated_sources` (declared positions stay in `meta.sources`);
  `run_pipeline` prints a one-line summary per relocated source. Measured on the
  real ECCO with the fix enabled: both dry sources relocate ~43 km to water; full
  prior 24 h 10→17 cells, 168 h 15→36.
  - **The relocation is opt-in (`build_probability_field(...,
    relocate_dry_sources=True)`), enabled only for the production prior in
    `run_pipeline`; the default is False = bit-identical for every existing
    caller.** This is not a style choice — the first (universal) implementation
    relocated dry sources in *every* prior, including the twin's offset *truth*
    field, and silently broke three controlled experiments
    (`test_wave_bd/be/bf`): the truth source list is the declared list shifted by
    a known Δ, and an offset source can land on a dry cell, so relocating it moved
    the ground truth and destroyed the "truth = prior sources + known Δ" geometry
    (hit rates fell to 0). The test suite caught it; the fix is opt-in so the
    production prior gets the correction while all controlled experiments and
    library callers keep their exact behavior. Wet sources are never moved in any
    mode, so the synthetic sample field and production HYCOM 1/12° are untouched
    (the `relocated_sources` meta key is added only when a move actually happens).
  - Honest boundary: this fixes the *degenerate point-mass-on-land* failure, not
    the weak-current limitation — the ECCO climatology's regional currents are
    still ~0.06–0.08 m/s, so offline-ecco mobility spreads slowly; that is a data
    property, not a bug, and production defaults to `--currents hycom`. Validation
    (`tests/test_dry_source_relocation.py`, 6 tests): pure-function relocation (wet untouched;
    dry→unique nearest wet with from/to/dist; all-land field returns unchanged
    without crashing), opt-in behavior (mass leaves the land cell; meta recorded),
    default-off bit-identity (dry source stays put, no meta key), and wet-source
    no-op even when opted in. BD/BE/BF twins re-verified green. Offline suite
    1105 passed, 1 skipped (the 4 live network tests were deselected this run —
    the HYCOM thredds server was transiently unresponsive; they passed in the
    prior full-suite run and are unrelated to this offline change).

- **The offline-replay assimilation now models false alarms at the
  operator-supplied `--replay-false-alarm` rate instead of a fixed 0.05 —
  closing the caliber desync BX pre-registered (one sensor, one number)**
  (Wave BY): BX wired the crew's false-alarm rate into the recovery-zone
  evidence annotation, but the replay assimilation still modeled false alarms
  at its calibration default 0.05 regardless — so the *same* uploaded
  observations were denoised at one rate and evidence-flagged at another. BY
  aligns them: `_run_offline_replay` now parses `--replay-false-alarm` once
  (before assimilation) and passes it as `p_false_alarm` to
  `assimilate_bayesian`, reusing the same value for the BT evidence annotation
  (the duplicate computation near `plan_recovery` is removed). Default
  `--replay-false-alarm=0` → assimilation falls back to the calibration default
  0.05 and no annotation is emitted (bit-identical). Because BY now routes the
  operator value into the assimilation's `0 < p_fa < p_d` constraint, a guard at
  the CLI rejects `p_fa ≥ p_d` (replay detection rate p_d=0.75) with a readable
  error instead of an assimilation traceback. Validation
  (`tests/test_replay_zone_evidence.py`, +3 tests via a spy on `assimilate_bayesian`):
  assimilation receives the operator rate when >0, receives 0.05 by default
  (bit-identity), and an out-of-range rate exits cleanly. 1103 passed.

- **The validation report is now reproducible — the twin's current field is
  pinned to the deterministic synthetic sample field; before, it silently
  depended on whether a gitignored real-ECCO file happened to exist locally
  (NEGATIVE-FINDING SELF-AUDIT; this caught a real report/code desync before it
  was committed as if nothing changed)** (Wave BV): regenerating
  `recovery_validation_report.md` produced numbers that did NOT match the
  committed report (e.g. 结果二 Δ12 km: committed 2 zones / 40 obs / 20.6%
  prior-truth overlap vs regenerated 1 zone / 36 obs / 0.0%). Investigation
  established the code itself is fully deterministic — prior- and offset-mode
  twins reproduce bit-for-bit across separate processes, and the sample-field
  generator is analytic (no RNG) hence deterministic. The discrepancy was the
  **current field**: the twin reads `load_current_field(source="ecco")`, which
  prefers the gitignored real-ECCO climatology `aligned_currents_2d.nc` when it
  exists locally and only otherwise uses the synthetic sample field. The
  committed report was generated on the synthetic field (the same field the
  `test_wave_*` suite uses); regenerating on a machine that happens to have the
  real-ECCO file silently switches fields and drifts. Left unfixed, every future
  regeneration would have quietly desynced the report from the committed
  evidence.
  - **The fix**: `recovery_validation._pin_validation_field()` pins the report
    twin to the deterministic synthetic sample field by default (generating it if
    absent), honoring an explicit `FLOTSAM_ECCO_NC` override. This realizes the
    twin's documented promise ("离线合成场, 同输入逐位复现") and matches the test
    suite's field. After the fix, regeneration reproduces the committed numbers
    exactly — the only diff vs the prior report is the BU text.
  - **Guard** (`tests/test_twin_pin_determinism.py`, 4 tests): pin behavior (unset→synthetic
    generated & exported; explicit→respected) plus offset-twin
    bit-reproducibility with pinned n_zones / n_obs / overlap /
    observation-fingerprint, so any future code change that alters twin results
    fails loudly and forces a conscious report regeneration + changelog note
    instead of a silent desync. Full suite 1096 passed.
  - **Secondary finding (pre-registered, not fixed here)**: on the real-ECCO
    climatology, 2 of the 3 Yangtze sources sit on land-masked (NaN-current)
    cells and regional currents are weak (~0.06 m/s, under one 0.1° cell per
    day), so offline `--currents ecco` advection is degenerate — the prior
    spreads to only 8 cells in 24 h and 16 in 168 h. Production defaults to
    `--currents hycom` and is unaffected, but any offline-ecco mobility analysis
    is. Pre-registered: relocate sources to wet cells / validate coastal
    advection before citing offline-ecco mobility results.

- The in-progress Wave AY `wind.py` rewrite (cached ERA5 fetch) removed the
  module-level `make_era5_wind_fn` import, breaking the monkeypatch seam in
  `test_era5_fallback_to_climate_offline` — the test now patches
  `wind_era5.fetch_era5_wind` (the seam the lazy loader actually uses).
  The ERA5→climate fallback behavior itself was intact.

- **False alarms are now falsifiable in Bayesian assimilation**
  (`bayes_assimilation.py`, Wave AW): three structural false-positive
  vulnerabilities. (1) The non-detection mask excluded the entire 3σ
  detection kernel from negative evidence, so a strong false alarm
  immunized a ~3 km neighborhood against refutation forever — now
  observations are attributed to their owning sortie (drone_id + time
  window) and only that sortie skips its own detection core
  (kernel weight ≥ 0.5); later independent re-flights accumulate negative
  evidence normally, so false alarms can be surveyed down. Unattributable
  observations (replay/satellite) keep the conservative full shield.
  (2) Detection evidence is now capped — per-observation effective count
  and per-cell total log-odds both bounded to `max_count_evidence`
  (default 5) equivalent detections; uncapped, a single count=100
  satellite-proxy detection (or ~25 correlated same-cell false alarms at
  30 s sampling) pinned a cell at p≈1. (3) Confidence no longer
  normalizes update counts by the global max — that let one heavily
  re-detected cell (e.g. a false-alarm cell hit 25×) suppress every
  other cell below the conf≥0.7 recovery gate; it now uses absolute
  update gating, so single-pass-confirmed cells reach proper confidence.
- **Adaptive-loop range-feasible targeting** (`adaptive_loop.py`): targets
  farther than range/2 from base are filtered before clustering — they
  could never satisfy `plan_sortie`'s segment+return range check and
  degenerated into at-base waypoints, burning a whole round on zero
  observations.
- **Persistent plastic is re-detectable** (`drone_simulator.py`): the
  consumed-particle set now resets per `execute_plan` (per round). Drones
  photograph plastic, they don't collect it — previously a revisit to a
  confirmed cell found nothing by construction and the Bayesian
  non-detection update eroded genuinely confirmed mass round over round.

- **`_local_spread` shape bug** (`probability_field.py`): the uncertainty
  proxy returned `(H-1, W-1)` instead of `(H, W)` — one row/col short of the
  probability grid. Latent because nothing consumed `uncertainty` with shape
  validation; the new `prior.nc` writer (first code to persist both arrays)
  caught it. Fixed by padding the integral image with a leading zero row/col
  so the box-filter output aligns with the grid.
- **Atomic run promotion** (`run_pipeline.py`): pipeline artifacts are now
  written to a per-run staging dir (`pipeline_output/.staging/<region>_<pid>/`)
  and promoted to the root "latest" layout only after the full run succeeds
  (archive → promote → staging cleanup). Previously each step wrote straight
  to the root, so any interrupted run (kill / ENOSPC / Ctrl-C) left a
  half-written, region-inconsistent "latest" layout (e.g. region A's
  `evolution.nc` next to region B's manifest) that the console served.
  Stale staging dirs (>1 h) are reclaimed on the next run; `.staging/` is
  gitignored. Tests: +1 full-run staging→promote→cleanup E2E; the replay-CLI
  test now asserts an interrupted run leaves the root untouched. Suite now
  **178 passed**.

- **GDP drifter fetch was broken by three query bugs** (previously reported
  as "endpoint unreachable"): ERDDAP constraint operators must be
  URL-encoded (raw `<>` gets blocked by the WAF), constraints use
  `variable>=value` without parentheses, and the time constraint is in
  seconds since 1970 (not days). Response times are ISO-8601 strings.
  All fixed; HTTP 404 (no matching drifters) now returns an empty list
  instead of raising.
- **Cross-run reproducibility**: `build_probability_field` seeded its
  release-spread RNG with the builtin `hash(src.label)`, which is randomized
  per process by `PYTHONHASHSEED` — the same input produced a different
  probability field on every run. Now uses `hashlib.sha256` (deterministic),
  with a subprocess-based regression test pinning byte-identical output
  across hash seeds.

## [0.3.0] - 2026-12-14

> This release also ships the internal governance, CI and documentation
> hardening recorded under [Unreleased] through 2026-12-14; those entries stay
> under the development heading until the next version renumbers them.

### Added

- **HYCOM ESPC-D-V02 near-real-time currents** (`flotsam_pipeline/hycom_currents.py`):
  1/12° (~9 km) global ocean currents via free OpenDAP, 3-hourly, analysis
  through ~present plus an 8-day forecast. Fetches only the needed region +
  time window + surface layer (a 96 h regional subset downloads in ~3 s vs
  minutes for the full product), normalizes longitude to [-180, 180),
  hand-decodes the time axis (the dataset's `tau` variable breaks xarray's
  `decode_times`), and caches to local NetCDF. `load_current_field(source=
  "hycom"|"ecco")` is the unified entry point; the pipeline auto-falls back
  to ECCO when HYCOM is unreachable.
- **Plateau detection in the adaptive loop** (`adaptive_loop.py`): new
  `plateau_patience` / `plateau_min_gain` parameters — when re-planning stops
  gaining confirmed-mass for N consecutive rounds the loop stops early and
  reports the plateau honestly instead of burning the remaining rounds.
  `RoundStats` gains a `plateau` flag.
- **Pipeline tests** for HYCOM (lon normalization, time decoding, offline
  ECCO source), ERA5 endpoint selection (recent → Forecast, historical →
  Archive), and plateau detection — suite now 28 tests.

### Changed

- **Version surfaces aligned to 0.3.0** (REL): `flotsam_pipeline/_version.py`
  is the single authority; `CITATION.cff`, both READMEs' BibTeX blocks and the
  banner image now derive from it, and `make release-check` passes. The
  release workflow (`v*` tag → build → `twine check` → artifacts) can now run;
  PyPI publishing remains a deliberate trusted-publishing step.
- **Open-Meteo wind endpoint auto-selection** (`web_demo/web/wind_era5.py`):
  ERA5 reanalysis (Archive API) has ~5-day publication latency and rejects
  recent dates with HTTP 400. Windows touching the last ~5 days or the
  future now use the Forecast API automatically, so near-real-time runs
  (HYCOM start = present) get real wind instead of silently falling back to
  climatology.
- **Demo scenario** (`run_pipeline.py`): `--currents hycom|ecco` flag
  (default hycom); sensor tuned to swath 500 m / p_detect 0.75 so the
  end-to-end run converges in 3 rounds (84% → 95% confirmed mass) on real
  HYCOM currents + real ERA5 wind.

## [0.2.1] - 2026-08-16

### Added

- **Pipeline wind forcing** (`flotsam_pipeline/wind.py`): unified wind
  function for the agentic loop — real ERA5 reanalysis wind via Open-Meteo
  (zero-registration) with automatic fallback to the climatological wind
  when offline. Wired into all three consumers: probability-field windage
  (①), planner wind windows (②), and simulator observation-confidence
  degradation (③). `run_pipeline` now accepts `--wind era5|climate`.
- **`MissionPlan` JSON export** (`flotsam_pipeline/plan_io.py`): stable
  schema `flotsam.mission-plan/v1` with versioned round-trip
  (`plan_to_json` / `plan_from_json`), dual unix + ISO-8601 timestamps, and
  schema-version validation. The real-hardware / human-crew integration
  point called out in RFC 0002 "Future work".
- **CJK map rendering** (`report.py`): auto-detects an available Chinese
  font (PingFang / Hiragino / Noto CJK / …) so the distribution map renders
  Chinese labels instead of tofu boxes; log-scale colorbar uses plain-text
  ticks to avoid a missing-minus glyph warning.
- **Pipeline tests** for `plan_io` (round-trip, schema versioning, ISO
  fields) and `wind` (climate source, ERA5 offline fallback, unknown-source
  rejection) — suite now 21 tests.

### Changed

- **Peak-normalized assimilation** (`assimilation.py`): observation evidence
  is now normalized to its peak (bounded multiplicative boost `1 + α`)
  instead of its sum scaled by grid size. The old scheme let one round of
  sparse observations overwhelm the prior, collapsing unobserved prior mass
  and making the `mass_covered` convergence criterion jump to ~100% in
  round 1. The posterior now preserves unobserved prior mass, so the
  adaptive loop genuinely requires multiple rounds.
- **Demo scenario** (`run_pipeline.py`): three dispersed river sources
  (苏北口 / 长江口 / 杭州湾) with a 2-drone swarm and small cluster radius,
  so the end-to-end run exercises real multi-round adaptive re-planning
  (3 rounds, 86% → 96% confirmed mass) instead of converging in round 1.
  Also exports `mission_plan.json` alongside the report.

### Fixed

- Distribution map no longer emits matplotlib "missing glyph" warnings for
  Chinese text or the log-scale minus sign.

## [0.2.0] - 2026-08-16

### Added

- **Agentic pipeline** (`flotsam_pipeline/`, v0.2.0): the five-layer loop
  *predict → plan → survey → assimilate → report* for regional plastic
  pollution mapping, per `docs/agentic_pipeline_architecture.md`:
  - `probability_field.py` — multi-source particle release → normalized
    72 h drift probability field with per-cell uncertainty.
  - `mission_planner.py` — probability × uncertainty target selection,
    greedy geographic clustering, range-closed drone routes (return fuel
    reserved), wind-window scheduling.
  - `drone_simulator.py` — `SurveyExecutor` protocol + simulator
    implementation; the real-hardware integration point.
  - `assimilation.py` — Gaussian-kernel observation assimilation into a
    posterior distribution field with per-cell confidence.
  - `report.py` — markdown pollution report + CF-conventions NetCDF
    distribution field.
  - `adaptive_loop.py` — multi-round adaptive survey: assimilate round N →
    re-plan round N+1 targeting high-density × low-confidence cells
    (information-gain greedy), stop when confirmed density mass reaches
    the target.
  - `run_pipeline.py` — one-command Yangtze Estuary end-to-end demo
    (`python -m flotsam_pipeline.run_pipeline`, ~0.2 s).
- **Pipeline test suite** (`tests/test_pipeline.py`): 15 tests covering all
  six layers plus an end-to-end smoke test on synthetic currents.
- **RFCs**: `docs/rfcs/0001-weather-data-api.md` (wind provider contract)
  and `docs/rfcs/0002-drone-task-planner-api.md` (planner/executor
  boundary and invariants).
- **Example pipeline output** (`pipeline_output/`): generated pollution
  report and distribution field from the Yangtze Estuary demo.
- **Real ERA5 wind forcing** (`web_demo/web/wind_era5.py`): fetches hourly
  10 m U/V wind from the Open-Meteo Archive API (ECMWF ERA5, 0.25°,
  zero-registration) over a small grid around the release point, with
  bilinear space + linear time interpolation. `/simulate` now accepts
  `wind_source: "climate" | "era5"` and falls back to the climatological
  approximation when the network call fails.
- **Ecosystem evaluation** (`docs/ecosystem_evaluation.md`): assessed
  Parcels, plasticparcels, OpenDrift, PyGNOME, CMEMS/HYCOM/ERA5 data
  sources, and visualization libraries; defined integration priorities
  and license red lines (GPL/AGPL isolation rules).
- **Parcels cross-validation** (`web_demo/verify_against_parcels.py`):
  independent oracle verifying the NumPy kernel against Parcels RK4 —
  uniform flow (0.01 km diff), circular flow radius conservation
  (1.7% drift), and real ECCO 5-day trajectory (0.6 km diff). Run via
  `pip install -e ".[verify]"` then `python web_demo/verify_against_parcels.py`.

### Changed

- Wind function signature in `advect_2d` is now `fn(lat, lon, t)` — the
  time argument enables time-varying (real) wind fields. The climatological
  wind function accepts and ignores `t`.
- Frontend: new wind-source toggle (气候态 / ERA5 真实风) in the control panel.

## [0.1.0] - 2026-08-16

First tagged release of Flotsam — the ADVECT V1.0 science core plus
GPU-free tooling and an interactive demo.

### Added

- **NumPy 2D kernel** (`web_demo/numpy_advector.py`): faithful vectorized
  port of the upstream OpenCL 2D kernel — Taylor-2 advection, eddy diffusion,
  no-beaching boundary handling. Zero GPU/OpenCL dependency.
- **Web demo** (`web_demo/web/`): FastAPI backend + Leaflet/Canvas frontend.
  Click a point on the map → 500 particles × 19-day drift trajectories.
- **ECCO pipeline** (`web_demo/run_pipeline.py`): aligns and time-interpolates
  ECCO EVEL/NVEL surface currents into a single 2D forcing field.
- **Climatological wind approximation** (`web_demo/web/wind_climate.py`):
  analytic trade-wind/westerly/polar-easterly model with 1–5% windage
  (Lebreton et al. 2018) — demos run without downloading wind fields.
- **NumPy kernel test suite** (`tests/test_numpy_advector.py`).
- **CI**: GitHub Actions running lint + non-OpenCL pytest on Python 3.11.
- **Community docs**: bilingual README (EN + ZH), ROADMAP, CONTRIBUTING,
  CODE_OF_CONDUCT, CITATION.cff, issue/PR templates.
- **Open-source strategy** (`docs/open_source_strategy.md`) and science
  library survey (`docs/simulation_libraries.md`).

### Changed

- `pytest` moved from install requirements to the `[test]` extra.
- Version reset to 0.1.0 to mark the start of Flotsam's own release line
  (upstream ADVECT ended at 1.0.1).
- LICENSE updated with modification copyright notice (upstream MIT and
  Boyan Slat attribution preserved).

### Fixed

- Removed hardcoded personal paths from `web_demo/web/app.py` and
  `INTEGRATOR/generate_ECCO_W.py` (now parameterized).
- Fixed stale `src/` path reference in `tests/integration_tests/test_circular_drift.py`.

### Upstream baseline

Everything under `ADVECTOR/`, `INTEGRATOR/`, `documentation/`, and
`tests/src/` is [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
by The Ocean Cleanup (MIT, © 2021 Boyan Slat), unmodified except where noted above.
