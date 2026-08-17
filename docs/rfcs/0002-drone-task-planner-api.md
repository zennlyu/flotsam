# RFC 0002: Drone Task Planner API

- **Status**: Accepted
- **Date**: 2026-08-16
- **Author**: Zenn
- **Implementation**: `flotsam_pipeline/mission_planner.py`, `flotsam_pipeline/drone_simulator.py`, `flotsam_pipeline/observation_io.py`

## Summary

Define the stable API boundary between the **mission planner** (which decides
*where* to fly) and the **survey executor** (which decides *how* to fly —
simulator today, real drone fleet tomorrow). The contract is a single
`SurveyExecutor` protocol plus four dataclasses, so swapping simulation for
hardware never touches the planner, assimilation, or reporting layers.

## Motivation

The agentic pipeline (`predict → plan → survey → assimilate → report`) must
work in three modes with identical planner code:

1. **Simulation** (now): `DroneSimulator` samples a synthetic ground-truth
   field along planned tracks.
2. **Hardware-in-the-loop** (adapter layer ready, no hardware yet): a real
   flight-control adapter executes sorties and returns detections from
   onboard vision models. `hardware_adapter.py` provides the translation
   layer (see below); a concrete driver is the remaining work.
3. **Human-in-the-loop** (implemented): a planner emits a plan
   (`mission_plan.json`), a human crew flies it, and observations are
   uploaded afterwards as a versioned JSON contract
   (`flotsam.observations/v1`, see `observation_io.py`). `ReplayExecutor`
   replays that batch into `run_adaptive_loop`, so assimilation and
   reporting are agnostic to whether observations came from simulation or a
   real flight.

Without a fixed contract, each mode would fork the planner. With one, the
planner is tested once against the protocol and every executor is a drop-in.

## Design

### The protocol

```python
@runtime_checkable
class SurveyExecutor(Protocol):
    def execute(self, sortie: Sortie, spec: DroneSpec) -> list[Observation]:
        """Execute one sortie and return the observations collected."""
        ...

    def execute_plan(self, plan: MissionPlan) -> list[Observation]:
        """Execute a whole plan and return all observations.

        Recommended default: call `execute` per sortie and concatenate
        (see `DroneSimulator.execute_plan`); hardware adapters may override
        to add parallel dispatch / retries.
        """
        ...
```

The planner produces a `MissionPlan` (a list of `Sortie`s plus wind windows);
any `SurveyExecutor` consumes sorties and returns observations. Batching,
retries, and parallelism are the executor's concern, not the planner's.

`run_adaptive_loop` drives the loop through `execute_plan`; single-sortie
consumers use `execute`. The protocol is `@runtime_checkable` so executors
can be validated at the boundary (`isinstance(executor, SurveyExecutor)`).

### Data contracts (all in `flotsam_pipeline/models.py`)

| Type | Direction | Contents |
|---|---|---|
| `ProbabilityField` | planner input | normalized lon/lat probability grid + per-cell uncertainty |
| `DroneSpec` | planner input | fleet size, range, cruise speed, max wind, endurance, swath width, detection probability, base location |
| `MissionPlan` | planner → executor | sorties (ordered waypoints with arrival times), wind windows, metadata |
| `Sortie` | planner → executor | drone id, waypoint list `(lon, lat, t_arrive)`, start/end times, distance |
| `Observation` | executor → assimilation | timestamp, position, detected count, confidence (0–1) |

### Observation upload contract (mode 3)

`observation_io.py` defines the machine-readable contract a human crew (or
external flight platform) uses to feed observations back after flying a plan.
It mirrors `plan_io.py`:

- Schema string `flotsam.observations/v1`; breaking changes bump the version.
- Every timestamp is given as unix seconds (machine-authoritative) **and**
  ISO-8601 UTC (human-readable); the reader relies only on unix fields.
- `observations_from_dict` validates each record and raises `ValueError`
  (with the record index) on: missing fields, non-numeric values, non-finite
  numbers, `lat` outside `[-90, 90]`, negative or non-integer `count`,
  `confidence` outside `[0, 1]`, or booleans masquerading as numbers.
- Returned observations are sorted by time (executor guarantee 1). An empty
  list is legal (a "no detections" flight).

`ReplayExecutor` (in `drone_simulator.py`) wraps an uploaded batch and
implements `SurveyExecutor`. Its `execute_plan` is **one-shot**: the first
call returns the whole batch, subsequent calls return `[]`. This prevents
`run_adaptive_loop` from double-counting the same evidence across rounds
(replaying a batch twice would over-weight it in assimilation). Uploaded
observations are not spatially clipped to the planned route — a human crew
may legitimately deviate, and the uploader owns the positions.

CLI wiring: `run_pipeline.py --observations <file.json>` switches the loop to
replay mode (skips the synthetic ground-truth simulation, forces a single
round, since an uploaded batch is a one-time delivery).

**Offline replay against the archived prior.** A crew typically uploads
observations hours or days after flying — by then the currents have changed,
so re-running prediction would assimilate against a *different* prior than
the one that generated the plan. To replay against the correct prior, every
run archives its prior probability field as `prior.nc`
(`probability_field.save_probability_field_nc`, CF NetCDF with the field meta
as a JSON attribute). Then:

```
python -m flotsam_pipeline.run_pipeline \
    --region <key> --prior runs/<run>/prior.nc --observations obs.json
```

This skips the entire prediction stage (no current/wind re-fetch), loads the
archived prior, assimilates the uploaded observations, and regenerates the
report + recovery plan. Honest boundaries: with no current field the recovery
intercept points fall back to zone centroids (no forward advection); there are
no wind windows and no `evolution.nc` (the console disables the evolution
toggle for such runs). The run archives and promotes like any other.

Crew-side tooling (`python -m flotsam_pipeline.observation_io`):
`--template` generates a ready-to-fill upload file (empty observations +
inline field guide + the exact validate/replay commands); `--check
<file.json>` validates an upload standalone (exit 0/1) and prints a summary
plus the replay command, so crews catch schema errors before running the
pipeline.

**Flight briefing (`flight_briefing.py`).** `mission_plan.json` is the
machine-readable contract (for flight controllers / replay); a human crew
additionally needs a readable briefing to fly from. `render_briefing` turns a
`MissionPlan` into restrained Markdown: wind windows, per-sortie waypoint
tables (index / lat / lon / ETA, with takeoff/return-base tags), and the
post-flight observation-upload steps. Two honesty details:

- The planner emits a single full-horizon sentinel window
  (`max_wind_ms=0.0`) when no wind field was supplied; the briefing detects
  this sentinel and renders "无风约束" instead of listing a fake window.
- If the run archived `prior.nc`, the briefing's replay command is
  pre-filled with `--prior <run>/prior.nc` (offline replay); otherwise it
  falls back to the online `--observations` form.

Entry points: CLI `python -m flotsam_pipeline.flight_briefing
<mission_plan.json> [--out/--region/--run-key/--prior]`, and the console
endpoint `GET /api/run/{key}/briefing` (rendered on demand, no cache; the
`--prior` path is auto-wired when the run dir contains `prior.nc`). Topbar
link: "飞行简报 FLIGHT BRIEFING".

**Web observation upload (console).** The terminal tooling above assumes
shell access; the console also offers a browser path for the same contract:

- `GET /api/run/{key}/upload-template` — the `flotsam.observations/v1`
  template pre-filled with the run's region name and plan reference.
- `POST /api/run/{key}/upload` — validates the payload with the same
  `observations_from_dict` rules as the CLI (`--check`), archives it to
  `runs/<key>/uploaded_obs.json`, and returns a summary plus the exact
  replay command (`--prior` auto-wired when the run archived `prior.nc`).
  Validation failure → 422 with the indexed error; the `latest` flat-layout
  pseudo-run is rejected (409) because it has no archive dir.

Upload does **not auto-replay**: replay rewrites the root "latest" layout,
so it is always an explicit second step — either the "回放观测 REPLAY OBS"
button in the same modal (see below) or the terminal command. The modal
accepts either CSV lines (`time, lon, lat, count, confidence`; ISO or unix
time; blank/`#` lines skipped) or pasted contract JSON; an empty batch (a
"no detections" flight) is legal. Topbar button: "上传观测 UPLOAD OBS".

**Browser replay (closing the loop).** Replay can also be triggered from the
console, completing the mode-3 loop without a terminal:

- `POST /api/run/{key}/replay` — requires the run to have both
  `uploaded_obs.json` (archived upload) and `prior.nc` (offline replay needs
  the archived prior). Spawns the pipeline as a detached subprocess
  (`run_pipeline --region <key> --prior <run>/prior.nc --observations
  <run>/uploaded_obs.json`), logging to `.staging/replay_<region>.log`.
- `GET /api/replay-status` — polls the job (`running` / `done` / `failed` /
  `idle`); on success it reports the new archived run key (detected by
  diffing `runs/` before/after).
- A **single-task lock** serializes replays: they rewrite the root "latest"
  layout, so concurrent replays would corrupt it. Job state is in-memory
  (a server restart drops it; the archived run itself is unaffected).

The modal's "回放观测 REPLAY OBS" button starts the job and polls every
1.5 s; on completion it reloads the run list and opens the new run. Offline
replay is network-free and seconds-fast, so it is safe to run from the
console; the terminal command remains available and is shown in the modal.

### Hardware adapter translation layer (mode 2)

Mode 2 (hardware-in-the-loop) is promised as "a single class implementing
one method." Every real adapter still has to cross **two translation seams**;
`hardware_adapter.py` standardizes both so a real flight controller
(MavLink / DJI Cloud API / in-house) implements only one method:

- **Seam 1 (outbound)** — `waypoints_to_dict(plan, spec, region)` turns a
  `MissionPlan` into a flight-controller wire format
  (`flotsam.waypoints/v1`): per-sortie lon/lat/ETA waypoints with dual
  unix + ISO-8601 timestamps plus the fleet parameters a controller needs
  (cruise speed, swath, base). `waypoints_from_dict` round-trips it with
  schema/structure validation.
- **Seam 2 (inbound)** — `detections_to_observations(raw)` validates raw
  onboard-vision detections with the **same** rules as
  `observation_io._validate_observation`, so hardware observations enter
  assimilation under exactly the same boundary constraints as simulated or
  human-uploaded ones.
- `HardwareSurveyExecutor` (abstract) implements the full `SurveyExecutor`
  protocol; a subclass implements only `fly_mission(waypoints) -> list[dict]`
  (send the wire format to the controller, return raw detections). The base
  class does both translations. `validate_executor` runtime-checks the
  protocol before handing an executor to `run_adaptive_loop`.

Honest boundary: the module contains **no concrete driver and fabricates no
hardware capability** — `fly_mission` is abstract and must be implemented by
a real adapter. With no real drone today, the loop still runs via
`DroneSimulator` (mode 1) or `ReplayExecutor` (mode 3); this module only
pre-standardizes and tests the translation code a future hardware adapter
will need.

### Planner guarantees (invariants)

The planner MUST produce plans satisfying:

1. **Range closure**: every sortie's total distance, *including the return
   leg to base*, ≤ `DroneSpec.range_km`. (Enforced by reserving return fuel
   during route trimming — see `plan_sortie`.)
2. **Endurance**: sortie duration ≤ `DroneSpec.endurance_h`.
3. **Wind window**: no waypoint is scheduled outside a window where forecast
   wind ≤ `DroneSpec.max_wind_ms`. With no wind function supplied, the whole
   planning horizon is one unlimited window.
4. **Determinism**: identical inputs (including `t_start`) produce identical
   plans — plans are diffable and replayable.

### Executor guarantees

1. Observations are returned in chronological order.
2. `confidence` reflects conditions at detection time (e.g. degraded by wind
   or sea state), not a fixed constant.
3. An executor that detects nothing returns `[]`, never `None`.

## Target selection strategy

`plan_mission` selects cells by `prob × (1 + uncertainty)` — high-probability
*and* high-uncertainty cells are both worth visiting. Targets are greedily
clustered by distance (`cluster_radius_km`, default 30 km) so one sortie
services one geographic neighborhood, then each cluster becomes a route:
base → cluster waypoints (probability-descending) → base, trimmed to the
range-closure invariant above.

This is deliberately simple. The contract is designed so the strategy can be
upgraded (e.g. information-gain / Thompson-sampling re-planning between
rounds) without changing the executor interface.

## Consequences

**Positive**

- Real-hardware integration is a single class implementing one method
  (`HardwareSurveyExecutor.fly_mission`; the outbound/inbound translation
  seams are pre-built and tested in `hardware_adapter.py`).
- Planner invariants are unit-testable without any hardware
  (`tests/test_pipeline.py::TestMissionPlanner`).
- The same `MissionPlan` can be serialized (JSON/NetCDF) for human crews.

**Negative / accepted trade-offs**

- Waypoint timing assumes constant cruise speed and ignores loiter, turn
  time, and battery discharge curves — acceptable for survey planning, not
  for flight control. Real adapters must re-time waypoints themselves.
- No inter-sortie deconfliction (airspace separation) yet; sorties are
  treated as independent. Multi-drone deconfliction is a future RFC.
- `p_detect` is a scalar in `DroneSpec`; real vision models produce
  per-image, per-class probabilities. The `Observation.confidence` field is
  the escape hatch for richer models.

## Future work (not in this RFC)

- ~~Multi-round adaptive loop: assimilate round-N observations → rebuild
  uncertainty → re-plan round N+1 targeting low-confidence, high-density
  cells~~ — **implemented** in `adaptive_loop.py` (information-gain greedy
  re-planning with a confirmed-density-mass convergence criterion).
- ~~Human-in-the-loop observation upload (mode 3)~~ — **implemented** in
  `observation_io.py` (schema `flotsam.observations/v1`) +
  `ReplayExecutor` (one-shot replay into `run_adaptive_loop`) +
  `run_pipeline.py --observations`.
- Airspace / NOTAM constraints as planner inputs.
- ~~Hardware adapter translation layer (mode 2)~~ — **implemented** in
  `hardware_adapter.py` (outbound `flotsam.waypoints/v1` wire format +
  inbound detection validation + abstract `HardwareSurveyExecutor`). A
  concrete flight-controller driver remains future work (needs hardware).
- ~~`MissionPlan` JSON schema for external consumers~~ — **implemented** in
  `plan_io.py` (schema `flotsam.mission-plan/v1`, versioned round-trip,
  dual unix + ISO-8601 timestamps).
