# RFC 0002: Drone Task Planner API

- **Status**: Accepted
- **Date**: 2026-08-16
- **Author**: Zenn
- **Implementation**: `flotsam_pipeline/mission_planner.py`, `flotsam_pipeline/drone_simulator.py`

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
2. **Hardware-in-the-loop** (next): a real flight-control adapter executes
   sorties and returns detections from onboard vision models.
3. **Human-in-the-loop** (later): a planner emits a plan, a human crew flies
   it, and observations are uploaded afterwards.

Without a fixed contract, each mode would fork the planner. With one, the
planner is tested once against the protocol and every executor is a drop-in.

## Design

### The protocol

```python
class SurveyExecutor(Protocol):
    def execute(self, sortie: Sortie, spec: DroneSpec) -> list[Observation]:
        """Execute one sortie and return the observations collected."""
        ...
```

The planner produces a `MissionPlan` (a list of `Sortie`s plus wind windows);
any `SurveyExecutor` consumes sorties one at a time and returns observations.
Batching, retries, and parallelism are the executor's concern, not the
planner's.

### Data contracts (all in `flotsam_pipeline/models.py`)

| Type | Direction | Contents |
|---|---|---|
| `ProbabilityField` | planner input | normalized lon/lat probability grid + per-cell uncertainty |
| `DroneSpec` | planner input | fleet size, range, cruise speed, max wind, endurance, swath width, detection probability, base location |
| `MissionPlan` | planner → executor | sorties (ordered waypoints with arrival times), wind windows, metadata |
| `Sortie` | planner → executor | drone id, waypoint list `(lon, lat, t_arrive)`, start/end times, distance |
| `Observation` | executor → assimilation | timestamp, position, detected count, confidence (0–1) |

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

- Real-hardware integration is a single class implementing one method.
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
- Airspace / NOTAM constraints as planner inputs.
- ~~`MissionPlan` JSON schema for external consumers~~ — **implemented** in
  `plan_io.py` (schema `flotsam.mission-plan/v1`, versioned round-trip,
  dual unix + ISO-8601 timestamps).
