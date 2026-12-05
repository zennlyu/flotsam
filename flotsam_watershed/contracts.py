"""
flotsam_watershed.contracts — 4 套流域双向版本化 JSON 契约
==========================================================

与 flotsam_pipeline (docs/contracts.md) 保持完全一致的契约工程纪律:
1. 顶层强制声明 schema 与版本号, 未知/不匹配 schema 严格拒绝 (ValueError)
2. 全部双向成对 (to_dict/from_dict, to_json/from_json)
3. 数值字段严格拒把 bool 当数字, 强制有限数 (reject NaN/Inf) 与物理范围校验
4. site-observations/v1 提供无损投影到 flotsam.observations/v1 的桥接器
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from flotsam_pipeline.models import Observation

from .models import (
    CLEANUP_PLAN_SCHEMA,
    CLEANUP_VERIFICATION_SCHEMA,
    SITE_OBSERVATIONS_SCHEMA,
    WASTE_CLASSES,
    WATERSHED_GRAPH_SCHEMA,
    CleanupPlan,
    CleanupVerification,
    InterceptionOrder,
    LandWorkOrder,
    Reach,
    RoadEdge,
    RoadNode,
    SiteObservation,
    VehicleRoute,
    WatershedGraph,
)

VALID_DOMAINS = ("land", "river", "lake", "ocean")
VALID_CHANGE_TYPES = ("new", "persistent", "cleared")


def _iso_utc(ts: float | None = None) -> str:
    dt = (
        datetime.now(timezone.utc)
        if ts is None
        else datetime.fromtimestamp(float(ts), tz=timezone.utc)
    )
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_num(
    val: Any, name: str, *, lo: float | None = None, hi: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name}: expected finite number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name}: must be finite, got {val}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name}: {fval} < {lo}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name}: {fval} > {hi}")
    return fval


def _check_int(val: Any, name: str, *, lo: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name}: expected int, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise ValueError(f"{name}: {val} < {lo}")
    return int(val)


def _check_schema(payload: Any, expected: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError(f"contract payload must be dict, got {type(payload).__name__}")
    got = payload.get("schema")
    if got != expected:
        raise ValueError(f"schema mismatch: expected {expected!r}, got {got!r}")
    return payload


def _dump_json(payload: dict, path: str | Path | None = None) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def _load_json_dict(source: str | Path) -> dict:
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.lstrip().startswith("{")
    ):
        raw = Path(source).read_text(encoding="utf-8")
    else:
        raw = source
    return json.loads(raw)


# ============================================================
# 1. flotsam.watershed-graph/v1
# ============================================================
def watershed_graph_to_dict(wg: WatershedGraph) -> dict:
    return {
        "schema": WATERSHED_GRAPH_SCHEMA,
        "generated_at": _iso_utc(),
        "watershed_id": wg.watershed_id,
        "name": wg.name,
        "grid": {
            "lon": [float(x) for x in wg.lon],
            "lat": [float(y) for y in wg.lat],
            "dem_m": np.asarray(wg.dem_m, dtype=np.float64).tolist(),
            "landuse": np.asarray(wg.landuse, dtype=np.int32).tolist(),
            "road_dist_m": np.asarray(wg.road_dist_m, dtype=np.float64).tolist(),
            "village_dist_m": np.asarray(wg.village_dist_m, dtype=np.float64).tolist(),
            "transfer_station_dist_m": np.asarray(
                wg.transfer_station_dist_m, dtype=np.float64
            ).tolist(),
            "reach_mask": np.asarray(wg.reach_mask, dtype=np.int32).tolist(),
        },
        "reaches": [
            {
                "reach_id": r.reach_id,
                "downstream_id": r.downstream_id,
                "length_m": float(r.length_m),
                "slope": float(r.slope),
                "width_m": float(r.width_m),
                "curvature": float(r.curvature),
                "veg_frac": float(r.veg_frac),
                "hyacinth_frac": float(r.hyacinth_frac),
                "struct_factor": float(r.struct_factor),
                "q_base_m3s": float(r.q_base_m3s),
                "q_crit_m3s": float(r.q_crit_m3s),
                "lon": float(r.lon),
                "lat": float(r.lat),
                "intercept_feasible": bool(r.intercept_feasible),
                "intercept_cost": float(r.intercept_cost),
                "intercept_efficiency": float(r.intercept_efficiency),
                "background_flux_t": float(r.background_flux_t),
            }
            for r in wg.reaches
        ],
        "road_network": {
            "depot_node_id": int(wg.depot_node_id),
            "transfer_node_id": int(wg.transfer_node_id),
            "nodes": [
                {
                    "node_id": int(n.node_id),
                    "lon": float(n.lon),
                    "lat": float(n.lat),
                    "kind": str(n.kind),
                }
                for n in wg.road_nodes
            ],
            "edges": [
                {
                    "u": int(e.u),
                    "v": int(e.v),
                    "length_km": float(e.length_km),
                    "truck_accessible": bool(e.truck_accessible),
                }
                for e in wg.road_edges
            ],
        },
        "meta": dict(wg.meta),
    }


def watershed_graph_from_dict(payload: dict) -> WatershedGraph:
    d = _check_schema(payload, WATERSHED_GRAPH_SCHEMA)
    grid = d.get("grid")
    if not isinstance(grid, dict):
        raise ValueError("watershed-graph missing grid dict")
    lon = np.asarray(grid["lon"], dtype=np.float64)
    lat = np.asarray(grid["lat"], dtype=np.float64)
    if lon.ndim != 1 or lat.ndim != 1 or len(lon) == 0 or len(lat) == 0:
        raise ValueError("grid lon/lat must be non-empty 1D arrays")
    shape = (len(lat), len(lon))

    def _arr2d(key: str, dtype) -> np.ndarray:
        arr = np.asarray(grid[key], dtype=dtype)
        if arr.shape != shape:
            raise ValueError(f"grid.{key} shape {arr.shape} != expected {shape}")
        if np.issubdtype(dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"grid.{key} contains non-finite values")
        return arr

    reaches = []
    for i, r in enumerate(d.get("reaches", [])):
        reaches.append(
            Reach(
                reach_id=str(r["reach_id"]),
                downstream_id=(
                    None if r.get("downstream_id") is None else str(r["downstream_id"])
                ),
                length_m=_check_num(r["length_m"], f"reaches[{i}].length_m", lo=1.0),
                slope=_check_num(r["slope"], f"reaches[{i}].slope", lo=1e-6),
                width_m=_check_num(r["width_m"], f"reaches[{i}].width_m", lo=0.5),
                curvature=_check_num(
                    r["curvature"], f"reaches[{i}].curvature", lo=0.0, hi=1.0
                ),
                veg_frac=_check_num(
                    r["veg_frac"], f"reaches[{i}].veg_frac", lo=0.0, hi=1.0
                ),
                hyacinth_frac=_check_num(
                    r["hyacinth_frac"], f"reaches[{i}].hyacinth_frac", lo=0.0, hi=1.0
                ),
                struct_factor=_check_num(
                    r["struct_factor"], f"reaches[{i}].struct_factor", lo=0.0, hi=1.0
                ),
                q_base_m3s=_check_num(
                    r["q_base_m3s"], f"reaches[{i}].q_base_m3s", lo=0.0
                ),
                q_crit_m3s=_check_num(
                    r["q_crit_m3s"], f"reaches[{i}].q_crit_m3s", lo=1e-6
                ),
                lon=_check_num(r["lon"], f"reaches[{i}].lon", lo=-180.0, hi=180.0),
                lat=_check_num(r["lat"], f"reaches[{i}].lat", lo=-90.0, hi=90.0),
                intercept_feasible=bool(r.get("intercept_feasible", True)),
                intercept_cost=_check_num(
                    r.get("intercept_cost", 1800.0),
                    f"reaches[{i}].intercept_cost",
                    lo=0.0,
                ),
                intercept_efficiency=_check_num(
                    r.get("intercept_efficiency", 0.65),
                    f"reaches[{i}].intercept_efficiency",
                    lo=0.0,
                    hi=1.0,
                ),
                background_flux_t=_check_num(
                    r.get("background_flux_t", 0.0),
                    f"reaches[{i}].background_flux_t",
                    lo=0.0,
                ),
            )
        )
    if not reaches:
        raise ValueError("watershed-graph must contain at least one reach")

    rn = d.get("road_network", {})
    nodes = [
        RoadNode(
            node_id=_check_int(n["node_id"], f"nodes[{i}].node_id", lo=0),
            lon=_check_num(n["lon"], f"nodes[{i}].lon", lo=-180.0, hi=180.0),
            lat=_check_num(n["lat"], f"nodes[{i}].lat", lo=-90.0, hi=90.0),
            kind=str(n.get("kind", "junction")),
        )
        for i, n in enumerate(rn.get("nodes", []))
    ]
    edges = [
        RoadEdge(
            u=_check_int(e["u"], f"edges[{i}].u", lo=0),
            v=_check_int(e["v"], f"edges[{i}].v", lo=0),
            length_km=_check_num(e["length_km"], f"edges[{i}].length_km", lo=0.0),
            truck_accessible=bool(e.get("truck_accessible", True)),
        )
        for i, e in enumerate(rn.get("edges", []))
    ]
    return WatershedGraph(
        watershed_id=str(d["watershed_id"]),
        name=str(d["name"]),
        lon=lon,
        lat=lat,
        dem_m=_arr2d("dem_m", np.float64),
        landuse=_arr2d("landuse", np.int32),
        road_dist_m=_arr2d("road_dist_m", np.float64),
        village_dist_m=_arr2d("village_dist_m", np.float64),
        transfer_station_dist_m=_arr2d("transfer_station_dist_m", np.float64),
        reach_mask=_arr2d("reach_mask", np.int32),
        reaches=reaches,
        road_nodes=nodes,
        road_edges=edges,
        depot_node_id=_check_int(rn.get("depot_node_id", 0), "depot_node_id", lo=0),
        transfer_node_id=_check_int(
            rn.get("transfer_node_id", 0), "transfer_node_id", lo=0
        ),
        meta=dict(d.get("meta", {})),
    )


def watershed_graph_to_json(wg: WatershedGraph, path: str | Path | None = None) -> str:
    return _dump_json(watershed_graph_to_dict(wg), path)


def watershed_graph_from_json(source: str | Path) -> WatershedGraph:
    return watershed_graph_from_dict(_load_json_dict(source))


# ============================================================
# 2. flotsam.site-observations/v1
# ============================================================
def site_observations_to_dict(
    observations: list[SiteObservation],
    *,
    watershed_id: str = "synthetic",
    meta: dict | None = None,
) -> dict:
    return {
        "schema": SITE_OBSERVATIONS_SCHEMA,
        "uploaded_at": _iso_utc(),
        "watershed_id": watershed_id,
        "n_observations": len(observations),
        "observations": [
            {
                "t": float(o.t),
                "t_iso": _iso_utc(o.t),
                "lon": float(o.lon),
                "lat": float(o.lat),
                "count": int(o.count),
                "confidence": float(o.confidence),
                "drone_id": int(o.drone_id),
                "domain": str(o.domain),
                "area_m2": float(o.area_m2),
                "volume_m3": float(o.volume_m3),
                "volume_sigma_m3": float(o.volume_sigma_m3),
                "waste_class": str(o.waste_class),
                "change_type": str(o.change_type),
                "site_ref": str(o.site_ref),
            }
            for o in observations
        ],
        "meta": dict(meta or {}),
    }


def site_observations_from_dict(payload: dict) -> list[SiteObservation]:
    d = _check_schema(payload, SITE_OBSERVATIONS_SCHEMA)
    rows = d.get("observations")
    if not isinstance(rows, list):
        raise ValueError("site-observations.observations must be list")
    out: list[SiteObservation] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"observations[{i}] must be dict")
        domain = str(r.get("domain", "land"))
        if domain not in VALID_DOMAINS:
            raise ValueError(f"observations[{i}].domain invalid: {domain!r}")
        wclass = str(r.get("waste_class", "bulky_mixed"))
        if wclass not in WASTE_CLASSES:
            raise ValueError(f"observations[{i}].waste_class invalid: {wclass!r}")
        ctype = str(r.get("change_type", "persistent"))
        if ctype not in VALID_CHANGE_TYPES:
            raise ValueError(f"observations[{i}].change_type invalid: {ctype!r}")
        out.append(
            SiteObservation(
                t=_check_num(r["t"], f"observations[{i}].t", lo=0.0),
                lon=_check_num(r["lon"], f"observations[{i}].lon", lo=-180.0, hi=180.0),
                lat=_check_num(r["lat"], f"observations[{i}].lat", lo=-90.0, hi=90.0),
                count=_check_int(r["count"], f"observations[{i}].count", lo=0),
                confidence=_check_num(
                    r["confidence"], f"observations[{i}].confidence", lo=0.0, hi=1.0
                ),
                drone_id=_check_int(
                    r.get("drone_id", 0), f"observations[{i}].drone_id"
                ),
                domain=domain,
                area_m2=_check_num(
                    r.get("area_m2", 0.0), f"observations[{i}].area_m2", lo=0.0
                ),
                volume_m3=_check_num(
                    r.get("volume_m3", 0.0), f"observations[{i}].volume_m3", lo=0.0
                ),
                volume_sigma_m3=_check_num(
                    r.get("volume_sigma_m3", 0.0),
                    f"observations[{i}].volume_sigma_m3",
                    lo=0.0,
                ),
                waste_class=wclass,
                change_type=ctype,
                site_ref=str(r.get("site_ref", "")),
            )
        )
    return out


def site_observations_to_json(
    observations: list[SiteObservation],
    *,
    watershed_id: str = "synthetic",
    meta: dict | None = None,
    path: str | Path | None = None,
) -> str:
    return _dump_json(
        site_observations_to_dict(observations, watershed_id=watershed_id, meta=meta),
        path,
    )


def site_observations_from_json(source: str | Path) -> list[SiteObservation]:
    return site_observations_from_dict(_load_json_dict(source))


def site_observations_to_flotsam_v1(
    observations: list[SiteObservation],
) -> list[Observation]:
    """向下投影到 flotsam_pipeline.models.Observation (兼容原海洋/通用观测契约)."""
    return [
        Observation(
            t=o.t,
            lon=o.lon,
            lat=o.lat,
            count=o.count,
            confidence=o.confidence,
            drone_id=o.drone_id,
        )
        for o in observations
    ]


# ============================================================
# 3. flotsam.cleanup-plan/v1
# ============================================================
def cleanup_plan_to_dict(plan: CleanupPlan) -> dict:
    return {
        "schema": CLEANUP_PLAN_SCHEMA,
        "generated_at": _iso_utc(),
        "watershed_id": plan.watershed_id,
        "strategy_name": plan.strategy_name,
        "budget_limit": float(plan.budget_limit),
        "total_cost": float(plan.total_cost),
        "baseline_river_export_t": float(plan.baseline_river_export_t),
        "post_plan_river_export_t": float(plan.post_plan_river_export_t),
        "river_reduction_t": float(plan.river_reduction_t),
        "river_reduction_pct": float(plan.river_reduction_pct),
        "local_mass_cleared_t": float(plan.local_mass_cleared_t),
        "utility_score": float(plan.utility_score),
        "land_orders": [
            {
                "order_id": o.order_id,
                "site_id": o.site_id,
                "lon": float(o.lon),
                "lat": float(o.lat),
                "est_mass_t": float(o.est_mass_t),
                "mass_ci90_t": [float(o.mass_ci90_t[0]), float(o.mass_ci90_t[1])],
                "escape_risk": float(o.escape_risk),
                "access_mode": str(o.access_mode),
                "assigned_unit_id": str(o.assigned_unit_id),
                "cleanup_cost": float(o.cleanup_cost),
                "deadline_h": float(o.deadline_h),
                "arrival_h": float(o.arrival_h),
            }
            for o in plan.land_orders
        ],
        "vehicle_routes": [
            {
                "unit_id": r.unit_id,
                "unit_type": r.unit_type,
                "capacity_t": float(r.capacity_t),
                "trips": [[str(s) for s in trip] for trip in r.trips],
                "total_distance_km": float(r.total_distance_km),
                "total_mass_t": float(r.total_mass_t),
                "total_time_h": float(r.total_time_h),
                "total_cost": float(r.total_cost),
            }
            for r in plan.vehicle_routes
        ],
        "interceptions": [
            {
                "reach_id": it.reach_id,
                "lon": float(it.lon),
                "lat": float(it.lat),
                "device_type": str(it.device_type),
                "expected_pass_t": float(it.expected_pass_t),
                "expected_intercept_t": float(it.expected_intercept_t),
                "cost": float(it.cost),
                "efficiency": float(it.efficiency),
            }
            for it in plan.interceptions
        ],
        "meta": dict(plan.meta),
    }


def cleanup_plan_from_dict(payload: dict) -> CleanupPlan:
    d = _check_schema(payload, CLEANUP_PLAN_SCHEMA)
    land_orders = [
        LandWorkOrder(
            order_id=str(o["order_id"]),
            site_id=str(o["site_id"]),
            lon=_check_num(o["lon"], f"land_orders[{i}].lon", lo=-180.0, hi=180.0),
            lat=_check_num(o["lat"], f"land_orders[{i}].lat", lo=-90.0, hi=90.0),
            est_mass_t=_check_num(
                o["est_mass_t"], f"land_orders[{i}].est_mass_t", lo=0.0
            ),
            mass_ci90_t=(
                _check_num(
                    o["mass_ci90_t"][0], f"land_orders[{i}].mass_ci90_t[0]", lo=0.0
                ),
                _check_num(
                    o["mass_ci90_t"][1], f"land_orders[{i}].mass_ci90_t[1]", lo=0.0
                ),
            ),
            escape_risk=_check_num(
                o["escape_risk"], f"land_orders[{i}].escape_risk", lo=0.0, hi=1.0
            ),
            access_mode=str(o["access_mode"]),
            assigned_unit_id=str(o["assigned_unit_id"]),
            cleanup_cost=_check_num(
                o["cleanup_cost"], f"land_orders[{i}].cleanup_cost", lo=0.0
            ),
            deadline_h=_check_num(
                o["deadline_h"], f"land_orders[{i}].deadline_h", lo=0.0
            ),
            arrival_h=_check_num(o["arrival_h"], f"land_orders[{i}].arrival_h", lo=0.0),
        )
        for i, o in enumerate(d.get("land_orders", []))
    ]
    vehicle_routes = [
        VehicleRoute(
            unit_id=str(r["unit_id"]),
            unit_type=str(r["unit_type"]),
            capacity_t=_check_num(
                r["capacity_t"], f"vehicle_routes[{i}].capacity_t", lo=0.0
            ),
            trips=[[str(s) for s in trip] for trip in r.get("trips", [])],
            total_distance_km=_check_num(
                r["total_distance_km"], f"vehicle_routes[{i}].total_distance_km", lo=0.0
            ),
            total_mass_t=_check_num(
                r["total_mass_t"], f"vehicle_routes[{i}].total_mass_t", lo=0.0
            ),
            total_time_h=_check_num(
                r["total_time_h"], f"vehicle_routes[{i}].total_time_h", lo=0.0
            ),
            total_cost=_check_num(
                r["total_cost"], f"vehicle_routes[{i}].total_cost", lo=0.0
            ),
        )
        for i, r in enumerate(d.get("vehicle_routes", []))
    ]
    interceptions = [
        InterceptionOrder(
            reach_id=str(it["reach_id"]),
            lon=_check_num(it["lon"], f"interceptions[{i}].lon", lo=-180.0, hi=180.0),
            lat=_check_num(it["lat"], f"interceptions[{i}].lat", lo=-90.0, hi=90.0),
            device_type=str(it["device_type"]),
            expected_pass_t=_check_num(
                it["expected_pass_t"], f"interceptions[{i}].expected_pass_t", lo=0.0
            ),
            expected_intercept_t=_check_num(
                it["expected_intercept_t"],
                f"interceptions[{i}].expected_intercept_t",
                lo=0.0,
            ),
            cost=_check_num(it["cost"], f"interceptions[{i}].cost", lo=0.0),
            efficiency=_check_num(
                it["efficiency"], f"interceptions[{i}].efficiency", lo=0.0, hi=1.0
            ),
        )
        for i, it in enumerate(d.get("interceptions", []))
    ]
    return CleanupPlan(
        watershed_id=str(d["watershed_id"]),
        strategy_name=str(d["strategy_name"]),
        budget_limit=_check_num(d["budget_limit"], "budget_limit", lo=0.0),
        total_cost=_check_num(d["total_cost"], "total_cost", lo=0.0),
        land_orders=land_orders,
        vehicle_routes=vehicle_routes,
        interceptions=interceptions,
        baseline_river_export_t=_check_num(
            d["baseline_river_export_t"], "baseline_river_export_t", lo=0.0
        ),
        post_plan_river_export_t=_check_num(
            d["post_plan_river_export_t"], "post_plan_river_export_t", lo=0.0
        ),
        river_reduction_t=_check_num(d["river_reduction_t"], "river_reduction_t"),
        river_reduction_pct=_check_num(d["river_reduction_pct"], "river_reduction_pct"),
        local_mass_cleared_t=_check_num(
            d["local_mass_cleared_t"], "local_mass_cleared_t", lo=0.0
        ),
        utility_score=_check_num(d["utility_score"], "utility_score"),
        meta=dict(d.get("meta", {})),
    )


def cleanup_plan_to_json(plan: CleanupPlan, path: str | Path | None = None) -> str:
    return _dump_json(cleanup_plan_to_dict(plan), path)


def cleanup_plan_from_json(source: str | Path) -> CleanupPlan:
    return cleanup_plan_from_dict(_load_json_dict(source))


# ============================================================
# 4. flotsam.cleanup-verification/v1
# ============================================================
def verifications_to_dict(
    verifications: list[CleanupVerification],
    *,
    watershed_id: str = "synthetic",
) -> dict:
    return {
        "schema": CLEANUP_VERIFICATION_SCHEMA,
        "generated_at": _iso_utc(),
        "watershed_id": watershed_id,
        "n_verifications": len(verifications),
        "n_verified": sum(1 for v in verifications if v.verified),
        "verifications": [
            {
                "order_id": v.order_id,
                "site_id": v.site_id,
                "verified_at": float(v.verified_at),
                "verified_iso": _iso_utc(v.verified_at),
                "before_volume_m3": float(v.before_volume_m3),
                "after_volume_m3": float(v.after_volume_m3),
                "removal_ratio": float(v.removal_ratio),
                "verified": bool(v.verified),
                "rebound_forecast_days": float(v.rebound_forecast_days),
                "note": str(v.note),
            }
            for v in verifications
        ],
    }


def verifications_from_dict(payload: dict) -> list[CleanupVerification]:
    d = _check_schema(payload, CLEANUP_VERIFICATION_SCHEMA)
    rows = d.get("verifications")
    if not isinstance(rows, list):
        raise ValueError("cleanup-verification.verifications must be list")
    out: list[CleanupVerification] = []
    for i, v in enumerate(rows):
        if not isinstance(v.get("verified"), bool):
            raise ValueError(f"verifications[{i}].verified must be bool")
        out.append(
            CleanupVerification(
                order_id=str(v["order_id"]),
                site_id=str(v["site_id"]),
                verified_at=_check_num(
                    v["verified_at"], f"verifications[{i}].verified_at", lo=0.0
                ),
                before_volume_m3=_check_num(
                    v["before_volume_m3"],
                    f"verifications[{i}].before_volume_m3",
                    lo=0.0,
                ),
                after_volume_m3=_check_num(
                    v["after_volume_m3"], f"verifications[{i}].after_volume_m3", lo=0.0
                ),
                removal_ratio=_check_num(
                    v["removal_ratio"],
                    f"verifications[{i}].removal_ratio",
                    lo=0.0,
                    hi=1.0,
                ),
                verified=bool(v["verified"]),
                rebound_forecast_days=_check_num(
                    v["rebound_forecast_days"],
                    f"verifications[{i}].rebound_forecast_days",
                    lo=0.0,
                ),
                note=str(v.get("note", "")),
            )
        )
    return out


def verifications_to_json(
    verifications: list[CleanupVerification],
    *,
    watershed_id: str = "synthetic",
    path: str | Path | None = None,
) -> str:
    return _dump_json(
        verifications_to_dict(verifications, watershed_id=watershed_id),
        path,
    )


def verifications_from_json(source: str | Path) -> list[CleanupVerification]:
    return verifications_from_dict(_load_json_dict(source))
