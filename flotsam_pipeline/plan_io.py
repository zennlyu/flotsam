"""
plan_io — MissionPlan 序列化 (JSON 导出 / 回读)
================================================

把规划器产出的 MissionPlan 序列化为稳定的 JSON 契约, 供:
- 人工阅读与离线回放 (RFC 0002 模式 3, `flotsam.observations/v1`)
- 计划归档 (确定性验证: 同输入同计划)

本仓库不包含飞控. 这份 JSON 是任务文件, 不是飞控指令.

约定:
- schema 字段固定为 "flotsam.mission-plan/v1", 破坏性变更升版本号
- 所有时间同时给出 unix seconds (机器权威) 和 ISO 8601 UTC (人类可读)
- plan_from_dict 只依赖 unix 字段, ISO 仅为展示

设计参考: docs/rfcs/0002-drone-task-planner-api.md "Future work"
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .models import MissionPlan, Sortie, Waypoint, WindWindow

SCHEMA = "flotsam.mission-plan/v1"


def _iso(t_unix: float) -> str:
    return pd.Timestamp(t_unix, unit="s").isoformat() + "Z"


def plan_to_dict(plan: MissionPlan, region_name: str = "") -> dict:
    """MissionPlan → 可 JSON 序列化的 dict (schema v1)."""
    return {
        "schema": SCHEMA,
        "generated_at": _iso(pd.Timestamp.now(tz="UTC").timestamp()),
        "region": region_name,
        "n_sorties": plan.n_sorties,
        "total_distance_km": plan.total_distance_km,
        "wind_windows": [
            {
                "t_start": w.t_start,
                "t_end": w.t_end,
                "start_iso": _iso(w.t_start),
                "end_iso": _iso(w.t_end),
                "max_wind_ms": w.max_wind_ms,
            }
            for w in plan.wind_windows
        ],
        "sorties": [
            {
                "drone_id": s.drone_id,
                "t_start": s.t_start,
                "t_end": s.t_end,
                "start_iso": _iso(s.t_start),
                "end_iso": _iso(s.t_end),
                "duration_h": s.duration_h,
                "distance_km": s.distance_km,
                "target_cells": [list(tc) for tc in s.target_cells],
                "waypoints": [
                    {
                        "lon": w.lon,
                        "lat": w.lat,
                        "t_arrive": w.t_arrive,
                        "t_arrive_iso": _iso(w.t_arrive),
                    }
                    for w in s.waypoints
                ],
                # round (CA4): 自适应轮次归属; None → 键不出现 (旧产物
                # 逐位不变, 与 AX loop_config 同款后向兼容策略)
                **({"round": int(s.round)} if s.round is not None else {}),
            }
            for s in plan.sorties
        ],
        "meta": plan.meta,
    }


def plan_to_json(plan: MissionPlan, path: str | Path | None = None, **kwargs) -> str:
    """MissionPlan → JSON 字符串; 给定 path 时同时写文件."""
    text = json.dumps(plan_to_dict(plan, **kwargs), ensure_ascii=False, indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def plan_from_dict(d: dict) -> MissionPlan:
    """dict (schema v1) → MissionPlan. 只依赖 unix 时间字段."""
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.mission-plan/"):
        raise ValueError(f"未知的计划 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的计划 schema 版本: {version} (本模块支持 v1)")

    windows = [
        WindWindow(
            t_start=float(w["t_start"]),
            t_end=float(w["t_end"]),
            max_wind_ms=float(w.get("max_wind_ms", 0.0)),
        )
        for w in d.get("wind_windows", [])
    ]
    sorties = [
        Sortie(
            drone_id=int(s["drone_id"]),
            waypoints=[
                Waypoint(
                    lon=float(w["lon"]),
                    lat=float(w["lat"]),
                    t_arrive=float(w["t_arrive"]),
                )
                for w in s["waypoints"]
            ],
            t_start=float(s["t_start"]),
            t_end=float(s["t_end"]),
            target_cells=[(int(tc[0]), int(tc[1])) for tc in s.get("target_cells", [])],
            distance_km=float(s.get("distance_km", 0.0)),
            round=(int(s["round"]) if s.get("round") is not None else None),
        )
        for s in d.get("sorties", [])
    ]
    return MissionPlan(sorties=sorties, wind_windows=windows, meta=d.get("meta", {}))


def plan_from_json(text: str | Path) -> MissionPlan:
    """JSON 字符串或文件路径 → MissionPlan."""
    if isinstance(text, Path) or (
        isinstance(text, str) and not text.lstrip().startswith("{")
    ):
        text = Path(text).read_text(encoding="utf-8")
    return plan_from_dict(json.loads(text))
