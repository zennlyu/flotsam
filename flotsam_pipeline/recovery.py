"""
⑦ recovery — 后验分布场 → 被动回收规划
========================================

北极星第四阶段 "被动回收" 的规划层 (仿真/规划, 无真实回收硬件):

已确认的污染分布场 (高密度 × 高置信格) → 聚类为回收区 →
每个回收区沿**同一套流场**向下游平流 horizon 小时 → 建议被动拦截点.

被动回收原理 (对齐 The Ocean Cleanup 拦截器模式): 拦截装置不主动追逐
塑料, 而是布设在汇聚/下游通道上, 让洋流把漂浮物自然输送进收集口.
因此拦截点 = 回收区质心在流场下的前向漂移终点 (可加小幅 windage).

诚实边界:
- 本层只产出**规划建议** (回收区 + 拦截点 + 预期汇聚质量份额),
  不控制任何真实回收装置; 真实执行 = 未来 RecoveryExecutor 硬件层.
- 拦截点精度继承预测子系统精度 (区域尺度 ~15-25 km, 可靠窗口 24-48h).
- 回收区只取**已观测确认** (confidence ≥ 阈值) 的密度质量, 未确认区
  不投入回收资源 (先巡航确认, 再谈回收).

设计参考: docs/agentic_pipeline_architecture.md §2.⑦
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .mission_planner import haversine_km
from .models import DistributionField

RECOVERY_SCHEMA = "flotsam.recovery-plan/v1"


# ============================================================
# 数据契约
# ============================================================
@dataclass
class RecoveryZone:
    """一个被动回收区 (已确认的塑料聚集区).

    Attributes:
        zone_id: 从 0 起编号 (按可回收质量降序)
        lon, lat: 回收区质心 (密度加权)
        mass_fraction: 该区占**已确认总质量**的份额 (0-1)
        confidence: 区内平均置信度
        n_cells: 区内格数
        intercept_lon, intercept_lat: 建议被动拦截点 (质心前向漂移终点)
        drift_km: 质心 → 拦截点距离
        horizon_h: 前向平流时长
    """

    zone_id: int
    lon: float
    lat: float
    mass_fraction: float
    confidence: float
    n_cells: int
    intercept_lon: float
    intercept_lat: float
    drift_km: float
    horizon_h: float


@dataclass
class RecoveryPlan:
    """被动回收规划."""

    zones: list[RecoveryZone]
    confirmed_mass_fraction: float  # 全区域中被确认 (conf≥阈值) 的质量份额
    meta: dict = field(default_factory=dict)

    @property
    def n_zones(self) -> int:
        return len(self.zones)


# ============================================================
# 回收区识别
# ============================================================
def identify_recovery_zones(
    dist: DistributionField,
    conf_threshold: float = 0.7,
    top_k: int = 5,
    cluster_radius_km: float = 20.0,
) -> list[dict]:
    """从后验分布场提取已确认的回收区.

    只取 confidence ≥ conf_threshold 的格 (观测确认过), 按密度加权聚类,
    返回每区的质心/质量份额/置信度/格数. 按质量份额降序, 取 top_k.

    Returns:
        [{lon, lat, mass_fraction, confidence, n_cells, cells:[(yi,xi),...]}]
    """
    confirmed = dist.confidence >= conf_threshold
    if not confirmed.any() or dist.density.sum() <= 0:
        return []

    # 已确认质量 (归一化密度场中的份额)
    confirmed_mass = float(dist.density[confirmed].sum())
    if confirmed_mass <= 0:
        return []

    # 已确认格按密度降序, 贪心距离聚类 (质心用密度加权)
    ys, xs = np.where(confirmed)
    cells = [
        (int(yi), int(xi), float(dist.density[yi, xi]))
        for yi, xi in zip(ys, xs)
        if dist.density[yi, xi] > 0
    ]
    cells.sort(key=lambda c: c[2], reverse=True)

    clusters: list[list[tuple[int, int, float]]] = []
    remaining = list(cells)
    while remaining:
        seed = remaining.pop(0)
        slat, slon = float(dist.lat[seed[0]]), float(dist.lon[seed[1]])
        cluster = [seed]
        for c in list(remaining):
            clat, clon = float(dist.lat[c[0]]), float(dist.lon[c[1]])
            if haversine_km(clat, clon, slat, slon) <= cluster_radius_km:
                cluster.append(c)
                remaining.remove(c)
        clusters.append(cluster)

    zones = []
    for cluster in clusters:
        w = np.array([c[2] for c in cluster])
        lats = np.array([float(dist.lat[c[0]]) for c in cluster])
        lons = np.array([float(dist.lon[c[1]]) for c in cluster])
        confs = np.array([float(dist.confidence[c[0], c[1]]) for c in cluster])
        zones.append(
            {
                "lon": float(np.average(lons, weights=w)),
                "lat": float(np.average(lats, weights=w)),
                "mass_fraction": float(w.sum() / confirmed_mass),
                "confidence": float(np.average(confs, weights=w)),
                "n_cells": len(cluster),
                "cells": [(c[0], c[1]) for c in cluster],
            }
        )
    zones.sort(key=lambda z: z["mass_fraction"], reverse=True)
    return zones[:top_k]


# ============================================================
# 拦截点: 质心沿流场前向平流
# ============================================================
def _advect_endpoints(
    field,
    points: list[tuple[float, float]],
    t_start: float,
    horizon_h: float,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> list[tuple[float, float]]:
    """把若干点沿流场平流 horizon 小时, 返回终点 (lon, lat).

    复用 web_demo/numpy_advector.advect_2d (与预测子系统同一内核).
    搁浅/NaN 粒子回退到最后有效位置.
    """
    import sys

    import xarray as xr

    repo_root = Path(__file__).parent.parent
    sys.path.insert(0, str(repo_root / "web_demo"))
    from numpy_advector import advect_2d  # noqa: E402

    n = len(points)
    lons = np.array([p[0] for p in points], dtype=np.float64)
    lats = np.array([p[1] for p in points], dtype=np.float64)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", lons),
            "lat": ("p_id", lats),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(int(t_start), unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )

    dt = 1800.0
    num_steps = max(1, int(horizon_h * 3600 / dt))
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(t_start),
        dt=dt,
        num_timesteps=num_steps,
        save_every=max(1, num_steps),  # 只要终点
        eddy_diffusivity=0.0,  # 拦截点要确定性, 不加随机扩散
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )

    endpoints = []
    lon_arr = out.lon.values  # (n_particles, n_times)
    lat_arr = out.lat.values
    for i in range(n):
        lo, la = float(lon_arr[i, -1]), float(lat_arr[i, -1])
        if np.isnan(lo) or np.isnan(la):
            # 搁浅/出界: 回退到最后有效位置
            valid = ~np.isnan(lon_arr[i]) & ~np.isnan(lat_arr[i])
            if valid.any():
                j = int(np.where(valid)[0][-1])
                lo, la = float(lon_arr[i, j]), float(lat_arr[i, j])
            else:
                lo, la = float(lons[i]), float(lats[i])
        endpoints.append((lo, la))
    return endpoints


def plan_recovery(
    dist: DistributionField,
    current_field=None,
    t_start: float | None = None,
    horizon_h: float = 24.0,
    conf_threshold: float = 0.7,
    top_k: int = 5,
    cluster_radius_km: float = 20.0,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> RecoveryPlan:
    """后验分布场 → 被动回收规划.

    Args:
        dist: 同化后的分布场
        current_field: 流场 (CurrentField2D); None = 拦截点退回质心 (无平流)
        t_start: 平流起始时刻; None = 流场首个时刻
        horizon_h: 拦截点前向平流时长 (建议 ≤ 48, 对齐可靠预测窗口)
        conf_threshold: 回收区最低置信度 (只回收已确认区)
        top_k: 最多回收区数
        cluster_radius_km: 回收区聚类半径
        windage: 风漂系数 (被动拦截通常取 0, 跟随次表层流)
        wind_uv_fn: 风场函数 (windage>0 时使用)
    """
    raw_zones = identify_recovery_zones(
        dist,
        conf_threshold=conf_threshold,
        top_k=top_k,
        cluster_radius_km=cluster_radius_km,
    )

    confirmed = dist.confidence >= conf_threshold
    confirmed_mass_fraction = (
        float(dist.density[confirmed].sum()) if dist.density.sum() > 0 else 0.0
    )

    if not raw_zones:
        return RecoveryPlan(
            zones=[],
            confirmed_mass_fraction=confirmed_mass_fraction,
            meta={
                "conf_threshold": conf_threshold,
                "horizon_h": horizon_h,
                "advection": "none (no confirmed zones)",
            },
        )

    # 拦截点: 质心前向平流
    centers = [(z["lon"], z["lat"]) for z in raw_zones]
    advection = "none"
    if current_field is not None:
        if t_start is None:
            t_start = float(current_field.time[0])
        try:
            endpoints = _advect_endpoints(
                current_field,
                centers,
                t_start,
                horizon_h,
                windage=windage,
                wind_uv_fn=wind_uv_fn,
            )
            advection = "forward"
        except Exception as e:  # noqa: BLE001 - 平流失败退回质心
            endpoints = centers
            advection = f"failed ({e})"
    else:
        endpoints = centers

    zones = []
    for i, (z, (ilo, ila)) in enumerate(zip(raw_zones, endpoints)):
        drift = haversine_km(z["lat"], z["lon"], ila, ilo)
        zones.append(
            RecoveryZone(
                zone_id=i,
                lon=z["lon"],
                lat=z["lat"],
                mass_fraction=z["mass_fraction"],
                confidence=z["confidence"],
                n_cells=z["n_cells"],
                intercept_lon=ilo,
                intercept_lat=ila,
                drift_km=drift,
                horizon_h=horizon_h,
            )
        )

    return RecoveryPlan(
        zones=zones,
        confirmed_mass_fraction=confirmed_mass_fraction,
        meta={
            "conf_threshold": conf_threshold,
            "horizon_h": horizon_h,
            "cluster_radius_km": cluster_radius_km,
            "windage": windage,
            "advection": advection,
        },
    )


# ============================================================
# JSON 导出 (真实回收执行器 / 人工机组接口)
# ============================================================
def recovery_to_dict(plan: RecoveryPlan, region_name: str = "") -> dict:
    """RecoveryPlan → 可 JSON 序列化的 dict (schema v1)."""
    return {
        "schema": RECOVERY_SCHEMA,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "region": region_name,
        "n_zones": plan.n_zones,
        "confirmed_mass_fraction": plan.confirmed_mass_fraction,
        "zones": [
            {
                "zone_id": z.zone_id,
                "lon": z.lon,
                "lat": z.lat,
                "mass_fraction": z.mass_fraction,
                "confidence": z.confidence,
                "n_cells": z.n_cells,
                "intercept_lon": z.intercept_lon,
                "intercept_lat": z.intercept_lat,
                "drift_km": z.drift_km,
                "horizon_h": z.horizon_h,
            }
            for z in plan.zones
        ],
        "meta": plan.meta,
    }


def recovery_to_json(
    plan: RecoveryPlan, path: str | Path | None = None, **kwargs
) -> str:
    """RecoveryPlan → JSON 字符串; 给定 path 时同时写文件."""
    text = json.dumps(recovery_to_dict(plan, **kwargs), ensure_ascii=False, indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
