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
  不控制任何真实回收装置; 真实执行 = 未来 RecoveryExecutor 硬件层
  (协议已在本模块预留, 与巡航层 SurveyExecutor 对称; 仓库内暂无实现,
  不虚构回收执行能力).
- 拦截点精度继承预测子系统精度 (区域尺度 ~15-25 km, 可靠窗口 24-48h).
- 回收区只取**已观测确认** (confidence ≥ 阈值) 的密度质量, 未确认区
  不投入回收资源 (先巡航确认, 再谈回收).

JSON 契约是双向的 (与 plan_io / observation_io 对称): recovery_to_json
导出, recovery_from_json 回读 (逐区校验). 真实回收执行器 / 外部消费方
按 schema flotsam.recovery-plan/v1 消费.

设计参考: docs/agentic_pipeline_architecture.md §2.⑦
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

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


@runtime_checkable
class RecoveryExecutor(Protocol):
    """回收执行器协议 — 真实回收装置接入时实现此接口 (边界预留).

    与巡航层的 SurveyExecutor (RFC 0002) 对称: 规划层产出 RecoveryPlan
    (机器可读契约, schema flotsam.recovery-plan/v1), 执行层决定**如何执行**
    回收. 当前无真实回收硬件, 本层只产出规划建议; 真实接入 (拦截器/围栏
    布设船、自动拦截装置) 实现本协议即可, 上下游 (规划/报告) 不感知差异.

    诚实边界: 协议是**预留**, 仓库内暂无任何实现 (含仿真实现) — 不虚构
    回收执行能力. 真实执行还需回收量核算 (recovery accounting), 见
    docs/HANDOFF.md §十.
    """

    def execute(self, plan: RecoveryPlan) -> dict:
        """执行回收计划, 返回回收核算结果.

        Returns:
            核算 dict, 至少含:
            - n_zones_attempted: 尝试布设的回收区数
            - recovered_mass: 回收质量 (相对单位, 与分布场密度同口径)
            - zones: 逐区结果 [{zone_id, deployed: bool, note: str}]
        """
        ...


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


# ============================================================
# JSON 回读 (与 plan_io / observation_io 对称的双向契约)
# ============================================================
def _validate_zone(z: dict, idx: int) -> RecoveryZone:
    """单区 dict → RecoveryZone, 越界即抛 ValueError (带索引定位)."""

    def _finite_number(key: str) -> float:
        if key not in z:
            raise ValueError(f"回收区 #{idx} 缺少字段 {key!r}")
        v = z[key]
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f"回收区 #{idx} 的 {key!r} 不是数字: {v!r}")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"回收区 #{idx} 的 {key!r} 非有限值: {v!r}")
        return v

    lon = _finite_number("lon")
    lat = _finite_number("lat")
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"回收区 #{idx} 的 lat 超出 [-90, 90]: {lat}")
    mass_fraction = _finite_number("mass_fraction")
    if not (0.0 <= mass_fraction <= 1.0):
        raise ValueError(f"回收区 #{idx} 的 mass_fraction 超出 [0, 1]: {mass_fraction}")
    confidence = _finite_number("confidence")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"回收区 #{idx} 的 confidence 超出 [0, 1]: {confidence}")
    n_cells = int(_finite_number("n_cells"))
    if n_cells < 0:
        raise ValueError(f"回收区 #{idx} 的 n_cells 须非负: {n_cells}")

    return RecoveryZone(
        zone_id=int(_finite_number("zone_id")),
        lon=lon,
        lat=lat,
        mass_fraction=mass_fraction,
        confidence=confidence,
        n_cells=n_cells,
        intercept_lon=_finite_number("intercept_lon"),
        intercept_lat=_finite_number("intercept_lat"),
        drift_km=_finite_number("drift_km"),
        horizon_h=_finite_number("horizon_h"),
    )


def recovery_from_dict(d: dict) -> RecoveryPlan:
    """dict (schema v1) → RecoveryPlan, 逐区校验 (见 _validate_zone)."""
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.recovery-plan/"):
        raise ValueError(f"未知的回收规划 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的回收规划 schema 版本: {version} (本模块支持 v1)")

    raw = d.get("zones", [])
    if not isinstance(raw, list):
        raise ValueError(f"zones 须为列表, 实为 {type(raw).__name__}")
    zones = [_validate_zone(z, i) for i, z in enumerate(raw)]

    cmf = d.get("confirmed_mass_fraction", 0.0)
    if isinstance(cmf, bool) or not isinstance(cmf, (int, float)):
        raise ValueError(f"confirmed_mass_fraction 不是数字: {cmf!r}")
    return RecoveryPlan(
        zones=zones,
        confirmed_mass_fraction=float(cmf),
        meta=d.get("meta", {}),
    )


def recovery_from_json(text: str | Path) -> RecoveryPlan:
    """JSON 字符串或文件路径 → RecoveryPlan."""
    if isinstance(text, Path) or (
        isinstance(text, str) and not text.lstrip().startswith("{")
    ):
        text = Path(text).read_text(encoding="utf-8")
    return recovery_from_dict(json.loads(text))
