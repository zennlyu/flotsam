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
按 schema flotsam.recovery-plan/v1 消费. 执行侧的核算同样是版本化契约:
RecoveryExecutor.execute() 返回 RecoveryAccounting, accounting_to_json /
accounting_from_json 按 schema flotsam.recovery-accounting/v1 双向序列化.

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
ACCOUNTING_SCHEMA = "flotsam.recovery-accounting/v1"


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


@dataclass
class ZoneAccounting:
    """单个回收区的执行核算.

    Attributes:
        zone_id: 对应 RecoveryZone.zone_id
        deployed: 是否成功布设拦截
        recovered_mass: 该区回收质量 (相对单位, 与分布场密度同口径)
        note: 执行备注 (自由文本, 可为空)
    """

    zone_id: int
    deployed: bool
    recovered_mass: float = 0.0
    note: str = ""


@dataclass
class RecoveryAccounting:
    """回收执行核算 — RecoveryExecutor.execute() 的返回契约.

    recovered_mass 是**权威总量** (如称重); 逐区 recovered_mass 是归因
    拆分, 因测量口径差异允许与总量不完全相等 (不做求和一致性强制).
    """

    zones: list[ZoneAccounting]
    recovered_mass: float  # 回收总质量 (相对单位)
    meta: dict = field(default_factory=dict)

    @property
    def n_zones_attempted(self) -> int:
        return len(self.zones)

    @property
    def n_zones_deployed(self) -> int:
        return sum(1 for z in self.zones if z.deployed)


@runtime_checkable
class RecoveryExecutor(Protocol):
    """回收执行器协议 — 真实回收装置接入时实现此接口 (边界预留).

    与巡航层的 SurveyExecutor (RFC 0002) 对称: 规划层产出 RecoveryPlan
    (机器可读契约, schema flotsam.recovery-plan/v1), 执行层决定**如何执行**
    回收, 并返回 RecoveryAccounting (机器可读核算, schema
    flotsam.recovery-accounting/v1, 可经 accounting_to_json 归档).
    当前无真实回收硬件, 本层只产出规划建议; 真实接入 (拦截器/围栏
    布设船、自动拦截装置) 实现本协议即可, 上下游 (规划/报告) 不感知差异.

    诚实边界: 协议是**预留**, 仓库内暂无任何实现 (含仿真实现) — 不虚构
    回收执行能力.
    """

    def execute(self, plan: RecoveryPlan) -> RecoveryAccounting:
        """执行回收计划, 返回回收核算 (类型化契约, 可序列化归档)."""
        ...


# ============================================================
# 回收区识别
# ============================================================
def _water_mask_from_field(field, lon, lat) -> np.ndarray:
    """dist 网格 → 水域掩码 (True=水域).

    流场 U/V 在**所有时刻**均 NaN 的 dist 格视为陆地. 在流场自身网格上
    判定后按最近邻映射到 dist 网格 (HYCOM 1/12° 细于 dist 0.1°).
    同化核会把近岸检出证据抹到陆地格 (核不感知陆海), 若不排除, 回收区
    会落到岸上 — 实测 13 个真实数据 run 的 43 个区中 14 个 (33%) 在陆地格.
    """
    valid = np.isfinite(np.asarray(field.U)).any(axis=0)  # (nlat_f, nlon_f)
    f_lat = np.asarray(field.lat)
    f_lon = np.asarray(field.lon)
    yi = np.array([int(np.argmin(np.abs(f_lat - la))) for la in np.asarray(lat)])
    xi = np.array([int(np.argmin(np.abs(f_lon - lo))) for lo in np.asarray(lon)])
    return valid[np.ix_(yi, xi)]


def identify_recovery_zones(
    dist: DistributionField,
    conf_threshold: float = 0.7,
    top_k: int = 5,
    cluster_radius_km: float = 20.0,
    water_mask: np.ndarray | None = None,
    mass_coverage: float = 1.0,
) -> list[dict]:
    """从后验分布场提取已确认的回收区.

    只取 confidence ≥ conf_threshold 的格 (观测确认过), 按密度加权聚类,
    返回每区的质心/质量份额/置信度/格数. 按质量份额降序, 依截断策略取区.

    截断策略 (BD): 按质量降序取区, 直到**累计质量覆盖** ≥ mass_coverage
    (或达到 top_k 上限). mass_coverage=1.0 退化为旧行为 (取满 top_k,
    含近零质量填充区). BB 证明填充区浪费拦截位 (中度错位情景 3/5 区
    质量 ≤0.1%); 截断把拦截预算集中到已确认质量主体上.

    Args:
        water_mask: 与 dist 同形的布尔掩码 (True=水域, BA). 给定时陆地格
            不参与聚类 — 被动拦截装置只能布设在水域; 搁浅质量由
            plan_recovery 在 meta 中如实报告.
        mass_coverage: 累计已确认质量覆盖目标 (0-1]; 达到即停止取区.
            1.0 = 不截断 (取满 top_k, 后向兼容).

    Returns:
        [{lon, lat, mass_fraction, confidence, n_cells, cells:[(yi,xi),...]}]
    """
    confirmed = dist.confidence >= conf_threshold
    if water_mask is not None:
        confirmed = confirmed & np.asarray(water_mask, dtype=bool)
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
    return _truncate_zones(zones, top_k, mass_coverage)


def _truncate_zones(
    zones: list[dict], top_k: int, mass_coverage: float
) -> list[dict]:
    """按质量降序取区, 累计覆盖 ≥ mass_coverage 即停 (上限 top_k).

    至少保留 1 区 (首个区加入后再判断覆盖) — 空列表由调用方处理.
    mass_coverage ≥ 1.0 → 取满 top_k (旧行为逐位).
    """
    out: list[dict] = []
    cum = 0.0
    for z in zones:
        if len(out) >= top_k:
            break
        out.append(z)
        cum += z["mass_fraction"]
        if cum >= mass_coverage:
            break
    return out


# ============================================================
# 证据质量标注 (BT): 检出证据强度 相对 虚警地板
# ============================================================
def _cell_index(lon_grid: np.ndarray, lat_grid: np.ndarray, lon, lat):
    """(lon, lat) → 最近网格 (yi, xi)."""
    xi = int(np.clip(np.argmin(np.abs(lon_grid - lon)), 0, len(lon_grid) - 1))
    yi = int(np.clip(np.argmin(np.abs(lat_grid - lat)), 0, len(lat_grid) - 1))
    return (yi, xi)


def compute_zone_evidence(
    zone_cells: list[list[tuple[int, int]]],
    observations,
    plans,
    lon,
    lat,
    p_false_alarm: float,
    sample_interval_s: float = 30.0,
    cruise_speed_ms: float = 20.0,
) -> list[dict]:
    """逐回收区计算"检出证据强度 相对 虚警地板"的比值 (BT 证据质量标注).

    物理依据 (BS 诊断): 虚警按 p_false_alarm 在航迹每个采样点落地, 故一个纯
    虚警区按巡航努力归一后的检出率恰落在 ≈p_false_alarm 的"地板"上; 致密真
    羽流区的检出率显著高于地板. 因此
        evidence_ratio = (n_events / effort) / p_false_alarm
    刻画该区的证据比虚警地板高出多少倍:
        ~1   → 贴在地板上 (弱证据: 稀疏真区 或 纯虚警, observation 级不可分);
        >>1  → 显著高于地板 (致密羽流核心, 可靠).

    诚实边界 (继承 BS 负结果): 这是**证据质量标注**, 供专业用户人工降权弱区,
    **不是过滤器** — 稀疏真区同样贴在地板上, 自动剔除会误删真区 (BS 已证 7 个
    过滤方向均被否). 系统只如实报告每区证据强度, 不替用户删区.

    effort 复现 drone_simulator.execute 的采样 (每 leg n_samples=max(1,
    int(leg_s/sample_interval_s)), leg_s=leg_km/(cruise_speed_ms/1000)), 与虚警
    注入同口径; haversine 与仿真器逐位一致 (同 R=6371 公式).

    Args:
        zone_cells: 每区的格列表 [(yi, xi), ...] (与 identify_recovery_zones 的
            cells 字段同序).
        observations: Observation 列表 (含虚警, 下游不可区分 — 正是标注的意义).
        plans: MissionPlan 列表 (各轮巡航计划, 供努力计算).
        lon, lat: dist 网格 1D 坐标.
        p_false_alarm: 虚警率 (地板). 必须 >0 (否则无虚警, 标注无意义, 调用方
            应跳过).
        sample_interval_s, cruise_speed_ms: 与仿真/巡航一致的采样参数.

    Returns:
        与 zone_cells 等长的 list[dict]: {n_events, tot_count, effort,
        detection_rate, evidence_ratio}. effort=0 时 detection_rate/
        evidence_ratio 记 0.0 (无巡航努力, 证据无从谈起).
    """
    if p_false_alarm <= 0:
        raise ValueError(
            f"compute_zone_evidence 需 p_false_alarm>0 (虚警地板), 得到 {p_false_alarm}"
        )
    lon_g = np.asarray(lon, dtype=np.float64)
    lat_g = np.asarray(lat, dtype=np.float64)

    # 逐格巡航努力 (采样点数)
    effort_cell: dict = {}
    for plan in plans:
        for s in plan.sorties:
            wps = s.waypoints
            for i in range(len(wps) - 1):
                a, b = wps[i], wps[i + 1]
                leg_km = haversine_km(a.lat, a.lon, b.lat, b.lon)
                if leg_km < 1e-6:
                    continue
                leg_s = leg_km / (cruise_speed_ms / 1000.0)
                n_samples = max(1, int(leg_s / sample_interval_s))
                for k in range(n_samples):
                    frac = k / n_samples
                    lo = a.lon + (b.lon - a.lon) * frac
                    la = a.lat + (b.lat - a.lat) * frac
                    c = _cell_index(lon_g, lat_g, lo, la)
                    effort_cell[c] = effort_cell.get(c, 0) + 1

    # 逐格检出事件 (含虚警 — 与真检出同契约)
    ev_cell: dict = {}
    for o in observations:
        if o.count <= 0:
            continue
        c = _cell_index(lon_g, lat_g, o.lon, o.lat)
        e = ev_cell.setdefault(c, [0, 0])
        e[0] += 1
        e[1] += o.count

    out = []
    for cells in zone_cells:
        cellset = set(cells)
        effort = sum(effort_cell.get(c, 0) for c in cellset)
        n_events = sum(ev_cell.get(c, (0, 0))[0] for c in cellset)
        tot_count = sum(ev_cell.get(c, (0, 0))[1] for c in cellset)
        rate = (n_events / effort) if effort > 0 else 0.0
        out.append(
            {
                "n_events": int(n_events),
                "tot_count": int(tot_count),
                "effort": int(effort),
                "detection_rate": float(rate),
                "evidence_ratio": float(rate / p_false_alarm) if effort > 0 else 0.0,
            }
        )
    return out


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

    复用包内 numpy_advector.advect_2d (与预测子系统同一内核).
    搁浅/NaN 粒子回退到最后有效位置.
    """
    import xarray as xr

    from .numpy_advector import advect_2d  # noqa: E402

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


# ============================================================
# 后验期望拦截 (BH): 无需真值的拦截质量自证 + 成本-拦截权衡
# ============================================================
def _sample_posterior(
    dist, n_particles: int, seed: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """从后验密度场采样粒子 (lons, lats); 空后验返回 None.

    与 drone_simulator.GroundTruthField.from_probability_field 同一采样口径
    (按格密度加权抽样 + 格内 ±半格均匀抖动), 只是密度来自同化后验而非先验.
    格间距取 meta.grid_res_deg, 缺省用 lon 轴中位差分 (不硬编码).
    """
    rng = np.random.default_rng(seed)
    flat = np.asarray(dist.density, dtype=np.float64).ravel()
    s = float(flat.sum())
    if s <= 0:
        return None
    res = dist.meta.get("grid_res_deg")
    if res is None and dist.nlon > 1:
        res = float(np.median(np.diff(np.asarray(dist.lon, dtype=np.float64))))
    res = float(res) if res else 0.1
    idx = rng.choice(len(flat), size=n_particles, p=flat / s)
    yi, xi = np.divmod(idx, dist.nlon)
    lons = np.asarray(dist.lon[xi], dtype=np.float64) + rng.uniform(
        -res / 2, res / 2, n_particles
    )
    lats = np.asarray(dist.lat[yi], dtype=np.float64) + rng.uniform(
        -res / 2, res / 2, n_particles
    )
    return lons, lats


def _advect_trajectories(
    field,
    lons: np.ndarray,
    lats: np.ndarray,
    t_start: float,
    horizon_h: float,
    windage: float = 0.0,
    wind_uv_fn=None,
    dt: float = 1800.0,
) -> tuple[np.ndarray, np.ndarray]:
    """把粒子沿流场前向平流, 返回全轨迹 (n, T) — 确定性 (无随机扩散)."""
    import xarray as xr

    from .numpy_advector import advect_2d  # noqa: E402

    n = len(lons)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(int(t_start), unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )
    num_steps = max(1, int(horizon_h * 3600 / dt))
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(t_start),
        dt=dt,
        num_timesteps=num_steps,
        save_every=1,  # 全轨迹 (拦截是过程量)
        eddy_diffusivity=0.0,
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )
    return out.lon.values, out.lat.values


def _capture_fraction(
    traj_lon: np.ndarray,
    traj_lat: np.ndarray,
    points: list[tuple[float, float]],
    radius_km: float,
) -> float:
    """轨迹集中"至少有一时刻进入某拦截点 radius_km 内"的粒子份额."""
    if len(points) == 0:
        return 0.0
    traj_lon = np.asarray(traj_lon)
    traj_lat = np.asarray(traj_lat)
    lat0 = float(np.nanmean(traj_lat))
    kx = 111.32 * np.cos(np.deg2rad(lat0))
    ky = 111.32
    best = np.full(traj_lon.shape[0], np.inf)
    for plon, plat in points:
        dx = (traj_lon - plon) * kx
        dy = (traj_lat - plat) * ky
        d = np.sqrt(dx * dx + dy * dy)
        with np.errstate(invalid="ignore"):
            dmin = np.nanmin(d, axis=1)
        best = np.fmin(best, dmin)
    return float((best <= radius_km).mean())


def expected_interception_tradeoff(
    dist,
    current_field,
    intercepts: list[tuple[float, float]],
    radii_km: tuple[float, ...],
    t_start: float,
    horizon_h: float,
    n_particles: int = 4000,
    seed: int = 0,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> list[dict]:
    """后验期望拦截的成本-拦截权衡 (BH).

    从同化后验 dist.density 采样 n_particles 粒子 → 决策时刻起前向平流
    horizon → 对"前 k 个拦截点"逐一计算期望捕获份额. 全程无需真值, 生产可用:
    给运营方一条"多放一个拦截装置, 期望多拦多少"的证据曲线, 替代拍脑袋 top_k.

    诚实边界 (BH 孪生标定): 期望值与真值命中率强相关 (Pearson≈0.86,
    Spearman≈0.84) 且随装置数单调, 但大半径下系统性偏保守 (~0.3-0.5×, 后验
    比真值细丝更弥散), 小半径下方差较大 — 宜作相对比较/排序与成本权衡,
    不宜当作绝对拦截承诺.

    Args:
        dist: 同化后验分布场 (density 归一)
        current_field: 流场 (平流后验粒子)
        intercepts: 拦截点序列 [(lon, lat)], 按部署优先级排序 (前 k = 部署 k 个)
        radii_km: 捕获半径扫描 (拦截装置有效宽度代理)
        t_start, horizon_h, windage, wind_uv_fn: 平流口径 (与拦截点一致)
        n_particles, seed: 后验采样规模与种子 (确定性)

    Returns:
        [{"k": k, "intercepts": k, "capture": {R: 期望份额}}, ...] k=1..len(intercepts)
    """
    if not intercepts:
        return []
    sampled = _sample_posterior(dist, n_particles, seed)
    if sampled is None:
        return [
            {"k": k, "intercepts": k, "capture": {r: 0.0 for r in radii_km}}
            for k in range(1, len(intercepts) + 1)
        ]
    lons, lats = sampled
    traj_lon, traj_lat = _advect_trajectories(
        current_field, lons, lats, t_start, horizon_h,
        windage=windage, wind_uv_fn=wind_uv_fn,
    )
    tradeoff = []
    for k in range(1, len(intercepts) + 1):
        pts = list(intercepts[:k])
        tradeoff.append(
            {
                "k": k,
                "intercepts": k,
                # 字符串键: meta 会经 json.dumps 导出, 显式字符串键避免
                # float→str 隐式转换造成的回读歧义
                "capture": {
                    f"{float(r):g}km": _capture_fraction(
                        traj_lon, traj_lat, pts, r
                    )
                    for r in radii_km
                },
            }
        )
    return tradeoff


def optimal_asset_count(
    tradeoff: list[dict],
    radius_km: float,
    value_cost_ratio: float,
) -> dict:
    """成本模型下的最优拦截装置部署数 (BP).

    把 BH 证据曲线 (expected_interception_tradeoff) 转成**部署决策**: 给定
    无量纲价值-成本比 rho = (拦截全部已确认质量的价值 V) / (单个装置成本 c),
    净收益 (以单装置成本为单位) 为
        net(k) = rho * capture(k) - k,   k = 0..K
    (k=0 = 不部署, net=0). 返回最大化净收益的 k*. 只有当 rho 足够大、拦截
    价值抵得过装置成本时才部署 — 系统因此能如实说"此处拦截不划算, 不放",
    而不是永远 top_k 拉满. 这是'低成本被动回收'的量化依据.

    判据与边际条件: k* = argmax net(k) (主判据, 对任意形状的 capture 曲线都
    正确). 边际净收益 marginal(k) = rho*(capture(k)-capture(k-1)) - 1 即"第 k
    个装置的增量拦截价值 - 其成本"; capture 凹 (边际递减) 时 k* 恰为 marginal
    跨零处. 平局取较小 k (净收益相同下选更低成本/更保守, 与'低成本'一致).

    只用无量纲 rho 而非 V、c 两个绝对数: 决策只依赖其比值, 避免引入无依据的
    绝对货币量 (运营方代入自己的 V/c 即可读 k*).

    Args:
        tradeoff: BH 曲线 [{"k","capture":{"<R>km": fraction}}] (k=1..K)
        radius_km: 评估用捕获半径 (须与 tradeoff 的 capture 键之一对应, 即
            所评估装置的有效宽度)
        value_cost_ratio: rho = V/c (>0; 无量纲). rho<=0 → k*=0.

    Returns:
        {"value_cost_ratio", "radius_km", "k_star", "capture_at_k_star",
         "net_benefit_at_k_star", "k_max", "net_benefit_curve": {"k": net},
         "marginal_net_benefit": {"k": marginal}}  曲线键为字符串 (JSON 安全)
    """
    if value_cost_ratio < 0:
        raise ValueError(
            f"value_cost_ratio 须 >= 0, 得到 {value_cost_ratio}"
        )
    key = f"{float(radius_km):g}km"
    rho = float(value_cost_ratio)

    caps: dict[int, float] = {0: 0.0}
    for row in tradeoff:
        k = int(row["k"])
        caps[k] = float(row.get("capture", {}).get(key, 0.0))
    k_max = max(caps) if caps else 0

    if not tradeoff or k_max == 0 or rho <= 0.0:
        return {
            "value_cost_ratio": rho,
            "radius_km": float(radius_km),
            "k_star": 0,
            "capture_at_k_star": 0.0,
            "net_benefit_at_k_star": 0.0,
            "k_max": k_max,
            "net_benefit_curve": {"0": 0.0},
            "marginal_net_benefit": {},
        }

    net = {k: rho * caps[k] - k for k in range(0, k_max + 1)}
    # argmax; range 升序 + max 取首个最大 → 平局取较小 k (低成本保守)
    k_star = max(range(0, k_max + 1), key=lambda k: net[k])
    marginal = {
        k: rho * (caps[k] - caps[k - 1]) - 1.0 for k in range(1, k_max + 1)
    }
    return {
        "value_cost_ratio": rho,
        "radius_km": float(radius_km),
        "k_star": int(k_star),
        "capture_at_k_star": float(caps[k_star]),
        "net_benefit_at_k_star": float(net[k_star]),
        "k_max": int(k_max),
        "net_benefit_curve": {str(k): float(net[k]) for k in range(0, k_max + 1)},
        "marginal_net_benefit": {
            str(k): float(marginal[k]) for k in range(1, k_max + 1)
        },
    }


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
    mass_coverage: float = 1.0,
    expected_interception: bool = False,
    expected_interception_radii_km: tuple[float, ...] = (5.0, 10.0, 15.0),
    expected_interception_particles: int = 4000,
    value_cost_ratio: float | None = None,
    evidence_observations=None,
    evidence_plans=None,
    evidence_p_fa: float | None = None,
    evidence_sample_interval_s: float = 30.0,
    evidence_cruise_speed_ms: float = 20.0,
) -> RecoveryPlan:
    """后验分布场 → 被动回收规划.

    Args:
        dist: 同化后的分布场
        current_field: 流场 (CurrentField2D); None = 拦截点退回质心 (无平流).
            给定时另用于构建水域掩码: 陆地格 (流场全时刻 NaN) 不参与
            回收区聚类, 搁浅质量份额记入 meta.beached_mass_fraction (BA)
        t_start: 拦截点平流起始时刻; None = 流场首个时刻. 生产语义应为
            **决策时刻** (先验是 t0+duration 的终点分布, 同化后的 dist 描述
            决策时刻的分布 — 拦截点须从决策时刻向前平流, BA 修复)
        horizon_h: 拦截点前向平流时长 (建议 ≤ 48, 对齐可靠预测窗口)
        conf_threshold: 回收区最低置信度 (只回收已确认区)
        top_k: 最多回收区数
        cluster_radius_km: 回收区聚类半径
        windage: 风漂系数 (被动拦截通常取 0, 跟随次表层流)
        wind_uv_fn: 风场函数 (windage>0 时使用)
        mass_coverage: 累计已确认质量覆盖目标 (0-1], BD 截断策略 —
            按质量降序取区直到覆盖达标 (或 top_k). 1.0 = 旧行为 (取满
            top_k, 含近零质量填充区). 截断幅度自证于 meta
            (n_zones_available / n_zones_kept / mass_coverage_achieved).
        expected_interception: BH 开关 — True 时从同化后验采样粒子前向平流,
            对"前 k 个拦截点"计算期望捕获份额 (无需真值, 生产可用), 结果记入
            meta["expected_interception_tradeoff"]. 默认 False (多一次后验
            平流, 生产按需开启). 诚实边界见 expected_interception_tradeoff.
        expected_interception_radii_km: 期望捕获半径扫描 (拦截装置有效宽度代理)
        expected_interception_particles: 后验采样粒子数 (确定性, seed=0)
        value_cost_ratio: BP 成本模型开关 (默认 None = 不计算, 逐位不变). 给定
            rho = V/c (>0, 无量纲) 且 expected_interception=True 时, 对每个半径
            用 optimal_asset_count 把 BH 曲线转成最优部署数 k*, 记入
            meta["asset_recommendation"]. 只在已产出 BH 曲线时生效.
        evidence_observations / evidence_plans / evidence_p_fa: BT 证据质量标注
            开关 (三者同时给定且 evidence_p_fa>0 时生效, 默认 None = 不计算逐位
            不变). 用 compute_zone_evidence 对每个回收区算"检出率相对虚警地板的
            倍数" (evidence_ratio), 记入 meta["zone_evidence"] — 供专业用户人工
            降权贴在虚警地板上的弱区 (~1), 优先证据显著超地板 (>>1) 的致密区.
            **标注非过滤**: 稀疏真区也贴地板 (BS 已证), 不自动删区.
        evidence_sample_interval_s / evidence_cruise_speed_ms: 努力计算的采样参数,
            须与巡航仿真/真实巡航一致 (否则努力口径错位).
    """
    # 水域掩码 (BA): 有流场时排除陆地格 — 同化核抹上岸的已确认质量
    # 不产生水域拦截区, 搁浅份额在 meta 中如实报告
    water_mask = None
    beached: dict = {}
    if current_field is not None:
        water_mask = _water_mask_from_field(current_field, dist.lon, dist.lat)
        confirmed_all = dist.confidence >= conf_threshold
        land_confirmed = confirmed_all & ~water_mask
        tot_confirmed = float(dist.density[confirmed_all].sum())
        land_mass = float(dist.density[land_confirmed].sum())
        beached = {
            "beached_mass_fraction": land_mass / tot_confirmed
            if tot_confirmed > 0
            else 0.0,
            "n_land_cells_excluded": int(land_confirmed.sum()),
        }

    raw_zones = identify_recovery_zones(
        dist,
        conf_threshold=conf_threshold,
        top_k=top_k,
        cluster_radius_km=cluster_radius_km,
        water_mask=water_mask,
        mass_coverage=mass_coverage,
    )
    # 截断自证 (BD): 可用区数 = 不截断时的区数; 截断只在 mass_coverage<1
    # 时发生, 此时重算一次全量 (网格小, 代价可忽略)
    if mass_coverage < 1.0:
        n_zones_available = len(
            identify_recovery_zones(
                dist,
                conf_threshold=conf_threshold,
                top_k=top_k,
                cluster_radius_km=cluster_radius_km,
                water_mask=water_mask,
                mass_coverage=1.0,
            )
        )
    else:
        n_zones_available = len(raw_zones)
    truncation = {
        "mass_coverage_target": mass_coverage,
        "n_zones_available": n_zones_available,
        "n_zones_kept": len(raw_zones),
        "mass_coverage_achieved": float(
            sum(z["mass_fraction"] for z in raw_zones)
        ),
    }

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
                **beached,
                **truncation,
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

    # BH: 后验期望拦截权衡 (opt-in) — 无需真值, 给运营方"多放一个拦截
    # 装置, 期望多拦多少"的证据曲线. 拦截点按区质量降序 = 部署优先级.
    ei_meta: dict = {}
    if expected_interception and current_field is not None:
        t0_ei = (
            float(t_start)
            if t_start is not None
            else float(current_field.time[0])
        )
        intercepts = [(z.intercept_lon, z.intercept_lat) for z in zones]
        try:
            tradeoff = expected_interception_tradeoff(
                dist,
                current_field,
                intercepts,
                tuple(expected_interception_radii_km),
                t0_ei,
                horizon_h,
                n_particles=expected_interception_particles,
                windage=windage,
                wind_uv_fn=wind_uv_fn,
            )
            ei_meta = {
                "expected_interception_tradeoff": tradeoff,
                "expected_interception_particles": expected_interception_particles,
                "expected_interception_radii_km": list(
                    expected_interception_radii_km
                ),
            }
            # BP: 成本模型把 BH 曲线转成逐半径最优部署数 (仅在给定 rho 时)
            if value_cost_ratio is not None:
                ei_meta["asset_recommendation"] = {
                    "value_cost_ratio": float(value_cost_ratio),
                    "by_radius": {
                        f"{float(r):g}km": optimal_asset_count(
                            tradeoff, r, value_cost_ratio
                        )
                        for r in expected_interception_radii_km
                    },
                }
        except Exception as e:  # noqa: BLE001 - 权衡失败不阻塞规划主体
            ei_meta = {"expected_interception_error": str(e)}

    # BT: 证据质量标注 (opt-in) — 逐区附上检出率相对虚警地板的倍数, 供专业
    # 用户人工降权贴在地板上的弱区. 标注非过滤 (BS 负结果: 稀疏真区也贴地板).
    zone_evidence_meta: dict = {}
    if (
        evidence_observations is not None
        and evidence_plans is not None
        and evidence_p_fa is not None
        and evidence_p_fa > 0
        and raw_zones
    ):
        try:
            ze = compute_zone_evidence(
                [z["cells"] for z in raw_zones],
                evidence_observations,
                evidence_plans,
                dist.lon,
                dist.lat,
                evidence_p_fa,
                sample_interval_s=evidence_sample_interval_s,
                cruise_speed_ms=evidence_cruise_speed_ms,
            )
            zone_evidence_meta = {
                "zone_evidence": {
                    "p_false_alarm_floor": float(evidence_p_fa),
                    "note": (
                        "evidence_ratio = 该区检出率/虚警地板. ~1=贴地板弱证据区 "
                        "(稀疏真区或纯虚警, observation 级不可分), >>1=致密羽流核心 "
                        "(可靠). 标注供人工降权, 非自动剔除 (BS 负结果)."
                    ),
                    "zones": [{"zone_id": i, **ev} for i, ev in enumerate(ze)],
                }
            }
        except Exception as e:  # noqa: BLE001 - 标注失败不阻塞规划主体
            zone_evidence_meta = {"zone_evidence_error": str(e)}

    return RecoveryPlan(
        zones=zones,
        confirmed_mass_fraction=confirmed_mass_fraction,
        meta={
            "conf_threshold": conf_threshold,
            "horizon_h": horizon_h,
            "cluster_radius_km": cluster_radius_km,
            "windage": windage,
            "advection": advection,
            **beached,
            **truncation,
            **ei_meta,
            **zone_evidence_meta,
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


# ============================================================
# 回收核算契约 (RecoveryExecutor.execute() 的返回, 双向)
# ============================================================
def accounting_to_dict(acc: RecoveryAccounting, region_name: str = "") -> dict:
    """RecoveryAccounting → 可 JSON 序列化的 dict (schema v1)."""
    return {
        "schema": ACCOUNTING_SCHEMA,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "region": region_name,
        "n_zones_attempted": acc.n_zones_attempted,
        "n_zones_deployed": acc.n_zones_deployed,
        "recovered_mass": acc.recovered_mass,
        "zones": [
            {
                "zone_id": z.zone_id,
                "deployed": z.deployed,
                "recovered_mass": z.recovered_mass,
                "note": z.note,
            }
            for z in acc.zones
        ],
        "meta": acc.meta,
    }


def accounting_to_json(
    acc: RecoveryAccounting, path: str | Path | None = None, **kwargs
) -> str:
    """RecoveryAccounting → JSON 字符串; 给定 path 时同时写文件."""
    text = json.dumps(accounting_to_dict(acc, **kwargs), ensure_ascii=False, indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _validate_zone_accounting(z: dict, idx: int) -> ZoneAccounting:
    """单区核算 dict → ZoneAccounting, 越界即抛 ValueError (带索引定位)."""
    if "zone_id" not in z:
        raise ValueError(f"核算区 #{idx} 缺少字段 'zone_id'")
    zid = z["zone_id"]
    if isinstance(zid, bool) or not isinstance(zid, (int, float)):
        raise ValueError(f"核算区 #{idx} 的 zone_id 不是数字: {zid!r}")
    if "deployed" not in z:
        raise ValueError(f"核算区 #{idx} 缺少字段 'deployed'")
    dep = z["deployed"]
    if not isinstance(dep, bool):
        raise ValueError(f"核算区 #{idx} 的 deployed 须为布尔: {dep!r}")
    mass = z.get("recovered_mass", 0.0)
    if isinstance(mass, bool) or not isinstance(mass, (int, float)):
        raise ValueError(f"核算区 #{idx} 的 recovered_mass 不是数字: {mass!r}")
    mass = float(mass)
    if not math.isfinite(mass) or mass < 0:
        raise ValueError(f"核算区 #{idx} 的 recovered_mass 须为非负有限值: {mass}")
    note = z.get("note", "")
    if not isinstance(note, str):
        raise ValueError(f"核算区 #{idx} 的 note 须为字符串: {note!r}")
    return ZoneAccounting(
        zone_id=int(zid), deployed=dep, recovered_mass=mass, note=note
    )


def accounting_from_dict(d: dict) -> RecoveryAccounting:
    """dict (schema v1) → RecoveryAccounting, 逐区校验."""
    schema = d.get("schema", "")
    if not schema.startswith("flotsam.recovery-accounting/"):
        raise ValueError(f"未知的回收核算 schema: {schema!r}")
    version = schema.split("/", 1)[1]
    if version != "v1":
        raise ValueError(f"不支持的回收核算 schema 版本: {version} (本模块支持 v1)")

    raw = d.get("zones", [])
    if not isinstance(raw, list):
        raise ValueError(f"zones 须为列表, 实为 {type(raw).__name__}")
    zones = [_validate_zone_accounting(z, i) for i, z in enumerate(raw)]

    mass = d.get("recovered_mass", 0.0)
    if isinstance(mass, bool) or not isinstance(mass, (int, float)):
        raise ValueError(f"recovered_mass 不是数字: {mass!r}")
    mass = float(mass)
    if not math.isfinite(mass) or mass < 0:
        raise ValueError(f"recovered_mass 须为非负有限值: {mass}")
    return RecoveryAccounting(zones=zones, recovered_mass=mass, meta=d.get("meta", {}))


def accounting_from_json(text: str | Path) -> RecoveryAccounting:
    """JSON 字符串或文件路径 → RecoveryAccounting."""
    if isinstance(text, Path) or (
        isinstance(text, str) and not text.lstrip().startswith("{")
    ):
        text = Path(text).read_text(encoding="utf-8")
    return accounting_from_dict(json.loads(text))
