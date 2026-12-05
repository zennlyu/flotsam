"""
flotsam_watershed.land_mobilization — L1-B 风/雨脉冲启动与入河逃逸动力学
========================================================================

基于 Mellink 等 (2022, Frontiers in Environmental Science) Plastic Pathfinder
与 Mellink, van Emmerik & Mani (2024, Scientific Reports) 坡面启动实验框架,
计算每个农村露天垃圾堆点在未来 T 小时风/雨强迫下的:
  1. 逐小时启动与入河质量通量 S_{land -> e}(t) (严格质量守恒)
  2. 堆点入河逃逸比例 E_i(T) ∈ [0, 1]
  3. 陆域→河段转移敏感度矩阵 A_{i -> e} (直接喂给 L3 源-汇联合 MILP)
  4. 暴雨冲刷临界截止时刻 storm_deadline_h (直接喂给下层 CVRP 时间窗)

关键物理特性 (可由单元测试解析验证):
- 仅靠降雨击打、无地表径流 (P_cum <= 0.2*S) 时, 径流启动概率趋零
- 硬化地面塑料袋在 3 级风 (~4.5-5.5 m/s) 下启动率高, 明显高于硬质瓶罐与草地
- 地形越陡、离河越近、坡面摩擦越低 → D8 汇水截留越少 → 逃逸风险越高
- 质量严格守恒: 留在堆点 + 坡面再滞留 + 进入河网 == 初始质量 (误差 < 1e-12)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import (
    LANDUSE_BARE,
    LANDUSE_FARMLAND,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
    LANDUSE_RIVER,
    LANDUSE_SHRUB,
    DumpSite,
    StormScenario,
    WatershedGraph,
)

# SCS-CN 径流曲线数 (工程先验, 按土地利用与不透水率设定)
SCS_CN_BY_LANDUSE: dict[int, float] = {
    LANDUSE_PAVED: 94.0,  # 硬化地面快速产流
    LANDUSE_GREENHOUSE: 89.0,  # 塑料棚顶/地膜覆膜产流快
    LANDUSE_BARE: 84.0,  # 裸土/压实坑塘
    LANDUSE_FARMLAND: 77.0,  # 常规农田
    LANDUSE_GRASS: 69.0,  # 草坡
    LANDUSE_SHRUB: 60.0,  # 林灌截留强
    LANDUSE_RIVER: 98.0,
}

# 坡面再滞留衰减系数 (1/km): 粒子沿 D8 路径向河道移动时被地表植被/摩擦截留的强度
LAND_TRAP_PER_KM: dict[int, float] = {
    LANDUSE_PAVED: 0.15,
    LANDUSE_BARE: 0.45,
    LANDUSE_GREENHOUSE: 0.55,
    LANDUSE_FARMLAND: 0.95,
    LANDUSE_GRASS: 1.35,
    LANDUSE_SHRUB: 2.10,
    LANDUSE_RIVER: 0.0,
}

# 风启动临界风速基准 U0(waste_class, landuse) [m/s] (锚定 Mellink 2024 坡面实验趋势)
_WIND_BASE_CLASS: dict[str, float] = {
    "film_bag": 3.6,  # 3 级风 (~4.5-5.5 m/s) 在硬化面即可高概率启动
    "packaging": 5.0,
    "agri_mulch": 5.4,
    "bottle_cup": 7.2,
    "bulky_mixed": 15.5,  # 大件混杂堆几乎不被常规风吹动
}
_WIND_LANDUSE_OFFSET: dict[int, float] = {
    LANDUSE_PAVED: 0.0,
    LANDUSE_BARE: 0.6,
    LANDUSE_GREENHOUSE: 0.5,
    LANDUSE_FARMLAND: 1.5,
    LANDUSE_GRASS: 2.3,
    LANDUSE_SHRUB: 3.4,
    LANDUSE_RIVER: 0.0,
}

# 径流启动临界冲刷指数 Ψ_crit [mm/h 等效]
_RUNOFF_BASE_CLASS: dict[str, float] = {
    "film_bag": 2.4,
    "packaging": 3.2,
    "bottle_cup": 3.8,
    "agri_mulch": 4.2,
    "bulky_mixed": 14.5,  # 大件混杂垃圾需强坡面洪流才局部冲刷
}
_RUNOFF_LANDUSE_MULT: dict[int, float] = {
    LANDUSE_PAVED: 0.75,
    LANDUSE_BARE: 0.95,
    LANDUSE_GREENHOUSE: 0.85,
    LANDUSE_FARMLAND: 1.25,
    LANDUSE_GRASS: 1.45,
    LANDUSE_SHRUB: 1.85,
    LANDUSE_RIVER: 0.5,
}

_D8_OFFSETS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, float(np.sqrt(2.0))),
    (-1, 1, float(np.sqrt(2.0))),
    (1, -1, float(np.sqrt(2.0))),
    (1, 1, float(np.sqrt(2.0))),
)


@dataclass
class D8RoutingGrid:
    """流域 D8 地形汇水拓扑预计算结果."""

    next_row: np.ndarray  # (nlat, nlon) int, -1 表示河道或出口终点
    next_col: np.ndarray  # (nlat, nlon) int
    slope_tan: np.ndarray  # (nlat, nlon) float, 局部最陡下坡 tan(theta)
    target_reach_idx: (
        np.ndarray
    )  # (nlat, nlon) int, 最终汇入的 reaches 索引 (-1=内流洼地)
    flow_length_m: np.ndarray  # (nlat, nlon) float, 到入河点的坡面汇水路径长度 (m)
    path_trap_integral: (
        np.ndarray
    )  # (nlat, nlon) float, 沿途无量纲摩擦截留积分 ∫λ_trap ds


@dataclass
class MobilizationResult:
    """全流域 L1-B 暴雨脉冲启动与入河逃逸模拟结果."""

    site_escape_risk: dict[str, float]  # site_id -> E_i(T) ∈ [0, 1]
    site_target_reach: dict[str, str | None]  # site_id -> target reach_id
    site_deadline_h: dict[str, float]  # site_id -> 冲刷前清扫截止时刻 (h)
    site_remaining_t: dict[str, float]  # site_id -> 暴雨后仍留在原堆的质量 (t)
    site_retrapped_t: dict[str, float]  # site_id -> 途中被坡面植被再截留质量 (t)
    site_river_entered_t: dict[str, float]  # site_id -> 实际进入河网的质量 (t)
    lateral_inflow_t: np.ndarray  # (n_reaches, nt) 逐河段逐小时陆域入河质量 (t/h)
    sensitivity_A: np.ndarray  # (n_sites, n_reaches) 单位质量从堆点 i 进入河段 e 的份额
    mass_balance_max_err_t: float  # 质量守恒最大绝对误差 (t)
    site_lateral_inflow_t: np.ndarray | None = (
        None  # (n_sites, n_reaches, nt) 逐堆点精确入河时序 (t/h)
    )


def compute_d8_routing(wg: WatershedGraph) -> D8RoutingGrid:
    """对 DEM 计算严格 D8 最陡下坡汇水方向并追踪每格的入河河段与沿途截留积分."""
    nlat, nlon = wg.nlat, wg.nlon
    cell_m = wg.cell_size_m
    dem = wg.dem_m
    rmask = wg.reach_mask

    next_r = np.full((nlat, nlon), -1, dtype=np.int32)
    next_c = np.full((nlat, nlon), -1, dtype=np.int32)
    slope_tan = np.zeros((nlat, nlon), dtype=np.float64)

    for r in range(nlat):
        for c in range(nlon):
            if rmask[r, c] >= 0:
                continue
            best_s = 0.0
            br, bc = -1, -1
            z0 = dem[r, c]
            for dr, dc, mult in _D8_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < nlat and 0 <= nc < nlon:
                    drop = z0 - dem[nr, nc]
                    if drop > 0.0:
                        s = drop / (mult * cell_m)
                        if s > best_s:
                            best_s = s
                            br, bc = nr, nc
            next_r[r, c] = br
            next_c[r, c] = bc
            slope_tan[r, c] = best_s

    target_reach = np.full((nlat, nlon), -1, dtype=np.int32)
    flow_len_m = np.zeros((nlat, nlon), dtype=np.float64)
    path_trap = np.zeros((nlat, nlon), dtype=np.float64)

    max_steps = nlat * nlon
    for r in range(nlat):
        for c in range(nlon):
            if rmask[r, c] >= 0:
                target_reach[r, c] = int(rmask[r, c])
                continue
            cr, cc = r, c
            length_m = 0.0
            trap_acc = 0.0
            for _ in range(max_steps):
                nr, nc = int(next_r[cr, cc]), int(next_c[cr, cc])
                if nr < 0:
                    break
                step_m = float(np.hypot(nr - cr, nc - cc)) * cell_m
                length_m += step_m
                lu = int(wg.landuse[cr, cc])
                # 坡度越大冲刷越快, 植被截留略微减弱
                slope_relief = 1.0 / (1.0 + 6.0 * slope_tan[cr, cc])
                trap_acc += (
                    LAND_TRAP_PER_KM.get(lu, 1.0) * (step_m / 1000.0) * slope_relief
                )
                cr, cc = nr, nc
                if rmask[cr, cc] >= 0:
                    target_reach[r, c] = int(rmask[cr, cc])
                    break
            flow_len_m[r, c] = length_m
            path_trap[r, c] = trap_acc

    return D8RoutingGrid(
        next_row=next_r,
        next_col=next_c,
        slope_tan=slope_tan,
        target_reach_idx=target_reach,
        flow_length_m=flow_len_m,
        path_trap_integral=path_trap,
    )


def compute_scs_runoff_hourly(precip_mm_h: np.ndarray, cn: float) -> np.ndarray:
    """SCS-CN 产流模型: 逐小时降水 (mm/h) → 逐小时地表径流深 (mm/h).

    无地表产流 (累计雨量 <= 0.2*S) 时严格返回 0.0.
    """
    p = np.maximum(np.asarray(precip_mm_h, dtype=np.float64), 0.0)
    cn_clamped = float(np.clip(cn, 30.0, 99.0))
    s_mm = (25400.0 / cn_clamped) - 254.0
    ia = 0.2 * s_mm
    p_cum = np.cumsum(p)
    q_cum = np.where(
        p_cum > ia,
        ((p_cum - ia) ** 2) / np.maximum(p_cum + 0.8 * s_mm, 1e-9),
        0.0,
    )
    q_hourly = np.diff(np.concatenate(([0.0], q_cum)))
    return np.maximum(q_hourly, 0.0)


def wind_mobilization_prob(
    wind_ms: float | np.ndarray,
    waste_class: str,
    landuse: int,
    slope_tan: float = 0.0,
    kappa_w: float = 1.6,
) -> np.ndarray:
    """单小时风致启动概率 (Mellink 2024 坡面实验趋势)."""
    u0 = _WIND_BASE_CLASS.get(waste_class, 8.0) + _WIND_LANDUSE_OFFSET.get(landuse, 1.0)
    u_crit = u0 * max(0.45, 1.0 - 1.5 * float(slope_tan))
    w = np.asarray(wind_ms, dtype=np.float64)
    # 极低风速下截断避免 Sigmoid 尾部泄漏
    raw = 1.0 / (1.0 + np.exp(-np.clip(kappa_w * (w - u_crit), -30.0, 30.0)))
    return np.where(w < 0.4 * u_crit, 0.0, raw)


def runoff_mobilization_prob(
    runoff_mm_h: float | np.ndarray,
    waste_class: str,
    landuse: int,
    slope_tan: float = 0.0,
    gamma_slope: float = 12.0,
    kappa_r: float = 0.55,
) -> np.ndarray:
    """单小时地表径流冲刷启动概率 (无地表径流时严格为 0)."""
    r = np.maximum(np.asarray(runoff_mm_h, dtype=np.float64), 0.0)
    psi = r * (1.0 + gamma_slope * float(slope_tan))
    psi_crit = _RUNOFF_BASE_CLASS.get(waste_class, 8.0) * _RUNOFF_LANDUSE_MULT.get(
        landuse, 1.0
    )
    raw = 1.0 / (1.0 + np.exp(-np.clip(kappa_r * (psi - psi_crit), -30.0, 30.0)))
    return np.where(r <= 1e-9, 0.0, raw)


def simulate_land_mobilization(
    wg: WatershedGraph,
    sites: list[DumpSite],
    storm: StormScenario,
    *,
    routing: D8RoutingGrid | None = None,
    dt_h: float = 1.0,
) -> MobilizationResult:
    """运行全流域 L1-B 暴雨脉冲启动与 D8 入河逃逸模拟 (严格质量守恒)."""
    d8 = routing if routing is not None else compute_d8_routing(wg)
    nt = len(storm.times_h)
    n_reaches = len(wg.reaches)
    n_sites = len(sites)

    lateral_inflow = np.zeros((n_reaches, nt), dtype=np.float64)
    site_lateral_inflow = np.zeros((n_sites, n_reaches, nt), dtype=np.float64)
    sensitivity_A = np.zeros((n_sites, n_reaches), dtype=np.float64)

    site_escape: dict[str, float] = {}
    site_target: dict[str, str | None] = {}
    site_deadline: dict[str, float] = {}
    site_rem: dict[str, float] = {}
    site_ret: dict[str, float] = {}
    site_ent: dict[str, float] = {}

    # 预计算各土地利用的逐小时 SCS-CN 径流深
    runoff_cache = {
        lu: compute_scs_runoff_hourly(storm.precip_mm_h, cn)
        for lu, cn in SCS_CN_BY_LANDUSE.items()
    }

    max_err = 0.0
    for idx, site in enumerate(sites):
        r, c = site.row, site.col
        lu = int(wg.landuse[r, c])
        s_tan = float(d8.slope_tan[r, c])
        r_idx = int(d8.target_reach_idx[r, c])
        trap_int = float(d8.path_trap_integral[r, c])
        flow_m = float(d8.flow_length_m[r, c])

        reach_id = wg.reaches[r_idx].reach_id if r_idx >= 0 else None
        site_target[site.site_id] = reach_id

        r_series = runoff_cache.get(lu, runoff_cache[LANDUSE_BARE])
        # 单步脱附概率 (按时间步长温和缩放, 防止 1 小时即全脱附)
        p_w = (
            wind_mobilization_prob(storm.wind_speed_ms, site.waste_class, lu, s_tan)
            * 0.12
            * dt_h
        )
        p_r = (
            runoff_mobilization_prob(r_series, site.waste_class, lu, s_tan)
            * 0.28
            * dt_h
        )
        p_mob = np.clip(1.0 - (1.0 - p_w) * (1.0 - p_r), 0.0, 0.95)

        m_left = float(site.mass_t)
        m_retrapped = 0.0
        m_entered = 0.0
        deadline = float(storm.duration_h)
        deadline_found = False

        for t_i in range(nt):
            dm = m_left * float(p_mob[t_i])
            m_left -= dm
            if dm <= 0.0:
                continue
            if r_idx < 0:
                m_retrapped += dm
                continue

            # 坡面汇水输送透过率: 径流越强, 冲刷克服沿途摩擦越容易; 距离越远截留越多
            runoff_boost = 1.0 + 0.08 * float(r_series[t_i])
            t_path = float(np.exp(-trap_int / runoff_boost))
            # 轻质塑料更易顺水流穿行, 混杂大件在平缓坡易迅速搁浅
            if site.waste_class == "bulky_mixed":
                t_path *= float(np.clip(0.25 + 6.0 * s_tan, 0.15, 0.80))
            t_path = float(np.clip(t_path, 0.0, 1.0))

            dm_river = dm * t_path
            dm_trap = dm - dm_river
            m_retrapped += dm_trap
            m_entered += dm_river

            # 坡面汇流滞后 (典型坡面流速 0.15-0.6 m/s)
            overland_v = 0.18 + 0.02 * float(r_series[t_i]) + 2.0 * s_tan
            lag_steps = int(round((flow_m / max(overland_v, 0.1)) / 3600.0 / dt_h))
            t_arr = min(nt - 1, t_i + max(0, lag_steps))
            lateral_inflow[r_idx, t_arr] += dm_river
            site_lateral_inflow[idx, r_idx, t_arr] += dm_river

            if (
                not deadline_found
                and site.mass_t > 0
                and (m_entered / site.mass_t) >= 0.05
            ):
                deadline = max(2.0, float(storm.times_h[t_i]) - 2.0)
                deadline_found = True

        err = abs((m_left + m_retrapped + m_entered) - float(site.mass_t))
        max_err = max(max_err, err)

        esc = m_entered / site.mass_t if site.mass_t > 0 else 0.0
        site_escape[site.site_id] = float(esc)
        site_deadline[site.site_id] = float(deadline)
        site_rem[site.site_id] = float(m_left)
        site_ret[site.site_id] = float(m_retrapped)
        site_ent[site.site_id] = float(m_entered)

        if r_idx >= 0:
            sensitivity_A[idx, r_idx] = float(esc)

        # 回写到 site 方便下游规划与报告读取
        site.escape_risk = float(esc)
        site.target_reach_id = reach_id
        site.storm_deadline_h = float(deadline)

    return MobilizationResult(
        site_escape_risk=site_escape,
        site_target_reach=site_target,
        site_deadline_h=site_deadline,
        site_remaining_t=site_rem,
        site_retrapped_t=site_ret,
        site_river_entered_t=site_ent,
        lateral_inflow_t=lateral_inflow,
        sensitivity_A=sensitivity_A,
        mass_balance_max_err_t=float(max_err),
        site_lateral_inflow_t=site_lateral_inflow,
    )
