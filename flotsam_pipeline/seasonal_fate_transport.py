"""flotsam_pipeline.seasonal_fate_transport — 跨盆地输运 / 熵 / 亚盆地 / 集合

从 seasonal_fate 按领域拆出 (E-40): 输运矩阵及其信息论与年际度量.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import xarray as xr

from .beaching import BEACHED
from .dynamic_basins import (
    EXITED,
    FLOATING,
    FateMap,
    basin_labels_at,
    build_fate_map,
    cluster_floating_subbasins,
)
from .ensemble import EnsembleConfig
from .fate_stats import (
    FateStatistics,
    _assign_basin,
    basin_transport_matrix,
    run_long_term_fate,
)
from .seasonal import SEASON_DEF, seasonal_wind_u_v
from .seasonal_fate import _centered_year_slope  # noqa: E402


def seasonal_basin_transport(
    scenarios: dict[int, FateStatistics],
    basins: dict[str, tuple[float, float, float, float]],
) -> dict:
    """季节化跨盆地输运矩阵 (G2: G1 情景 × W17 输运统计).

    对每个逐月归趋情景调用 W17 `basin_transport_matrix` (origin 盆地 →
    终点盆地/outside/exited 粒子数), 再按季节累加并归一化为份额. 回答
    "某河口释放的塑料, 冬天去哪片海域/哪段岸, 夏天又去哪".

    守恒性直接继承 W17: 每月矩阵行和 == n_total; 季节份额按行和归一,
    每个 origin 的各 dest 份额之和 == 1 (只要该 origin 在该季有粒子).

    Args:
        scenarios: monthly_release_fate_scenarios 输出 {month: FateStatistics}
        basins: {盆地名: (lon_min, lon_max, lat_min, lat_max)}

    Returns:
        {"season_matrix": {季节: {(origin, dest): 份额}},
         "annual_matrix": {(origin, dest): 份额},
         "season_counts": {季节: {(origin, dest): 粒子数}},
         "origins": [...], "dests": [...],
         "dominant_dest": {季节: {origin: 份额最大的 dest}},
         "seasonal_contrast": {(origin, dest): 四季份额极差 (max-min)},
         "meta": {...}}
    """
    months = sorted(scenarios)
    # 逐月 W17 矩阵 (粒子数)
    monthly_counts: dict[int, dict[tuple[str, str], int]] = {}
    origins_set: set[str] = set()
    for m in months:
        tm = basin_transport_matrix(scenarios[m], basins)
        if not tm["conserved"]:
            raise ValueError(f"月份 {m} 的 W17 输运矩阵不守恒, 拒绝聚合")
        monthly_counts[m] = tm["matrix"]
        origins_set.update(tm["origins"])

    origins = sorted(origins_set)
    dests = list(basins) + ["outside", "exited"]

    def _aggregate(month_list: list[int]) -> tuple[dict, dict]:
        """累加指定月份的计数 → (counts, fractions)."""
        counts: dict[tuple[str, str], int] = {}
        for m in month_list:
            for key, cnt in monthly_counts[m].items():
                counts[key] = counts.get(key, 0) + cnt
        row_sums: dict[str, int] = {o: 0 for o in origins}
        for (o, _d), cnt in counts.items():
            row_sums[o] = row_sums.get(o, 0) + cnt
        fractions = {
            key: (cnt / row_sums[key[0]] if row_sums.get(key[0], 0) else 0.0)
            for key, cnt in counts.items()
        }
        return counts, fractions

    season_matrix: dict[str, dict] = {}
    season_counts: dict[str, dict] = {}
    dominant_dest: dict[str, dict] = {}
    for season, season_months in SEASON_DEF.items():
        sel = [m for m in months if m in season_months]
        if not sel:
            continue
        counts, fractions = _aggregate(sel)
        season_counts[season] = counts
        season_matrix[season] = fractions
        dom: dict[str, str] = {}
        for o in origins:
            row = {d: fractions.get((o, d), 0.0) for d in dests}
            if any(v > 0 for v in row.values()):
                dom[o] = max(row, key=row.get)
        dominant_dest[season] = dom

    annual_counts, annual_matrix = _aggregate(months)

    # 季节对比: 每个 (origin, dest) 的四季份额极差
    seasonal_contrast: dict[tuple[str, str], float] = {}
    for o in origins:
        for d in dests:
            vals = [season_matrix[s].get((o, d), 0.0) for s in season_matrix]
            if len(vals) >= 2:
                seasonal_contrast[(o, d)] = float(max(vals) - min(vals))

    return {
        "season_matrix": season_matrix,
        "annual_matrix": annual_matrix,
        "season_counts": season_counts,
        "origins": origins,
        "dests": dests,
        "dominant_dest": dominant_dest,
        "seasonal_contrast": seasonal_contrast,
        "meta": {
            "months": months,
            "basins": {k: list(v) for k, v in basins.items()},
            "honest_boundary": (
                "geometric bbox basins (not dynamic, see N3 for dynamic "
                "fate-map basins); seasonal wind is a first-harmonic "
                "parameterization; per-month scenarios anchored at mid-month"
            ),
        },
    }


def multiyear_basin_transport_climatology(
    my: dict,
    basins: dict[str, tuple[float, float, float, float]],
    quantiles: tuple[float, float] = (0.05, 0.95),
) -> dict:
    """跨盆地输运年际气候态: G2 输运份额 × J1 年际 (M1).

    对 J1 输出逐年调用 `seasonal_basin_transport` 得
    annual_matrix[year][(origin, dest)] (份额, 行和归一), 再逐
    (origin, dest) 对跨多年统计:

    - `mean_matrix[key]`: 多年平均输运份额
    - `q_low/q_high[key]`: 年际分位区间
    - `peak_year[key]`: 该对份额最高的年份 (平手取最早年; 全零 None)
    - `cv[key]`: 年际变异系数 (mean>0 处 std/mean, 否则 0)
    - `dominant_dest_stability[origin]`: 各年主导去向 (份额最大 dest) 的
      众数与一致率 (主导年数/年数; 1.0 = 去向稳定, <1 = 年际翻转)

    Args:
        my: multiyear_seasonal_fate 输出
        basins: {盆地名: (lon_min, lon_max, lat_min, lat_max)}
        quantiles: (q_low, q_high), 各 ∈ [0, 1]

    Returns:
        {"n_years", "mean_matrix", "q_low", "q_high", "peak_year", "cv",
         "annual_matrix_by_year": {(o,d): {year: 份额}},
         "dominant_dest_stability": {origin: {"mode", "consistency",
                                              "by_year"}},
         "origins", "dests", "meta"}

    诚实边界: 盆地为几何 bbox (同 G2, 非动力学盆地); 年际分位采样伪随机
    调制参数化; 多年均值是份额的算术平均 (非跨年重归一), 故 mean_matrix
    行和可能 ≠ 1 (各年行和均为 1, 平均后仍 ∈ [0,1] 但不保证归一).
    """
    q_lo, q_hi = quantiles
    if not (0.0 <= q_lo <= 1.0 and 0.0 <= q_hi <= 1.0):
        raise ValueError(f"quantiles 须 ∈ [0, 1], 得到 {quantiles}")

    scenarios = my["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("my['scenarios'] 为空")

    per_year: dict[int, dict] = {}
    for y in years:
        # seasonal_basin_transport 内部校验逐月 W17 矩阵守恒, 不守恒抛错
        per_year[y] = seasonal_basin_transport(scenarios[y], basins)

    origins = per_year[years[0]]["origins"]
    dests = per_year[years[0]]["dests"]

    # 收集所有出现过的 (origin, dest) 对 (缺失年按 0.0 补齐)
    all_keys: set[tuple[str, str]] = set()
    for y in years:
        all_keys.update(per_year[y]["annual_matrix"].keys())

    annual_by_key: dict[tuple[str, str], dict[int, float]] = {}
    for key in sorted(all_keys):
        annual_by_key[key] = {
            y: float(per_year[y]["annual_matrix"].get(key, 0.0)) for y in years
        }

    mean_matrix: dict[tuple[str, str], float] = {}
    q_low: dict[tuple[str, str], float] = {}
    q_high: dict[tuple[str, str], float] = {}
    peak_year: dict[tuple[str, str], int | None] = {}
    cv: dict[tuple[str, str], float] = {}
    for key in sorted(all_keys):
        vals = np.array([annual_by_key[key][y] for y in years], dtype=np.float64)
        mean = float(vals.mean())
        mean_matrix[key] = mean
        q_low[key] = float(np.quantile(vals, q_lo))
        q_high[key] = float(np.quantile(vals, q_hi))
        cv[key] = float(vals.std() / mean) if mean > 0 else 0.0
        peak_year[key] = years[int(np.argmax(vals))] if vals.max() > 0 else None

    # 主导去向稳定性: 每年每 origin 的主导 dest (份额最大; 全零年记 None)
    stability: dict[str, dict] = {}
    for o in origins:
        by_year: dict[int, str | None] = {}
        for y in years:
            row = {d: per_year[y]["annual_matrix"].get((o, d), 0.0) for d in dests}
            by_year[y] = (
                max(row, key=row.get) if any(v > 0 for v in row.values()) else None
            )
        modes = [d for d in by_year.values() if d is not None]
        if modes:
            # 众数 (平手取字典序最小, 保证确定性)
            counts = {d: modes.count(d) for d in set(modes)}
            mode = min(counts, key=lambda d: (-counts[d], d))
            consistency = counts[mode] / len(years)
        else:
            mode, consistency = None, 0.0
        stability[o] = {
            "mode": mode,
            "consistency": float(consistency),
            "by_year": by_year,
        }

    return {
        "n_years": len(years),
        "mean_matrix": mean_matrix,
        "q_low": q_low,
        "q_high": q_high,
        "peak_year": peak_year,
        "cv": cv,
        "annual_matrix_by_year": annual_by_key,
        "dominant_dest_stability": stability,
        "origins": origins,
        "dests": dests,
        "meta": {
            "years": years,
            "basins": {k: list(v) for k, v in basins.items()},
            "quantiles": [float(q_lo), float(q_hi)],
            "honest_boundary": (
                "geometric bbox basins (not dynamic); interannual quantiles "
                "sample the pseudo-random modulation parameterization; "
                "mean_matrix is the arithmetic mean of per-year fractions "
                "(rows not re-normalized across years)"
            ),
        },
    }


def trend_basin_transport_slope(
    tr: dict,
    basins: dict[str, tuple[float, float, float, float]],
) -> dict:
    """跨盆地输运份额趋势斜率: P1 趋势情景 × M1 跨盆地输运 (V1).

    对 P1 输出逐年调用 `seasonal_basin_transport` 得
    annual_matrix[year][(origin, dest)] (份额, 行和归一), 再逐
    (origin, dest) 对对年份做最小二乘回归 → `slope[(o,d)]` (份额/年):
    > 0 = 该路径份额随年代增强 (趋势情景下输运格局漂移的方向). 回答
    "趋势情景下哪条跨盆地输运路径增强最快, 主导去向是否翻转".

    Args:
        tr: trend_multiyear_fate (或任意 multiyear_seasonal_fate) 输出
        basins: {盆地名: (lon_min, lon_max, lat_min, lat_max)}

    Returns:
        {"slope": {(o,d): 最小二乘斜率 (全零对记 0)},
         "annual_fraction_by_year": {(o,d): {year: 份额}},
         "strengthening_pairs": 正斜率对 (降序; |slope|<=1e-12 视为平),
         "weakening_pairs": 负斜率对 (升序, 最负在前; 同上容差),
         "worst_pair": 最大正斜率对 (无正则 None),
         "dominant_dest_shift": {origin: {"first_year_dest",
             "last_year_dest", "shifted"}},
         "conserved": 恒 True (逐年守恒由 seasonal_basin_transport
             抛错强制), "meta"}

    诚实边界: 盆地为几何 bbox (同 G2/M1); 份额斜率是描述性最小二乘
    (n_years 通常 <10, 自由度低, 不做显著性推断); trend 为人为线性参数化;
    份额行和逐年归一, 斜率单位 = 份额/年; dominant_dest_shift 只比较
    首尾年主导去向 (不追踪中间年路径); 全零年主导去向记 None.
    """
    scenarios = tr["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("tr['scenarios'] 为空")

    per_year: dict[int, dict] = {}
    for y in years:
        # seasonal_basin_transport 内部校验逐月 W17 矩阵守恒, 不守恒抛错;
        # 故能走到这里即逐年守恒成立
        per_year[y] = seasonal_basin_transport(scenarios[y], basins)

    # 收集所有出现过的 (origin, dest) 对 (缺失年按 0.0 补齐)
    all_keys: set[tuple[str, str]] = set()
    for y in years:
        all_keys.update(per_year[y]["annual_matrix"].keys())

    annual_by_key: dict[tuple[str, str], dict[int, float]] = {
        key: {y: float(per_year[y]["annual_matrix"].get(key, 0.0)) for y in years}
        for key in sorted(all_keys)
    }

    slope: dict[tuple[str, str], float] = {}
    for key in sorted(all_keys):
        vals = np.array([annual_by_key[key][y] for y in years], dtype=np.float64)
        if len(years) >= 2 and vals.max() > 0:
            slope[key] = _centered_year_slope(years, vals)
        else:
            slope[key] = 0.0

    # |slope| <= 1e-12 视为平 (polyfit 对常数序列有 ~1e-17 浮点噪声)
    _FLAT_TOL = 1e-12
    strengthening = sorted(
        (k for k, s in slope.items() if s > _FLAT_TOL), key=lambda k: -slope[k]
    )
    weakening = sorted(
        (k for k, s in slope.items() if s < -_FLAT_TOL), key=lambda k: slope[k]
    )
    worst_pair = strengthening[0] if strengthening else None

    # 主导去向翻转: 各 origin 首尾年份额最大的 dest (全零年记 None)
    origins = per_year[years[0]]["origins"]
    dests = per_year[years[0]]["dests"]
    dominant_dest_shift: dict[str, dict] = {}
    for o in origins:
        ends: dict[str, str | None] = {}
        for tag, y in (("first", years[0]), ("last", years[-1])):
            row = {d: per_year[y]["annual_matrix"].get((o, d), 0.0) for d in dests}
            ends[tag] = (
                max(row, key=row.get) if any(v > 0 for v in row.values()) else None
            )
        dominant_dest_shift[o] = {
            "first_year_dest": ends["first"],
            "last_year_dest": ends["last"],
            "shifted": ends["first"] != ends["last"],
        }

    return {
        "slope": slope,
        "annual_fraction_by_year": annual_by_key,
        "strengthening_pairs": strengthening,
        "weakening_pairs": weakening,
        "worst_pair": worst_pair,
        "dominant_dest_shift": dominant_dest_shift,
        "conserved": True,
        "meta": {
            "years": years,
            "basins": {k: list(v) for k, v in basins.items()},
            "trend": tr.get("meta", {}).get("trend"),
            "honest_boundary": (
                "geometric bbox basins (not dynamic); per-pair slope is "
                "descriptive least squares on annual fractions (low df, "
                "no significance testing); trend is a prescribed linear "
                "parameterization; slope unit is fraction/year; "
                "dominant_dest_shift compares first vs last year only"
            ),
        },
    }


def transport_path_entropy(
    bt: dict,
    base: float = 2.0,
) -> dict:
    """输运路径 Shannon 熵·可预测性 (Y1: G2/M1 份额矩阵信息论度量).

    对 `seasonal_basin_transport` 输出的 annual_matrix, 逐 origin 计算
    Shannon 熵 H = −Σ p·log_b(p) (p = 该 origin 到各 dest 的份额,
    0·log0 按极限取 0). 熵低 = 去向集中可预测 (好布防), 熵高 = 去向
    弥散 (难清理). 归一化 H/log_b(k), k = 该 origin 有正份额的 dest 数
    (k≤1 时归一化记 0), 避免空 dest 稀释.

    Args:
        bt: seasonal_basin_transport 输出 (需 annual_matrix/origins)
        base: 对数底 (默认 2 → 单位 bit; base=e → nat)

    Returns:
        {"entropy_by_origin": {origin: H},
         "normalized_by_origin": {origin: H/log_b(k)},
         "n_active_dests_by_origin": {origin: k},
         "most_predictable_origin": 熵最低的 origin,
         "least_predictable_origin": 熵最高的 origin,
         "meta"}

    诚实边界: 熵度量的是份额矩阵的分散度 (几何盆地划分下), 不是动力学
    混沌或真实海洋不确定性; 归一化用活跃 dest 数 (非全部 dest 数);
    0·log0 按极限取 0; 份额为粒子数比例非质量.
    """
    if base <= 0 or base == 1:
        raise ValueError(f"base 须 > 0 且 ≠ 1, 得到 {base}")
    matrix = bt.get("annual_matrix", {})
    origins = bt.get("origins", [])
    if not matrix or not origins:
        raise ValueError("bt['annual_matrix']/origins 为空")

    entropy_by_origin: dict[str, float] = {}
    normalized_by_origin: dict[str, float] = {}
    n_active: dict[str, int] = {}
    for o in origins:
        ps = np.array(
            [v for (oo, _d), v in matrix.items() if oo == o and v > 0], dtype=np.float64
        )
        k = int(ps.size)
        n_active[o] = k
        if k == 0:
            entropy_by_origin[o] = 0.0
            normalized_by_origin[o] = 0.0
            continue
        h = float(-(ps * np.log(ps) / np.log(base)).sum())
        entropy_by_origin[o] = h
        normalized_by_origin[o] = h / float(np.log(k) / np.log(base)) if k > 1 else 0.0

    most = min(entropy_by_origin, key=entropy_by_origin.get)
    least = max(entropy_by_origin, key=entropy_by_origin.get)
    return {
        "entropy_by_origin": entropy_by_origin,
        "normalized_by_origin": normalized_by_origin,
        "n_active_dests_by_origin": n_active,
        "most_predictable_origin": most,
        "least_predictable_origin": least,
        "meta": {
            "base": float(base),
            "origins": list(origins),
            "honest_boundary": (
                "Shannon entropy of the transport-fraction matrix under "
                "geometric bbox basins — a dispersion measure, not dynamic "
                "chaos or real-ocean uncertainty; normalized by log_b of "
                "the active-destination count (empty dests excluded); "
                "0*log0 taken as the 0 limit; fractions are particle-"
                "number ratios, not mass"
            ),
        },
    }


def interannual_entropy_trend(
    tr: dict,
    basins: dict[str, tuple[float, float, float, float]],
    base: float = 2.0,
) -> dict:
    """年际熵变率·可预测性漂移: Y1 输运路径熵 × J1/P1 多年情景 (Z1).

    对 multiyear_seasonal_fate / trend_multiyear_fate 输出逐年调用
    `seasonal_basin_transport` + `transport_path_entropy`, 得
    entropy_by_year[year][origin] (bit); 逐 origin 对年份做最小二乘
    回归 → `entropy_slope[origin]` (bit/年): > 0 = 该源去向逐年更弥散
    (可预测性下降), < 0 = 逐年更集中. 回答"趋势情景下可预测性是否
    逐年漂移".

    Args:
        tr: trend_multiyear_fate (或任意 multiyear_seasonal_fate) 输出
        basins: {盆地名: (lon_min, lon_max, lat_min, lat_max)}
        base: 对数底 (默认 2 → bit)

    Returns:
        {"entropy_by_year": {year: {origin: H}},
         "entropy_slope": {origin: 最小二乘斜率 (全零序列记 0)},
         "most_dispersing_origin": 斜率最大正的 origin (无正则 None),
         "conserved": 恒 True (逐年守恒由 seasonal_basin_transport
             抛错强制), "meta"}

    诚实边界: 熵斜率是描述性最小二乘 (n_years 通常 <10, 自由度低, 不做
    显著性推断); 盆地为几何 bbox; trend 为人为线性参数化; 熵单位由
    base 决定 (默认 bit).
    """
    scenarios = tr["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("tr['scenarios'] 为空")

    entropy_by_year: dict[int, dict] = {}
    for y in years:
        # seasonal_basin_transport 内部校验逐月 W17 矩阵守恒, 不守恒抛错
        bt = seasonal_basin_transport(scenarios[y], basins)
        entropy_by_year[y] = transport_path_entropy(bt, base=base)["entropy_by_origin"]

    origins = sorted(entropy_by_year[years[0]])
    entropy_slope: dict[str, float] = {}
    for o in origins:
        vals = np.array(
            [entropy_by_year[y].get(o, 0.0) for y in years], dtype=np.float64
        )
        if len(years) >= 2 and vals.max() > 0:
            entropy_slope[o] = _centered_year_slope(years, vals)
        else:
            entropy_slope[o] = 0.0

    positive = {o: s for o, s in entropy_slope.items() if s > 1e-12}
    most_dispersing = max(positive, key=positive.get) if positive else None

    return {
        "entropy_by_year": entropy_by_year,
        "entropy_slope": entropy_slope,
        "most_dispersing_origin": most_dispersing,
        "conserved": True,
        "meta": {
            "years": years,
            "basins": {k: list(v) for k, v in basins.items()},
            "base": float(base),
            "trend": tr.get("meta", {}).get("trend"),
            "honest_boundary": (
                "entropy slope is descriptive least squares on annual "
                "Shannon entropy (low df, no significance testing); "
                "geometric bbox basins; trend is a prescribed linear "
                "parameterization; entropy unit set by base (default bit)"
            ),
        },
    }


def seasonal_dynamic_transport(
    scenarios: dict[int, FateStatistics],
    fate_map: FateMap,
) -> dict:
    """季节动力学输运 (H2: G1 情景 × N3 归趋图 × G2 聚合结构).

    G2 `seasonal_basin_transport` 用**几何 bbox** 给粒子终点分 dest. 本函数
    把 dest 分类升级为**动力学**: 对每个逐月情景的粒子, 用其**终点位置**
    在 H1 归趋图上做最近邻查询 (`basin_labels_at`), 取该处的拉格朗日归趋
    标签作为 dest — dest 由流场 + 海岸 + 搁浅物理决定, 不是人为 bbox.

    dest 分类 (与 N3 三态对齐):
        粒子在情景中已出界 → "exited" (归趋图无法分类域外点)
        否则 → 归趋图在终点处的标签: "beached" / "floating" / "exited";
        落在陆地/无效单元 (-1) → "unassigned"

    与 G1 终态搁浅份额的区别: 情景中仍漂浮的粒子, 这里按归趋图给出的
    **最终归趋**分类 (它最终会搁浅/继续漂浮/出界), 而非仅"仍在漂浮" —
    因此比单纯终态搁浅份额多一层"最终去向"信息.

    守恒: 每个粒子恰好归一个 dest, 各 dest 份额之和 == 1 (含 unassigned).

    Args:
        scenarios: monthly_release_fate_scenarios 输出 {month: FateStatistics}
        fate_map: build_fate_map / seasonal_fate_maps 某月的归趋图

    Returns:
        {"season_matrix": {季节: {dest: 份额}},
         "season_counts": {季节: {dest: 粒子数}},
         "dests": [...], "dominant_dest": {季节: dest},
         "seasonal_contrast": {dest: 四季份额极差},
         "meta": {...}}
    """
    name_by_code = {BEACHED: "beached", EXITED: "exited", FLOATING: "floating"}
    dests = ["beached", "floating", "exited", "unassigned"]
    months = sorted(scenarios)

    season_counts: dict[str, dict[str, int]] = {
        s: {d: 0 for d in dests} for s in SEASON_DEF
    }
    for m in months:
        season = next(s for s, ms in SEASON_DEF.items() if m in ms)
        res = scenarios[m].result
        n = res.meta["n_particles"]
        final_lon = res.lon[:, -1]
        final_lat = res.lat[:, -1]
        exited = res.exit_code != 0

        labels = np.full(n, "unassigned", dtype=object)
        # 出界粒子直接 exited
        labels[exited] = "exited"
        alive = ~exited
        if np.any(alive):
            code = basin_labels_at(fate_map, final_lon[alive], final_lat[alive])
            for i, idx in enumerate(np.where(alive)[0]):
                c = int(code[i])
                labels[idx] = name_by_code.get(c, "unassigned")

        for d in labels:
            season_counts[season][str(d)] += 1

    season_matrix: dict[str, dict[str, float]] = {}
    dominant_dest: dict[str, str] = {}
    for season in SEASON_DEF:
        counts = season_counts[season]
        total = sum(counts.values())
        if not total:
            # 该季无情景月份 (与 G2 seasonal_basin_transport 一致: 跳过)
            del season_counts[season]
            continue
        season_matrix[season] = {
            d: (counts[d] / total if total else 0.0) for d in dests
        }
        dominant_dest[season] = max(dests, key=lambda d: counts[d])

    seasonal_contrast = {
        d: float(
            max(season_matrix[s][d] for s in season_matrix)
            - min(season_matrix[s][d] for s in season_matrix)
        )
        for d in dests
    }

    return {
        "season_matrix": season_matrix,
        "season_counts": season_counts,
        "dests": dests,
        "dominant_dest": dominant_dest,
        "seasonal_contrast": seasonal_contrast,
        "meta": {
            "months": months,
            "honest_boundary": (
                "dest from nearest-neighbor fate-map label at particle end "
                "position; fate-map labels are three-state (no spatial "
                "sub-basin clustering, see N3); first-harmonic seasonal wind; "
                "constant p_beach/p_resuspend"
            ),
        },
    }


def seasonal_subbasin_comparison(
    maps: dict[int, FateMap],
    n_clusters: int,
    seed: int = 0,
) -> dict:
    """亚盆地季节对比 (I2: I1 × H1 融合) — 汇聚区位置/份额的季节漂移.

    对 H1 的逐月季节归趋图各做 I1 亚盆地聚类, 回答"冬天塑料汇到哪个带,
    夏天汇到哪个带, 汇聚区随季节移动了多远".

    跨月簇对应: k-means 标签在不同月份间是任意的, 用**最近邻贪心配対**
    把 month_b 的簇中心匹配到 month_a 的簇中心 (确定性), 再计算配对质心
    位移. 另报告逐月 FLOATING 终点均值 (lon/lat) 作为整体漂移的稳健指标.

    Args:
        maps: seasonal_fate_maps 输出 {month: FateMap}
        n_clusters: 每月聚类的亚盆地数 (透传 cluster_floating_subbasins)
        seed: 聚类种子 (各月同 seed, 可复现)

    Returns:
        {"per_month": {month: cluster_floating_subbasins 输出},
         "mean_endpoint_lon": {month: FLOATING 终点均值经度},
         "mean_endpoint_lat": {month: FLOATING 终点均值纬度},
         "centroid_shift_km": {(month_a, month_b): 配对质心平均位移 km},
         "meta": {...}}
    """
    months = sorted(maps)
    per_month = {
        m: cluster_floating_subbasins(maps[m], n_clusters=n_clusters, seed=seed)
        for m in months
    }

    mean_lon: dict[int, float] = {}
    mean_lat: dict[int, float] = {}
    for m in months:
        fm = maps[m]
        fl = fm.basin_id == FLOATING
        if fl.any():
            mean_lon[m] = float(np.nanmean(fm.end_lon[fl]))
            mean_lat[m] = float(np.nanmean(fm.end_lat[fl]))
        else:
            mean_lon[m] = float("nan")
            mean_lat[m] = float("nan")

    def _km(lon, lat):
        """度 → 局部切平面 km (参考纬度取所有月份终点纬度均值)."""
        lats = [mean_lat[m] for m in months if not np.isnan(mean_lat[m])]
        lat0 = float(np.mean(lats)) if lats else 0.0
        return (lon * 111.320 * float(np.cos(np.deg2rad(lat0))), lat * 111.132)

    shift: dict[tuple[int, int], float] = {}
    for i, ma in enumerate(months):
        for mb in months[i + 1 :]:
            ca = per_month[ma]
            cb = per_month[mb]
            if ca["n_floating"] == 0 or cb["n_floating"] == 0:
                shift[(ma, mb)] = float("nan")
                continue
            # 最近邻贪心配対 (确定性): 逐 a 簇找最近的未用 b 簇
            ax, ay = _km(ca["centroids_lon"], ca["centroids_lat"])
            bx, by = _km(cb["centroids_lon"], cb["centroids_lat"])
            used = set()
            dists = []
            for j in range(len(ax)):
                best, best_d = -1, np.inf
                for l in range(len(bx)):
                    if l in used:
                        continue
                    d = float(np.hypot(ax[j] - bx[l], ay[j] - by[l]))
                    if d < best_d:
                        best, best_d = l, d
                if best >= 0:
                    used.add(best)
                    dists.append(best_d)
            shift[(ma, mb)] = float(np.mean(dists)) if dists else float("nan")

    return {
        "per_month": per_month,
        "mean_endpoint_lon": mean_lon,
        "mean_endpoint_lat": mean_lat,
        "centroid_shift_km": shift,
        "meta": {
            "months": months,
            "n_clusters": n_clusters,
            "seed": seed,
            "honest_boundary": (
                "k-means geometric clustering (not dynamic boundaries); "
                "cross-month cluster matching is greedy nearest-neighbor; "
                "one tracer per cell; first-harmonic seasonal wind"
            ),
        },
    }
