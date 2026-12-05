"""flotsam_pipeline.seasonal_fate_maps — 季节归趋的空间产品 (地图/热点/斜率)

从 seasonal_fate 按领域拆出 (E-40): 只产出空间网格产品, 复用同一套情景与聚合.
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


def seasonal_beaching_map(
    scenarios: dict[int, FateStatistics],
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.25,
) -> dict:
    """逐季搁浅热点图: 把各情景终态搁浅粒子的位置网格化累加.

    Args:
        scenarios: {month: FateStatistics}
        bbox: (lon_min, lon_max, lat_min, lat_max) 热点图域
        grid_res_deg: 网格分辨率 (度)

    Returns:
        {"lon", "lat": 网格坐标,
         "season_map": {季节: (nlat, nlon) 搁浅粒子计数},
         "annual_map": 全年累计计数,
         "meta": {...}}

    诚实边界: bbox 外的搁浅粒子不计入图内 (计数和 < 终态搁浅数);
    调用方应让 bbox 覆盖关心的岸段.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    glon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    glat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    lon_edges = _grid_edges(glon)
    lat_edges = _grid_edges(glat)

    season_map = {s: np.zeros((len(glat), len(glon))) for s in SEASON_DEF}
    months_used: list[int] = []
    for m, fs in scenarios.items():
        season = next(s for s, ms in SEASON_DEF.items() if m in ms)
        res = fs.result
        mask = res.state[:, -1] == BEACHED
        blon = res.lon[:, -1][mask]
        blat = res.lat[:, -1][mask]
        H, _, _ = np.histogram2d(blat, blon, bins=[lat_edges, lon_edges])
        season_map[season] += H
        months_used.append(m)

    annual_map = sum(season_map.values())
    return {
        "lon": glon,
        "lat": glat,
        "season_map": season_map,
        "annual_map": annual_map,
        "meta": {
            "bbox": list(bbox),
            "grid_res_deg": grid_res_deg,
            "months_used": sorted(months_used),
            "honest_boundary": (
                "beached particles outside bbox are not counted; constant "
                "p_beach/p_resuspend; seasonal wind is a first-harmonic "
                "parameterization, not reanalysis"
            ),
        },
    }


def multiyear_beaching_climatology_map(
    my: dict,
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.25,
    quantiles: tuple[float, float] = (0.05, 0.95),
) -> dict:
    """多年搁浅热点气候态图: J1 多年情景 × 空间网格化 (K1).

    对每个 (year, month) 情景把终态搁浅粒子网格化 (与
    `seasonal_beaching_map` 同约定: _grid_edges + histogram2d), 逐年求和
    得 annual_maps[year], 再逐格跨多年统计:

    - `mean_map`: 逐格多年平均搁浅计数 (气候态热点图)
    - `q_low`/`q_high`: 逐格年际分位区间 (不确定性空间化)
    - `peak_year_map`: 逐格计数最高的年份 (平手取最早年; 全零格 None)
    - `cv_map`: 逐格年际变异系数 (mean>0 处 std/mean, 否则 0)

    Args:
        my: multiyear_seasonal_fate 输出
        bbox: (lon_min, lon_max, lat_min, lat_max) 热点图域
        grid_res_deg: 网格分辨率 (度, > 0)
        quantiles: (q_low, q_high), 各 ∈ [0, 1]

    Returns:
        {"lon", "lat", "annual_maps": {year: (nlat, nlon)},
         "mean_map", "q_low", "q_high", "peak_year_map" (object 数组),
         "cv_map", "total_beached_in_bbox", "conserved", "meta"}

    守恒: 逐格 annual_maps[year] 总和 == 该年 bbox 内搁浅粒子数;
    total_beached_in_bbox == 各年之和 == mean_map.sum() × n_years.

    诚实边界: bbox 外搁浅粒子不计入 (同 seasonal_beaching_map); 逐格
    分位采样的是伪随机年际调制参数化, 不是真实海洋年际分布; 网格计数
    是粒子数不是质量 (未加权源强).
    """
    if grid_res_deg <= 0:
        raise ValueError(f"grid_res_deg 须 > 0, 得到 {grid_res_deg}")
    q_lo, q_hi = quantiles
    if not (0.0 <= q_lo <= 1.0 and 0.0 <= q_hi <= 1.0):
        raise ValueError(f"quantiles 须 ∈ [0, 1], 得到 {quantiles}")

    scenarios = my["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("my['scenarios'] 为空")

    lon_min, lon_max, lat_min, lat_max = bbox
    glon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    glat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    lon_edges = _grid_edges(glon)
    lat_edges = _grid_edges(glat)

    annual_maps: dict[int, np.ndarray] = {}
    for y in years:
        acc = np.zeros((len(glat), len(glon)))
        for fs in scenarios[y].values():
            res = fs.result
            mask = res.state[:, -1] == BEACHED
            blon = res.lon[:, -1][mask]
            blat = res.lat[:, -1][mask]
            H, _, _ = np.histogram2d(blat, blon, bins=[lat_edges, lon_edges])
            acc += H
        annual_maps[y] = acc

    stack = np.stack([annual_maps[y] for y in years])  # (ny, nlat, nlon)
    mean_map = stack.mean(axis=0)
    std_map = stack.std(axis=0)  # ddof=0, 与 J1/J2 口径一致
    # CE1: 安全分母 — np.where 先算两侧再选, mean=0 时 std/0 触发
    # invalid-divide 警告 (结果虽被丢弃); 用安全分母保持逐位等价
    safe_mean = np.where(mean_map > 0, mean_map, 1.0)
    cv_map = np.where(mean_map > 0, std_map / safe_mean, 0.0)
    q_low = np.quantile(stack, q_lo, axis=0)
    q_high = np.quantile(stack, q_hi, axis=0)

    peak_year_map = np.full(mean_map.shape, None, dtype=object)
    nonzero = stack.max(axis=0) > 0
    argmax = stack.argmax(axis=0)  # 平手取第一个 (最早年, years 已排序)
    peak_year_map[nonzero] = np.array(years, dtype=object)[argmax[nonzero]]

    total = int(stack.sum())
    per_year = {y: int(annual_maps[y].sum()) for y in years}
    conserved = sum(per_year.values()) == total

    return {
        "lon": glon,
        "lat": glat,
        "annual_maps": annual_maps,
        "mean_map": mean_map,
        "q_low": q_low,
        "q_high": q_high,
        "peak_year_map": peak_year_map,
        "cv_map": cv_map,
        "total_beached_in_bbox": total,
        "per_year_in_bbox": per_year,
        "conserved": bool(conserved),
        "meta": {
            "bbox": list(bbox),
            "grid_res_deg": grid_res_deg,
            "years": years,
            "quantiles": [float(q_lo), float(q_hi)],
            "honest_boundary": (
                "beached particles outside bbox are not counted; cell "
                "quantiles sample the pseudo-random interannual modulation "
                "parameterization, not the real ocean; counts are particle "
                "numbers, not mass-weighted"
            ),
        },
    }


def trend_beaching_slope_map(
    tr: dict,
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.25,
) -> dict:
    """逐格搁浅热点趋势斜率图: P1 趋势情景 × K1 网格化 (R1).

    对 P1 输出的每个 (year, month) 情景把终态搁浅粒子网格化 (与 K1
    同约定), 逐年求和得 annual_maps[year], 再逐格对年份做最小二乘回归
    → `slope_map` (粒/年²): > 0 = 该格搁浅随年代增多 (恶化), < 0 = 减少
    (缓解). 回答"趋势情景下哪段岸恶化最快".

    Args:
        tr: trend_multiyear_fate (或任意 multiyear_seasonal_fate) 输出
        bbox: (lon_min, lon_max, lat_min, lat_max) 热点图域
        grid_res_deg: 网格分辨率 (度, > 0)

    Returns:
        {"lon", "lat", "annual_maps": {year: (nlat, nlon)},
         "slope_map": (nlat, nlon) 逐格最小二乘斜率 (全零格记 0),
         "n_worsening": slope>0 格数, "n_improving": slope<0 格数,
         "worst_cell": {"lon", "lat", "slope"} 最恶化格 (无则 None),
         "conserved", "meta"}

    诚实边界: bbox 外搁浅不计入; 逐格斜率是描述性最小二乘 (n_years 通常
    <10, 自由度低, 不做显著性推断); trend 为人为线性参数化; 计数为粒子数
    非质量.
    """
    if grid_res_deg <= 0:
        raise ValueError(f"grid_res_deg 须 > 0, 得到 {grid_res_deg}")

    scenarios = tr["scenarios"]
    years = sorted(scenarios)
    if not years:
        raise ValueError("tr['scenarios'] 为空")

    lon_min, lon_max, lat_min, lat_max = bbox
    glon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    glat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    lon_edges = _grid_edges(glon)
    lat_edges = _grid_edges(glat)

    annual_maps: dict[int, np.ndarray] = {}
    for y in years:
        acc = np.zeros((len(glat), len(glon)))
        for fs in scenarios[y].values():
            res = fs.result
            mask = res.state[:, -1] == BEACHED
            blon = res.lon[:, -1][mask]
            blat = res.lat[:, -1][mask]
            H, _, _ = np.histogram2d(blat, blon, bins=[lat_edges, lon_edges])
            acc += H
        annual_maps[y] = acc

    stack = np.stack([annual_maps[y] for y in years])  # (ny, nlat, nlon)
    slope_map = np.zeros(stack.shape[1:])
    active = stack.max(axis=0) > 0  # 全零格无斜率可言, 记 0
    if len(years) >= 2 and active.any():
        # AJ 修复: 用中心化 x 的一阶最小二乘闭式解替代 np.polyfit.
        # polyfit 直接用原始年份 (2000+) 时 Vandermonde 病态, 整数计数
        # 的精确零斜率会染上 ~1e-15 的浮点噪声 (依赖升级扰动最后一位
        # 即可让噪声翻正 → 凭空出现"恶化格"). 中心化后整数计数的斜率
        # 精确量化于 1/Σ(y-ȳ)², 噪声在源头消除. 数学上与 polyfit 等价.
        for i, j in zip(*np.where(active)):
            slope_map[i, j] = _centered_year_slope(years, stack[:, i, j])

    n_worsening = int((slope_map > 0).sum())
    n_improving = int((slope_map < 0).sum())
    if n_worsening > 0:
        wi, wj = np.unravel_index(int(np.argmax(slope_map)), slope_map.shape)
        worst_cell = {
            "lon": float(glon[wj]),
            "lat": float(glat[wi]),
            "slope": float(slope_map[wi, wj]),
        }
    else:
        worst_cell = None

    total = int(stack.sum())
    per_year = {y: int(annual_maps[y].sum()) for y in years}
    conserved = sum(per_year.values()) == total

    return {
        "lon": glon,
        "lat": glat,
        "annual_maps": annual_maps,
        "slope_map": slope_map,
        "n_worsening": n_worsening,
        "n_improving": n_improving,
        "worst_cell": worst_cell,
        "conserved": bool(conserved),
        "meta": {
            "bbox": list(bbox),
            "grid_res_deg": grid_res_deg,
            "years": years,
            "trend": tr.get("meta", {}).get("trend"),
            "honest_boundary": (
                "beached particles outside bbox are not counted; per-cell "
                "slope is descriptive least squares (low df, no significance "
                "testing); trend is a prescribed linear parameterization; "
                "counts are particle numbers, not mass-weighted"
            ),
        },
    }


def seasonal_fate_maps(
    field,
    bbox: tuple[float, float, float, float],
    year: int,
    months: list[int] | None = None,
    horizon_days: float = 30.0,
    grid_res_deg: float = 0.25,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    **fate_map_kwargs,
) -> dict[int, FateMap]:
    """季节化动力学归趋图 (H1: G1 季节风 × N3 拉格朗日归趋图融合).

    对指定月份各做一次"月中锚定"的逐格示踪归趋图 (N3 build_fate_map),
    用季节风 (G1 seasonal_wind_u_v) 驱动. 回答"这片海域的水/塑料最终去哪"
    的**季节版本** — 归趋图盆地边界由流场 + 海岸 + 搁浅物理 + 季节风
    共同决定.

    Args:
        field: 流场 (稳态背景)
        bbox: 归趋图域 (lon_min, lon_max, lat_min, lat_max)
        year: 情景参考年 (气候风年循环, 仅用于定时刻)
        months: 要模拟的月份 (默认 1-12)
        horizon_days, grid_res_deg: 透传 build_fate_map
        windage: 风漂系数 (>0 时季节风才生效)
        monsoon_kwargs: 透传 seasonal_wind_u_v 的季风参数
        seed: 随机种子
        **fate_map_kwargs: 透传 build_fate_map (dt_s/p_beach/p_resuspend/
            stokes_uv_fn)

    Returns:
        {month: FateMap}
    """
    if months is None:
        months = list(range(1, 13))
    monsoon_kwargs = monsoon_kwargs or {}

    def wind_fn(lat, lon, t):
        return seasonal_wind_u_v(lat, lon, t, **monsoon_kwargs)

    out: dict[int, FateMap] = {}
    for m in months:
        start_unix = float(pd.Timestamp(year=year, month=m, day=15).timestamp())
        out[m] = build_fate_map(
            field,
            bbox,
            grid_res_deg=grid_res_deg,
            horizon_days=horizon_days,
            windage=windage,
            wind_uv_fn=wind_fn,
            seed=seed,
            start_unix=start_unix,
            **fate_map_kwargs,
        )
    return out


def seasonal_fate_map_diff(
    maps: dict[int, FateMap],
    month_a: int,
    month_b: int,
) -> dict:
    """两个月份归趋图的差异诊断 (H1).

    逐格比较两个月的盆地标签, 统计翻转 (归趋随季节改变的单元). 回答
    "哪些海域的归趋随季节改变, 改变了多少".

    Args:
        maps: seasonal_fate_maps 输出 {month: FateMap}
        month_a, month_b: 要比较的两个月份 (须都在 maps 中)

    Returns:
        {"flipped": (nlat, nlon) bool 翻转掩码 (仅海洋单元参与),
         "n_flipped": 翻转单元数, "n_ocean": 参与比较的海洋单元数,
         "flip_fraction": 翻转份额 (n_flipped / n_ocean),
         "transitions": {(标签a, 标签b): 计数} 翻转方向统计,
         "meta": {...}}
    """
    if month_a not in maps or month_b not in maps:
        raise ValueError(f"月份 {month_a}/{month_b} 不在 maps 中")
    fa, fb = maps[month_a], maps[month_b]
    if fa.basin_id.shape != fb.basin_id.shape:
        raise ValueError("两个归趋图形状不一致, 无法逐格比较")

    # 参与比较的单元: 两图都是海洋 (basin_id >= 0)
    ocean = (fa.basin_id >= 0) & (fb.basin_id >= 0)
    n_ocean = int(ocean.sum())
    flipped = ocean & (fa.basin_id != fb.basin_id)
    n_flipped = int(flipped.sum())

    transitions: dict[tuple[int, int], int] = {}
    for va, vb in zip(fa.basin_id[flipped], fb.basin_id[flipped]):
        key = (int(va), int(vb))
        transitions[key] = transitions.get(key, 0) + 1

    return {
        "flipped": flipped,
        "n_flipped": n_flipped,
        "n_ocean": n_ocean,
        "flip_fraction": n_flipped / n_ocean if n_ocean else 0.0,
        "transitions": transitions,
        "meta": {
            "month_a": month_a,
            "month_b": month_b,
            "honest_boundary": (
                "one tracer per cell, no diffusion/ensemble; constant "
                "p_beach/p_resuspend; first-harmonic seasonal wind"
            ),
        },
    }


def _grid_edges(g: np.ndarray) -> np.ndarray:
    """由网格中心坐标构造直方图边界 (半格外延)."""
    d = g[1] - g[0]
    return np.concatenate([[g[0] - d / 2], (g[:-1] + g[1:]) / 2, [g[-1] + d / 2]])
