"""
㉑ seasonal_fate — 季节化长期归趋预报 (G1: W16 × W17 耦合)
============================================================

Wave E 分别交付了**季节风** (W16 `seasonal.seasonal_wind_u_v`) 与**长期
搁浅归趋** (W17 `fate_stats.run_long_term_fate`), 但二者从未耦合: W17 的
长期积分只用稳态风, 跨月-年尺度的归趋**从不经历季风反转**; W16 的季节
产品只到 30 天概率场, **没有搁浅/归趋**. 这是一个系统性缺口 — 真实海洋
塑料的跨月归宿强烈依赖释放季节 (冬季风把塑料推向一侧岸, 夏季风推向
另一侧).

本模块把时变季风风函数喂进长期归趋引擎, 产出**季节化长期归趋**产品:

1. `run_seasonal_long_term_fate` — 用 `seasonal_wind_u_v(lat, lon, t)` 作为
   wind_uv_fn 驱动 `run_long_term_fate`. 积分过程中风随 t 演化, 粒子经历
   完整的季节反转.
2. `monthly_release_fate_scenarios` — 对 12 个月 (或子集) 各做一次"月中
   释放"长期归趋情景 (与 W16 `monthly_release_scenarios` 同约定, 锚定 15 日).
3. `aggregate_seasonal_fate` — 把逐月搁浅份额聚合成四季/年度搁浅份额 +
   季节性搁浅指数 (月间变异系数) + 峰值月.
4. `seasonal_beaching_map` — 逐季搁浅热点图 (把终态搁浅粒子位置网格化),
   回答"哪个季节哪段岸冲上的塑料最多".

验证 (见 tests/test_pipeline.py::TestSeasonalFate)
--------------------------------------------------
- **退化性质**: 季风幅度 = 0 时 `seasonal_wind_u_v` 严格退化为
  `climate_wind_u_v`, 故季节化长期归趋与稳态风长期归趋**逐位一致**
  (同 seed 同粒子). 这保证耦合不引入任何额外数值行为.
- **解析方向性**: 构造"东海岸 + 纯风驱 (洋流=0)"场, 夏季风向东 (向岸) →
  搁浅多; 冬季风向西 (离岸) → 搁浅少. 断言 summer > winter.
- **质量账本**: 季节化长期积分每步 W10 恒等式 violation == 0.
- **聚合守恒**: 逐月搁浅份额与情景一致; 搁浅热点图内计数 == 终态搁浅数.

诚实边界
--------
- 季节风是 W16 的**一阶谐波参数化** (叠加在解析气候风上), 不是真实再分析
  风场; 本模块度量的是"季风参数对长期归宿的影响", **不是**真实海洋季节
  归趋预报. 真实月尺度风场接入是数据工作 (接口已预留: 任意
  fn(lat, lon, t) -> (u, v) 可替换).
- 海流视为**稳态背景** (内核按时间 clamp), 不含海流季节变化.
- 搁浅/再悬浮沿用 W10 **常数假设** (不分辨海岸地形/波能/粒径).
- 逐月情景是"月中单点释放"代表该月强迫, 不解析月内天气尺度变率.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import xarray as xr

from .beaching import BEACHED
from .fate_stats import FateStatistics, basin_transport_matrix, run_long_term_fate
from .seasonal import SEASON_DEF, seasonal_wind_u_v


def run_seasonal_long_term_fate(
    field,
    p0,
    start_time: float,
    horizon_days: float,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    **fate_kwargs,
) -> FateStatistics:
    """季节风驱动的长期搁浅归趋模拟.

    把 W16 的时变季风风函数 `seasonal_wind_u_v` 作为 wind_uv_fn 喂进 W17 的
    `run_long_term_fate`. 积分中 t 推进, 风随季节演化, 粒子经历完整季风反转.

    Args:
        field: 流场 (稳态背景)
        p0: 初始粒子 (lon/lat/release_date)
        start_time: 起始时刻 (unix seconds); 决定初始季节相位
        horizon_days: 模拟时长 (天)
        windage: 风漂系数 (>0 时季节风才生效)
        monsoon_kwargs: 透传 seasonal_wind_u_v 的季风参数
            (monsoon_u/monsoon_v/monsoon_center_lat/monsoon_width_lat);
            全为 0 时严格退化为稳态气候风.
        **fate_kwargs: 透传 run_long_term_fate (dt_s/save_every/p_beach/
            p_resuspend/eddy_diffusivity/seed/stokes_uv_fn).

    Returns:
        FateStatistics (搁浅累积曲线 + 守恒账本 + 终态)
    """
    monsoon_kwargs = monsoon_kwargs or {}

    def wind_fn(lat, lon, t):
        return seasonal_wind_u_v(lat, lon, t, **monsoon_kwargs)

    return run_long_term_fate(
        field,
        p0,
        start_time,
        horizon_days,
        windage=windage,
        wind_uv_fn=wind_fn,
        **fate_kwargs,
    )


def _particles_from_sources(sources, start_unix: float, seed: int,
                            spread_deg: float) -> xr.Dataset:
    """从 ReleaseSource 列表生成粒子 (源位置周围小幅散布), 全部在
    start_unix 同时释放. 与 probability_field 的散布约定一致
    (hashlib 而非内置 hash, 保证跨进程可复现)."""
    all_lon: list[np.ndarray] = []
    all_lat: list[np.ndarray] = []
    for src in sources:
        label_hash = int.from_bytes(
            hashlib.sha256(src.label.encode("utf-8")).digest()[:4], "big"
        )
        rng = np.random.default_rng(seed + label_hash % 10000)
        lats = src.lat + rng.uniform(-spread_deg, spread_deg, src.n_particles)
        lons = src.lon + rng.uniform(-spread_deg, spread_deg, src.n_particles)
        all_lon.append(lons.astype(np.float64))
        all_lat.append(lats.astype(np.float64))
    lon = np.concatenate(all_lon)
    lat = np.concatenate(all_lat)
    n = len(lon)
    release_dt = np.full(n, pd.Timestamp(start_unix, unit="s").to_datetime64())
    return xr.Dataset(
        {"lon": ("p_id", lon), "lat": ("p_id", lat),
         "release_date": ("p_id", release_dt)},
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )


def monthly_release_fate_scenarios(
    field,
    sources,
    year: int,
    horizon_days: float,
    months: list[int] | None = None,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
    spread_deg: float = 0.05,
    **fate_kwargs,
) -> dict[int, FateStatistics]:
    """对指定月份各做一次"月中释放"长期归趋情景, 返回 {month: FateStatistics}.

    每个情景把释放锚定到该月 15 日 (代表该月的季节强迫), 用季节风驱动
    长期搁浅积分. 与 W16 `monthly_release_scenarios` 的月份锚定约定一致.

    Args:
        field: 流场 (稳态背景)
        sources: 释放源列表 (ReleaseSource)
        year: 情景参考年 (气候风是年循环, 具体年份仅用于定时刻)
        horizon_days: 每个情景的长期积分时长 (天)
        months: 要模拟的月份 (默认 1-12)
        windage, monsoon_kwargs, seed: 透传 run_seasonal_long_term_fate
        spread_deg: 源周围散布半径 (度)
        **fate_kwargs: 透传 (dt_s/save_every/p_beach/p_resuspend/...)

    Returns:
        {month: FateStatistics}
    """
    if months is None:
        months = list(range(1, 13))
    out: dict[int, FateStatistics] = {}
    for m in months:
        start_unix = float(pd.Timestamp(year=year, month=m, day=15).timestamp())
        p0 = _particles_from_sources(sources, start_unix, seed, spread_deg)
        out[m] = run_seasonal_long_term_fate(
            field, p0, start_unix, horizon_days,
            windage=windage, monsoon_kwargs=monsoon_kwargs,
            seed=seed, **fate_kwargs,
        )
    return out


def aggregate_seasonal_fate(scenarios: dict[int, FateStatistics]) -> dict:
    """把逐月长期归趋情景聚合成季节性搁浅产品.

    Args:
        scenarios: monthly_release_fate_scenarios 的输出 {month: FateStatistics}

    Returns:
        {"monthly_beached": {month: 终态搁浅份额},
         "season_beached": {季节: 该季各月搁浅份额均值},
         "annual_beached": 全年均值,
         "seasonality_index": 月度搁浅的变异系数 (std/mean, 越大越季节集中),
         "peak_month": 搁浅份额最高的月份,
         "meta": {...}}
    """
    monthly = {m: fs.beached_fraction_final for m, fs in scenarios.items()}
    months = sorted(monthly)
    vals = np.array([monthly[m] for m in months], dtype=np.float64)

    season_beached: dict[str, float] = {}
    for season, season_months in SEASON_DEF.items():
        sel = [monthly[m] for m in months if m in season_months]
        if sel:
            season_beached[season] = float(np.mean(sel))

    annual = float(np.mean(vals)) if len(vals) else 0.0
    std = float(np.std(vals)) if len(vals) else 0.0
    seasonality_index = std / annual if annual > 0 else 0.0
    peak_month = int(months[int(np.argmax(vals))]) if len(vals) else None

    return {
        "monthly_beached": monthly,
        "season_beached": season_beached,
        "annual_beached": annual,
        "seasonality_index": seasonality_index,
        "peak_month": peak_month,
        "meta": {"months": months, "n_scenarios": len(months)},
    }


def _grid_edges(g: np.ndarray) -> np.ndarray:
    """由网格中心坐标构造直方图边界 (半格外延)."""
    d = g[1] - g[0]
    return np.concatenate([[g[0] - d / 2], (g[:-1] + g[1:]) / 2, [g[-1] + d / 2]])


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
            key: (cnt / row_sums[o] if row_sums.get(o, 0) else 0.0)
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
            vals = [season_matrix[s].get((o, d), 0.0)
                    for s in season_matrix]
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
