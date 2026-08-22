"""
⑯ seasonal — 季节/季风预报模式 (W16)
======================================

气候态强迫的**月尺度释放情景** → **季节性漂移概率图** (清漂规划产品).

思路
----
运营级清漂不是"今天漂到哪", 而是"哪个季节在哪片海域布防最有效".
本模块把稳态气候风 (wind_climate) 叠加一个**一阶谐波季风扰动**, 对一年
12 个月分别做粒子释放情景, 再把 12 张月度概率场聚合成:

- 四季 (冬/春/夏/秋) 漂移概率图 — 按季布防
- 年度平均概率图 — 全年常态
- 季节性指数 (各月概率的变异系数) — 哪些海域"季节性集中"最明显
- 峰值月份 (每格概率最大的月份) — 每片海域"什么时候最该去"

季风参数化 (一阶谐波近似)
--------------------------
在稳态气候风 (u0, v0) 上叠加一个随季节反转的季风项:

    s(t) = cos(2π·(doy − 20)/365.25)      # +1 = 北半球冬季, −1 = 夏季
    m(lat) = exp(−((lat − lat0)/w)²)       # 季风带钟形权重 (默认 25°N 中心)
    u = u0 − A_u · m · s                    # 冬季 u<0 (向西流动), 夏季 u>0
    v = v0 − A_v · m · s                    # 冬季 v<0 (向南流动), 夏季 v>0

这复现了东亚季风的冬夏反转: 冬季东北季风 (流向西南, u<0, v<0),
夏季西南季风 (流向东北, u>0, v>0). 相位取 1 月 20 日最冷/7 月最暖
(含季节滞后), 零交叉在 4 月下旬与 10 月下旬.

诚实边界
--------
- 季节风是**一阶谐波近似**, 叠加在解析气候风上, **不是真实再分析**;
  真实月尺度风场 (ERA5 月平均 / CFSR) 接入是数据工作, 本模块给出可互换的
  风函数接口 (fn(lat, lon, t) -> (u, v)).
- 季风项只作用于**北半球副热带季风带** (钟形权重在 25°N, 南半球自然趋零);
  南半球季风 (澳北/南美) 需要另设中心, 未建模.
- **海流视为稳态背景** (内核按时间 clamp), 不含海流的季节变化; 真实季节
  环流 (如黑潮季节摆动) 是未来工作.
- 验证用**同模型独立种子生成的合成浮标终点**做自洽性检验 (空间相关);
  与**真实历史浮标季节统计**的对比是数据任务, 本模块预留接口不伪造数据.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .probability_field import build_probability_field
from .wind import climate_wind_u_v

# 气象季节定义 (北半球). 12 月跨属次年冬季, 聚合时按月份数字归组.
SEASON_DEF: dict[str, list[int]] = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
}


def seasonal_factor(t_unix) -> np.ndarray:
    """季节谐波 ∈[−1, +1]: +1 ≈ 北半球冬季 (1 月中), −1 ≈ 夏季 (7 月中).

    s(t) = cos(2π·(doy − 20)/365.25), doy 为一年中的第几天.
    advect_2d 每步对所有粒子推进同一时刻, 故对均匀时间取快路径.
    """
    t = np.asarray(t_unix, dtype=np.float64)
    flat = t.ravel()
    if flat.size == 0:
        return np.cos(np.asarray([], dtype=np.float64))

    def _doy(ts_scalar: float) -> float:
        return float(pd.Timestamp(ts_scalar, unit="s").dayofyear)

    if np.all(flat == flat[0]):
        s = np.cos(2.0 * np.pi * (_doy(float(flat[0])) - 20.0) / 365.25)
        return np.full(t.shape, s, dtype=np.float64)
    doy = np.array([_doy(x) for x in flat], dtype=np.float64)
    return np.cos(2.0 * np.pi * (doy - 20.0) / 365.25).reshape(t.shape)


def seasonal_wind_u_v(
    lat,
    lon,
    t=None,
    monsoon_u: float = 2.0,
    monsoon_v: float = 2.5,
    monsoon_center_lat: float = 25.0,
    monsoon_width_lat: float = 15.0,
):
    """季节 (季风) 风函数, 签名与 climate_wind_u_v / ERA5 风函数一致.

    fn(lat, lon, t) -> (u_ms, v_ms). t 为 unix seconds; t=None 时退化为
    稳态气候风 (与 climate_wind_u_v 完全一致).

    Args:
        monsoon_u, monsoon_v: 季风扰动幅度 (m/s), 冬夏反向
        monsoon_center_lat, monsoon_width_lat: 季风带钟形权重的中心/宽度 (度)
    """
    lat = np.asarray(lat, dtype=np.float64)
    u0, v0 = climate_wind_u_v(lat, lon)
    if t is None:
        return u0, v0
    s = seasonal_factor(t)
    m = np.exp(-(((lat - monsoon_center_lat) / monsoon_width_lat) ** 2))
    du = -monsoon_u * m * s
    dv = -monsoon_v * m * s
    return u0 + du, v0 + dv


def monthly_release_scenarios(
    field,
    sources,
    year: int,
    months: list[int] | None = None,
    duration_h: float = 24.0 * 30,
    grid_res_deg: float = 0.1,
    bbox: tuple[float, float, float, float] | None = None,
    dt_s: float = 1800.0,
    eddy_diffusivity: float = 10.0,
    windage: float = 0.03,
    monsoon_kwargs: dict | None = None,
    seed: int = 42,
) -> dict[int, object]:
    """对指定月份各做一次"月中释放"情景, 返回 {month: ProbabilityField}.

    每个情景把释放锚定到该月 15 日 (代表该月的季节强迫), 用季节风函数
    驱动平流; 海流按稳态背景 (内核 clamp). 所有情景共用同一网格/bbox,
    保证后续可逐格聚合.

    Args:
        field: 海流场 (稳态背景)
        sources: 释放源列表
        year: 情景参考年 (气候风是年循环, 具体年份不影响, 仅用于定时刻)
        months: 要模拟的月份 (默认 1-12)
        duration_h: 每个情景的漂移时长 (默认 30 天 = 月尺度)
        windage: 风漂系数 (季节产品建议 0.03 宏观塑料代表值)
        monsoon_kwargs: 透传给 seasonal_wind_u_v 的季风参数
        seed: 随机种子 (同一 seed → 各月情景可复现)
    """
    if months is None:
        months = list(range(1, 13))
    monsoon_kwargs = monsoon_kwargs or {}

    def wind_fn(lat, lon, t):
        return seasonal_wind_u_v(lat, lon, t, **monsoon_kwargs)

    out: dict[int, object] = {}
    for m in months:
        start_unix = float(pd.Timestamp(year=year, month=m, day=15).timestamp())
        out[m] = build_probability_field(
            field,
            sources,
            duration_h=duration_h,
            grid_res_deg=grid_res_deg,
            bbox=bbox,
            dt_s=dt_s,
            eddy_diffusivity=eddy_diffusivity,
            windage=windage,
            wind_uv_fn=wind_fn,
            seed=seed,
            start_unix=start_unix,
        )
    return out


@dataclass
class SeasonalProbabilityMap:
    """季节性漂移概率图 (清漂规划产品).

    Attributes:
        lon, lat: 网格 (与输入月度场一致)
        season_prob: {季节名: 归一化概率场} — 按季布防
        annual_prob: 全年平均概率场 (归一化)
        seasonality_index: 各月概率的变异系数 (std/mean) — 越大越"季节集中"
        peak_month: 每格概率最大的月份 (1-12)
        meta: 月份覆盖/网格/参数等
    """

    lon: np.ndarray
    lat: np.ndarray
    season_prob: dict[str, np.ndarray]
    annual_prob: np.ndarray
    seasonality_index: np.ndarray
    peak_month: np.ndarray
    meta: dict = field(default_factory=dict)


def aggregate_seasonal(
    scenarios_by_month: dict[int, object],
    season_def: dict[str, list[int]] | None = None,
) -> SeasonalProbabilityMap:
    """把月度概率场聚合成季节/年度产品.

    Args:
        scenarios_by_month: {month: ProbabilityField}, 须共用同一网格
        season_def: 季节 → 月份列表; 默认北半球气象季节
    """
    season_def = season_def or SEASON_DEF
    months = sorted(scenarios_by_month)
    if not months:
        raise ValueError("scenarios_by_month 为空")

    ref = scenarios_by_month[months[0]]
    lon, lat = ref.lon, ref.lat
    for m in months[1:]:
        f = scenarios_by_month[m]
        if not (
            np.allclose(f.lon, lon) and np.allclose(f.lat, lat)
        ):
            raise ValueError(f"月份 {m} 的网格与基准月 {months[0]} 不一致, 无法聚合")

    stack = np.stack([scenarios_by_month[m].prob for m in months])  # (nmon,nlat,nlon)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        seasonality_index = np.where(mean > 1e-12, std / mean, 0.0)

    peak_idx = stack.argmax(axis=0)
    peak_month = np.array([months[i] for i in peak_idx.ravel()]).reshape(peak_idx.shape)

    annual = mean.copy()
    s = annual.sum()
    if s > 0:
        annual = annual / s

    season_prob: dict[str, np.ndarray] = {}
    for season, ms in season_def.items():
        present = [m for m in ms if m in scenarios_by_month]
        if not present:
            continue
        sp = np.stack([scenarios_by_month[m].prob for m in present]).mean(axis=0)
        tot = sp.sum()
        if tot > 0:
            sp = sp / tot
        season_prob[season] = sp

    return SeasonalProbabilityMap(
        lon=lon,
        lat=lat,
        season_prob=season_prob,
        annual_prob=annual,
        seasonality_index=seasonality_index,
        peak_month=peak_month,
        meta={
            "months": months,
            "season_def": {k: v for k, v in season_def.items()},
            "n_months": len(months),
        },
    )


def season_hotspots(
    seasonal_map: SeasonalProbabilityMap, season: str, top_k: int = 5
) -> list[dict]:
    """某季节概率最高的 top_k 格 (清漂布防候选点), 按概率降序."""
    prob = seasonal_map.season_prob.get(season)
    if prob is None:
        raise KeyError(f"季节 {season!r} 不在 seasonal_map 中")
    flat = prob.ravel()
    order = np.argsort(flat)[::-1][:top_k]
    nlon = len(seasonal_map.lon)
    out = []
    for k in order:
        yi, xi = divmod(int(k), nlon)
        out.append(
            {
                "lon": float(seasonal_map.lon[xi]),
                "lat": float(seasonal_map.lat[yi]),
                "prob": float(flat[k]),
            }
        )
    return out


def validate_seasonal_with_drifters(
    seasonal_map: SeasonalProbabilityMap,
    drifter_density_by_season: dict[str, np.ndarray],
) -> dict[str, dict]:
    """季节概率图 vs (合成/历史) 浮标季节密度场的自洽性检验.

    对每个季节计算**空间相关系数** (Pearson) — 概率图与浮标终点密度场的
    形态一致性; 1 = 完全一致. 合成浮标用同模型独立种子生成时, 相关应接近 1;
    接真实历史浮标时, 该值即"季节预报 vs 观测"的客观技巧.

    Args:
        drifter_density_by_season: {季节名: (nlat, nlon) 归一化密度场},
            网格须与 seasonal_map 一致.

    Returns:
        {季节名: {"spatial_correlation": r, "n_nonzero_drifter_cells": int}}
    """
    results: dict[str, dict] = {}
    for season, dens in drifter_density_by_season.items():
        prob = seasonal_map.season_prob.get(season)
        if prob is None:
            continue
        dens = np.asarray(dens, dtype=np.float64)
        if dens.shape != prob.shape:
            raise ValueError(
                f"季节 {season!r} 浮标密度形状 {dens.shape} != 概率图 {prob.shape}"
            )
        p, d = prob.ravel(), dens.ravel()
        if p.std() < 1e-15 or d.std() < 1e-15:
            r = 0.0  # 退化场 (全零/全匀) 无相关定义
        else:
            r = float(np.corrcoef(p, d)[0, 1])
        results[season] = {
            "spatial_correlation": r,
            "n_nonzero_drifter_cells": int((dens > 0).sum()),
        }
    return results
