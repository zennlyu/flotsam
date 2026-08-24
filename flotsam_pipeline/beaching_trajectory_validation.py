"""
beaching_trajectory_validation — 单物体搁浅轨迹 vs 模型搁浅概率场评分 (Wave AF)
================================================================================

闭合提案 §7 第三个衔接点: 当一次真实投放实验中有物体**实际搁浅**时,
评估模型对该搁浅事件的预测能力。与 Wave AB/AC 的"存量空间排序"口径
不同, 这里评估的是**单个物体的搁浅落点**是否落在模型预测的搁浅足迹内。

方法:
1. `beaching_footprint`: 从物体投放点释放 n 粒子 → advect_with_beaching
   → 收集搁浅粒子位置 → 网格化为搁浅概率场 (2D 直方图, 归一化)
2. `score_observed_beaching`: 把观测搁浅落点与足迹对照, 给出:
   - prob_at_obs: 观测落点所在格的搁浅概率
   - percentile: 该格概率在所有非零格中的分位 (越高=越"热点")
   - separation_km: 观测落点到最近模型搁浅粒子的大圆距离
   - in_footprint: 观测落点是否落在非零搁浅概率区内

诚实边界:
- 这是**单释放点**的搁浅足迹, 度量"从该投放点出发的物体最可能搁浅在哪",
  不是全海域搁浅风险场 (后者见 beaching_validation.py 的逐段/逐海滩口径)
- 观测搁浅时刻 t_beach 仅用于记录, 足迹按固定 duration_h 前向积分;
  若真实搁浅早于/晚于 duration_h, 分离距离会偏大 (报告中标注)
- 网格分辨率 grid_res_deg 决定 prob_at_obs 的平滑度; 粗网格会把分离
  抹平, 细网格在粒子数不足时出现空穴
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .beaching import advect_with_beaching, BEACHED


def beaching_footprint(
    field,
    release_lon: float,
    release_lat: float,
    start_time: float,
    duration_h: float = 96.0,
    n_particles: int = 500,
    p_beach: float = 1.0,
    grid_res_deg: float = 0.1,
    jitter_deg: float = 0.02,
    dt: float = 1800.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> dict:
    """从单投放点释放粒子 → 搁浅足迹 (搁浅粒子位置 + 网格概率场).

    Args:
        field: 流场 (CurrentField2D, 含陆地 NaN 掩码)
        release_lon, release_lat: 投放点 (度)
        start_time: 投放时刻 (unix s)
        duration_h: 前向积分时长 (小时)
        n_particles: 释放粒子数
        p_beach: 单次撞岸搁浅概率
        grid_res_deg: 搁浅概率场网格分辨率 (度)
        jitter_deg: 释放点抖动半径 (度), 避免单点释放的数值退化
        dt, seed, windage, wind_uv_fn: 同 advect_with_beaching

    Returns:
        dict:
            beached_lon, beached_lat: 搁浅粒子位置 (1D)
            lon_grid, lat_grid: 概率场格点 (1D)
            prob: (lat, lon) 搁浅概率场 (归一化, 和=1 若有搁浅)
            n_beached, n_released: 搁浅/释放粒子数
            meta: 参数
    """
    if n_particles < 1:
        raise ValueError(f"n_particles 须 ≥1, 得到 {n_particles}")
    rng = np.random.default_rng(seed)
    lon0 = release_lon + rng.uniform(-jitter_deg, jitter_deg, n_particles)
    lat0 = release_lat + rng.uniform(-jitter_deg, jitter_deg, n_particles)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", lon0),
            "lat": ("p_id", lat0),
            "release_date": (
                "p_id",
                np.full(
                    n_particles, pd.Timestamp(start_time, unit="s").to_datetime64()
                ),
            ),
        },
        coords={"p_id": np.arange(n_particles, dtype=np.int64)},
    )

    num_timesteps = int(duration_h * 3600 / dt)
    res = advect_with_beaching(
        field,
        p0,
        start_time=start_time,
        dt=dt,
        num_timesteps=num_timesteps,
        save_every=max(1, num_timesteps // 4),
        p_beach=p_beach,
        seed=seed,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )

    final_state = res.state[:, -1]
    alive = res.exit_code == 0
    beached_mask = (final_state == BEACHED) & alive
    b_lon = res.lon[:, -1][beached_mask]
    b_lat = res.lat[:, -1][beached_mask]

    # 网格化搁浅足迹
    lon_min = float(np.nanmin(res.lon)) - grid_res_deg
    lon_max = float(np.nanmax(res.lon)) + grid_res_deg
    lat_min = float(np.nanmin(res.lat)) - grid_res_deg
    lat_max = float(np.nanmax(res.lat)) + grid_res_deg
    lon_grid = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    lat_grid = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    if len(b_lon):
        H, _, _ = np.histogram2d(b_lat, b_lon, bins=[lat_grid, lon_grid])
        total = H.sum()
        prob = H / total if total > 0 else H
    else:
        prob = np.zeros((len(lat_grid) - 1, len(lon_grid) - 1))
    # histogram2d 输出 (n_lat_bins, n_lon_bins), 格点数 = len(grid)-1
    lon_centers = 0.5 * (lon_grid[:-1] + lon_grid[1:])
    lat_centers = 0.5 * (lat_grid[:-1] + lat_grid[1:])

    return {
        "beached_lon": b_lon,
        "beached_lat": b_lat,
        "lon_grid": lon_centers,
        "lat_grid": lat_centers,
        "prob": prob,
        "n_beached": int(beached_mask.sum()),
        "n_released": n_particles,
        "meta": {
            "release_lon": release_lon,
            "release_lat": release_lat,
            "start_time": start_time,
            "duration_h": duration_h,
            "p_beach": p_beach,
            "grid_res_deg": grid_res_deg,
            "windage": windage,
            "seed": seed,
        },
    }


def _haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    """大圆距离 (km), R=6371 (与 beaching_validation 同口径)."""
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def score_observed_beaching(
    footprint: dict,
    obs_lon: float,
    obs_lat: float,
    obs_t: float | None = None,
) -> dict:
    """观测搁浅落点 vs 模型搁浅足迹评分.

    Args:
        footprint: beaching_footprint 的返回
        obs_lon, obs_lat: 观测搁浅位置 (度)
        obs_t: 观测搁浅时刻 (unix s, 可选, 仅记录)

    Returns:
        dict:
            prob_at_obs: 观测落点所在格搁浅概率 (0 若足迹外/无搁浅)
            percentile: 该格概率在非零格中的分位 ∈[0,100] (无搁浅 → None)
            separation_km: 到最近模型搁浅粒子距离 (无搁浅粒子 → None)
            in_footprint: 观测落点是否落在非零概率区
            n_beached: 足迹搁浅粒子数
            honest_boundary: str
    """
    lon_grid = footprint["lon_grid"]
    lat_grid = footprint["lat_grid"]
    prob = footprint["prob"]
    b_lon = footprint["beached_lon"]
    b_lat = footprint["beached_lat"]
    n_beached = footprint["n_beached"]

    if n_beached == 0:
        return {
            "prob_at_obs": 0.0,
            "percentile": None,
            "separation_km": None,
            "in_footprint": False,
            "n_beached": 0,
            "obs_t": obs_t,
            "honest_boundary": (
                "足迹无搁浅粒子 (投放点在该流场窗口内不产生搁浅), "
                "观测搁浅无法对照 — 可能投放点/时长/搁浅参数与真实不符"
            ),
        }

    # 最近邻格
    i = int(np.argmin(np.abs(lat_grid - obs_lat)))
    j = int(np.argmin(np.abs(lon_grid - obs_lon)))
    p_obs = float(prob[i, j])
    in_fp = p_obs > 0.0

    # 分位: 在非零格中
    nonzero = prob[prob > 0]
    if len(nonzero):
        percentile = float(100.0 * np.mean(nonzero <= p_obs))
    else:
        percentile = None

    sep = float(np.min(_haversine_km(obs_lon, obs_lat, b_lon, b_lat)))

    return {
        "prob_at_obs": p_obs,
        "percentile": percentile,
        "separation_km": sep,
        "in_footprint": in_fp,
        "n_beached": n_beached,
        "obs_t": obs_t,
        "honest_boundary": (
            "单释放点搁浅足迹, 度量'从该投放点出发最可能搁浅在哪', "
            "非全海域风险场; 足迹按固定 duration_h 积分, 真实搁浅时刻偏离会"
            "增大分离距离; 网格分辨率影响 prob_at_obs 平滑度"
        ),
    }
