"""
① probability_field — 多源粒子释放 → 漂移概率场 (默认 48h)
====================================================

复用 web_demo/numpy_advector 的 advect_2d 内核:
每个释放源放 N 粒子, 终点落格归一化为概率密度, 多源按强度加权叠加.

设计参考: docs/agentic_pipeline_architecture.md §2.①
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# 复用 web_demo 的 numpy 内核
WEB_DEMO_DIR = Path(__file__).parent.parent / "web_demo"
sys.path.insert(0, str(WEB_DEMO_DIR))

from numpy_advector import CurrentField2D, advect_2d  # noqa: E402

from .models import ProbabilityField, ReleaseSource  # noqa: E402


def build_probability_field(
    field: CurrentField2D,
    sources: list[ReleaseSource],
    duration_h: float = 48.0,
    grid_res_deg: float = 0.1,
    bbox: tuple[float, float, float, float] | None = None,
    dt_s: float = 1800.0,
    eddy_diffusivity: float = 10.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    seed: int = 42,
    start_unix: float | None = None,
) -> ProbabilityField:
    """从多个释放源生成漂移概率场.

    Args:
        field: 海流场 (CurrentField2D)
        sources: 释放源列表
        duration_h: 预测时长 (小时)
        grid_res_deg: 概率场网格分辨率 (度)
        bbox: (lon_min, lon_max, lat_min, lat_max); None = 自动包围所有源 ±2°
        dt_s: 积分步长 (秒)
        windage, wind_uv_fn: 风漂参数 (透传给 advect_2d)
        stokes_uv_fn: Stokes 漂移速度函数 fn(lat, lon, t) -> (u, v) (透传)
        seed: 随机种子
        start_unix: 释放/模拟起始时刻 (unix seconds); None = field.time[0]
            (默认行为). 季节情景 (W16) 用它把释放锚定到指定月份, 配合
            时变 (季节) 风函数; 流场按内核时间 clamp 处理 (视为稳态背景).

    Returns:
        ProbabilityField (prob 归一化, sum==1)
    """
    if start_unix is None:
        start_unix = float(field.time[0])
    num_timesteps = int(duration_h * 3600 / dt_s)

    # ---- 确定概率场网格范围 ----
    if bbox is None:
        lon_min = min(s.lon for s in sources) - 2.0
        lon_max = max(s.lon for s in sources) + 2.0
        lat_min = max(min(s.lat for s in sources) - 2.0, -89.0)
        lat_max = min(max(s.lat for s in sources) + 2.0, 89.0)
    else:
        lon_min, lon_max, lat_min, lat_max = bbox

    grid_lon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    grid_lat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    prob = np.zeros((len(grid_lat), len(grid_lon)))
    unc_num = np.zeros_like(prob)  # 到达时间一阶矩
    unc_sq = np.zeros_like(prob)  # 到达时间二阶矩 (用于方差)
    total_weight = 0.0

    for src in sources:
        # 释放粒子 (源位置周围小幅散布, 模拟河口宽度)
        # 注意: 用 hashlib 而非内置 hash() — 后者受 PYTHONHASHSEED 影响,
        # 每个进程随机, 会导致同一输入跨运行不可复现.
        label_hash = int.from_bytes(
            hashlib.sha256(src.label.encode("utf-8")).digest()[:4], "big"
        )
        rng = np.random.default_rng(seed + label_hash % 10000)
        spread = grid_res_deg / 2
        lats = src.lat + rng.uniform(-spread, spread, src.n_particles)
        lons = src.lon + rng.uniform(-spread, spread, src.n_particles)

        # 释放时刻: 默认全部在模拟起始; 时变源 (河流动态排放) 用逐粒子时刻
        if src.release_times is not None:
            rel = np.asarray(src.release_times, dtype=np.float64)
            if len(rel) != src.n_particles:
                raise ValueError(
                    f"源 {src.label!r}: release_times 长度 {len(rel)} "
                    f"!= n_particles {src.n_particles}"
                )
            # 释放时刻不能晚于模拟结束, 也不能早于起始
            rel = np.clip(rel, start_unix, start_unix + duration_h * 3600)
            release_dt = pd.to_datetime(rel, unit="s").to_numpy().astype("datetime64[s]")
        else:
            release_dt = np.full(
                src.n_particles,
                pd.Timestamp(start_unix, unit="s").to_datetime64(),
            )

        p0 = xr.Dataset(
            {
                "lon": ("p_id", lons.astype(np.float64)),
                "lat": ("p_id", lats.astype(np.float64)),
                "release_date": ("p_id", release_dt),
            },
            coords={"p_id": np.arange(src.n_particles, dtype=np.int64)},
        )

        out = advect_2d(
            field=field,
            p0=p0,
            start_time=start_unix,
            dt=dt_s,
            num_timesteps=num_timesteps,
            save_every=num_timesteps,  # 只保存终点
            advection_scheme="taylor2",
            eddy_diffusivity=eddy_diffusivity,
            seed=seed,
            windage=windage,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )

        flon = out.lon.values[:, -1]
        flat = out.lat.values[:, -1]
        ok = ~np.isnan(flon) & ~np.isnan(flat)
        flon, flat = flon[ok], flat[ok]
        if len(flon) == 0:
            continue

        # 落格 (最近邻)
        xi = np.clip(
            np.round((flon - grid_lon[0]) / grid_res_deg).astype(int),
            0,
            len(grid_lon) - 1,
        )
        yi = np.clip(
            np.round((flat - grid_lat[0]) / grid_res_deg).astype(int),
            0,
            len(grid_lat) - 1,
        )
        w = src.strength / src.n_particles
        np.add.at(prob, (yi, xi), w)
        # 到达时间 = duration (所有粒子同时到达终点), 用位置散布近似不确定性
        # 这里用格内粒子数的离散度作为不确定性代理: 后续可换成时间维度
        total_weight += src.strength

    # ---- 归一化 ----
    s = prob.sum()
    if s > 0:
        prob = prob / s

    # ---- 不确定性: 用局部概率的熵代理 (格概率越分散, 越不确定) ----
    # 简化: uncertainty = 邻域概率标准差 (平滑梯度大的地方 = 锋面 = 值得确认)
    uncertainty = _local_spread(prob, radius=2)

    return ProbabilityField(
        lon=grid_lon,
        lat=grid_lat,
        prob=prob,
        uncertainty=uncertainty,
        meta={
            "duration_h": duration_h,
            "grid_res_deg": grid_res_deg,
            "n_sources": len(sources),
            "sources": [
                {
                    "label": s.label,
                    "lon": s.lon,
                    "lat": s.lat,
                    "strength": s.strength,
                    "n_particles": s.n_particles,
                }
                for s in sources
            ],
            "total_particles": sum(s.n_particles for s in sources),
            "start_time": pd.Timestamp(start_unix, unit="s").isoformat(),
        },
    )


def _local_spread(p: np.ndarray, radius: int = 2) -> np.ndarray:
    """局部标准差 (滑动窗口), 作为不确定性代理. 纯 numpy 实现.

    返回与输入同形状 (H, W). 用累积和 (积分图) 做 box filter:
    在积分图顶部/左侧补一行/列零, 使 k×k 窗口和输出 (N-k+1) 个值
    (而非 N-k), 保证与概率场网格对齐.
    """
    if p.sum() == 0:
        return np.zeros_like(p)
    k = 2 * radius + 1
    pad = np.pad(p, radius, mode="constant", constant_values=0)

    # 用累积和做 box filter (补零行/列 → 输出与 pad 的 (N-k+1) 对齐)
    def box_sum(a):
        c = a.cumsum(0).cumsum(1)
        c = np.pad(c, ((1, 0), (1, 0)), mode="constant", constant_values=0)
        out = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
        return out

    n = k * k
    m1 = box_sum(pad) / n
    m2 = box_sum(pad**2) / n
    var = np.clip(m2 - m1**2, 0, None)
    return np.sqrt(var)


# ============================================================
# NetCDF I/O — 先验概率场持久化 (离线回放同化的前提)
# ============================================================
def save_probability_field_nc(
    pf: ProbabilityField, path: str | Path, region_name: str = ""
):
    """ProbabilityField → CF NetCDF (prior.nc).

    把先验概率场随运行归档, 使之后上传的观测可以**离线**对同一先验做
    同化 (run_pipeline --observations --prior), 无需重跑预测.
    meta 以 JSON 字符串存全局属性 (含嵌套 sources 列表).
    """
    import json

    ds = xr.Dataset(
        {
            "probability": (
                ["lat", "lon"],
                pf.prob,
                {
                    "long_name": "Drift probability density (normalized)",
                    "units": "normalized (sum=1)",
                },
            ),
            "uncertainty": (
                ["lat", "lon"],
                pf.uncertainty,
                {
                    "long_name": "Arrival-time uncertainty proxy",
                    "units": "normalized local spread",
                },
            ),
        },
        coords={"lon": pf.lon, "lat": pf.lat},
        attrs={
            "title": f"Flotsam drift probability field (prior) — {region_name}",
            "Conventions": "CF-1.6",
            "source": "Flotsam agentic pipeline (probability_field)",
            "meta_json": json.dumps(pf.meta, ensure_ascii=False),
        },
    )
    ds.to_netcdf(path)


def load_probability_field_nc(path: str | Path) -> ProbabilityField:
    """CF NetCDF (prior.nc) → ProbabilityField."""
    import json

    ds = xr.open_dataset(path, decode_times=False)
    try:
        meta = json.loads(ds.attrs.get("meta_json", "{}"))
    except (ValueError, TypeError):
        meta = {}
    pf = ProbabilityField(
        lon=np.asarray(ds["lon"].values, dtype=np.float64),
        lat=np.asarray(ds["lat"].values, dtype=np.float64),
        prob=np.asarray(ds["probability"].values, dtype=np.float64),
        uncertainty=np.asarray(ds["uncertainty"].values, dtype=np.float64),
        meta=meta,
    )
    ds.close()
    return pf
