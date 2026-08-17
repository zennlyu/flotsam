"""
①b evolution — 漂移概率场的时间演化 (t+Δh 快照序列)
====================================================

`build_probability_field` 只产出预测窗口末 (默认 t+48h) 的单一概率场.
本模块沿**同一次粒子平流**按固定间隔保存快照, 产出概率场的时间序列:
"塑料在 t+6h / t+12h / ... / t+48h 分别在哪" — 让分布场从单帧变成
可汇报的演化过程 (控制台时间演化动画的数据源).

实现: 复用 advect_2d 内核, save_every = 快照间隔步数 (一次平流输出所有
快照, 不重复积分); 每个快照把粒子位置落格归一化为概率密度. 与
build_probability_field 相同的网格/散布/种子 → 末帧与单帧概率场一致.

诚实边界: 快照是**预测** (给定流场下的拉格朗日粒子位置), 不是观测;
精度继承预测子系统 (区域尺度 ~15-25km, 可靠窗口 24-48h).

设计参考: docs/agentic_pipeline_architecture.md §2.①
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

WEB_DEMO_DIR = Path(__file__).parent.parent / "web_demo"
sys.path.insert(0, str(WEB_DEMO_DIR))

from numpy_advector import advect_2d  # noqa: E402

from .models import ReleaseSource  # noqa: E402


@dataclass
class ProbabilityEvolution:
    """漂移概率场时间序列.

    prob[t] 为第 t 个快照的归一化概率密度 (各自 sum==1).
    time_h: 各快照相对模拟起始的小时偏移 (升序, 末帧 = duration_h).
    """

    lon: np.ndarray
    lat: np.ndarray
    time_h: np.ndarray  # (nt,)
    prob: np.ndarray  # (nt, nlat, nlon)
    meta: dict = field(default_factory=dict)

    @property
    def nt(self) -> int:
        return len(self.time_h)


def build_evolution(
    field,
    sources: list[ReleaseSource],
    duration_h: float = 48.0,
    slice_h: float = 6.0,
    grid_res_deg: float = 0.1,
    bbox: tuple[float, float, float, float] | None = None,
    dt_s: float = 1800.0,
    eddy_diffusivity: float = 10.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    seed: int = 42,
) -> ProbabilityEvolution:
    """生成漂移概率场时间序列 (与 build_probability_field 同参数).

    Args:
        slice_h: 快照间隔 (小时); duration_h 应为其整数倍
        其余参数同 build_probability_field
    """
    start_unix = float(field.time[0])
    num_timesteps = int(duration_h * 3600 / dt_s)
    steps_per_slice = max(1, int(slice_h * 3600 / dt_s))
    if num_timesteps % steps_per_slice != 0:
        # 对齐: 让末帧恰好落在 duration_h
        steps_per_slice = max(1, num_timesteps // max(1, int(duration_h / slice_h)))
    n_slices = num_timesteps // steps_per_slice

    if bbox is None:
        lon_min = min(s.lon for s in sources) - 2.0
        lon_max = max(s.lon for s in sources) + 2.0
        lat_min = max(min(s.lat for s in sources) - 2.0, -89.0)
        lat_max = min(max(s.lat for s in sources) + 2.0, 89.0)
    else:
        lon_min, lon_max, lat_min, lat_max = bbox

    grid_lon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    grid_lat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    prob = np.zeros((n_slices, len(grid_lat), len(grid_lon)))

    for src in sources:
        label_hash = int.from_bytes(
            hashlib.sha256(src.label.encode("utf-8")).digest()[:4], "big"
        )
        rng = np.random.default_rng(seed + label_hash % 10000)
        spread = grid_res_deg / 2
        lats = src.lat + rng.uniform(-spread, spread, src.n_particles)
        lons = src.lon + rng.uniform(-spread, spread, src.n_particles)

        if src.release_times is not None:
            rel = np.asarray(src.release_times, dtype=np.float64)
            rel = np.clip(rel, start_unix, start_unix + duration_h * 3600)
            release_dt = (
                pd.to_datetime(rel, unit="s").to_numpy().astype("datetime64[s]")
            )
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
            save_every=steps_per_slice,  # 每 slice_h 保存一次
            advection_scheme="taylor2",
            eddy_diffusivity=eddy_diffusivity,
            seed=seed,
            windage=windage,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )

        lon_traj = out.lon.values  # (n_particles, n_saved)
        lat_traj = out.lat.values
        n_saved = lon_traj.shape[1]
        w = src.strength / src.n_particles

        # 对齐保存帧与快照索引 (advect_2d 保存帧数可能含/不含初始帧)
        for k in range(min(n_slices, n_saved)):
            # 取末尾对齐的帧 (保证末帧 = duration_h)
            j = n_saved - n_slices + k if n_saved >= n_slices else k
            flon = lon_traj[:, j]
            flat = lat_traj[:, j]
            ok = ~np.isnan(flon) & ~np.isnan(flat)
            if not ok.any():
                continue
            xi = np.clip(
                np.round((flon[ok] - grid_lon[0]) / grid_res_deg).astype(int),
                0,
                len(grid_lon) - 1,
            )
            yi = np.clip(
                np.round((flat[ok] - grid_lat[0]) / grid_res_deg).astype(int),
                0,
                len(grid_lat) - 1,
            )
            np.add.at(prob[k], (yi, xi), w)

    # 逐快照归一化 (每帧 sum==1, 展现空间展布随时间演化)
    for k in range(n_slices):
        s = prob[k].sum()
        if s > 0:
            prob[k] = prob[k] / s

    time_h = np.array(
        [(k + 1) * steps_per_slice * dt_s / 3600.0 for k in range(n_slices)]
    )

    return ProbabilityEvolution(
        lon=grid_lon,
        lat=grid_lat,
        time_h=time_h,
        prob=prob,
        meta={
            "duration_h": duration_h,
            "slice_h": slice_h,
            "grid_res_deg": grid_res_deg,
            "n_sources": len(sources),
            "start_time": pd.Timestamp(start_unix, unit="s").isoformat(),
        },
    )


# ============================================================
# NetCDF I/O
# ============================================================
def save_evolution_nc(evo: ProbabilityEvolution, path: str | Path, region_name: str = ""):
    """ProbabilityEvolution → CF NetCDF (time × lat × lon)."""
    ds = xr.Dataset(
        {
            "probability": (
                ["time", "lat", "lon"],
                evo.prob,
                {
                    "long_name": "Drift probability density (per-snapshot normalized)",
                    "units": "normalized (sum=1 per slice)",
                },
            ),
        },
        coords={
            "lon": evo.lon,
            "lat": evo.lat,
            # units 用纯 "hours" (不带 "since <date>"), 避免 xarray 把它当
            # CF datetime 编码 ("hours since forecast start" 会因解析不了
            # "forecast start" 而报错). 语义放在 long_name.
            "time": (
                "time",
                evo.time_h,
                {"units": "hours", "long_name": "hours since forecast start"},
            ),
        },
        attrs={
            "title": f"Flotsam drift probability evolution — {region_name}",
            "Conventions": "CF-1.6",
            "source": "Flotsam agentic pipeline (probability_field evolution)",
            "duration_h": evo.meta.get("duration_h", ""),
            "slice_h": evo.meta.get("slice_h", ""),
        },
    )
    ds.to_netcdf(path)


def load_evolution_nc(path: str | Path) -> ProbabilityEvolution:
    """CF NetCDF → ProbabilityEvolution."""
    ds = xr.open_dataset(path, decode_times=False)
    evo = ProbabilityEvolution(
        lon=np.asarray(ds["lon"].values, dtype=np.float64),
        lat=np.asarray(ds["lat"].values, dtype=np.float64),
        time_h=np.asarray(ds["time"].values, dtype=np.float64),
        prob=np.asarray(ds["probability"].values, dtype=np.float64),
        meta={k: ds.attrs.get(k, "") for k in ("duration_h", "slice_h")},
    )
    ds.close()
    return evo
