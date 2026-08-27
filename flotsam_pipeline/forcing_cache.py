"""forcing_cache — Open-Meteo forcing 拉取的本地归档缓存 (Wave AY).

背景: HYCOM 流场早已有缓存 (``hycom_cache``), 但先验还依赖三类每次实时
拉取的 Open-Meteo 数据 — ERA5 风 (``wind_era5``)、Stokes 波浪
(``stokes_drift``)、降水 (``river_forcing``)。它们未归档 → 先验跨时刻漂移
(AX 战役两次补跑先验相关仅 0.61), 真实数据 A/B 无法同先验对比。

本模块给这三类拉取提供"按拉取窗归档"的 NetCDF 缓存: 同一窗口的重复拉取
直接命中缓存, 逐位复现。网格型 (风/Stokes, ``lat×lon×time`` 的 u/v) 与
序列型 (降水, ``time`` 的 mm/h) 各一套读写。

诚实边界:
- 缓存把**首次拉取时刻**的再分析/预报冻结下来 — 这是可复现性工具, 不是
  "永远拿最新数据"的机制。``use_cache=False`` 或删除缓存文件可强制刷新。
- 缓存键只编码拉取窗口 (lat/lon/start/end/radius/step); Open-Meteo 端点
  (Archive vs Forecast) 随 ``now`` 变化, 但同一窗口命中缓存后不再触网, 故
  端点漂移不影响已缓存窗口的复现。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).parent.parent


def default_cache_dir() -> Path:
    """默认缓存目录; ``FLOTSAM_OPENMETEO_CACHE`` 可覆盖 (对齐 FLOTSAM_ECCO_NC)."""
    return Path(
        os.environ.get(
            "FLOTSAM_OPENMETEO_CACHE",
            REPO_ROOT / "simulation_output" / "openmeteo_cache",
        )
    )


def grid_key(
    prefix: str,
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float,
    step_deg: float,
) -> str:
    """网格型拉取 (风/Stokes) 的缓存文件名."""
    return (
        f"{prefix}_{lat:.2f}_{lon:.2f}_{int(start_unix)}_{int(end_unix)}"
        f"_r{radius_deg:.1f}_s{step_deg:.1f}.nc"
    )


def series_key(
    prefix: str, lat: float, lon: float, start_unix: float, end_unix: float
) -> str:
    """序列型拉取 (降水) 的缓存文件名."""
    return f"{prefix}_{lat:.2f}_{lon:.2f}_{int(start_unix)}_{int(end_unix)}.nc"


def save_grid_nc(
    path: str | Path,
    lat: np.ndarray,
    lon: np.ndarray,
    time: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> None:
    """归档 (lat, lon, time, u, v) 网格为 NetCDF."""
    import xarray as xr

    ds = xr.Dataset(
        {
            "u": (("lat", "lon", "time"), np.asarray(u, dtype=np.float64)),
            "v": (("lat", "lon", "time"), np.asarray(v, dtype=np.float64)),
        },
        coords={
            "lat": np.asarray(lat, dtype=np.float64),
            "lon": np.asarray(lon, dtype=np.float64),
            "time": np.asarray(time, dtype=np.float64),
        },
        attrs={"conventions": "flotsam.forcing-cache/v1", "units": "m/s"},
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def load_grid_nc(path: str | Path) -> dict | None:
    """读回网格; 文件缺失/损坏返回 None (调用方降级为实时拉取)."""
    try:
        import xarray as xr

        ds = xr.open_dataset(path)
        return {
            "lat": np.asarray(ds["lat"].values),
            "lon": np.asarray(ds["lon"].values),
            "time": np.asarray(ds["time"].values),
            "u": np.asarray(ds["u"].values),
            "v": np.asarray(ds["v"].values),
        }
    except Exception:  # noqa: BLE001 - 缓存损坏不应阻断运行
        return None


def save_series_nc(path: str | Path, time: np.ndarray, values: np.ndarray) -> None:
    """归档 (time, values) 序列为 NetCDF (降水 mm/h)."""
    import xarray as xr

    ds = xr.Dataset(
        {"values": (("time",), np.asarray(values, dtype=np.float64))},
        coords={"time": np.asarray(time, dtype=np.float64)},
        attrs={"conventions": "flotsam.forcing-cache/v1", "units": "mm/h"},
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def load_series_nc(path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    """读回序列; 文件缺失/损坏返回 None (调用方降级为实时拉取)."""
    try:
        import xarray as xr

        ds = xr.open_dataset(path)
        return (
            np.asarray(ds["time"].values),
            np.asarray(ds["values"].values),
        )
    except Exception:  # noqa: BLE001
        return None
