"""
stokes_drift — 波浪 Stokes 漂移接入 (Open-Meteo Marine API)
=============================================================

波浪破碎产生的净表层质量输运 (Stokes drift), 独立于风漂, 对漂浮塑料
的预测精度影响显著 (量级 0.01-0.1 m/s, 与风漂相当).

物理模型 (深水规则波近似):
    表层 Stokes 漂移速度  u_s = ω k a²·2 = 4π³ H² / (g T³)
    其中 H = 有效波高, T = 波周期, a = H/2, 深水色散 k = ω²/g.
    方向 = 波浪传播方向 (Open-Meteo wave_direction 即传播方向).

数据源: Open-Meteo Marine API (零注册免费):
    https://marine-api.open-meteo.com/v1/marine        (近期 + 16 天预报)
    https://historical-marine-api.open-meteo.com/v1/marine  (历史)
    逐小时 wave_height / wave_direction / wave_period.

设计 (与 wind_era5 一致):
    - 以区域中心取小网格 (默认 ±2°, 1° 步长), 一次 API 调用拉全网格.
    - 提供 stokes_uv_fn(lat, lon, t): 双线性空间 + 线性时间插值.
    - 端点自动选择: 时间窗触及近 5 天/未来 → Forecast Marine API,
      否则 Historical Marine API.
    - 网络失败抛 RuntimeError, 由调用方降级 (Stokes 项置零).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

MARINE_FORECAST = "https://marine-api.open-meteo.com/v1/marine"
MARINE_HISTORICAL = "https://historical-marine-api.open-meteo.com/v1/marine"
DEFAULT_TIMEOUT_S = 30.0
G = 9.81  # m/s²


def stokes_speed_ms(wave_height_m, wave_period_s) -> np.ndarray:
    """深水表层 Stokes 漂移速度幅值: u_s = 4π³ H² / (g T³).

    Args:
        wave_height_m: 有效波高 H (m)
        wave_period_s: 波周期 T (s)
    Returns:
        速度幅值 (m/s), 非法输入 (H<=0 或 T<=0) 为 0.
    """
    H = np.asarray(wave_height_m, dtype=np.float64)
    T = np.asarray(wave_period_s, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = 4.0 * np.pi**3 * H**2 / (G * T**3)
    return np.where((H > 0) & (T > 0) & np.isfinite(u), u, 0.0)


def _compass_to_uv(speed, direction_deg):
    """罗盘方向 (北 0°, 顺时针, 传播去向) → (u 东向, v 北向)."""
    theta = np.deg2rad(np.asarray(direction_deg, dtype=np.float64))
    s = np.asarray(speed, dtype=np.float64)
    return s * np.sin(theta), s * np.cos(theta)


class StokesDriftGrid:
    """一次拉取的 Stokes 漂移网格. u/v 形状 (nlat, nlon, ntime)."""

    def __init__(self, lat, lon, time, u, v):
        self.lat = np.asarray(lat, dtype=np.float64)  # 升序
        self.lon = np.asarray(lon, dtype=np.float64)  # 升序
        self.time = np.asarray(time, dtype=np.float64)  # unix seconds
        self.u = np.asarray(u, dtype=np.float64)
        self.v = np.asarray(v, dtype=np.float64)

    def sample(self, lat_q, lon_q, t_q):
        """双线性空间 + 线性时间插值. 输入可为标量或数组."""
        lat_q = np.atleast_1d(np.asarray(lat_q, dtype=np.float64))
        lon_q = np.atleast_1d(np.asarray(lon_q, dtype=np.float64))
        t_q = np.atleast_1d(np.asarray(t_q, dtype=np.float64))

        # 时间索引 (线性插值, 越界 clamp)
        t_idx = np.interp(t_q, self.time, np.arange(len(self.time)))
        t0 = np.clip(np.floor(t_idx).astype(int), 0, len(self.time) - 2)
        t1 = t0 + 1
        wt = np.clip(t_idx - t0, 0.0, 1.0)

        # 空间索引 (双线性, 越界 clamp)
        y_idx = np.interp(lat_q, self.lat, np.arange(len(self.lat)))
        x_idx = np.interp(lon_q, self.lon, np.arange(len(self.lon)))
        y0 = np.clip(np.floor(y_idx).astype(int), 0, len(self.lat) - 2)
        y1 = y0 + 1
        x0 = np.clip(np.floor(x_idx).astype(int), 0, len(self.lon) - 2)
        x1 = x0 + 1
        wy = np.clip(y_idx - y0, 0.0, 1.0)
        wx = np.clip(x_idx - x0, 0.0, 1.0)

        def _interp(arr):
            def bilinear(ti):
                c00 = arr[y0, x0, ti]
                c01 = arr[y0, x1, ti]
                c10 = arr[y1, x0, ti]
                c11 = arr[y1, x1, ti]
                top = c00 * (1 - wx) + c01 * wx
                bot = c10 * (1 - wx) + c11 * wx
                return top * (1 - wy) + bot * wy

            return bilinear(t0) * (1 - wt) + bilinear(t1) * wt

        return _interp(self.u), _interp(self.v)


def _build_grid_coords(lat: float, lon: float, radius_deg: float, step_deg: float):
    """以 (lat, lon) 为中心生成规则网格坐标 (升序)."""
    n = int(np.floor(radius_deg / step_deg))
    lats = np.clip([lat + i * step_deg for i in range(-n, n + 1)], -89.9, 89.9)
    lons = np.sort(
        ((np.array([lon + i * step_deg for i in range(-n, n + 1)]) + 180) % 360) - 180
    )
    return np.asarray(lats), lons


def fetch_stokes_drift(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> StokesDriftGrid:
    """拉取以 (lat, lon) 为中心的逐小时 Stokes 漂移网格.

    cache_dir/use_cache: 本地 NetCDF 归档缓存 (AY, 真实数据可复现).
    Raises:
        RuntimeError: 网络/解析失败 (调用方应降级, Stokes 项置零)
    """
    import pandas as pd

    # ---- 归档缓存 (AY): 同窗口命中 → 逐位复现, 不触网 ----
    cache_path = None
    if cache_dir is not None:
        from .forcing_cache import grid_key, load_grid_nc

        cache_path = Path(cache_dir) / grid_key(
            "stokes", lat, lon, start_unix, end_unix, radius_deg, step_deg
        )
        if use_cache and cache_path.exists():
            hit = load_grid_nc(cache_path)
            if hit is not None:
                print(f"[stokes] 使用缓存 {cache_path.name}")
                return StokesDriftGrid(**hit)

    lats, lons = _build_grid_coords(lat, lon, radius_deg, step_deg)
    start_date = pd.Timestamp(start_unix, unit="s").strftime("%Y-%m-%d")
    end_date = pd.Timestamp(end_unix, unit="s").strftime("%Y-%m-%d")

    grid_lats, grid_lons = np.meshgrid(lats, lons, indexing="ij")
    lat_str = ",".join(f"{v:.4f}" for v in grid_lats.ravel())
    lon_str = ",".join(f"{v:.4f}" for v in grid_lons.ravel())

    # 端点选择: 近期/未来 → Forecast Marine API; 历史 → Historical Marine API
    now_unix = pd.Timestamp.now(tz="UTC").timestamp()
    use_forecast = end_unix > (now_unix - 5 * 24 * 3600)
    base_url = MARINE_FORECAST if use_forecast else MARINE_HISTORICAL

    params = {
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": "wave_height,wave_direction,wave_period",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - 统一降级
        raise RuntimeError(f"Open-Meteo Marine fetch failed: {e}") from e

    if isinstance(payload, dict):
        payload = [payload]

    n_points = len(lats) * len(lons)
    if len(payload) != n_points:
        raise RuntimeError(
            f"Open-Meteo Marine returned {len(payload)} points, expected {n_points}"
        )

    times_iso = payload[0]["hourly"]["time"]
    time_unix = (
        pd.to_datetime(times_iso, utc=True)
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype(np.float64)
    )
    n_time = len(time_unix)

    u = np.zeros((len(lats), len(lons), n_time))
    v = np.zeros((len(lats), len(lons), n_time))
    for k, point in enumerate(payload):
        i, j = divmod(k, len(lons))
        hourly = point.get("hourly", {})
        hs = hourly.get("wave_height")
        tp = hourly.get("wave_period")
        dr = hourly.get("wave_direction")
        if hs is None or tp is None or dr is None:
            continue
        speed = stokes_speed_ms(
            np.asarray(hs, dtype=np.float64), np.asarray(tp, dtype=np.float64)
        )
        uu, vv = _compass_to_uv(speed, dr)
        u[i, j, : len(uu)] = np.nan_to_num(uu)
        v[i, j, : len(vv)] = np.nan_to_num(vv)

    if cache_path is not None:
        from .forcing_cache import save_grid_nc

        save_grid_nc(cache_path, lats, lons, time_unix, u, v)
    return StokesDriftGrid(lat=lats, lon=lons, time=time_unix, u=u, v=v)


def make_stokes_uv_fn(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
):
    """构造可传给 advect_2d 的 Stokes 函数 fn(lat, lon, t) -> (u_ms, v_ms).

    内部拉取一次波浪网格并缓存于闭包. 网络失败时抛 RuntimeError.
    cache_dir/use_cache: 透传归档缓存 (AY, 真实数据可复现).
    """
    grid = fetch_stokes_drift(
        lat,
        lon,
        start_unix,
        end_unix,
        radius_deg=radius_deg,
        step_deg=step_deg,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    def stokes_uv_fn(lat_q, lon_q, t_q):
        return grid.sample(lat_q, lon_q, t_q)

    return stokes_uv_fn
