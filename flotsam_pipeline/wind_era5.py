"""
真实 ERA5 风场接入 (Open-Meteo Archive API)
=============================================

把 web demo 的风漂 forcing 从"气候态解析近似"升级为**真实 ERA5 再分析风**.

数据源: Open-Meteo Historical Weather API
    https://open-meteo.com/en/docs/historical-weather-api
    - 底层为 ECMWF ERA5 (0.25°, 逐小时, 1940 至今)
    - 零注册、无需 API key, 直接 REST 调用
    - 许可: 非商业免费 (商业化需购买许可或改用 cdsapi)

设计 (v0.2 首版, 务实取舍):
    - 以释放点为中心取一个小网格 (默认 ±2°, 1° 步长 → 5x5=25 点),
      一次 API 调用拉全网格的逐小时 10m U/V 风.
    - 提供 wind_uv_fn(lat, lon, t): 双线性空间插值 + 线性时间插值.
      粒子漂移时能取到所在位置、所在时刻的真实风.
    - 网络失败时抛异常, 由调用方 (app.py) 降级回气候态风.

与 wind_climate.py 的关系:
    两者都提供签名一致的 wind_uv_fn(lat, lon, t) -> (u_ms, v_ms),
    可在 advect_2d 里互换. climate 版稳态、零依赖、永不失败;
    era5 版真实、需网络. 参考 docs/ecosystem_evaluation.md §2.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEOUT_S = 30.0
# ERA5 再分析有 ~5 天发布延迟; 比这更新的时间窗改用 Forecast API
ARCHIVE_LATENCY_S = 5 * 24 * 3600


@dataclass
class Era5WindGrid:
    """一次拉取的 ERA5 风场网格. u/v 形状 (nlat, nlon, ntime)."""

    lat: np.ndarray  # (nlat,) 升序
    lon: np.ndarray  # (nlon,) 升序
    time: np.ndarray  # (ntime,) unix seconds
    u: np.ndarray  # (nlat, nlon, ntime) m/s, 东向为正
    v: np.ndarray  # (nlat, nlon, ntime) m/s, 北向为正

    def sample(self, lat_q, lon_q, t_q):
        """双线性空间 + 线性时间插值. 输入可为标量或数组."""
        lat_q = np.atleast_1d(np.asarray(lat_q, dtype=np.float64))
        lon_q = np.atleast_1d(np.asarray(lon_q, dtype=np.float64))
        t_q = np.atleast_1d(np.asarray(t_q, dtype=np.float64))

        # ---- 时间索引 (线性插值, 越界 clamp) ----
        t_idx = np.interp(t_q, self.time, np.arange(len(self.time)))
        t0 = np.clip(np.floor(t_idx).astype(int), 0, len(self.time) - 2)
        t1 = t0 + 1
        wt = np.clip(t_idx - t0, 0.0, 1.0)

        # ---- 空间索引 (双线性, 越界 clamp) ----
        y_idx = np.interp(lat_q, self.lat, np.arange(len(self.lat)))
        x_idx = np.interp(lon_q, self.lon, np.arange(len(self.lon)))
        y0 = np.clip(np.floor(y_idx).astype(int), 0, len(self.lat) - 2)
        y1 = y0 + 1
        x0 = np.clip(np.floor(x_idx).astype(int), 0, len(self.lon) - 2)
        x1 = x0 + 1
        wy = np.clip(y_idx - y0, 0.0, 1.0)
        wx = np.clip(x_idx - x0, 0.0, 1.0)

        def _interp(arr):
            # 逐时间层做双线性, 再沿时间线性混合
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
    lats = np.array([lat + i * step_deg for i in range(-n, n + 1)])
    lons = np.array([lon + i * step_deg for i in range(-n, n + 1)])
    lats = np.clip(lats, -89.9, 89.9)
    lons = ((lons + 180) % 360) - 180  # 归一化到 [-180, 180)
    lons = np.sort(lons)
    return lats, lons


def fetch_era5_wind(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Era5WindGrid:
    """拉取以 (lat, lon) 为中心的 ERA5 逐小时风网格.

    Args:
        lat, lon: 释放点 (度)
        start_unix, end_unix: 模拟时间窗 (unix seconds)
        radius_deg, step_deg: 网格半径与步长 (度)
    Returns:
        Era5WindGrid
    Raises:
        RuntimeError: 网络/解析失败 (调用方应降级回气候态风)
    """
    import pandas as pd

    lats, lons = _build_grid_coords(lat, lon, radius_deg, step_deg)
    start_date = pd.Timestamp(start_unix, unit="s").strftime("%Y-%m-%d")
    end_date = pd.Timestamp(end_unix, unit="s").strftime("%Y-%m-%d")

    # Open-Meteo 多点查询: latitude/longitude 逗号分隔成对传入
    lat_str = ",".join(f"{v:.4f}" for v in lats)
    lon_str = ",".join(f"{v:.4f}" for v in lons)
    # 网格点是 lat x lon 的笛卡尔积, 按 (lat 外, lon 内) 顺序展开
    grid_lats, grid_lons = np.meshgrid(lats, lons, indexing="ij")
    lat_str = ",".join(f"{v:.4f}" for v in grid_lats.ravel())
    lon_str = ",".join(f"{v:.4f}" for v in grid_lons.ravel())

    # 端点选择: ERA5 再分析 (Archive) 有 ~5 天发布延迟. 若请求时间窗触及
    # 近 5 天或未来 (如 HYCOM 近实时场景), 改用 Forecast API (best_match 模型,
    # 覆盖近 ~3 个月历史 + 16 天预报), 否则 Archive 会返回 400.
    now_unix = pd.Timestamp.now(tz="UTC").timestamp()
    use_forecast = end_unix > (now_unix - ARCHIVE_LATENCY_S)
    base_url = OPEN_METEO_FORECAST if use_forecast else OPEN_METEO_ARCHIVE

    params = {
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": "wind_u_component_10m,wind_v_component_10m",
        "start_date": start_date,
        "end_date": end_date,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    if not use_forecast:
        params["models"] = "era5"  # Forecast API 不接受 models 参数
    url = f"{base_url}?{urllib.parse.urlencode(params)}"

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - 统一降级
        raise RuntimeError(f"Open-Meteo ERA5 fetch failed: {e}") from e

    # 多点返回 list, 单点返回 dict — 统一成 list
    if isinstance(payload, dict):
        payload = [payload]

    n_points = len(lats) * len(lons)
    if len(payload) != n_points:
        raise RuntimeError(
            f"Open-Meteo returned {len(payload)} points, expected {n_points}"
        )

    # 解析时间轴 (以第一个点为准)
    times_iso = payload[0]["hourly"]["time"]
    time_unix = (
        pd.to_datetime(times_iso, utc=True)
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype(np.float64)
    )
    n_time = len(time_unix)

    u = np.full((len(lats), len(lons), n_time), np.nan)
    v = np.full((len(lats), len(lons), n_time), np.nan)
    for k, point in enumerate(payload):
        i, j = divmod(k, len(lons))
        hourly = point.get("hourly", {})
        uu = hourly.get("wind_u_component_10m")
        vv = hourly.get("wind_v_component_10m")
        if uu is None or vv is None:
            continue
        u[i, j, : len(uu)] = np.asarray(uu, dtype=np.float64)
        v[i, j, : len(vv)] = np.asarray(vv, dtype=np.float64)

    # 缺测填 0 (ERA5 陆地点也有风, 缺测多为 API 边界)
    u = np.nan_to_num(u, nan=0.0)
    v = np.nan_to_num(v, nan=0.0)

    return Era5WindGrid(lat=lats, lon=lons, time=time_unix, u=u, v=v)


def make_era5_wind_fn(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
):
    """构造可传给 advect_2d 的风函数 fn(lat, lon, t) -> (u_ms, v_ms).

    内部拉取一次 ERA5 网格并缓存于闭包. 网络失败时抛 RuntimeError.
    """
    grid = fetch_era5_wind(
        lat, lon, start_unix, end_unix, radius_deg=radius_deg, step_deg=step_deg
    )

    def wind_uv_fn(lat_q, lon_q, t_q):
        u, v = grid.sample(lat_q, lon_q, t_q)
        return u, v

    return wind_uv_fn
