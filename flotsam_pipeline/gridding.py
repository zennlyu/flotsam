"""gridding — 规则 (lat, lon, time) 网格上的取样与网格坐标生成 (单一实现).

两处曾经各写一份完全相同的实现: `wind_era5.Era5WindGrid.sample` 与
`stokes_drift.StokesDriftGrid.sample` 都是「双线性空间插值 + 线性时间插值,
越界 clamp」, 连嵌套的 `_interp`/`bilinear` 都逐字相同; `_build_grid_coords`
也同样两份. 换采样核 (例如改成高阶插值) 时两边必须同步, 而它们各自被不同
的 forcing 路径消费 — 正是最容易只改一边的形状.
"""

from __future__ import annotations

import numpy as np

__all__ = ["build_grid_coords", "sample_series"]


def build_grid_coords(lat: float, lon: float, radius_deg: float, step_deg: float):
    """以 (lat, lon) 为中心生成规则网格坐标 (升序, 经度归一到 [-180, 180)).

    Args:
        lat, lon: 中心点 (度)
        radius_deg: 半径 (度)
        step_deg: 步长 (度)

    Returns:
        (lats, lons) 一维升序数组
    """
    n = int(np.floor(radius_deg / step_deg))
    lats = np.clip([lat + i * step_deg for i in range(-n, n + 1)], -89.9, 89.9)
    lons = np.sort(
        ((np.array([lon + i * step_deg for i in range(-n, n + 1)]) + 180) % 360) - 180
    )
    return np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)


def sample_series(lat_axis, lon_axis, time_axis, values, lat_q, lon_q, t_q):
    """双线性空间 + 线性时间插值 (规则网格, 越界 clamp).

    输入标量或数组均可 (内部 atleast_1d). 返回与查询同形状的插值结果.

    Args:
        lat_axis, lon_axis, time_axis: 一维升序网格坐标
        values: (nlat, nlon, ntime) 场
        lat_q, lon_q, t_q: 查询点 (度 / unix seconds)
    """
    lat_q = np.atleast_1d(np.asarray(lat_q, dtype=np.float64))
    lon_q = np.atleast_1d(np.asarray(lon_q, dtype=np.float64))
    t_q = np.atleast_1d(np.asarray(t_q, dtype=np.float64))

    # 时间索引 (线性插值, 越界 clamp)
    t_idx = np.interp(t_q, time_axis, np.arange(len(time_axis)))
    t0 = np.clip(np.floor(t_idx).astype(int), 0, len(time_axis) - 2)
    t1 = t0 + 1
    wt = np.clip(t_idx - t0, 0.0, 1.0)

    # 空间索引 (双线性, 越界 clamp)
    y_idx = np.interp(lat_q, lat_axis, np.arange(len(lat_axis)))
    x_idx = np.interp(lon_q, lon_axis, np.arange(len(lon_axis)))
    y0 = np.clip(np.floor(y_idx).astype(int), 0, len(lat_axis) - 2)
    y1 = y0 + 1
    x0 = np.clip(np.floor(x_idx).astype(int), 0, len(lon_axis) - 2)
    x1 = x0 + 1
    wy = np.clip(y_idx - y0, 0.0, 1.0)
    wx = np.clip(x_idx - x0, 0.0, 1.0)

    def bilinear(ti):
        c00 = values[y0, x0, ti]
        c01 = values[y0, x1, ti]
        c10 = values[y1, x0, ti]
        c11 = values[y1, x1, ti]
        top = c00 * (1 - wx) + c01 * wx
        bot = c10 * (1 - wx) + c11 * wx
        return top * (1 - wy) + bot * wy

    return bilinear(t0) * (1 - wt) + bilinear(t1) * wt
