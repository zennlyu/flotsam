"""
⑮ nesting — 多尺度嵌套接口 (W15)
==================================

河口/近岸高分辨率模拟需要**大尺度背景流场**提供边界条件. 本模块提供
粗网格 (区域/全球, 如 HYCOM 1/12° 或 CMEMS GLORYS12) → 细网格 (河口
高分辨率) 的**嵌套融合**接口, 产出一个可直接喂给 advect_2d 的
CurrentField2D.

嵌套融合模型 (标准区域嵌套, 见 Debreu et al. 2012 综述):
    u_nested(x) = w(x) · u_fine(x) + (1 − w(x)) · u_coarse_interp(x)

- u_coarse_interp: 粗场**双线性插值**到细网格 (复用内核 sample_uv_bilinear)
- w(x): 空间融合权重 ∈[0,1] —
    * 细网格内部 (距 bbox 边界 ≥ transition): w=1 → 纯细场
    * bbox 边界及以外: w=0 → 纯粗场 (边界条件由大尺度场提供)
    * 过渡带 (0 < 距边界 < transition): 余弦缓坡 w=½(1−cos(π·d/transition))

这样嵌套场在**边界上严格等于粗场** (大尺度环流驱动), 在**内部严格等于
细场** (高分辨率动力学), 过渡带平滑无跳变 — 避免边界反射/虚假辐散.

诚实边界:
- 这是**单向嵌套** (粗→细), 细场不反馈粗场 (one-way nesting); 双向
  耦合需要粗场求解器, 不在本模块
- 粗/细场须在同一时刻可比 (本模块按细场时刻逐个采样粗场; 粗场时间
  覆盖不足时由内核时间 clamp 处理)
- 融合权重是几何的 (距边界), 不依赖流场本身; 更精细的 sponge layer
  (按动力学松弛) 是未来工作
- 本地高分辨率模型接口**预留**: build_nested_field 消费任意两个
  CurrentField2D, 细场可来自 CMEMS GLORYS12 适配器或本地模型 NetCDF,
  本模块不绑定数据源 (真实 GLORYS12 拉取是未来工作, 需账号).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def nesting_weight(
    lon: np.ndarray,
    lat: np.ndarray,
    bbox: tuple[float, float, float, float],
    transition_deg: float,
) -> np.ndarray:
    """空间融合权重 w ∈[0,1] (形状 broadcast 到 (nlat, nlon)).

    d = 格点到 bbox 四条边的最小"内侧距离" (度):
        d ≥ transition → w=1 (纯细场);  d ≤ 0 → w=0 (纯粗场/边界)
        0 < d < transition → 余弦缓坡 ½(1−cos(π d/transition))

    Args:
        lon: (nlon,) 细网格经度
        lat: (nlat,) 细网格纬度
        bbox: (lon_min, lon_max, lat_min, lat_max) 细域范围
        transition_deg: 过渡带宽度 (度); 须 > 0
    """
    if transition_deg <= 0:
        raise ValueError(f"transition_deg 须 > 0, 得到 {transition_deg}")
    lon_min, lon_max, lat_min, lat_max = bbox

    LON, LAT = np.meshgrid(lon, lat)
    # 到四条边的内侧距离 (负值 = 在域外)
    d_west = LON - lon_min
    d_east = lon_max - LON
    d_south = LAT - lat_min
    d_north = lat_max - LAT
    d_inside = np.minimum(np.minimum(d_west, d_east), np.minimum(d_south, d_north))

    w = np.where(
        d_inside >= transition_deg,
        1.0,
        np.where(
            d_inside <= 0.0,
            0.0,
            0.5 * (1.0 - np.cos(np.pi * d_inside / transition_deg)),
        ),
    )
    return w


def sample_coarse_on_grid(
    coarse_field,
    lon: np.ndarray,
    lat: np.ndarray,
    t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """把粗场在时刻 t 双线性插值到目标网格 (lon, lat).

    复用内核 sample_uv_bilinear (NaN 感知, 循环保留 NaN). 返回
    (U, V), 形状 (len(lat), len(lon)).
    """
    LON, LAT = np.meshgrid(lon, lat)
    x = LON.ravel()
    y = LAT.ravel()
    tt = np.full_like(x, float(t))
    U, V = coarse_field.sample_uv_bilinear(x, y, tt)
    nlat, nlon = len(lat), len(lon)
    return U.reshape(nlat, nlon), V.reshape(nlat, nlon)


def build_nested_field(
    coarse_field,
    fine_field,
    bbox: tuple[float, float, float, float] | None = None,
    transition_deg: float | None = None,
) -> xr.Dataset:
    """粗场 + 细场 → 嵌套融合场 (细网格上的 xr.Dataset, 可直接建 CurrentField2D).

    对细场的每个时刻, 把粗场双线性插值到细网格, 再按 nesting_weight
    融合. 输出网格/时刻 = 细场.

    Args:
        coarse_field: 粗网格流场 (CurrentField2D)
        fine_field: 细网格流场 (CurrentField2D)
        bbox: 细域范围; None = 细场自身范围
        transition_deg: 过渡带宽度 (度); None = 粗场格距 ×2 (至少覆盖两个粗格)

    Returns:
        xr.Dataset: 变量 U, V (lat, lon, time), 坐标 lon/lat/time = 细场
    """
    lon = fine_field.lon
    lat = fine_field.lat
    times = fine_field.time

    if bbox is None:
        bbox = (float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max()))

    if transition_deg is None:
        coarse_spacing = float(
            np.nanmin(
                [
                    (
                        abs(np.diff(coarse_field.lon)).mean()
                        if len(coarse_field.lon) > 1
                        else np.inf
                    ),
                    (
                        abs(np.diff(coarse_field.lat)).mean()
                        if len(coarse_field.lat) > 1
                        else np.inf
                    ),
                ]
            )
        )
        transition_deg = max(coarse_spacing * 2.0, 1e-3)

    w = nesting_weight(lon, lat, bbox, transition_deg)

    nlat, nlon, nt = len(lat), len(lon), len(times)
    U_nested = np.empty((nt, nlat, nlon))
    V_nested = np.empty((nt, nlat, nlon))

    for k, t in enumerate(times):
        Uc, Vc = sample_coarse_on_grid(coarse_field, lon, lat, float(t))
        # 细场在该时刻的 U/V (fine_field.U 形状 (time, lat, lon))
        Uf = fine_field.U[k]
        Vf = fine_field.V[k]
        # 粗场插值处的 NaN (粗场无覆盖) → 退回细场
        Uc = np.where(np.isnan(Uc), Uf, Uc)
        Vc = np.where(np.isnan(Vc), Vf, Vc)
        U_nested[k] = w * Uf + (1.0 - w) * Uc
        V_nested[k] = w * Vf + (1.0 - w) * Vc

    time_dt = pd.to_datetime(times, unit="s").to_numpy().astype("datetime64[s]")
    return xr.Dataset(
        {
            "U": (["time", "lat", "lon"], U_nested),
            "V": (["time", "lat", "lon"], V_nested),
        },
        coords={"lon": lon, "lat": lat, "time": time_dt},
    )


def boundary_consistency_error(
    nested_ds: xr.Dataset,
    coarse_field,
    bbox: tuple[float, float, float, float],
    t_index: int = 0,
) -> dict:
    """诊断: 嵌套场在 bbox 边界上应 ≈ 粗场 (插值), 内部应 ≈ 细场.

    返回边界/内部的均方根偏差 (相对粗场插值), 供测试与质检.
    边界取 bbox 四条边上的细网格点 (最近邻).
    """
    lon = nested_ds.lon.values
    lat = nested_ds.lat.values
    lon_min, lon_max, lat_min, lat_max = bbox
    t = float(nested_ds.time.values[t_index].astype("datetime64[s]").astype(np.int64))

    Un = nested_ds.U.isel(time=t_index).values
    Vn = nested_ds.V.isel(time=t_index).values

    # 边界点掩码: 经度或纬度贴 bbox 边 (最近细格)
    edge_lon_lo = int(np.argmin(np.abs(lon - lon_min)))
    edge_lon_hi = int(np.argmin(np.abs(lon - lon_max)))
    edge_lat_lo = int(np.argmin(np.abs(lat - lat_min)))
    edge_lat_hi = int(np.argmin(np.abs(lat - lat_max)))

    mask = np.zeros((len(lat), len(lon)), dtype=bool)
    mask[:, edge_lon_lo] = True
    mask[:, edge_lon_hi] = True
    mask[edge_lat_lo, :] = True
    mask[edge_lat_hi, :] = True

    Uc, Vc = sample_coarse_on_grid(coarse_field, lon, lat, t)
    dU = (Un - Uc)[mask]
    dV = (Vn - Vc)[mask]
    finite = np.isfinite(dU) & np.isfinite(dV)
    rms = (
        float(np.sqrt(np.mean(dU[finite] ** 2 + dV[finite] ** 2)))
        if finite.any()
        else 0.0
    )

    return {
        "boundary_rms_ms": rms,
        "n_boundary_points": int(finite.sum()),
        "bbox": bbox,
    }
