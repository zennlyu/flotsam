"""
⑦b recovery_siting — 回收选址升级 (W9)
========================================

升级 recovery.py 的"只平流每区质心"为三个更物理的选址手段:

1. **全区粒子平流 → 汇聚密度场 argmax** (`convergence_intercept`):
   把回收区内**所有已确认格** (按密度加权) 作为粒子前向平流 horizon,
   终点落格成汇聚密度场, 取其 argmax 为拦截点. 相比质心平流:
   质心只是分布的一阶矩, 在剪切/汇聚流场里, 真正该布拦截器的位置是
   **质量汇聚处**, 不是质心漂移处.

2. **FTLE 场 (有限时间李雅普诺夫指数)** (`ftle_field`):
   FTLE 脊线 = 拉格朗日拟序结构 (LCS) = 物质输运的汇聚/分离带.
   高 FTLE 处相邻粒子在有限时间内被强烈拉伸/汇聚, 是被动拦截的
   天然候选带. 用流图 (flow map) 的 Jacobian 最大奇异值计算:
       FTLE(x0) = (1/|T|) ln sqrt(λ_max(F^T F)),  F = ∂φ_T/∂x0
   (Haller 2015; Shadden et al. 2005). 纯 numpy 有限差分, 无额外依赖.

3. **拦截点不确定性椭圆** (`intercept_uncertainty_ellipse`):
   给定一组拦截点样本 (如 W3 集合各成员的拦截点), 返回协方差椭圆的
   半长/半短轴 (km) 与朝向 — 把"拦截点是个点"升级为"拦截点是个区域".

诚实边界:
- FTLE 用中心差分近似流图 Jacobian, 扰动尺度 δ 需远小于流场特征尺度;
  边界格用单侧差分 (精度降一阶). 高 FTLE 数值依赖 δ 与 T 的选取,
  跨参数比较需谨慎 (返回 meta 记录 δ/T).
- 汇聚密度场继承平流内核精度 (区域尺度 ~15-25 km); 拦截点不确定性
  椭圆只反映**样本离散度**, 不含模型结构误差.
- 本模块只产出选址建议 (规划层), 不控制任何真实回收装置
  (与 recovery.py 的诚实边界一致).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import advect_2d  # noqa: E402

KM_PER_DEG = 111.32


def _advect_points(
    field,
    lons: np.ndarray,
    lats: np.ndarray,
    t_start: float,
    horizon_h: float,
    dt_s: float = 1800.0,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """把一批点沿流场平流 horizon, 返回终点 (lon, lat) 数组.

    搁浅/NaN 粒子回退到最后有效位置 (与 recovery._advect_endpoints 一致).
    零扩散 (选址要确定性).
    """
    n = len(lons)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(int(t_start), unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )
    num_steps = max(1, int(horizon_h * 3600 / dt_s))
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(t_start),
        dt=dt_s,
        num_timesteps=num_steps,
        save_every=num_steps,
        eddy_diffusivity=0.0,
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )
    lon_arr = out.lon.values
    lat_arr = out.lat.values
    end_lon = np.empty(n)
    end_lat = np.empty(n)
    for i in range(n):
        lo, la = float(lon_arr[i, -1]), float(lat_arr[i, -1])
        if np.isnan(lo) or np.isnan(la):
            valid = ~np.isnan(lon_arr[i]) & ~np.isnan(lat_arr[i])
            if valid.any():
                j = int(np.where(valid)[0][-1])
                lo, la = float(lon_arr[i, j]), float(lat_arr[i, j])
            else:
                lo, la = float(lons[i]), float(lats[i])
        end_lon[i], end_lat[i] = lo, la
    return end_lon, end_lat


# ============================================================
# 1. 全区粒子平流 → 汇聚密度场 → 拦截点
# ============================================================
def convergence_intercept(
    field,
    cells: list[tuple[int, int, float]],
    dist_lon: np.ndarray,
    dist_lat: np.ndarray,
    t_start: float,
    horizon_h: float = 24.0,
    grid_res_deg: float | None = None,
    windage: float = 0.0,
    wind_uv_fn=None,
) -> dict:
    """回收区全格粒子前向平流 → 汇聚密度场 → argmax 拦截点.

    Args:
        field: 流场 (CurrentField2D)
        cells: [(lat_idx, lon_idx, density_weight)] 回收区内已确认格
        dist_lon, dist_lat: 分布场网格坐标 (cells 索引对应)
        t_start: 平流起始时刻 (unix seconds)
        horizon_h: 前向平流时长
        grid_res_deg: 汇聚场网格分辨率; None = 分布场格距
        windage, wind_uv_fn: 风漂 (透传)

    Returns:
        dict: intercept_lon/lat (argmax), convergence_lon/lat (汇聚密度场),
              convergence_density (归一化), n_particles, drift_km
    """
    if not cells:
        raise ValueError("cells 为空, 无法选址")
    if grid_res_deg is None:
        grid_res_deg = (
            float(abs(dist_lat[1] - dist_lat[0])) if len(dist_lat) > 1 else 0.1
        )

    lons = np.array([float(dist_lon[xi]) for _, xi, _ in cells])
    lats = np.array([float(dist_lat[yi]) for yi, _, _ in cells])
    weights = np.array([w for _, _, w in cells], dtype=np.float64)
    wsum = weights.sum()
    if wsum <= 0:
        raise ValueError("cells 权重全零")
    weights = weights / wsum

    end_lon, end_lat = _advect_points(
        field,
        lons,
        lats,
        t_start,
        horizon_h,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )

    # 汇聚密度场: 终点落格 (权重加权)
    lon_min, lon_max = float(end_lon.min()), float(end_lon.max())
    lat_min, lat_max = float(end_lat.min()), float(end_lat.max())
    # 外扩一格避免边界粒子贴边
    pad = grid_res_deg
    glon = np.arange(lon_min - pad, lon_max + pad + grid_res_deg / 2, grid_res_deg)
    glat = np.arange(lat_min - pad, lat_max + pad + grid_res_deg / 2, grid_res_deg)
    density = np.zeros((len(glat), len(glon)))
    xi = np.clip(
        np.round((end_lon - glon[0]) / grid_res_deg).astype(int), 0, len(glon) - 1
    )
    yi = np.clip(
        np.round((end_lat - glat[0]) / grid_res_deg).astype(int), 0, len(glat) - 1
    )
    np.add.at(density, (yi, xi), weights)
    s = density.sum()
    if s > 0:
        density = density / s

    # argmax 拦截点
    am = int(np.argmax(density))
    ay, ax = divmod(am, len(glon))
    ilo, ila = float(glon[ax]), float(glat[ay])

    # 质心 (对照) 与漂移距离
    clon = float(np.average(lons, weights=weights))
    clat = float(np.average(lats, weights=weights))
    drift = _haversine(clat, clon, ila, ilo)

    return {
        "intercept_lon": ilo,
        "intercept_lat": ila,
        "centroid_lon": clon,
        "centroid_lat": clat,
        "convergence_lon": glon,
        "convergence_lat": glat,
        "convergence_density": density,
        "n_particles": len(cells),
        "drift_km": drift,
        "horizon_h": horizon_h,
    }


def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


# ============================================================
# 2. FTLE 场 (LCS 汇聚带指标)
# ============================================================
def ftle_field(
    field,
    lon: np.ndarray,
    lat: np.ndarray,
    t_start: float,
    horizon_h: float = 24.0,
    delta_deg: float | None = None,
    dt_s: float = 1800.0,
) -> dict:
    """计算 FTLE 场 (有限时间李雅普诺夫指数, 1/h 单位).

    在每个格点放 4 个扰动粒子 (±δ 经/纬) 平流 horizon, 用中心差分
    估计流图 Jacobian F = ∂φ_T/∂x0 (局部 km 坐标), FTLE = (1/T) ln σ_max(F).
    边界格用单侧差分. 高 FTLE = 强拉伸/汇聚带 (LCS 脊线).

    Args:
        field: 流场
        lon, lat: 计算 FTLE 的网格
        t_start: 起始时刻
        horizon_h: 积分时长 T
        delta_deg: 扰动尺度; None = 网格最小间距的一半
        dt_s: 平流步长

    Returns:
        dict: ftle (nlat, nlon), lon, lat, delta_deg, horizon_h
    """
    nlat, nlon = len(lat), len(lon)
    if delta_deg is None:
        dlon = float(abs(np.diff(lon)).mean()) if nlon > 1 else 0.1
        dlat = float(abs(np.diff(lat)).mean()) if nlat > 1 else 0.1
        delta_deg = min(dlon, dlat) / 2

    # 所有格点 + 4 扰动, 一次性平流 (向量化)
    LON, LAT = np.meshgrid(lon, lat)
    base_lon = LON.ravel()
    base_lat = LAT.ravel()
    n = len(base_lon)

    # 扰动: +dlon, -dlon, +dlat, -dlat
    offsets = [
        (delta_deg, 0.0),
        (-delta_deg, 0.0),
        (0.0, delta_deg),
        (0.0, -delta_deg),
    ]
    all_lon = np.concatenate([base_lon] + [base_lon + o[0] for o in offsets])
    all_lat = np.concatenate([base_lat] + [base_lat + o[1] for o in offsets])

    end_lon, end_lat = _advect_points(field, all_lon, all_lat, t_start, horizon_h, dt_s)

    # 拆回: 基准 + 4 扰动
    def split(arr):
        return (
            arr[:n],
            arr[n : 2 * n],
            arr[2 * n : 3 * n],
            arr[3 * n : 4 * n],
            arr[4 * n : 5 * n],
        )

    b_lon, px_lon, mx_lon, py_lon, my_lon = split(end_lon)
    b_lat, px_lat, mx_lat, py_lat, my_lat = split(end_lat)

    coslat = np.cos(np.deg2rad(base_lat))

    # 局部 km 坐标差分 (以基准终点为原点)
    def dkm(lo, la):
        dx = (lo - b_lon) * KM_PER_DEG * coslat
        dy = (la - b_lat) * KM_PER_DEG
        return dx, dy

    dx_px, dy_px = dkm(px_lon, px_lat)
    dx_mx, dy_mx = dkm(mx_lon, mx_lat)
    dx_py, dy_py = dkm(py_lon, py_lat)
    dx_my, dy_my = dkm(my_lon, my_lat)

    # 初始扰动在局部 km 的尺度
    d0x = delta_deg * KM_PER_DEG * coslat  # 经向扰动 (km)
    d0y = delta_deg * KM_PER_DEG  # 纬向扰动 (km)

    # Jacobian 列: ∂φ/∂x0 ≈ (φ(x0+δx)−φ(x0−δx)) / (2δx)
    # 中心差分; 若任一侧 NaN (搁浅) 退化为单侧
    F11 = np.where(
        np.isfinite(dx_px) & np.isfinite(dx_mx),
        (dx_px - dx_mx) / np.maximum(2 * d0x, 1e-9),
        np.where(
            np.isfinite(dx_px),
            dx_px / np.maximum(d0x, 1e-9),
            dx_mx / np.maximum(d0x, 1e-9),
        ),
    )
    F21 = np.where(
        np.isfinite(dy_px) & np.isfinite(dy_mx),
        (dy_px - dy_mx) / np.maximum(2 * d0x, 1e-9),
        np.where(
            np.isfinite(dy_px),
            dy_px / np.maximum(d0x, 1e-9),
            dy_mx / np.maximum(d0x, 1e-9),
        ),
    )
    F12 = np.where(
        np.isfinite(dx_py) & np.isfinite(dx_my),
        (dx_py - dx_my) / np.maximum(2 * d0y, 1e-9),
        np.where(
            np.isfinite(dx_py),
            dx_py / np.maximum(d0y, 1e-9),
            dx_my / np.maximum(d0y, 1e-9),
        ),
    )
    F22 = np.where(
        np.isfinite(dy_py) & np.isfinite(dy_my),
        (dy_py - dy_my) / np.maximum(2 * d0y, 1e-9),
        np.where(
            np.isfinite(dy_py),
            dy_py / np.maximum(d0y, 1e-9),
            dy_my / np.maximum(d0y, 1e-9),
        ),
    )

    # σ_max(F) = sqrt(λ_max(F^T F)), 2x2 解析
    a = F11 * F11 + F21 * F21
    b = F11 * F12 + F21 * F22
    c = F12 * F12 + F22 * F22
    tr = a + c
    det = a * c - b * b
    disc = np.sqrt(np.clip((tr / 2) ** 2 - det, 0, None))
    lam_max = tr / 2 + disc
    sigma_max = np.sqrt(np.clip(lam_max, 1e-12, None))

    T_h = horizon_h
    ftle = np.log(np.clip(sigma_max, 1e-12, None)) / max(T_h, 1e-9)
    ftle = np.where(np.isfinite(ftle), ftle, 0.0)

    return {
        "ftle": ftle.reshape(nlat, nlon),
        "lon": lon,
        "lat": lat,
        "delta_deg": delta_deg,
        "horizon_h": horizon_h,
    }


# ============================================================
# 3. 拦截点不确定性椭圆
# ============================================================
def intercept_uncertainty_ellipse(
    intercept_lons: np.ndarray,
    intercept_lats: np.ndarray,
) -> dict:
    """拦截点样本 (如集合各成员) → 协方差椭圆.

    Returns:
        dict: center_lon/lat, semi_major_km, semi_minor_km, orientation_deg
              (朝向自正东逆时针), n_samples
    """
    lons = np.asarray(intercept_lons, dtype=np.float64)
    lats = np.asarray(intercept_lats, dtype=np.float64)
    if len(lons) < 2:
        raise ValueError("至少需 2 个样本才能估计椭圆")
    if len(lons) != len(lats):
        raise ValueError("lon/lat 样本数不一致")

    lat0 = float(lats.mean())
    lon0 = float(lons.mean())
    coslat = np.cos(np.deg2rad(lat0))
    x = (lons - lon0) * KM_PER_DEG * coslat
    y = (lats - lat0) * KM_PER_DEG

    cov = np.cov(np.stack([x, y], axis=1).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    lam_major, lam_minor = eigvals[order]
    v_major = eigvecs[:, order[0]]

    # 2σ 椭圆半轴 (覆盖 ~86% 二维高斯质量)
    semi_major = float(2.0 * np.sqrt(max(lam_major, 0.0)))
    semi_minor = float(2.0 * np.sqrt(max(lam_minor, 0.0)))
    orientation = float(np.rad2deg(np.arctan2(v_major[1], v_major[0])))

    return {
        "center_lon": lon0,
        "center_lat": lat0,
        "semi_major_km": semi_major,
        "semi_minor_km": semi_minor,
        "orientation_deg": orientation,
        "n_samples": len(lons),
    }
