"""
⑲ dynamic_basins — 动力学盆地划分 / 拉格朗日归趋图 (N3: W17 升级)
====================================================================

W17 的跨盆地输运用**几何 bbox** 划分盆地 — 与流场无关, 不能反映真实
输运边界. 本模块用**拉格朗日方法**把域划分为**动力学盆地**: 在每个网格
单元放一个示踪粒子, 正向平流 (含 W10 概率搁浅) horizon 时长, 按**最终
归趋**给每个单元打上盆地标签 — 得到一张"这片海域的水/塑料最终去哪"的
**归趋图 (fate map)**.

盆地分类 (与 W10 三态对齐, 常量值 FLOATING=0/BEACHED=1/EXITED=2):
    FLOATING (0): 粒子仍在海上漂浮 (未搁浅未出界)
    BEACHED  (1): 粒子在 horizon 内搁浅 (冲上岸)
    EXITED   (2): 粒子出界/无效

这是**动力学**划分: 盆地边界由流场 + 海岸 + 搁浅物理决定, 不是人为
bbox. 同一盆地的单元共享归趋; 盆地边界近似拉格朗日输运屏障.

与 W17 的关系: fate map 给出每个单元的归趋; `fate_map_summary` 统计各
盆地份额. 若需 W17 的 origin→dest 矩阵, 可把 fate map 的盆地标签作为
dest 分类喂给输运统计 (见 basin_transport_from_fate_map).

诚实边界
--------
- 每单元**单个示踪粒子** (无扩散/无集合) — 刻画平均归趋, 不刻画单元内
  弥散; 加扩散会让边界模糊 (真实如此), 本模块给出确定性骨架.
- 盆地分类是**三态归趋**, 不做更细的空间聚类 (如把 FLOATING 再按终点
  位置分亚盆地) — 那是后续工作.
- 搁浅/再悬浮沿用 W10 常数假设.
- 这是**正向**归趋图; 反向 (从某岸反推来源) 用 backtrack 模块.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .beaching import BEACHED, EXITED, FLOATING, advect_with_beaching


@dataclass
class FateMap:
    """拉格朗日归趋图: 每个网格单元一个动力学盆地标签.

    Attributes:
        lon, lat: 网格坐标 (1D)
        basin_id: (nlat, nlon) int8 盆地标签 (BEACHED/EXITED/FLOATING);
            陆地单元 (流场 NaN) 为 -1 (不参与)
        end_lon, end_lat: (nlat, nlon) 示踪粒子终点位置 (陆地为 NaN)
        meta: 参数与统计
    """

    lon: np.ndarray
    lat: np.ndarray
    basin_id: np.ndarray
    end_lon: np.ndarray
    end_lat: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def ocean_mask(self) -> np.ndarray:
        """参与划分的海洋单元 (basin_id >= 0)."""
        return self.basin_id >= 0


def build_fate_map(
    field,
    bbox: tuple[float, float, float, float],
    grid_res_deg: float = 0.25,
    horizon_days: float = 30.0,
    dt_s: float = 6 * 3600.0,
    p_beach: float = 0.5,
    p_resuspend: float = 0.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    seed: int = 42,
    start_unix: float | None = None,
) -> FateMap:
    """在 bbox 内逐格放示踪粒子 → 正向平流 (含搁浅) → 归趋图.

    Args:
        field: 流场 (CurrentField2D)
        bbox: (lon_min, lon_max, lat_min, lat_max) 划分域
        grid_res_deg: 归趋图网格分辨率 (度)
        horizon_days: 平流时长 (天)
        dt_s: 积分步长 (秒)
        p_beach, p_resuspend, windage, wind_uv_fn, stokes_uv_fn, seed:
            透传 advect_with_beaching
        start_unix: 释放/起始时刻 (unix seconds); None = field.time[0]
            (默认行为不变). 时变风函数 (如季节风) 需要它锚定季节相位
            (H1: 季节化动力学归趋图).

    Returns:
        FateMap (每单元盆地标签 + 终点位置)
    """
    import pandas as pd
    import xarray as xr

    lon_min, lon_max, lat_min, lat_max = bbox
    glon = np.arange(lon_min, lon_max + grid_res_deg / 2, grid_res_deg)
    glat = np.arange(lat_min, lat_max + grid_res_deg / 2, grid_res_deg)
    LON, LAT = np.meshgrid(glon, glat)  # (nlat, nlon)
    nlon, nlat = len(glon), len(glat)

    # 展平为粒子; 陆地单元 (流场 NaN) 也先放粒子, 平流后按 in_ocean 判 -1
    x0 = LON.ravel().astype(np.float64)
    y0 = LAT.ravel().astype(np.float64)
    n = len(x0)

    # 标记初始即陆地的单元 (in_ocean 为假) → 不参与
    in_ocean0 = field.in_ocean_2d(x0, y0)

    start_time = float(field.time[0]) if start_unix is None else float(start_unix)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", x0),
            "lat": ("p_id", y0),
            "release_date": ("p_id", np.full(
                n, pd.Timestamp(start_time, unit="s").to_datetime64())),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )

    num_timesteps = int(horizon_days * 86400.0 / dt_s)
    res = advect_with_beaching(
        field, p0, start_time,
        dt=dt_s, num_timesteps=num_timesteps, save_every=num_timesteps,
        p_beach=p_beach, p_resuspend=p_resuspend,
        windage=windage, wind_uv_fn=wind_uv_fn, stokes_uv_fn=stokes_uv_fn,
        seed=seed,
    )

    end_lon = res.lon[:, -1]
    end_lat = res.lat[:, -1]
    state_final = res.state[:, -1]
    exited = res.exit_code != 0

    # 盆地标签: 出界 > 搁浅 > 漂浮; 初始陆地 → -1
    basin = np.full(n, FLOATING, dtype=np.int8)
    basin[state_final == BEACHED] = BEACHED
    basin[exited] = EXITED
    basin[~in_ocean0] = -1

    return FateMap(
        lon=glon,
        lat=glat,
        basin_id=basin.reshape(nlat, nlon),
        end_lon=end_lon.reshape(nlat, nlon),
        end_lat=end_lat.reshape(nlat, nlon),
        meta={
            "bbox": list(bbox),
            "grid_res_deg": grid_res_deg,
            "horizon_days": horizon_days,
            "dt_s": dt_s,
            "p_beach": p_beach,
            "p_resuspend": p_resuspend,
            "windage": windage,
            "n_ocean_cells": int(in_ocean0.sum()),
            "honest_boundary": (
                "one tracer per cell, no diffusion/ensemble; three-state fate, "
                "no sub-basin spatial clustering; constant p_beach/p_resuspend"
            ),
        },
    )


def fate_map_summary(fate_map: FateMap) -> dict:
    """归趋图 → 各盆地单元数与份额 (占海洋单元).

    Returns:
        {"beached": {"cells": n, "fraction": f}, "exited": {...},
         "floating": {...}, "n_ocean": N}
    """
    ocean = fate_map.ocean_mask
    n_ocean = int(ocean.sum())
    out = {"n_ocean": n_ocean}
    for name, code in (("beached", BEACHED), ("exited", EXITED),
                       ("floating", FLOATING)):
        cnt = int(np.sum(ocean & (fate_map.basin_id == code)))
        out[name] = {
            "cells": cnt,
            "fraction": cnt / n_ocean if n_ocean else 0.0,
        }
    return out


def basin_labels_at(
    fate_map: FateMap,
    lon: np.ndarray,
    lat: np.ndarray,
) -> np.ndarray:
    """最近邻查询: 给定坐标 → 归趋图盆地标签 (int8).

    对每个点取最近网格单元的 basin_id. 陆地/无效单元返回 -1; 域外点
    被 clip 到边缘单元 (与既有 basin_transport_from_fate_map 行为一致).
    H2 季节动力学输运用它把粒子终点/释放点归到动力学盆地.

    Args:
        fate_map: build_fate_map 结果
        lon, lat: 查询坐标 (度), 同形状

    Returns:
        (n,) int8 盆地标签 (BEACHED/EXITED/FLOATING, 陆地 -1)
    """
    olon = np.asarray(lon, dtype=np.float64)
    olat = np.asarray(lat, dtype=np.float64)
    xi = np.clip(np.round((olon - fate_map.lon[0]) /
                          (fate_map.lon[1] - fate_map.lon[0])).astype(int),
                 0, len(fate_map.lon) - 1)
    yi = np.clip(np.round((olat - fate_map.lat[0]) /
                          (fate_map.lat[1] - fate_map.lat[0])).astype(int),
                 0, len(fate_map.lat) - 1)
    return fate_map.basin_id[yi, xi]


def basin_transport_from_fate_map(
    fate_map: FateMap,
    origin_lon: np.ndarray,
    origin_lat: np.ndarray,
) -> dict:
    """把释放点归到归趋图盆地, 统计 origin→dest 份额.

    对每个释放点, 用最近邻网格单元的 basin_id 作为其 dest (动力学盆地).
    这是 W17 几何输运矩阵的**动力学版本**: dest 由流场归趋决定.

    Args:
        fate_map: build_fate_map 结果
        origin_lon, origin_lat: 释放点坐标 (度)

    Returns:
        {"dest_counts": {盆地名: n}, "dest_fractions": {盆地名: f},
         "n_points": N, "n_unassigned": n}  未分配 = 落在陆地/域外单元.
    """
    olon = np.asarray(origin_lon, dtype=np.float64)
    n = len(olon)

    basin_at = basin_labels_at(fate_map, olon, origin_lat)

    name_by_code = {BEACHED: "beached", EXITED: "exited", FLOATING: "floating"}
    counts = {"beached": 0, "exited": 0, "floating": 0}
    n_unassigned = 0
    for b in basin_at:
        if b < 0:
            n_unassigned += 1
        else:
            counts[name_by_code[int(b)]] += 1

    assigned = n - n_unassigned
    return {
        "dest_counts": counts,
        "dest_fractions": {k: (v / assigned if assigned else 0.0)
                           for k, v in counts.items()},
        "n_points": n,
        "n_unassigned": n_unassigned,
    }
