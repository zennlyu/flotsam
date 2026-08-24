"""
sample_data — 合成样例流场生成器 (W19 一键部署)
=================================================

真实 ECCO 气候态流场 (aligned_currents_2d.nc) 约 78 MB 且被 .gitignore
排除 (不入库), 干净克隆/容器里没有它. 本模块生成一个**小体量合成样例
流场**, 让一键部署在**无网络、无大文件**的情况下也能跑通完整闭环
(预测 → 巡航 → 同化 → 报告 → 回收) 并渲染控制台.

合成场设计 (长江口区域, 物理上合理但非真实):
- 网格: 120.5-125.5°E × 29-33.5°N, 0.1° (覆盖 yangtze bbox + 缓冲)
- 海岸线: lon < coast(lat) 为陆地 (NaN), 模拟苏北-长江口-杭州湾岸线
- 流场: 沿岸流 (南向) + 离岸 Ekman 分量 + 一个中尺度涡, 量级 0.1-0.5 m/s
- 时间: 3 天逐日 (稳态背景, 供平流/回溯/演化复用)

诚实边界: 这是**演示用合成场**, 不代表真实东海环流; 生产运行请用
`--currents hycom` (近实时) 或真实 ECCO. 生成器只负责让闭环可离线跑通.

用法:
    python -m flotsam_pipeline.sample_data            # 写默认样例路径
    FLOTSAM_ECCO_NC=/path/sample.nc python -m flotsam_pipeline.sample_data

默认输出 simulation_output/sample_currents.nc (**不覆盖**真实 ECCO 场);
部署时用 FLOTSAM_ECCO_NC 指向它即可让 --currents ecco 读到合成场.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent


def coastline_lon(lat: np.ndarray) -> np.ndarray:
    """岸线经度 (度): 给定纬度, 返回该纬度的海岸位置 (西侧为陆).

    简化岸线: 苏北 (北) 偏东, 长江口凹入, 杭州湾 (南) 再偏东 — 一个
    平滑的 S 形岸线. lon < coastline 视为陆地.
    """
    lat = np.asarray(lat, dtype=np.float64)
    # 基准岸线 121.6°E, 随纬度做 ±0.4° 的 S 形摆动
    return 121.6 + 0.4 * np.sin(np.deg2rad((lat - 31.25) * 40.0))


def build_sample_field(
    lon_min: float = 120.5,
    lon_max: float = 125.5,
    lat_min: float = 29.0,
    lat_max: float = 33.5,
    res: float = 0.1,
    n_days: int = 3,
) -> xr.Dataset:
    """构建合成样例流场 Dataset (U/V, time × lat × lon, 陆地 NaN)."""
    lon = np.arange(lon_min, lon_max + res / 2, res)
    lat = np.arange(lat_min, lat_max + res / 2, res)
    LON, LAT = np.meshgrid(lon, lat)  # (nlat, nlon)

    # ---- 陆地掩码: 岸线以西为陆 ----
    coast = coastline_lon(LAT)
    land = LON < coast

    # ---- 流场: 沿岸流 + 离岸分量 + 中尺度涡 ----
    # 沿岸流: 沿等深线向南 (v<0), 强度离岸衰减
    dist_offshore_deg = np.clip(LON - coast, 0.0, None)
    along = -0.35 * np.exp(-dist_offshore_deg / 1.5)  # 南向沿岸流
    # 离岸 Ekman 分量: 弱东向, 随离岸距离先增后减
    offshore = 0.12 * dist_offshore_deg * np.exp(-dist_offshore_deg / 1.2)
    # 中尺度涡: (123.5, 31.5) 附近的气旋式涡旋
    cx, cy, r_km = 123.5, 31.5, 60.0
    dx_km = (LON - cx) * 111.32 * np.cos(np.deg2rad(cy))
    dy_km = (LAT - cy) * 111.32
    r = np.hypot(dx_km, dy_km)
    theta = np.arctan2(dy_km, dx_km)
    swirl = 0.25 * np.exp(-r / r_km)
    u_eddy = -swirl * np.sin(theta)
    v_eddy = swirl * np.cos(theta)

    U = offshore + u_eddy
    V = along + v_eddy

    # 陆地置 NaN (内核 in_ocean 判定 + 搁浅边界)
    U = np.where(land, np.nan, U)
    V = np.where(land, np.nan, V)

    times = pd.date_range("2015-01-09", periods=n_days, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], np.repeat(U[None, :, :], n_days, axis=0)),
            "V": (["time", "lat", "lon"], np.repeat(V[None, :, :], n_days, axis=0)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
        attrs={
            "title": "Flotsam synthetic sample current field (demo only)",
            "source": "flotsam_pipeline.sample_data (not real ocean data)",
            "note": "Synthetic coastal field for offline one-command deploy",
        },
    )
    return ds


def generate_sample_data(
    out_path: str | Path | None = None, verbose: bool = True
) -> Path:
    """生成合成样例场并写 NetCDF. 返回输出路径.

    out_path 缺省 = $FLOTSAM_ECCO_NC 或 simulation_output/sample_currents.nc
    (独立于真实 ECCO 场 aligned_currents_2d.nc, 不覆盖). 部署时设
    FLOTSAM_ECCO_NC 指向本文件, --currents ecco 即读到合成场.
    """
    if out_path is None:
        out_path = os.environ.get(
            "FLOTSAM_ECCO_NC",
            REPO_ROOT / "simulation_output" / "sample_currents.nc",
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = build_sample_field()
    ds.to_netcdf(out_path)
    if verbose:
        n_land = int(np.isnan(ds.U.isel(time=0)).sum())
        n_total = int(ds.U.isel(time=0).size)
        print(
            f"[sample_data] 合成样例流场已生成 → {out_path}\n"
            f"  网格 {ds.sizes['lon']}×{ds.sizes['lat']}, {ds.sizes['time']} 天, "
            f"陆地格 {n_land}/{n_total} ({100 * n_land / n_total:.0f}%)\n"
            f"  注: 演示用合成场, 非真实环流; 生产请用 --currents hycom"
        )
    return out_path


if __name__ == "__main__":
    generate_sample_data()
