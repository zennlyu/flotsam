"""
cmems_currents — CMEMS GLORYS12 流场接入 (AJ2, 001_030)
=========================================================

GLORYS12: 哥白尼海洋环境监测服务 (CMEMS) 的全球 1/12° 再分析/近实时
流场产品, 分辨率与 HYCOM 同量级但物理一致性更好 (数据同化方案不同,
可作 HYCOM 的**独立对照源** — 双源交叉验证是业务化预报的基本要求).

依赖: copernicusmarine 工具箱 (EUPL-1.2; pip 调用不受传染, 见
docs/ecosystem_evaluation.md §5). 首次使用需免费注册账号并执行:

    copernicusmarine login

设计 (与 hycom_currents 一致的降级链):
    load_current_field(source="glorys") → 拉取失败抛 RuntimeError,
    由调用方决定降级 (HYCOM / ECCO).

归一化 (normalize_glorys, 纯函数离线可测):
    - uo/vo → U/V; 维度重排为 (time, lat, lon); 表层切片
    - 经度 [0,360) → [-180,180) 并升序 (CurrentField2D 约定)

诚实边界:
    - GLORYS12 是日平均产品 (再分析) 或 1h 近实时 — 时间分辨率与
      HYCOM 3h 不同, 对照时注意口径;
    - 本模块未经真实凭据端到端验证的部分以 skip 测试标注.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# GLORYS12 reanalysis daily, 表层 uo/vo (总流速).
# 2024+ 新目录 ID — 注意两个陷阱:
#   ① 旧 cmems_rean_glo_phy_my_012deg_3Ddaily 已下线;
#   ② cmems_obs-mob_glo_phy_my_0.125deg_P1D-m 的 ugo/vgo 是纯地转流
#      (thermal wind, 缺 Ekman/风生项), 不能用于漂移模拟 — 必须用本
#      mod_glo_phy_my 数据集的 uo/vo (eastward/northward_sea_water_velocity).
# 近实时替代: cmems_mod_glo_phy_anfc_0.083deg_P1D-m (滚动窗)
GLORYS_DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"

DEFAULT_TIMEOUT_S = 120.0


def normalize_glorys(ds: xr.Dataset) -> xr.Dataset:
    """CMEMS 原始 Dataset → CurrentField2D 兼容 Dataset (纯函数).

    步骤: uo/vo→U/V → depth 取表层 → 维度重排 (time,lat,lon) →
    经度 [0,360)→[-180,180) → 经纬度升序排序. 数值不改动.

    维度名兼容: 真实工具箱返回 CF 名 latitude/longitude, 离线合成
    fixture 常用 lat/lon — 两者都接受 (真实凭据测试抓出的缺口).
    """
    out = ds.rename({"uo": "U", "vo": "V"})
    if "depth" in out.U.dims:
        out = out.isel(depth=0)
    cf_to_short = {"latitude": "lat", "longitude": "lon"}
    rename = {
        cf: short
        for cf, short in cf_to_short.items()
        if cf in out.dims or cf in out.coords
    }
    if rename:
        out = out.rename(rename)
    # 统一维度顺序
    out = out.transpose("time", "lat", "lon")
    # [0,360) → [-180,180)
    lon = ((np.asarray(out.lon.values, dtype=np.float64) + 180.0) % 360.0) - 180.0
    lat = np.asarray(out.lat.values, dtype=np.float64)
    lon_order = np.argsort(lon)
    lat_order = np.argsort(lat)
    out = out.isel(lon=lon_order, lat=lat_order)
    out = out.assign_coords(lon=lon[lon_order], lat=lat[lat_order])
    return out


def fetch_glorys_currents(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    start_unix: float | None = None,
    duration_h: float = 96.0,
    dataset_id: str = GLORYS_DATASET_ID,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = False,
) -> xr.Dataset:
    """拉取区域 + 时间窗内的 GLORYS12 表层流 (需 CMEMS 账号登录).

    Returns:
        xr.Dataset: 变量 U, V (time, lat, lon); 坐标约定同 CurrentField2D.

    Raises:
        RuntimeError: 工具箱未安装 / 未登录 / 服务异常 (调用方降级).
    """
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = (
            f"glorys_{lon_min:.2f}_{lon_max:.2f}_{lat_min:.2f}_{lat_max:.2f}"
            f"_{int(start_unix) if start_unix else 'latest'}_{int(duration_h)}h.nc"
        )
        cache_path = cache_dir / key
        if use_cache and cache_path.exists():
            if verbose:
                print(f"[glorys] 使用缓存 {cache_path.name}")
            return xr.open_dataset(cache_path)

    try:
        import copernicusmarine
    except ImportError as e:  # noqa: BLE001
        raise RuntimeError(
            "copernicusmarine 未安装 (pip install copernicusmarine); "
            "首次使用需 copernicusmarine login (免费注册)"
        ) from e

    if start_unix is None:
        start_unix = pd.Timestamp.now(tz="UTC").timestamp() - 2 * 86400
    start_dt = pd.Timestamp(start_unix, unit="s")
    end_dt = start_dt + pd.Timedelta(hours=duration_h)

    try:
        raw = copernicusmarine.open_dataset(
            dataset_id=dataset_id,
            minimum_longitude=lon_min % 360.0,
            maximum_longitude=lon_max % 360.0,
            minimum_latitude=lat_min,
            maximum_latitude=lat_max,
            start_datetime=start_dt.to_pydatetime(),
            end_datetime=end_dt.to_pydatetime(),
            variables=["uo", "vo"],
            minimum_depth=0.0,
            maximum_depth=1.0,
        )
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"CMEMS open_dataset 失败: {e}") from e

    ds = normalize_glorys(raw)
    if cache_path is not None:
        ds.to_netcdf(cache_path)
        if verbose:
            print(f"[glorys] 缓存已写 {cache_path.name}")
    return ds


def load_glorys_field(
    bbox: tuple[float, float, float, float],
    start_unix: float | None = None,
    duration_h: float = 96.0,
    cache_dir: str | Path | None = None,
):
    """GLORYS12 → CurrentField2D (供 load_current_field source='glorys')."""
    from .numpy_advector import CurrentField2D

    lon_min, lon_max, lat_min, lat_max = bbox
    ds = fetch_glorys_currents(
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        start_unix=start_unix,
        duration_h=duration_h,
        cache_dir=cache_dir,
    )
    time_unix = (
        pd.to_datetime(ds.time.values, utc=True)
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype(np.float64)
    )
    ds = ds.assign_coords(time=pd.to_datetime(time_unix, unit="s").values)
    return CurrentField2D(ds, interpolation="bilinear"), "glorys"
