"""
stokes_cmems — CMEMS 波浪产品的 Stokes 漂移接入 (AK1, 001_027)
===============================================================

Stokes 三级降级链的第二级 (正式业务路径):

    1. Open-Meteo Marine (零注册, stokes_drift.py)
    2. CMEMS 波浪 NRT VSDX/VSDY ← 本模块 (需免费登录)
    3. 风查表近似 (stokes_fallback.py, AH2)

CMEMS 波浪产品直接输出表层 Stokes 漂移分量 (VSDX/VSDY), 无需从
波高/周期推导 — 与 Open-Meteo 的深水规则波近似相比是**更正式**的
来源 (谱积分产品). 网格采样复用 stokes_drift.StokesDriftGrid
(双线性空间 + 线性时间插值, 已有测试覆盖).

依赖: copernicusmarine (EUPL-1.2, 调用不受传染); 免费注册后
`copernicusmarine login`.

诚实边界:
- 数据集 ID 以 CMEMS 目录为准; 新版门户改名时用参数覆盖
- 本模块真实凭据路径以 skip 测试标注 (无凭据环境无法端到端验证)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .stokes_drift import StokesDriftGrid

# GLORYS 波浪 NRT (001_027 目录号); 新门户如改名可用参数覆盖
# 2024+ 新目录 ID (旧 cmems_obs-wav_glo_phy-wav_nrt_012deg_3h 已下线);
# VSDX/VSDY 谱积分 Stokes 产品, 近实时分析预报 1/12° 3h
WAVE_DATASET_ID = "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i"


def _open_cmems(**kwargs):
    """隔离 copernicusmarine 依赖 (测试 monkeypatch 点 + 缺安装指引)."""
    try:
        import copernicusmarine
    except ImportError as e:  # noqa: BLE001
        raise RuntimeError(
            "copernicusmarine 未安装 (pip install copernicusmarine); "
            "首次使用需 copernicusmarine login (免费注册)"
        ) from e
    return copernicusmarine.open_dataset(**kwargs)


def grid_from_cmems_ds(ds: xr.Dataset) -> StokesDriftGrid:
    """VSDX/VSDY Dataset → StokesDriftGrid (纯函数, 离线可测).

    经度 [0,360) → [-180,180) 并升序; 时间 → unix seconds.
    """
    lon = ((np.asarray(ds.lon.values, dtype=np.float64) + 180.0) % 360.0) - 180.0
    lat = np.asarray(ds.lat.values, dtype=np.float64)
    lon_order = np.argsort(lon)
    lat_order = np.argsort(lat)

    vsdx = (
        ds["VSDX"]
        .transpose("time", "lat", "lon")
        .values[:, lat_order, :][:, :, lon_order]
    )
    vsdy = (
        ds["VSDY"]
        .transpose("time", "lat", "lon")
        .values[:, lat_order, :][:, :, lon_order]
    )
    time_unix = (
        pd.to_datetime(np.asarray(ds.time.values), utc=True)
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype(np.float64)
    )
    return StokesDriftGrid(
        lat=lat[lat_order],
        lon=lon[lon_order],
        time=time_unix,
        # StokesDriftGrid 约定 u/v 形状 (nlat, nlon, ntime)
        u=np.nan_to_num(vsdx).transpose(1, 2, 0),
        v=np.nan_to_num(vsdy).transpose(1, 2, 0),
    )


def fetch_wave_stokes_cmems(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
    dataset_id: str = WAVE_DATASET_ID,
) -> StokesDriftGrid:
    """拉取以 (lat, lon) 为中心的波浪 Stokes 网格 (需 CMEMS 登录).

    Raises:
        RuntimeError: 工具箱缺失 / 未登录 / 服务异常 (带注册指引).
    """
    n = int(np.floor(radius_deg / step_deg))
    lats = [lat + i * step_deg for i in range(-n, n + 1)]
    lons = [((lon + i * step_deg + 180) % 360) - 180 for i in range(-n, n + 1)]
    start_dt = pd.Timestamp(start_unix, unit="s").to_pydatetime()
    end_dt = pd.Timestamp(end_unix, unit="s").to_pydatetime()
    try:
        raw = _open_cmems(
            dataset_id=dataset_id,
            variables=["VSDX", "VSDY"],
            minimum_latitude=min(lats),
            maximum_latitude=max(lats),
            minimum_longitude=min(lons),
            maximum_longitude=max(lons),
            start_datetime=start_dt,
            end_datetime=end_dt,
        )
    except Exception as e:  # noqa: BLE001 - 统一带指引降级
        raise RuntimeError(
            f"CMEMS 波浪拉取失败 ({e}); 免费注册后执行 copernicusmarine login"
        ) from e
    return grid_from_cmems_ds(raw)


def make_stokes_uv_fn_cmems(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    radius_deg: float = 2.0,
    step_deg: float = 1.0,
):
    """构造可传给 advect_2d 的 Stokes 函数 fn(lat, lon, t) -> (u_ms, v_ms).

    与 stokes_drift.make_stokes_uv_fn 同签名同语义 — resolve_stokes
    二级降级可直接替换.
    """
    grid = fetch_wave_stokes_cmems(
        lat,
        lon,
        start_unix,
        end_unix,
        radius_deg=radius_deg,
        step_deg=step_deg,
    )

    def stokes_uv_fn(lat_q, lon_q, t_q):
        return grid.sample(lat_q, lon_q, t_q)

    return stokes_uv_fn
