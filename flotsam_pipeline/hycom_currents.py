"""
hycom_currents — 近实时 1/12° 洋流接入 (HYCOM / ESPC-D-V02)
=============================================================

把预测系统的海流 forcing 从 ECCO 1° 月气候态升级为 **HYCOM 1/12° (~9 km)
近实时分析 + 8 天预报**, 空间分辨率提升一个量级, 且时间上是"现在".

数据源: ESPC-D-V02 "Best Time Series" FMRC (Fleet Numerical
Meteorology and Oceanography Center, 经 HYCOM.org 免费发布):
    https://tds.hycom.org/thredds/dodsC/FMRC_ESPC-D-V02_uv3z/
        FMRC_ESPC-D-V02_uv3z_best.ncd
    - 1/12° 全球, 3 小时步长, 表层 water_u / water_v (m/s)
    - 时间覆盖: 最近分析 (~现在) + 8 天预报
    - OpenDAP, 零注册免费

设计 (务实取舍):
    - 只拉预测所需的 **时间窗 + 空间子集 + 表层**, 避免全量下载
      (全量 16 天全球约数 GB; 子集后仅数十 MB).
    - 时间解码手工完成: 数据集里的 `tau` 变量 (hours since analysis)
      会让 xarray 的 decode_times 报错, 故 decode_times=False 后自行解析.
    - 经度从 HYCOM 的 [0,360) 归一到 [-180,180), 与 ECCO/管线一致.
    - 拉取结果缓存为本地 NetCDF, 重复运行零网络开销.
    - 输出 xarray.Dataset (U, V, lat, lon, time), 可直接喂给
      包内 numpy_advector.CurrentField2D.

与 ECCO 的关系: 两者都产出签名一致的 CurrentField2D, 可在管线里互换.
ECCO = 离线历史气候态 (零网络, 快); HYCOM = 近实时高分辨率 (需网络).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import CurrentField2D  # 内核叶子模块, 无回环

# ESPC-D-V02 表层流 "Best Time Series" (自动取最新预报运行)
ESPC_BEST_URL = (
    "https://tds.hycom.org/thredds/dodsC/"
    "FMRC_ESPC-D-V02_uv3z/FMRC_ESPC-D-V02_uv3z_best.ncd"
)
# GLBy0.08/expt_93.0 — GOFS 3.1 全球 1/12° 历史分析 (NRL), 2018-12 至 2024-09,
# 3 小时. 用于对历史浮标轨迹做预测验证 (需与浮标时刻匹配的流场).
GLBY008_URL = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0"
DEFAULT_TIMEOUT_S = 60.0

# 归档 NetCDF 流的契约标识 (唯一来源; 之前是内联字面量, 消费方无从引用).
CURRENTS_SCHEMA = "flotsam.currents/v1"


def _decode_hycom_time(time_var) -> np.ndarray:
    """手工解码 HYCOM 时间轴 → unix seconds.

    time.attrs['units'] 形如 'hours since 2026-08-07 12:00:00.000 UTC',
    values 是相对该基准的小时数. (不用 xarray decode_times, 因为同数据集
    的 tau 变量单位 'hours since analysis' 无法被默认日历解码.)
    """
    units = time_var.attrs.get("units", "")
    m = re.match(r"(\w+)\s+since\s+(.+)", units)
    if not m:
        raise ValueError(f"无法解析时间单位: {units!r}")
    unit, ref_str = m.group(1).lower(), m.group(2).strip()
    # 去掉尾部时区标记 (UTC/Z), pandas 按 naive UTC 解析
    ref_str = re.sub(r"\s*(UTC|Z)\s*$", "", ref_str, flags=re.I)
    ref_unix = pd.Timestamp(ref_str).timestamp()
    scale = {"hours": 3600.0, "hour": 3600.0, "minutes": 60.0, "seconds": 1.0}
    if unit not in scale:
        raise ValueError(f"不支持的时间单位: {unit!r}")
    return ref_unix + np.asarray(time_var.values, dtype=np.float64) * scale[unit]


def _norm_lon_180(lon: np.ndarray) -> np.ndarray:
    """[0,360) → [-180,180)."""
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0


def fetch_hycom_currents(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    start_unix: float | None = None,
    duration_h: float = 96.0,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    url: str = ESPC_BEST_URL,
    verbose: bool = False,
) -> xr.Dataset:
    """拉取区域 + 时间窗内的 HYCOM 表层流, 返回 CurrentField2D 兼容 Dataset.

    Args:
        lon_min, lon_max, lat_min, lat_max: 区域边界 (度, lon ∈ [-180,180))
        start_unix: 起始时刻 (unix seconds); None = 用数据集中最接近"现在"
            且向后仍有 duration_h 覆盖的时刻
        duration_h: 需要的向后时长 (小时)
        cache_dir: 缓存目录; 给定且 use_cache 时优先读/写本地 NetCDF
        use_cache: 是否使用缓存
        url: OpenDAP 数据地址
        verbose: 打印进度

    Returns:
        xr.Dataset: 变量 U, V (time, lat, lon); 坐标 lon ∈ [-180,180) 升序,
        lat 升序, time 为 datetime64. 陆地格为 NaN.

    Raises:
        RuntimeError: 网络/数据不可用 (调用方应降级回 ECCO)
    """
    import sys
    import time as _time

    # ---- 缓存键: 区域 + 时间窗 + 数据源 ----
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = (
            f"hycom_{lon_min:.2f}_{lon_max:.2f}_{lat_min:.2f}_{lat_max:.2f}"
            f"_{int(start_unix) if start_unix else 'latest'}_{int(duration_h)}h.nc"
        )
        cache_path = cache_dir / key
        if use_cache and cache_path.exists():
            if verbose:
                print(f"[hycom] 使用缓存 {cache_path.name}")
            return xr.open_dataset(cache_path)

    # ---- 打开远端数据集 (不解码时间, tau 变量会报错) ----
    try:
        ds = xr.open_dataset(url, decode_times=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"HYCOM OpenDAP 打开失败: {e}") from e

    try:
        time_unix = _decode_hycom_time(ds["time"])
        t_end_data = time_unix[-1]

        # ---- 确定起始时刻 ----
        if start_unix is None:
            now = pd.Timestamp.now(tz="UTC").timestamp()
            # 最接近 now 且向后仍有 duration_h 数据的时刻
            latest_ok = t_end_data - duration_h * 3600
            start_unix = min(now, latest_ok)
        # 对齐到数据集里最近的时刻
        i0 = int(np.argmin(np.abs(time_unix - start_unix)))
        start_unix = float(time_unix[i0])

        # 需要的时长覆盖 [start, start+duration]
        i1 = int(np.searchsorted(time_unix, start_unix + duration_h * 3600))
        i1 = min(max(i1, i0 + 2), len(time_unix))  # 至少 2 个时刻

        # ---- 空间子集: 把请求 lon 归一到 HYCOM 的 [0,360) ----
        hlon_min = (lon_min + 360.0) % 360.0
        hlon_max = (lon_max + 360.0) % 360.0
        if hlon_max < hlon_min:  # 跨越 0/360 边界 — 区域场景不支持, 提示
            raise RuntimeError(
                "请求区域跨越经度 0/360 边界, 当前版本不支持 (请拆分区域)"
            )

        # 注意: 该 FMRC 数据集的时间维命名不稳定 — 历史上 water_u 用 'time'
        # 而 water_v 用 'time1' (同单位同长度, FMRC 遗留); 2026-08 起服务端
        # 又统一回 'time'. 不硬编码: 逐变量探测其时间维名, 切片后统一 rename.
        spat = dict(lat=slice(lat_min, lat_max), lon=slice(hlon_min, hlon_max))
        u_da_raw = ds["water_u"].sel(**spat)
        v_da_raw = ds["water_v"].sel(**spat)

        def _slice_time(da, cand=("time", "time1")):
            for c in cand:
                if c in da.dims:
                    out = da.isel(depth=0, **{c: slice(i0, i1)})
                    return out.rename({c: "time"}) if c != "time" else out
            raise RuntimeError(f"water_u/v 无可识别时间维 (dims={da.dims})")

        u_da = _slice_time(u_da_raw)
        v_da = _slice_time(v_da_raw)

        if u_da.sizes.get("lat", 0) < 2 or u_da.sizes.get("lon", 0) < 2:
            raise RuntimeError(
                f"HYCOM 子集过小 (lat={u_da.sizes.get('lat')}, "
                f"lon={u_da.sizes.get('lon')}); 检查区域边界"
            )

        if verbose:
            print(
                f"[hycom] 拉取子集: {u_da.sizes['time']} 时刻 × "
                f"{u_da.sizes['lat']} lat × {u_da.sizes['lon']} lon ..."
            )
        t0 = _time.time()
        u = u_da.load().astype(np.float32)
        v = v_da.load().astype(np.float32)
        if verbose:
            print(f"[hycom] 下载完成, 耗时 {_time.time() - t0:.1f}s")

        # ---- 组装干净的 Dataset ----
        lon_out = _norm_lon_180(u_da["lon"].values)
        lat_out = u_da["lat"].values.astype(np.float64)
        time_out = (
            pd.to_datetime(time_unix[i0:i1], unit="s")
            .tz_localize(None)
            .to_numpy()
            .astype("datetime64[s]")
        )

        # 经度归一后可能乱序 (跨 -180/180 时), 排序对齐
        order = np.argsort(lon_out)
        lon_out = lon_out[order]
        u = u[:, :, order]
        v = v[:, :, order]

        out = xr.Dataset(
            {
                "U": (["time", "lat", "lon"], u.values.astype(np.float64)),
                "V": (["time", "lat", "lon"], v.values.astype(np.float64)),
            },
            coords={"lon": lon_out, "lat": lat_out, "time": time_out},
            attrs={
                "source": "HYCOM ESPC-D-V02 (1/12 deg, 3-hourly, near-real-time)",
                "fetch_time": pd.Timestamp.now(tz="UTC").isoformat(),
            },
        )

        if cache_path is not None:
            out.to_netcdf(cache_path)
            if verbose:
                print(f"[hycom] 已缓存 → {cache_path.name}")
        return out

    finally:
        ds.close()


def fetch_hycom_historical(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    start_unix: float,
    duration_h: float,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    url: str = GLBY008_URL,
    verbose: bool = False,
) -> xr.Dataset:
    """拉取 GLBy0.08 历史分析流场 (2018-12 至 2024-09), 用于浮标验证.

    与 fetch_hycom_currents 的区别: 这是历史存档 (非近实时), start_unix
    必须显式给定且落在存档窗口内; water_u/water_v 共用 'time' 维
    (无 ESPC 的 time/time1 分裂问题).

    Args:
        lon_min, lon_max, lat_min, lat_max: 区域边界 (度, lon ∈ [-180,180))
        start_unix: 起始时刻 (unix seconds, 必须在存档窗口内)
        duration_h: 向后时长 (小时)
        cache_dir, use_cache: 本地 NetCDF 缓存
        url: OpenDAP 数据地址
        verbose: 打印进度

    Returns:
        xr.Dataset: 变量 U, V (time, lat, lon), 与 fetch_hycom_currents 同格式

    Raises:
        RuntimeError: 网络/数据不可用, 或时刻超出存档窗口
    """
    import time as _time

    # ---- 缓存键 ----
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = (
            f"glby_{lon_min:.2f}_{lon_max:.2f}_{lat_min:.2f}_{lat_max:.2f}"
            f"_{int(start_unix)}_{int(duration_h)}h.nc"
        )
        cache_path = cache_dir / key
        if use_cache and cache_path.exists():
            if verbose:
                print(f"[hycom-hist] 使用缓存 {cache_path.name}")
            return xr.open_dataset(cache_path)

    try:
        ds = xr.open_dataset(url, decode_times=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"GLBy0.08 OpenDAP 打开失败: {e}") from e

    try:
        time_unix = _decode_hycom_time(ds["time"])
        t0_data, t1_data = time_unix[0], time_unix[-1]
        if not (t0_data <= start_unix <= t1_data):
            raise RuntimeError(
                f"start_unix {start_unix:.0f} 超出 GLBy0.08 存档窗口 "
                f"[{t0_data:.0f}, {t1_data:.0f}]"
            )

        i0 = int(np.argmin(np.abs(time_unix - start_unix)))
        start_unix = float(time_unix[i0])
        i1 = int(np.searchsorted(time_unix, start_unix + duration_h * 3600))
        i1 = min(max(i1, i0 + 2), len(time_unix))

        # 空间子集: 归一到 [0,360)
        hlon_min = (lon_min + 360.0) % 360.0
        hlon_max = (lon_max + 360.0) % 360.0
        if hlon_max < hlon_min:
            raise RuntimeError("请求区域跨越经度 0/360 边界, 当前版本不支持")

        spat = dict(lat=slice(lat_min, lat_max), lon=slice(hlon_min, hlon_max))
        u_da = ds["water_u"].sel(**spat).isel(depth=0, time=slice(i0, i1))
        v_da = ds["water_v"].sel(**spat).isel(depth=0, time=slice(i0, i1))

        if u_da.sizes.get("lat", 0) < 2 or u_da.sizes.get("lon", 0) < 2:
            raise RuntimeError(
                f"GLBy0.08 子集过小 (lat={u_da.sizes.get('lat')}, "
                f"lon={u_da.sizes.get('lon')}); 检查区域边界"
            )

        if verbose:
            print(
                f"[hycom-hist] 拉取子集: {u_da.sizes['time']} 时刻 × "
                f"{u_da.sizes['lat']} lat × {u_da.sizes['lon']} lon ..."
            )
        t0 = _time.time()
        u = u_da.load().astype(np.float32)
        v = v_da.load().astype(np.float32)
        if verbose:
            print(f"[hycom-hist] 下载完成, 耗时 {_time.time() - t0:.1f}s")

        lon_out = _norm_lon_180(u_da["lon"].values)
        lat_out = u_da["lat"].values.astype(np.float64)
        time_out = (
            pd.to_datetime(time_unix[i0:i1], unit="s")
            .tz_localize(None)
            .to_numpy()
            .astype("datetime64[s]")
        )

        order = np.argsort(lon_out)
        lon_out = lon_out[order]
        u = u[:, :, order]
        v = v[:, :, order]

        out = xr.Dataset(
            {
                "U": (["time", "lat", "lon"], u.values.astype(np.float64)),
                "V": (["time", "lat", "lon"], v.values.astype(np.float64)),
            },
            coords={"lon": lon_out, "lat": lat_out, "time": time_out},
            attrs={
                "source": "HYCOM GLBy0.08/expt_93.0 GOFS 3.1 (1/12 deg, 3-hourly, "
                "historical analysis 2018-12 to 2024-09)",
                "fetch_time": pd.Timestamp.now(tz="UTC").isoformat(),
            },
        )

        if cache_path is not None:
            out.to_netcdf(cache_path)
            if verbose:
                print(f"[hycom-hist] 已缓存 → {cache_path.name}")
        return out

    finally:
        ds.close()


def load_current_field(
    source: str = "hycom",
    bbox: tuple[float, float, float, float] = (121.0, 125.0, 29.5, 33.0),
    start_unix: float | None = None,
    duration_h: float = 96.0,
    cache_dir: str | Path | None = None,
    verbose: bool = False,
):
    """统一入口: 返回 CurrentField2D.

    Args:
        source: "hycom" (近实时 1/12°, 需网络) 或 "ecco" (离线气候态,
            读 simulation_output/aligned_currents_2d.nc)
        bbox: (lon_min, lon_max, lat_min, lat_max)
        start_unix, duration_h: 时间窗 (仅 hycom 用)
        cache_dir: hycom 缓存目录

    Returns:
        (CurrentField2D, source_used)
    """
    from .numpy_advector import CurrentField2D  # noqa: E402

    if source == "hycom":
        lon_min, lon_max, lat_min, lat_max = bbox
        ds = fetch_hycom_currents(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            start_unix=start_unix,
            duration_h=duration_h,
            cache_dir=cache_dir,
            verbose=verbose,
        )
        return CurrentField2D(ds), "hycom"

    if source == "glorys":
        # AJ2: CMEMS GLORYS12 — 需 copernicusmarine 安装+登录, 失败抛
        # RuntimeError 由调用方降级 (与 hycom 同一约定)
        from .cmems_currents import load_glorys_field

        return load_glorys_field(
            bbox, start_unix=start_unix, duration_h=duration_h, cache_dir=cache_dir
        )

    if source == "ecco":
        import os

        repo_root = Path(__file__).parent.parent
        # FLOTSAM_ECCO_NC 可覆盖默认路径 (一键部署挂载小体量合成样例场)
        nc = Path(
            os.environ.get(
                "FLOTSAM_ECCO_NC",
                repo_root / "simulation_output" / "aligned_currents_2d.nc",
            )
        )
        if not nc.exists():
            raise RuntimeError(
                f"缺少 ECCO 流场 {nc}; 请运行 web_demo/run_pipeline.py 生成, "
                f"或 python -m flotsam_pipeline.sample_data 生成合成样例场, "
                f"或设 FLOTSAM_ECCO_NC 指向任意 (time, lat, lon) U/V NetCDF"
            )
        return CurrentField2D(xr.open_dataset(nc)), "ecco"

    raise ValueError(f"未知流场源: {source!r} (可选 'hycom' | 'glorys' | 'ecco')")


def save_current_field_nc(field, path: str | Path, region_name: str = "") -> None:
    """把 CurrentField2D 归档为 NetCDF (currents.nc), 供离线反向溯源 (W18).

    反向积分需要与正向同一份流场; 运行归档时把流场落盘, 控制台之后
    无需重拉 HYCOM 即可对任意观测点做 backtrack + 源归因.

    Args:
        field: CurrentField2D (U/V 已转置为 (time, lat, lon))
        path: 输出 .nc 路径
        region_name: 写入 attrs 的区域名 (可选)
    """
    time_dt = pd.to_datetime(field.time, unit="s").to_numpy().astype("datetime64[s]")
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], field.U),
            "V": (["time", "lat", "lon"], field.V),
        },
        coords={
            "lon": field.lon,
            "lat": field.lat,
            "time": time_dt,
        },
        attrs={
            "schema": CURRENTS_SCHEMA,
            "region": region_name,
            "interpolation": field.interpolation,
        },
    )
    ds.to_netcdf(path)


class TrackField(NamedTuple):
    """按轨迹集取回的历史流场, 连同它自己的覆盖范围.

    调用方 (战役模块) 还要用同一份 bbox 与时间窗去取历史风 — 让它重新算一遍
    既重复又可能与流场窗口错位, 所以这里把流场和它的窗口一起返回.
    """

    field: CurrentField2D
    bbox: tuple[float, float, float, float]  # lon_min, lon_max, lat_min, lat_max
    t0: float
    t1: float


def field_for_tracks(
    tracks,
    forecast_h: float,
    *,
    margin_deg: float = 1.5,
    trailing_h: float = 6.0,
    cache_dir=None,
    verbose: bool = False,
    fetch=None,
) -> TrackField:
    """覆盖"所有轨迹起点 + forecast_h"的历史 HYCOM 流场.

    三条战役路径 (validation_campaign 的两条, drogue_campaign / drogue_windage)
    原先各自手写同一段: 全部轨迹点取 bbox 外扩 1.5 度, 时间窗取
    [min(t_start), max(t_start) + (forecast_h + 6h)], 再 fetch + CurrentField2D.
    边距与尾部余量 (trailing_h: 覆盖预报终点的插值余量) 是同一组常数 —
    现在只有这里一份.

    Args:
        tracks: 带 .lon / .lat 数组与 .t_start 的对象序列 (DrifterTrack)
        forecast_h: 预报时长 (h)
        margin_deg: 空间外扩 (度)
        trailing_h: 时间窗尾部余量 (h)
        fetch: 注入点 (测试 monkeypatch 用); 缺省走本模块 fetch_hycom_historical
    """
    fetch = fetch or fetch_hycom_historical
    lons = np.concatenate([np.asarray(t.lon, dtype=float) for t in tracks])
    lats = np.concatenate([np.asarray(t.lat, dtype=float) for t in tracks])
    bbox = (
        float(lons.min()) - margin_deg,
        float(lons.max()) + margin_deg,
        float(lats.min()) - margin_deg,
        float(lats.max()) + margin_deg,
    )
    t0 = min(t.t_start for t in tracks)
    t1 = max(t.t_start for t in tracks) + (forecast_h + trailing_h) * 3600.0
    ds = fetch(*bbox, t0, (t1 - t0) / 3600.0, cache_dir=cache_dir, verbose=verbose)
    return TrackField(field=CurrentField2D(ds), bbox=bbox, t0=t0, t1=t1)


def load_current_field_nc(path: str | Path):
    """从归档 NetCDF 重建 CurrentField2D (save_current_field_nc 的逆).

    Returns:
        CurrentField2D (bilinear 插值, 与在线运行一致)
    """
    from .numpy_advector import CurrentField2D  # noqa: E402

    return CurrentField2D(xr.open_dataset(path), interpolation="bilinear")
