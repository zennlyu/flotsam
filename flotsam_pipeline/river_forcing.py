"""
river_forcing — 降水驱动的河流动态塑料输入
=============================================

河流塑料输入不是恒定的: 降雨 → 地表径流 → 冲刷塑料入河 → 河口排放,
排放强度随降水过程显著波动 (暴雨期间可放大一个量级).

模型 (v0.3 轻量版):
    1. 拉取流域代表点的逐小时降水 (Open-Meteo, 零注册)
    2. 降水 → 径流: 线性水库 (降雨即产流, 指数退水)
         R_t = P_t + R_{t-1} · exp(-Δt / τ_recession)
    3. 径流 → 释放时刻分布: 粒子按 (基流 + 径流) 的比例分批释放,
       暴雨时段释放更多粒子 — 复用内核的逐粒子 release_date 机制
    4. 径流 → 源强度: 源 strength 按窗口平均径流相对基线的倍数缩放

数据源: Open-Meteo Forecast API (近期 + 16 天预报) / Archive API (历史),
端点自动选择逻辑与 wind_era5 一致.

设计参考: docs/agentic_pipeline_architecture.md §2.①
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_TIMEOUT_S = 30.0
ARCHIVE_LATENCY_S = 5 * 24 * 3600  # ERA5/再分析降水同样有 ~5 天延迟


def fetch_precipitation(
    lat: float,
    lon: float,
    start_unix: float,
    end_unix: float,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """拉取单点逐小时降水 (mm/h).

    cache_dir/use_cache: 本地 NetCDF 归档缓存 (AY, 真实数据可复现).
    Returns:
        (time_unix, precip_mm): 时刻数组 + 逐小时降水量
    Raises:
        RuntimeError: 网络/解析失败 (调用方应降级为恒定源强)
    """
    import pandas as pd

    # ---- 归档缓存 (AY): 同窗口命中 → 逐位复现, 不触网 ----
    cache_path = None
    if cache_dir is not None:
        from .forcing_cache import load_series_nc, series_key

        cache_path = Path(cache_dir) / series_key(
            "precip", lat, lon, start_unix, end_unix
        )
        if use_cache and cache_path.exists():
            hit = load_series_nc(cache_path)
            if hit is not None:
                print(f"[river] 使用缓存 {cache_path.name}")
                return hit

    start_date = pd.Timestamp(start_unix, unit="s").strftime("%Y-%m-%d")
    end_date = pd.Timestamp(end_unix, unit="s").strftime("%Y-%m-%d")

    now_unix = pd.Timestamp.now(tz="UTC").timestamp()
    use_forecast = end_unix > (now_unix - ARCHIVE_LATENCY_S)
    base_url = OPEN_METEO_FORECAST if use_forecast else OPEN_METEO_ARCHIVE

    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": "precipitation",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - 统一降级
        raise RuntimeError(f"Open-Meteo precipitation fetch failed: {e}") from e

    if isinstance(payload, list):
        payload = payload[0]

    hourly = payload.get("hourly", {})
    times_iso = hourly.get("time")
    precip = hourly.get("precipitation")
    if not times_iso or precip is None:
        raise RuntimeError("Open-Meteo 返回缺少 precipitation 字段")

    time_unix = (
        pd.to_datetime(times_iso, utc=True)
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype(np.float64)
    )
    precip_mm = np.nan_to_num(np.asarray(precip, dtype=np.float64))
    if cache_path is not None:
        from .forcing_cache import save_series_nc

        save_series_nc(cache_path, time_unix, precip_mm)
    return time_unix, precip_mm


def runoff_from_precipitation(
    precip_mm: np.ndarray,
    recession_h: float = 24.0,
    dt_h: float = 1.0,
) -> np.ndarray:
    """线性水库产流: R_t = P_t + R_{t-1}·exp(-Δt/τ).

    Args:
        precip_mm: 逐小时降水 (mm/h)
        recession_h: 退水时间常数 τ (小时); 越大径流越"拖尾"
        dt_h: 时间步长 (小时)
    Returns:
        径流指数序列 (与 precip 同长, 无量纲相对量)
    """
    decay = float(np.exp(-dt_h / recession_h))
    runoff = np.zeros_like(precip_mm, dtype=np.float64)
    r = 0.0
    for i, p in enumerate(precip_mm):
        r = p + r * decay
        runoff[i] = r
    return runoff


def dynamic_release_times(
    start_unix: float,
    duration_h: float,
    n_particles: int,
    runoff: np.ndarray,
    runoff_time_unix: np.ndarray,
    base_fraction: float = 0.3,
    seed: int = 0,
) -> np.ndarray:
    """按径流过程分配粒子释放时刻.

    释放概率密度 ∝ base_fraction + (1 - base_fraction) · 归一化径流,
    即干旱期仍有基流排放, 暴雨期排放放大.

    Args:
        start_unix, duration_h: 模拟时间窗
        n_particles: 粒子数
        runoff: 径流序列 (覆盖模拟窗口)
        runoff_time_unix: 径流序列对应时刻
        base_fraction: 基流占比 (0-1); 1.0 = 退化为均匀释放
        seed: 随机种子
    Returns:
        逐粒子释放时刻 (unix seconds, 升序)
    """
    rng = np.random.default_rng(seed)
    t_end = start_unix + duration_h * 3600

    # 截取模拟窗口内的径流
    mask = (runoff_time_unix >= start_unix) & (runoff_time_unix <= t_end)
    t_win = runoff_time_unix[mask]
    r_win = runoff[mask]
    if len(t_win) < 2:
        # 径流数据不覆盖窗口 → 均匀释放
        return np.sort(rng.uniform(start_unix, t_end, n_particles))

    # 释放概率密度
    r_norm = r_win / r_win.max() if r_win.max() > 0 else np.zeros_like(r_win)
    weights = base_fraction + (1.0 - base_fraction) * r_norm
    weights = weights / weights.sum()

    # 按权重抽样释放时刻 (在径流时刻之间均匀抖动)
    idx = rng.choice(len(t_win), size=n_particles, p=weights)
    dt = float(np.median(np.diff(t_win))) if len(t_win) > 1 else 3600.0
    times = t_win[idx] + rng.uniform(0, dt, n_particles)
    return np.sort(np.clip(times, start_unix, t_end))


def strength_multiplier(
    runoff: np.ndarray,
    runoff_time_unix: np.ndarray,
    start_unix: float,
    duration_h: float,
    baseline_percentile: float = 50.0,
    max_multiplier: float = 3.0,
) -> float:
    """窗口平均径流相对基线的倍数 → 源强度缩放因子.

    基线 = 全序列降序分位数 (默认中位数); 倍数截断在 [1/max, max].
    无有效径流数据时返回 1.0.
    """
    t_end = start_unix + duration_h * 3600
    mask = (runoff_time_unix >= start_unix) & (runoff_time_unix <= t_end)
    r_win = runoff[mask]
    if len(r_win) == 0:
        return 1.0
    baseline = (
        np.percentile(runoff[runoff > 0], baseline_percentile)
        if (runoff > 0).any()
        else 0.0
    )
    if baseline <= 0:
        return 1.0
    mult = float(r_win.mean() / baseline)
    return float(np.clip(mult, 1.0 / max_multiplier, max_multiplier))
