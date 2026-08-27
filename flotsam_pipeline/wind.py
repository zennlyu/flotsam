"""
wind — 管线风场接入 (ERA5 优先, 气候态回退)
=============================================

为 agentic 管线提供统一的风函数 fn(lat, lon, t) -> (u, v):

- 预测层 (①): 驱动粒子风漂 (windage × 风)
- 规划层 (②): 判定可飞风窗口
- 仿真层 (③): 观测置信度随风况降级

数据源优先级:
1. ERA5 真实再分析风 (Open-Meteo, 零注册) — 需网络
2. 气候态解析风 (wind_climate) — 零依赖永不失败, 网络不可用时自动降级

两个实现已 vendored 进包 (wind_climate / wind_era5), 签名一致可互换.
设计参考: docs/rfcs/0001-weather-data-api.md
"""

from __future__ import annotations

from pathlib import Path

# 风场实现 (vendored 进包, N5: 原 web_demo/web/{wind_climate,wind_era5}.py 的包内副本)
from .wind_climate import climate_wind_u_v  # noqa: E402


def get_wind_uv_fn(
    lat: float,
    lon: float,
    t_start: float,
    t_end: float,
    source: str = "era5",
    verbose: bool = False,
    cache_dir=None,
    use_cache: bool = True,
):
    """构造管线风函数.

    Args:
        lat, lon: 区域中心 (度)
        t_start, t_end: 需要风场覆盖的时间范围 (unix seconds)
        source: "era5" (真实风, 失败降级气候态) 或 "climate" (纯气候态)
        verbose: 打印实际使用的风源
        cache_dir, use_cache: ERA5 拉取归档缓存 (AY, 真实数据可复现)

    Returns:
        (wind_uv_fn, source_used): 风函数 + 实际数据源 ("era5" | "climate")
    """
    if source == "era5":
        try:
            fn = _era5_fn_cached(
                lat, lon, t_start, t_end, cache_dir=cache_dir, use_cache=use_cache
            )
            if verbose:
                print("[wind] 使用 ERA5 真实再分析风 (Open-Meteo)")
            return fn, "era5"
        except Exception as e:  # noqa: BLE001 - 网络失败统一降级
            if verbose:
                print(f"[wind] ERA5 获取失败 ({e}), 降级为气候态风")
    elif source != "climate":
        raise ValueError(f"未知风源: {source!r} (可选 'era5' | 'climate')")

    if verbose and source == "climate":
        print("[wind] 使用气候态解析风")
    return climate_wind_u_v, "climate"


def _era5_fn_cached(lat, lon, t_start, t_end, cache_dir=None, use_cache=True):
    """ERA5 风函数 + 归档缓存 (AY).

    缓存逻辑放在包内 wind.py 而非 vendored 的 wind_era5.py — 后者须与
    web_demo/web 副本逐字节一致 (防漂移测试), 且独立 web 环境无 forcing_cache
    可用。同窗口命中缓存则不触网, 逐位复现; 未命中则实时拉取并归档。
    """
    from .wind_era5 import Era5WindGrid, fetch_era5_wind

    cache_path = None
    grid = None
    if cache_dir is not None:
        from .forcing_cache import grid_key, load_grid_nc

        cache_path = Path(cache_dir) / grid_key(
            "era5wind", lat, lon, t_start, t_end, 2.0, 1.0
        )
        if use_cache and cache_path.exists():
            hit = load_grid_nc(cache_path)
            if hit is not None:
                print(f"[era5] 使用缓存 {cache_path.name}")
                grid = Era5WindGrid(**hit)
    if grid is None:
        grid = fetch_era5_wind(lat, lon, t_start, t_end)
        if cache_path is not None:
            from .forcing_cache import save_grid_nc

            save_grid_nc(cache_path, grid.lat, grid.lon, grid.time, grid.u, grid.v)

    def wind_uv_fn(lat_q, lon_q, t_q):
        return grid.sample(lat_q, lon_q, t_q)

    return wind_uv_fn
