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

复用 web_demo/web 的两个实现, 签名一致可互换.
设计参考: docs/rfcs/0001-weather-data-api.md
"""

from __future__ import annotations

import sys
from pathlib import Path

# 复用 web_demo 的风场实现
WEB_DIR = Path(__file__).parent.parent / "web_demo" / "web"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from wind_climate import climate_wind_u_v  # noqa: E402
from wind_era5 import make_era5_wind_fn  # noqa: E402


def get_wind_uv_fn(
    lat: float,
    lon: float,
    t_start: float,
    t_end: float,
    source: str = "era5",
    verbose: bool = False,
):
    """构造管线风函数.

    Args:
        lat, lon: 区域中心 (度)
        t_start, t_end: 需要风场覆盖的时间范围 (unix seconds)
        source: "era5" (真实风, 失败降级气候态) 或 "climate" (纯气候态)
        verbose: 打印实际使用的风源

    Returns:
        (wind_uv_fn, source_used): 风函数 + 实际数据源 ("era5" | "climate")
    """
    if source == "era5":
        try:
            fn = make_era5_wind_fn(lat, lon, t_start, t_end)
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
