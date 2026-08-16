"""
风漂 (windage) 参数化模型
===========================

不下载真实风场数据, 而是用气候态风带的解析近似.

气候态 10m 风场 (u, v) 经典近似:
- 赤道带 (|lat| < 5°): 东风, ~ -5 m/s
- 信风带 (5° < |lat| < 30°):
    北半球 NE 信风 → u = -U_trade (东向为负), v = +V_trade (向南, 北半球向北为负)
    南半球 SE 信风 → u = -U_trade, v = -V_trade
- 西风带 (30° < |lat| < 60°):
    北半球 SW 西风 → u = +U_west, v = +V_west
    南半球 NW 西风 → u = +U_west, v = -V_west
- 极地带 (|lat| > 60°): 极地东风 → u = -U_polar

用余弦形平滑过渡, 避免带间不连续:
    A(lat) = cos(pi * (lat - lat_center) / half_width) 半波形状

参考: The Ocean Cleanup 在 Lebreton et al. 2018 使用的 1%-5% windage.

Windage 定义: 漂浮物受 10m 风拖拽后, 相对水的额外速度比例
    V_debris = V_current + windage * V_wind
"""

from __future__ import annotations

import numpy as np

# 强度系数 (m/s, 数量级对齐气候观测平均)
TRADE_U = 5.5  # 信风东-西分量
TRADE_V = 2.0  # 信风北-南分量
WEST_U = 6.5  # 西风带东-西分量 (现在东向)
WEST_V = 2.5  # 西风带北-南分量
POLAR_U = 3.0  # 极地东风
EQUATOR_U = 4.0  # 赤道东风

# 带边界 (纬度, 度)
EQ_BND = 5.0
TRADE_BND_OUTER = 30.0
WEST_BND_OUTER = 60.0
# 过渡平滑宽度
SMOOTH = 5.0


def _smooth_step(x: np.ndarray, x0: float, width: float) -> np.ndarray:
    """0→1 smooth transition centered at x0 with width."""
    t = (x - x0) / width
    return np.clip(0.5 * (1 + np.tanh(t)), 0, 1)


def _smooth_band(x: np.ndarray, x_lo: float, x_hi: float, smooth: float) -> np.ndarray:
    """1 inside [x_lo, x_hi], 0 outside, with smooth edges."""
    return _smooth_step(x, x_lo, smooth) * (1 - _smooth_step(x, x_hi, smooth))


def climate_wind_u_v(
    lat: np.ndarray, lon: np.ndarray, t=None
) -> tuple[np.ndarray, np.ndarray]:
    """
    给定纬度, 返回气候态 10m 风 (u, v) 单位 m/s.
    u: 东向为正, v: 北向为正.

    签名与 wind_era5.make_era5_wind_fn 返回的风函数一致:
    fn(lat, lon, t) -> (u, v). 气候态风是稳态的, 忽略时间参数 t.
    """
    lat = np.asarray(lat, dtype=np.float64)
    abs_lat = np.abs(lat)
    sign = np.sign(lat)
    sign[sign == 0] = 1  # 赤道处理成北半球

    # ---- 各纬带的权重 (在 |lat| 上分段) ----
    w_equator = _smooth_band(abs_lat, -10, EQ_BND, SMOOTH)
    w_trade = _smooth_band(abs_lat, EQ_BND, TRADE_BND_OUTER, SMOOTH)
    w_west = _smooth_band(abs_lat, TRADE_BND_OUTER, WEST_BND_OUTER, SMOOTH)
    w_polar = _smooth_step(abs_lat, WEST_BND_OUTER, SMOOTH)
    # 归一化 (防重叠)
    total = w_equator + w_trade + w_west + w_polar + 1e-9
    w_equator /= total
    w_trade /= total
    w_west /= total
    w_polar /= total

    # ---- u 分量 (东西向) ----
    # 信风带: 东风 (u < 0)
    # 西风带: 西风 (u > 0)
    # 赤道:   弱东风
    # 极地:   东风
    u = (
        w_equator * (-EQUATOR_U)
        + w_trade * (-TRADE_U)
        + w_west * (+WEST_U)
        + w_polar * (-POLAR_U)
    )

    # ---- v 分量 (南北向) ----
    # 北半球信风带: 向南 (v < 0) — NE trade 的 meridional 分量
    # 南半球信风带: 向北 (v > 0) — SE trade
    # 北半球西风带: 向北 (v > 0) — SW westerlies
    # 南半球西风带: 向南 (v < 0) — NW westerlies
    v_trade = np.where(sign > 0, -TRADE_V, +TRADE_V)
    v_west = np.where(sign > 0, +WEST_V, -WEST_V)
    v = w_trade * v_trade + w_west * v_west

    return u, v


def windage_displacement(
    lat: np.ndarray, lon: np.ndarray, windage: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算 windage 引起的位移 (米).
    V_debris = windage * V_wind, 所以 dx = windage * u * dt, dy = windage * v * dt.

    Args:
        lat, lon: 当前粒子位置 (度)
        windage: 风漂系数 (无量纲, 典型 0.01 = 1%)
        dt: 积分步长 (秒)
    Returns:
        (dx_m, dy_m): 位移米
    """
    u, v = climate_wind_u_v(lat, lon)
    return windage * u * dt, windage * v * dt
