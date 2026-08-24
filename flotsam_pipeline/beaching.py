"""
⑧ beaching — 概率搁浅模型 (W10)
=================================

上游内核是 **no-beaching** (update_position_no_beaching_2d: 粒子撞岸后
沿岸滑行, 永不真正上岸). 这对"漂浮物最终去哪"是系统性偏差 — 真实塑料
会被冲上岸 (beaching) 并在岸上滞留, 之后可能再悬浮 (resuspension).

本模块给平流加上**三态搁浅状态机** + **质量守恒账本**:

    FLOATING ──撞岸且掷中 p_beach──▶ BEACHED (停在最后海上位置)
    BEACHED  ──每步掷中 p_resuspend──▶ FLOATING (再悬浮, 位置不变)
    FLOATING ──撞岸但未掷中──▶ 沿用 no-beaching 沿岸滑行 (仍 FLOATING)

- p_beach = p(beach | 撞岸): 单次撞岸的搁浅概率 (海岸粗糙度/波能代理)
- p_resuspend = p(resuspend | 已搁浅, 每步): 再悬浮概率 (潮汐/风暴代理)
- 搁浅粒子停在**撞岸前的最后海上位置** (in_ocean 仍为真), 再悬浮后
  无需"从陆地拉回海里"的特殊处理, 质量账本天然闭合.

质量守恒账本 (每 save 步记录):
    n_floating + n_beached + n_exited == n_total  (恒等式, 测试验证)
    (无粒子被凭空创建/销毁; 搁浅只是状态转移, 不是损失)

与主内核的关系: 本模块是**独立的平流实现** (复用 taylor2 位移 / eddy
扩散 / XorshiftRNG / in_ocean_2d / no-beaching 边界), 不修改 advect_2d —
既有 280+ 测试与所有下游 (概率场/集合/溯源) 行为不变. 搁浅作为
opt-in 能力, 供"长期归宿统计" (W17) 与"岸线污染预测"消费.

诚实边界:
- p_beach / p_resuspend 是**常数假设**, 真实搁浅依赖海岸地形坡度、
  波能、粒径 (本模块未分辨这些; 粒子分类 W13 可后续驱动逐类参数)
- 搁浅位置取"最后海上格"而非真实岸线交点, 空间精度 = 一个网格步长
- 再悬浮后粒子从原位置重新入海, 不模拟岸上输运 (沙滩翻动/风搬运)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import (  # noqa: E402
    XorshiftRNG,
    constrain_longitude,
    eddy_diffusion_step_2d,
    meters_to_degrees_lat,
    meters_to_degrees_lon,
    taylor2_displacement_2d,
    update_position_no_beaching_2d,
)

# 状态常量
FLOATING = 0
BEACHED = 1
EXITED = 2  # 出界/无效 (与内核 exit_code 语义对齐, 但这里仅作账本分类)


@dataclass
class BeachingResult:
    """搁浅平流结果.

    Attributes:
        lon, lat: (n_particles, n_save) 位置轨迹 (搁浅粒子位置冻结)
        state: (n_particles, n_save) 状态 (FLOATING/BEACHED)
        exit_code: (n_particles,) 0=正常, 非 0=出界/无效
        ledger: dict, 每 save 步的 {n_floating, n_beached, n_exited} 数组
        meta: 参数与守恒信息
    """

    lon: np.ndarray
    lat: np.ndarray
    state: np.ndarray
    exit_code: np.ndarray
    ledger: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n_beached_final(self) -> int:
        """终态搁浅粒子数."""
        return int(np.sum(self.state[:, -1] == BEACHED))

    @property
    def beached_fraction_final(self) -> float:
        """终态搁浅比例 (占未出界粒子)."""
        alive = self.exit_code == 0
        if not alive.any():
            return 0.0
        return float(np.sum(self.state[:, -1][alive] == BEACHED) / alive.sum())


def advect_with_beaching(
    field,
    p0: xr.Dataset,
    start_time: float,
    dt: float,
    num_timesteps: int,
    save_every: int,
    p_beach: float = 0.5,
    p_resuspend: float = 0.0,
    eddy_diffusivity: float = 0.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
    onshore_speed_ms: float = 0.0,
    onshore_band_km: float = 0.0,
) -> BeachingResult:
    """带概率搁浅的平流 (三态状态机 + 质量守恒账本).

    Args:
        field: 流场 (CurrentField2D)
        p0: 初始粒子 (lon/lat/release_date, 同 advect_2d)
        start_time, dt, num_timesteps, save_every: 同 advect_2d
        p_beach: 单次撞岸的搁浅概率 ∈[0,1]; 0=纯 no-beaching, 1=撞岸必搁浅
        p_resuspend: 每步再悬浮概率 ∈[0,1]; 0=搁浅永久
        eddy_diffusivity, seed, windage, wind_uv_fn, stokes_uv_fn: 同 advect_2d
        onshore_speed_ms: AL2 向岸输运参数化 — 海岸带内叠加指向海岸的
            法向速度 (波浪平均向岸输运的粗参数化; AB 负结果的物理根源
            之一是模型缺该过程). 默认 0 = 关闭 (与旧行为逐位一致).
        onshore_band_km: 海岸带宽度 (距最近陆地格的物理距离);
            带外粒子不受影响.

    Returns:
        BeachingResult (位置 + 状态轨迹 + 守恒账本)

    诚实边界: 向岸速度为常数粗参数化, 不解析波浪破碎/潮汐泵吸的
    时空变化; 方向由陆掩码梯度推得 (离岸方向最陡下降), 近岸小岛/
    复杂地形处近似粗糙; 参数量级应由源解析搁浅复验约束.
    """
    if not (0.0 <= p_beach <= 1.0):
        raise ValueError(f"p_beach 须在 [0,1], 得到 {p_beach}")
    if not (0.0 <= p_resuspend <= 1.0):
        raise ValueError(f"p_resuspend 须在 [0,1], 得到 {p_resuspend}")
    if onshore_speed_ms < 0.0 or onshore_band_km < 0.0:
        raise ValueError("onshore_speed_ms/onshore_band_km 须非负")
    onshore_enabled = onshore_speed_ms > 0.0 and onshore_band_km > 0.0

    n = len(p0.p_id)
    x = p0.lon.values.astype(np.float64).copy()
    y = p0.lat.values.astype(np.float64).copy()
    release_date = p0.release_date.values.astype("datetime64[s]").astype(np.float64)

    state = np.full(n, FLOATING, dtype=np.int8)
    exit_code = np.zeros(n, dtype=np.int8)

    rng = XorshiftRNG(n, seed=seed)
    # 独立的掷骰 RNG (与扩散 rng 分离, 避免相关)
    coin_rng = np.random.default_rng(seed + 1_000_003)

    out_steps = num_timesteps // save_every
    X_out = np.full((n, out_steps), np.nan)
    Y_out = np.full((n, out_steps), np.nan)
    S_out = np.full((n, out_steps), FLOATING, dtype=np.int8)
    led_floating = np.zeros(out_steps, dtype=np.int64)
    led_beach = np.zeros(out_steps, dtype=np.int64)
    led_exited = np.zeros(out_steps, dtype=np.int64)
    n_resuspend_events = 0  # 累计再悬浮事件 (BEACHED→FLOATING 转移次数)
    n_beach_events = 0  # 累计搁浅事件 (FLOATING→BEACHED 转移次数)

    t = np.full(n, start_time, dtype=np.float64)

    # ---- AL2: 向岸输运场预计算 (海岸带法向 + 距离) ----
    if onshore_enabled:
        from scipy.ndimage import distance_transform_edt

        ocean_mask = field._ocean_mask  # (nlat, nlon) True=海洋
        dist_cells = distance_transform_edt(ocean_mask)
        lat_spacing_m = float(np.abs(np.diff(field.lat)).mean()) * 111_320.0
        center_cos = float(np.cos(np.deg2rad(field.lat.mean())))
        lon_spacing_m = (
            float(np.abs(np.diff(field.lon)).mean()) * 111_320.0 * max(center_cos, 0.1)
        )
        dist_m = dist_cells * min(lat_spacing_m, lon_spacing_m)
        # 物理坐标 (东, 北) 的距离梯度 → 指向陆地的单位向量
        # (梯度先除以各轴格距换算成 /米, 再整体归一化)
        gy, gx = np.gradient(dist_cells)
        grad_east = gx / lon_spacing_m
        grad_north = gy / lat_spacing_m
        mag = np.hypot(grad_east, grad_north)
        with np.errstate(invalid="ignore", divide="ignore"):
            toward_east = np.where(
                mag > 0, -grad_east / np.where(mag > 0, mag, 1.0), 0.0
            )
            toward_north = np.where(
                mag > 0, -grad_north / np.where(mag > 0, mag, 1.0), 0.0
            )

    for step in range(num_timesteps):
        unreleased = t < release_date
        ok = (exit_code == 0) & ~unreleased

        # null location → 出界
        null_loc = np.isnan(x) | np.isnan(y)
        exit_code[ok & null_loc] = 1
        ok = ok & ~null_loc

        # ---- 再悬浮: 搁浅粒子掷骰回到漂浮 ----
        if p_resuspend > 0.0:
            beached = ok & (state == BEACHED)
            if np.any(beached):
                idx_b = np.where(beached)[0]
                coin = coin_rng.random(len(idx_b))
                resusp = idx_b[coin < p_resuspend]
                state[resusp] = FLOATING  # 位置不变 (仍在海上)
                n_resuspend_events += int(len(resusp))

        # ---- 漂浮粒子平流 ----
        in_sea = np.zeros(n, dtype=bool)
        floating = ok & (state == FLOATING)
        in_sea[floating] = field.in_ocean_2d(x[floating], y[floating])
        advect_mask = floating & in_sea

        if np.any(advect_mask):
            idx = np.where(advect_mask)[0]
            xi, yi, ti = x[idx], y[idx], t[idx]

            dx_m, dy_m = taylor2_displacement_2d(field, xi, yi, ti, dt)

            if windage > 0.0 and wind_uv_fn is not None:
                wu, wv = wind_uv_fn(yi, xi, ti)
                dx_m = dx_m + windage * wu * dt
                dy_m = dy_m + windage * wv * dt
            if stokes_uv_fn is not None:
                su, sv = stokes_uv_fn(yi, xi, ti)
                dx_m = dx_m + su * dt
                dy_m = dy_m + sv * dt
            if eddy_diffusivity > 0:
                sub_rng_state = rng.state[idx]
                sub_rng = XorshiftRNG.__new__(XorshiftRNG)
                sub_rng.state = sub_rng_state
                edx, edy = eddy_diffusion_step_2d(eddy_diffusivity, dt, sub_rng)
                rng.state[idx] = sub_rng.state
                dx_m = dx_m + edx
                dy_m = dy_m + edy

            # AL2: 海岸带内向岸输运 (最近格距离 ≤ 带宽的粒子).
            # 注意单位: dist_m 为米, onshore_band_km 为公里 → ×1000.
            if onshore_enabled:
                ii = np.abs(yi[:, None] - field.lat[None, :]).argmin(axis=1)
                jj = np.abs(xi[:, None] - field.lon[None, :]).argmin(axis=1)
                thr_m = onshore_band_km * 1000.0
                in_band = dist_m[ii, jj] <= thr_m
                if np.any(in_band):
                    dx_m[in_band] += (
                        toward_east[ii[in_band], jj[in_band]] * onshore_speed_ms * dt
                    )
                    dy_m[in_band] += (
                        toward_north[ii[in_band], jj[in_band]] * onshore_speed_ms * dt
                    )

            # 完整位移的落点 (用内核精确的米→度转换, 与 no-beaching 一致)
            new_x = constrain_longitude(xi + meters_to_degrees_lon(dx_m, yi))
            new_y = yi + meters_to_degrees_lat(dy_m, yi)
            lands = ~field.in_ocean_2d(new_x, new_y)

            # 撞岸的粒子: 掷骰决定搁浅 or 沿岸滑行
            if np.any(lands):
                idx_land = idx[lands]
                coin = coin_rng.random(len(idx_land))
                beach_mask = coin < p_beach
                # 搁浅: 停在撞岸前的最后海上位置 (xi, yi)
                beach_idx = idx_land[beach_mask]
                state[beach_idx] = BEACHED
                n_beach_events += int(len(beach_idx))
                # 不搁浅: 沿用 no-beaching 沿岸滑行, 保持漂浮
                slide_idx = idx_land[~beach_mask]
                if len(slide_idx) > 0:
                    sx, sy = update_position_no_beaching_2d(
                        field,
                        x[slide_idx],
                        y[slide_idx],
                        dx_m[lands][~beach_mask],
                        dy_m[lands][~beach_mask],
                    )
                    x[slide_idx] = sx
                    y[slide_idx] = sy

            # 未撞岸的粒子: 直接接受位移
            sea_mask = ~lands
            if np.any(sea_mask):
                idx_sea = idx[sea_mask]
                x[idx_sea] = new_x[sea_mask]
                y[idx_sea] = new_y[sea_mask]

            # 纬度越界
            bad_lat = np.abs(y[idx]) > 90
            if np.any(bad_lat):
                exit_code[idx[bad_lat]] = 2

        t = t + dt

        # ---- 保存 + 账本 ----
        if (step + 1) % save_every == 0:
            out_idx = (step + 1) // save_every - 1
            X_out[:, out_idx] = x
            Y_out[:, out_idx] = y
            S_out[:, out_idx] = state
            alive = exit_code == 0
            led_floating[out_idx] = int(np.sum(alive & (state == FLOATING)))
            led_beach[out_idx] = int(np.sum(alive & (state == BEACHED)))
            led_exited[out_idx] = int(np.sum(~alive))

    return BeachingResult(
        lon=X_out,
        lat=Y_out,
        state=S_out,
        exit_code=exit_code,
        ledger={
            "n_floating": led_floating,
            "n_beach": led_beach,
            "n_exited": led_exited,
            "n_resuspend_events": n_resuspend_events,
            "n_beach_events": n_beach_events,
        },
        meta={
            "p_beach": p_beach,
            "p_resuspend": p_resuspend,
            "n_particles": n,
            "dt": dt,
            "num_timesteps": num_timesteps,
            "honest_boundary": (
                "constant p_beach/p_resuspend; beached position = last "
                "offshore cell; "
                + (
                    "constant-speed onshore transport parameterized "
                    "in coastal band (crude wave-setup proxy)"
                    if onshore_enabled
                    else "no on-shore transport modeled"
                )
            ),
        },
    )


def check_mass_conservation(result: BeachingResult) -> dict:
    """验证质量守恒恒等式: 每步 n_floating + n_beach + n_exited == n_total.

    Returns:
        dict: conserved (bool), max_violation (int), n_total, per_step_sum
    """
    n_total = result.meta["n_particles"]
    s = (
        result.ledger["n_floating"]
        + result.ledger["n_beach"]
        + result.ledger["n_exited"]
    )
    violation = int(np.max(np.abs(s - n_total))) if len(s) else 0
    return {
        "conserved": bool(violation == 0),
        "max_violation": violation,
        "n_total": n_total,
        "per_step_sum": s,
    }
