"""
⑰ fate_stats — 长期归趋统计 (W17)
===================================

跨月-年尺度的**搁浅累积**与**跨盆地输运统计**, 建立在 W10 概率搁浅
(三态状态机 + 质量守恒账本) 之上, 并可消费 W15 嵌套场 (大尺度背景流).

产品
----
1. **搁浅累积曲线** — 逐 save 步的搁浅比例 (beached / total), 回答
   "释放的塑料经过 N 个月有多少冲上岸了". 无再悬浮时单调不减.
2. **月度搁浅累积** — 把累积曲线按月重采样, 供"跨月搁浅累积"报表.
3. **跨盆地输运矩阵** — 把域划分为若干命名盆地 (bbox), 统计
   origin→destination 粒子数矩阵, 回答 "A 海域释放的塑料最终去了哪些
   海域 / 冲上了哪段岸".

验证 (质量账本闭合)
-------------------
- 每一步 n_floating + n_beach + n_exited == n_total (W10 恒等式, 复用
  check_mass_conservation), 长期积分下 violation 必须恒为 0.
- 输运矩阵行和 == n_total (每个粒子恰好归属一个终点: 某盆地 / 域外 /
  出界), 与账本终态自洽.

诚实边界
--------
- 搁浅/再悬浮概率沿用 W10 的**常数假设** (不分辨海岸地形/波能/粒径).
- "跨月-年"通过**大 dt + 长步数**实现 (气候态/稳态背景下合理); 真实
  天气尺度过程 (风暴驱动的间歇性搁浅) 需高分辨率时变强迫, 未建模.
- 盆地划分是**几何的** (bbox), 不是动力学盆地 (如按 FTLE/LCS 分界,
  可后续接 W9 的 FTLE 场).
- 输运矩阵统计的是**粒子数**, 未加权源强/质量; 接 W13 粒子分类后可
  逐类统计 (未来工作).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .beaching import (
    BEACHED,
    FLOATING,
    BeachingResult,
    advect_with_beaching,
    check_mass_conservation,
)


@dataclass
class FateStatistics:
    """长期归趋统计结果.

    Attributes:
        result: 底层 BeachingResult (位置/状态轨迹 + 账本)
        time_h: (n_save,) 各 save 步的模拟时长 (小时)
        beached_fraction_curve: (n_save,) 逐 save 步搁浅比例 (beached/total)
        conservation: check_mass_conservation 输出 (conserved/max_violation)
        meta: 时长/盆地等
    """

    result: BeachingResult
    time_h: np.ndarray
    beached_fraction_curve: np.ndarray
    conservation: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def beached_fraction_final(self) -> float:
        return (
            float(self.beached_fraction_curve[-1])
            if len(self.beached_fraction_curve)
            else 0.0
        )


def run_long_term_fate(
    field,
    p0,
    start_time: float,
    horizon_days: float,
    dt_s: float = 6 * 3600.0,
    save_every: int = 4,
    p_beach: float = 0.5,
    p_resuspend: float = 0.0,
    eddy_diffusivity: float = 0.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
    stokes_uv_fn=None,
) -> FateStatistics:
    """长期 (跨月-年) 搁浅归趋模拟 + 统计.

    用较大 dt (默认 6h) 积分 horizon_days 天, 复用 W10 三态搁浅状态机与
    质量账本. 适合气候态/稳态背景下的长期归宿估计.

    Args:
        field: 流场 (可为 W15 嵌套场)
        p0: 初始粒子 (lon/lat/release_date)
        start_time: 起始时刻 (unix seconds)
        horizon_days: 模拟时长 (天); 30≈月尺度, 365≈年尺度
        dt_s: 积分步长 (秒), 默认 6h (长期模拟用大步长降本)
        save_every: 每 N 步保存一次 (账本/曲线分辨率)
        p_beach, p_resuspend, eddy_diffusivity, seed, windage,
        wind_uv_fn, stokes_uv_fn: 透传 advect_with_beaching

    Returns:
        FateStatistics (搁浅累积曲线 + 守恒账本 + 终态)
    """
    num_timesteps = int(horizon_days * 86400.0 / dt_s)
    if num_timesteps < 1:
        raise ValueError(f"horizon_days={horizon_days} 太短, 不足一个 dt={dt_s}s 步")
    save_every = max(1, min(save_every, num_timesteps))

    result = advect_with_beaching(
        field,
        p0,
        start_time,
        dt=dt_s,
        num_timesteps=num_timesteps,
        save_every=save_every,
        p_beach=p_beach,
        p_resuspend=p_resuspend,
        eddy_diffusivity=eddy_diffusivity,
        seed=seed,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        stokes_uv_fn=stokes_uv_fn,
    )

    n_save = result.lon.shape[1]
    time_h = np.arange(1, n_save + 1) * (dt_s * save_every / 3600.0)
    n_total = result.meta["n_particles"]
    beached_frac = result.ledger["n_beach"] / max(n_total, 1)

    conservation = check_mass_conservation(result)

    return FateStatistics(
        result=result,
        time_h=time_h,
        beached_fraction_curve=beached_frac,
        conservation=conservation,
        meta={
            "horizon_days": horizon_days,
            "dt_s": dt_s,
            "save_every": save_every,
            "n_particles": n_total,
            "p_beach": p_beach,
            "p_resuspend": p_resuspend,
            # 保留真实释放位置 (输运矩阵的 origin 基准; 第一个 save 步
            # 可能已平流走, 不能当 origin)
            "origin_lon": p0.lon.values.astype(np.float64).copy(),
            "origin_lat": p0.lat.values.astype(np.float64).copy(),
        },
    )


def monthly_beaching_accumulation(fate: FateStatistics) -> dict:
    """把搁浅累积曲线按月重采样 (跨月搁浅累积报表).

    每月取该月最后一个 save 步的搁浅比例 (月内累积). 不足一月的尾部
    归入最后一个整月之后的 "partial" 键 (若有).

    Returns:
        {"month_index": [...], "beached_fraction": [...],
         "time_h": [...], "n_full_months": int}
        month_index 从 1 开始 (第 N 个模拟月).
    """
    time_h = fate.time_h
    frac = fate.beached_fraction_curve
    if len(time_h) == 0:
        return {
            "month_index": [],
            "beached_fraction": [],
            "time_h": [],
            "n_full_months": 0,
        }

    hours_per_month = 24.0 * 30.0  # 气候月近似 30 天
    month_of_step = (time_h / hours_per_month).astype(int)  # 0-based 月
    n_full_months = int(month_of_step[-1])  # 最后一个完整月数 (0-based 上界)

    month_index, frac_out, t_out = [], [], []
    for m in range(0, n_full_months + 1):
        idx = np.where(month_of_step == m)[0]
        if len(idx) == 0:
            continue
        last = idx[-1]  # 该月最后一个 save 步
        month_index.append(m + 1)
        frac_out.append(float(frac[last]))
        t_out.append(float(time_h[last]))

    return {
        "month_index": month_index,
        "beached_fraction": frac_out,
        "time_h": t_out,
        "n_full_months": len(month_index),
    }


def _assign_basin(
    lon: np.ndarray,
    lat: np.ndarray,
    basins: dict[str, tuple[float, float, float, float]],
) -> np.ndarray:
    """把粒子位置分配到命名盆地 (bbox). 返回盆地名 object 数组;
    不在任何盆地 → "outside". 盆地重叠时按 dict 插入顺序优先."""
    names = np.full(len(lon), "outside", dtype=object)
    # 逆序遍历, 让先定义的盆地在重叠时优先 (后写被先写覆盖)
    for name in reversed(list(basins)):
        lon_min, lon_max, lat_min, lat_max = basins[name]
        mask = (
            (lon >= lon_min)
            & (lon <= lon_max)
            & (lat >= lat_min)
            & (lat <= lat_max)
            & ~np.isnan(lon)
            & ~np.isnan(lat)
        )
        names[mask] = name
    return names


def basin_transport_matrix(
    fate: FateStatistics,
    basins: dict[str, tuple[float, float, float, float]],
    origin_lon: np.ndarray | None = None,
    origin_lat: np.ndarray | None = None,
) -> dict:
    """跨盆地输运矩阵: origin 盆地 → 终点 (盆地 / outside / exited) 粒子数.

    Args:
        fate: run_long_term_fate 结果
        basins: {盆地名: (lon_min, lon_max, lat_min, lat_max)}
        origin_lon, origin_lat: 释放位置 (n_particles,); None = 用
            run_long_term_fate 记录的真实释放位置 (meta.origin_lon/lat).

    Returns:
        {"matrix": {(origin, dest): count}, "origins": [...], "dests": [...],
         "row_sums": {origin: total}, "conserved": bool}
        dest ∈ 盆地名 ∪ {"outside", "exited"}. 行和 == n_total (守恒).
    """
    res = fate.result
    n = res.meta["n_particles"]
    final_lon = res.lon[:, -1]
    final_lat = res.lat[:, -1]
    exited = res.exit_code != 0

    if origin_lon is None or origin_lat is None:
        # 优先用 run_long_term_fate 记录的真实释放位置; 兼容手工构造的
        # FateStatistics (无 origin 记录) → 退回第一个 save 步位置
        origin_lon = fate.meta.get("origin_lon", res.lon[:, 0])
        origin_lat = fate.meta.get("origin_lat", res.lat[:, 0])
    origin_lon = np.asarray(origin_lon, dtype=np.float64)
    origin_lat = np.asarray(origin_lat, dtype=np.float64)
    if len(origin_lon) != n or len(origin_lat) != n:
        raise ValueError("origin_lon/lat 长度须 == n_particles")

    origin_names = _assign_basin(origin_lon, origin_lat, basins)

    dest_names = np.full(n, "outside", dtype=object)
    dest_names[exited] = "exited"
    alive = ~exited
    dest_names[alive] = _assign_basin(final_lon[alive], final_lat[alive], basins)

    dest_labels = list(basins) + ["outside", "exited"]
    origin_labels = sorted(set(origin_names.tolist()))

    matrix: dict[tuple[str, str], int] = {}
    row_sums: dict[str, int] = {o: 0 for o in origin_labels}
    for o, d in zip(origin_names, dest_names):
        key = (str(o), str(d))
        matrix[key] = matrix.get(key, 0) + 1
        row_sums[str(o)] += 1

    conserved = sum(row_sums.values()) == n
    return {
        "matrix": matrix,
        "origins": origin_labels,
        "dests": dest_labels,
        "row_sums": row_sums,
        "conserved": bool(conserved),
        "n_total": n,
    }
