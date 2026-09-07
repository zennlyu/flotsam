"""
beaching_validation — 搁浅风险场 vs 真实海滩垃圾观测评分 (Wave AB)
==================================================================

把概率搁浅模型 (W10 advect_with_beaching) 的"逐岸段搁浅风险"与真实
海滩垃圾调查 (OSPAR, beach_litter_io) 做**空间相对排序**对照。

核心问题: 模型认为哪段岸冲上的塑料更多, 与真实调查的排序是否一致?

方法:
    1. beaching_risk_by_segment: 从离岸释放区均匀释放粒子 → 概率搁浅平流
       → 终态搁浅粒子按最近岸段 (segment bbox) 落格计数 → 逐段风险
    2. score_beaching_vs_litter: 模型逐段计数 vs 观测逐段 items/100m 的
       Spearman 秩相关 (对非正态垃圾计数稳健, 只比排序不比绝对量)

诚实边界 (重要, 禁止虚构能力):
    ① 释放源是**均匀离岸代理源** — 真实垃圾源未知 (本地丢弃/河流/远源),
       相关度量的是"流场+搁浅的空间输运结构", 不是源归因。
    ② 模型粒子数 ≠ 观测件数, 只比相对排序 (Spearman), 不比绝对量。
    ③ OSPAR 计数是调查日现存垃圾**存量** (含历史累积/本地丢弃), 不是
       近期海漂搁浅**增量** — 对照的是空间相对风险结构。
    ④ 单一代表流场窗口, 不含季节/年际变化 (逐季对照留待 AB3 扩展)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .beaching import BEACHED, advect_with_beaching, check_mass_conservation


def beaching_risk_by_segment(
    field,
    release_bbox: tuple[float, float, float, float],
    segments: list[dict],
    duration_h: float = 96.0,
    n_particles: int = 300,
    p_beach: float = 1.0,
    p_resuspend: float = 0.0,
    dt: float = 1800.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
    onshore_speed_ms: float = 0.0,
    onshore_band_km: float = 0.0,
) -> dict:
    """从离岸释放区均匀释放粒子 → 概率搁浅 → 逐岸段搁浅计数.

    Args:
        field: 流场 (CurrentField2D, 含陆地 NaN 掩码)
        release_bbox: (lon_min, lon_max, lat_min, lat_max) 释放区
        segments: 岸段列表, 每项 {id, lon_min, lon_max, lat_min, lat_max}
        duration_h: 平流时长 (小时)
        n_particles: 释放粒子数 (均匀随机)
        p_beach, p_resuspend, dt, seed, windage, wind_uv_fn: 同 advect_with_beaching
        onshore_speed_ms, onshore_band_km: AL3 — 向岸输运参数化 (同
            advect_with_beaching; 默认 0 = 关闭)

    Returns:
        dict: counts {seg_id: n_beached, "outside": n}, n_beached,
              n_floating, n_exited, n_released, ledger_ok, meta
    """
    lon_min, lon_max, lat_min, lat_max = release_bbox
    t0 = float(field.time[0])
    rng = np.random.default_rng(seed)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", rng.uniform(lon_min, lon_max, n_particles)),
            "lat": ("p_id", rng.uniform(lat_min, lat_max, n_particles)),
            "release_date": (
                "p_id",
                np.full(n_particles, pd.Timestamp(t0, unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n_particles, dtype=np.int64)},
    )

    num_timesteps = int(duration_h * 3600 / dt)
    res = advect_with_beaching(
        field,
        p0,
        start_time=t0,
        dt=dt,
        num_timesteps=num_timesteps,
        save_every=max(num_timesteps // 4, 1),
        p_beach=p_beach,
        p_resuspend=p_resuspend,
        seed=seed,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        onshore_speed_ms=onshore_speed_ms,
        onshore_band_km=onshore_band_km,
    )

    # 终态搁浅粒子位置
    beached_mask = res.state[:, -1] == BEACHED
    blon = res.lon[:, -1][beached_mask]
    blat = res.lat[:, -1][beached_mask]

    counts: dict[str, int] = {s["id"]: 0 for s in segments}
    counts["outside"] = 0
    for lo, la in zip(blon, blat):
        placed = False
        for s in segments:
            if s["lon_min"] <= lo < s["lon_max"] and s["lat_min"] <= la < s["lat_max"]:
                counts[s["id"]] += 1
                placed = True
                break
        if not placed:
            counts["outside"] += 1

    final_state = res.state[:, -1]
    alive = res.exit_code == 0
    n_floating = int(np.sum(final_state[alive] != BEACHED))
    n_exited = int(np.sum(~alive))
    ledger = check_mass_conservation(res)

    return {
        "counts": counts,
        "n_beached": int(res.n_beached_final),
        "n_floating": n_floating,
        "n_exited": n_exited,
        "n_released": n_particles,
        "ledger_ok": bool(ledger["conserved"]),
        "meta": {
            "p_beach": p_beach,
            "duration_h": duration_h,
            "n_particles": n_particles,
            "seed": seed,
            "release_bbox": release_bbox,
            "onshore_speed_ms": onshore_speed_ms,
            "onshore_band_km": onshore_band_km,
        },
    }


def _nearest_wet_cell(field, lon: float, lat: float, max_deg: float = 1.5):
    """陆格点 → 最近海格中心 (AC3: 探针口径恢复 — 河口口门点常落陆掩码).

    与 BZ 的 _relocate_dry_sources_to_water 同一思想 (亚格修正): HYCOM
    1/12° 把河口掩成陆地, 原地释放的粒子会坍缩为点质量 (实测 AC3 首跑
    4/5 源 U=V=0 → 搁浅仅 3/1500). 半径逐圈外扩找首个海格 (equirectangular
    距离, 找不到抛 RuntimeError — 调用方如实报错).
    """
    for r in np.arange(0.1, max_deg + 1e-9, 0.1):
        best = None
        dlon = np.arange(max(0.0, lon - r), min(180.0, lon + r) + 1e-9,
                         max(float(np.abs(np.diff(field.lon).mean())), 0.01))
        dlat = np.arange(max(-89.9, lat - r), min(89.9, lat + r) + 1e-9,
                         max(float(np.abs(np.diff(field.lat).mean())), 0.01))
        for la in dlat:
            for lo in dlon:
                if bool(field.in_ocean_2d(np.array([lo]), np.array([la]))[0]):
                    d = (lo - lon) ** 2 + (la - lat) ** 2
                    if best is None or d < best[0]:
                        best = (d, lo, la)
        if best is not None:
            return float(best[1]), float(best[2])
    raise RuntimeError(
        f"({lon}, {lat}) 半径 {max_deg}° 内无海格 — 源点远在内陆?"
    )


def _allocate_point_release(
    points: list[tuple[float, float, float]], n_particles: int
) -> list[int]:
    """点源清单 → 逐源粒子数 (AC1: AB 翻正路径 — 逐河口源解析释放).

    n_i = round(w_i/Σw · n_particles), 舍入余数给最大权重源 (并列取先,
    确定性), 总数守恒 = n_particles. 与 AC 探针 (南海 5 河口加权释放)
    同一口径.
    """
    w = np.array([float(p[2]) for p in points], dtype=np.float64)
    if not np.all(w > 0):
        raise ValueError("release_points 权重须 > 0")
    total = w.sum()
    n_by = [int(round(wi / total * n_particles)) for wi in w]
    deficit = n_particles - sum(n_by)
    if deficit != 0:
        n_by[int(np.argmax(w))] += deficit
    assert sum(n_by) == n_particles  # 守恒铁律
    return n_by


def beaching_risk_by_beach(
    field,
    beaches: list[dict],
    release_bbox: tuple[float, float, float, float] | None = None,
    release_points: list[tuple[float, float, float]] | None = None,
    duration_h: float = 96.0,
    n_particles: int = 300,
    p_beach: float = 1.0,
    p_resuspend: float = 0.0,
    dt: float = 1800.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
    onshore_speed_ms: float = 0.0,
    onshore_band_km: float = 0.0,
) -> dict:
    """从离岸释放区均匀释放粒子 → 概率搁浅 → 逐**点海滩**最近邻搁浅计数.

    与 beaching_risk_by_segment 的区别: 海滩是点 (OSPAR 100m 单元坐标),
    不是 bbox 岸段。搁浅粒子按 haversine 最近海滩分配 (全覆盖, 无
    outside)。适合 AB3 真实战役 (OSPAR 点海滩对照)。

    Args:
        field: 流场 (CurrentField2D, 含陆地 NaN 掩码)
        release_bbox: (lon_min, lon_max, lat_min, lat_max) 释放区 (与
            release_points 互斥; 两者都不给 → ValueError)
        release_points: [(lon, lat, weight), ...] 点源清单 (AC1 — 逐河口
            源解析释放; 粒子按权重分配, 亚格抖动 1/10 格距; 源点须在海中,
            落陆由调用方保证 — 与 AC 探针口径一致的诚实边界)
        beaches: 海滩列表, 每项 {id, lon, lat}
        其余同 beaching_risk_by_segment (含 AL3 onshore_speed_ms/onshore_band_km)

    Returns:
        dict: counts {beach_id: n_beached}, n_beached, n_floating,
              n_exited, n_released, ledger_ok, meta
    """
    # AC1: 释放模式互斥 — bbox 均匀 (AB 口径) vs points 逐河口加权 (AC 口径)
    if release_bbox is not None and release_points is not None:
        raise ValueError(
            "release_points 与 release_bbox 互斥 — 逐河口点源 (AC 口径)"
            "与均匀离岸 (AB 口径) 不能同给, 二选一"
        )
    if release_bbox is None and release_points is None:
        raise ValueError("须给 release_bbox (均匀) 或 release_points (点源) 之一")
    t0 = float(field.time[0])
    rng = np.random.default_rng(seed)
    if release_bbox is not None:
        lon_min, lon_max, lat_min, lat_max = release_bbox
        rlons = rng.uniform(lon_min, lon_max, n_particles)
        rlats = rng.uniform(lat_min, lat_max, n_particles)
        release_mode = "bbox"
        n_sources = 0
        release_relocated = []
    else:
        n_by = _allocate_point_release(release_points, n_particles)
        rlons = np.empty(n_particles)
        rlats = np.empty(n_particles)
        i0 = 0
        dlon = (
            float(np.abs(np.diff(field.lon).mean())) / 10
            if len(field.lon) > 1 else 0.01
        )
        dlat = (
            float(np.abs(np.diff(field.lat).mean())) / 10
            if len(field.lat) > 1 else 0.01
        )
        relocated = []
        for (slon, slat, _w), ni in zip(release_points, n_by):
            sl = slice(i0, i0 + ni)
            elon, elat = slon, slat
            if not bool(field.in_ocean_2d(np.array([slon]),
                                          np.array([slat]))[0]):
                # AC3 (探针口径恢复): 河口口门点常落陆掩码格 (HYCOM 1/12°
                # 把河口掩成陆地 — BZ 同款问题), 偏移到最近海格中心
                elon, elat = _nearest_wet_cell(field, slon, slat)
                relocated.append((slon, slat, elon, elat))
            rlons[sl] = elon + rng.uniform(-dlon, dlon, ni)
            rlats[sl] = elat + rng.uniform(-dlat, dlat, ni)
            i0 += ni
        release_mode = "points"
        n_sources = len(release_points)
        release_relocated = relocated
    p0 = xr.Dataset(
        {
            "lon": ("p_id", rlons),
            "lat": ("p_id", rlats),
            "release_date": (
                "p_id",
                np.full(n_particles, pd.Timestamp(t0, unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n_particles, dtype=np.int64)},
    )

    num_timesteps = int(duration_h * 3600 / dt)
    res = advect_with_beaching(
        field,
        p0,
        start_time=t0,
        dt=dt,
        num_timesteps=num_timesteps,
        save_every=max(num_timesteps // 4, 1),
        p_beach=p_beach,
        p_resuspend=p_resuspend,
        seed=seed,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        onshore_speed_ms=onshore_speed_ms,
        onshore_band_km=onshore_band_km,
    )

    beached_mask = res.state[:, -1] == BEACHED
    blon = res.lon[:, -1][beached_mask]
    blat = res.lat[:, -1][beached_mask]

    bids = [b["id"] for b in beaches]
    blons = np.array([b["lon"] for b in beaches])
    blats = np.array([b["lat"] for b in beaches])
    counts: dict[str, int] = {bid: 0 for bid in bids}
    for lo, la in zip(blon, blat):
        d = _haversine_km(lo, la, blons, blats)
        counts[bids[int(np.argmin(d))]] += 1

    final_state = res.state[:, -1]
    alive = res.exit_code == 0
    n_floating = int(np.sum(final_state[alive] != BEACHED))
    n_exited = int(np.sum(~alive))
    ledger = check_mass_conservation(res)

    return {
        "counts": counts,
        "n_beached": int(res.n_beached_final),
        "n_floating": n_floating,
        "n_exited": n_exited,
        "n_released": n_particles,
        "ledger_ok": bool(ledger["conserved"]),
        "meta": {
            "p_beach": p_beach,
            "duration_h": duration_h,
            "n_particles": n_particles,
            "seed": seed,
            "release_bbox": release_bbox,
            "release_mode": release_mode,
            "n_point_sources": n_sources,
            "release_relocated": [
                {"from_lon": a, "from_lat": b, "to_lon": c, "to_lat": d}
                for a, b, c, d in release_relocated
            ],
            "n_beaches": len(beaches),
            "onshore_speed_ms": onshore_speed_ms,
            "onshore_band_km": onshore_band_km,
        },
    }


def _haversine_km(lon1, lat1, lon2, lat2):
    """haversine 大圆距离 (km), 支持标量 vs 数组."""
    R = 6371.0
    dla = np.radians(np.asarray(lat2) - lat1)
    dlo = np.radians(np.asarray(lon2) - lon1)
    a = (
        np.sin(dla / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlo / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(a))


def campaign_pass_criteria(rho: float | None, p: float | None) -> bool:
    """AC 系战役的预注册通过判据 (AC1 固化语义, AC2 正式战役消费).

    通过 = 模型搁浅计数与观测丰度的 Spearman **正相关且显著**
    (rho > 0 且 p < 0.05) — 即"复现观测排序". 其余一律不通过, 含:
    显著负相关 (模型与观测反序 — 诚实负结果, 探针两季均为此类) /
    正相关不显著 / 无相关. 诚实边界: 战役可能仍为负结果, 负结果同样是
    可辩护的科学产出 (Wave AB/AC 探针的教训固化).
    """
    if rho is None or p is None:
        return False
    return bool(rho > 0 and p < 0.05)


def run_beaching_validation(
    field,
    beaches: list[dict],
    observed_items: dict[str, float],
    release_bbox: tuple[float, float, float, float] | None = None,
    release_points: list[tuple[float, float, float]] | None = None,
    duration_h: float = 96.0,
    n_particles: int = 300,
    p_beach: float = 1.0,
    seed: int = 42,
    windage: float = 0.0,
    wind_uv_fn=None,
    onshore_speed_ms: float = 0.0,
    onshore_band_km: float = 0.0,
) -> dict:
    """搁浅验证战役核心: 模型逐海滩风险 vs 观测 items/100m → Spearman.

    编排 beaching_risk_by_beach (模型侧) + score_beaching_vs_litter
    (评分侧)。observed_items 为空时只产出模型计数 (score.n_common=0,
    rho=None), 供先跑模型再补观测的两段式工作流。

    Args:
        field: 流场 (CurrentField2D)
        beaches: 海滩列表 {id, lon, lat}
        observed_items: {beach_id: items_per_100m} 观测丰度
        release_bbox: 离岸释放区
        duration_h, n_particles, p_beach, seed, windage, wind_uv_fn:
            同 beaching_risk_by_beach
        onshore_speed_ms, onshore_band_km: AL3 向岸输运参数化 (默认关闭)

    Returns:
        dict: counts / n_beached / n_released / ledger_ok / score / meta
    """
    risk = beaching_risk_by_beach(
        field,
        release_bbox=release_bbox,
        release_points=release_points,
        beaches=beaches,
        duration_h=duration_h,
        n_particles=n_particles,
        p_beach=p_beach,
        seed=seed,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        onshore_speed_ms=onshore_speed_ms,
        onshore_band_km=onshore_band_km,
    )
    score = score_beaching_vs_litter(risk["counts"], observed_items)
    return {
        "counts": risk["counts"],
        "n_beached": risk["n_beached"],
        "n_floating": risk["n_floating"],
        "n_exited": risk["n_exited"],
        "n_released": risk["n_released"],
        "ledger_ok": risk["ledger_ok"],
        "score": score,
        "meta": risk["meta"],
    }


def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩 (ties 取平均), 纯 numpy 实现."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    # 处理 ties: 同值取平均秩
    vals, inv, cnts = np.unique(x, return_inverse=True, return_counts=True)
    for i, v in enumerate(vals):
        if cnts[i] > 1:
            idx = inv == i
            ranks[idx] = ranks[idx].mean()
    return ranks


def _betacf(a: float, b: float, x: float) -> float:
    """正则化不完全 beta 函数的连分式 (Lentz 法, Numerical Recipes)."""
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """正则化不完全 beta 函数 I_x(a, b), 纯 numpy (无 scipy 依赖)."""
    from math import exp, lgamma

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * np.log(x) + b * np.log(1.0 - x)
    bt = exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf_two_tailed(t: float, df: int) -> float:
    """t 分布双尾 p 值: P(|T| > |t|), T ~ t(df). 纯 numpy."""
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def _spearman_pvalue(rho: float, n: int) -> float | None:
    """Spearman rho 的双尾 p 值 (t 近似). 样本 <3 或 |rho|=1 → None."""
    if n < 3:
        return None
    if abs(rho) >= 1.0:
        return 0.0  # 完美单调, p→0
    denom = 1.0 - rho * rho
    if denom <= 0:
        return 0.0
    t = rho * np.sqrt((n - 2) / denom)
    return _t_sf_two_tailed(abs(t), n - 2)


def score_beaching_vs_litter(
    model_counts: dict[str, int],
    observed_items: dict[str, float],
) -> dict:
    """模型逐段搁浅计数 vs 观测逐段 items/100m 的 Spearman 秩相关.

    只对共同段评分 (outside/缺失段不参与)。样本数 <3 时秩相关不可靠,
    诚实返回 rho=None (不虚构统计量)。

    Args:
        model_counts: {seg_id: n_beached} (可含 "outside", 自动排除)
        observed_items: {seg_id: items_per_100m}

    Returns:
        dict: spearman_rho (float | None), n_common, common_segments,
              honest_boundary
    """
    common = [k for k in model_counts if k in observed_items and k != "outside"]
    n = len(common)
    if n < 3:
        return {
            "spearman_rho": None,
            "p_value": None,
            "n_common": n,
            "common_segments": common,
            "honest_boundary": (
                "样本数 <3, Spearman 秩相关不可靠, 返回 None; "
                "OSPAR 计数为调查日垃圾存量 (stock), 非近期海漂搁浅增量, "
                "对照的是空间相对风险排序, 非绝对件数"
            ),
        }

    m = np.array([float(model_counts[k]) for k in common])
    o = np.array([float(observed_items[k]) for k in common])
    rm = _rankdata(m)
    ro = _rankdata(o)
    # Pearson on ranks
    if rm.std() == 0 or ro.std() == 0:
        rho = 0.0  # 一方无变异, 相关无定义, 取 0 (诚实: 无排序信息)
    else:
        rho = float(np.corrcoef(rm, ro)[0, 1])
    p = _spearman_pvalue(rho, n)

    return {
        "spearman_rho": rho,
        "p_value": p,
        "n_common": n,
        "common_segments": common,
        "honest_boundary": (
            "OSPAR 计数为调查日垃圾存量 (stock), 非近期海漂搁浅增量; "
            "模型粒子数为均匀离岸代理源, 对照的是空间相对风险排序, "
            "非绝对件数, 非源归因; p 值为 t 近似双尾检验"
        ),
    }


# ============================================================
# AB3 — OSPAR 真实战役编排
# ============================================================
def _fetch_ospar(**kwargs):
    """OSPAR 拉取注入点 (测试 monkeypatch)."""
    from .beach_litter_io import fetch_ospar_beach_litter

    return fetch_ospar_beach_litter(**kwargs)


def _load_field(**kwargs):
    """HYCOM 历史流场注入点 (测试 monkeypatch)."""
    from .hycom_currents import fetch_hycom_historical
    from .numpy_advector import CurrentField2D

    ds = fetch_hycom_historical(**kwargs)
    return CurrentField2D(ds)


# AC2: 南海域 5 河口清单 — AC 探针的临时脚本坐标正式化.
# 权重 = Meijer et al. (2021) 河口塑料通量的相对量级 (量级参考, 非精确
# 排名; Rhine 主导是共识). 坐标 = 河口口门点 (粗于实际羽流, 源解析建模
# 的下一步精化方向 — 诚实边界: 点坐标是该口径的最大不确定度来源).
# AB 口径的默认释放区 (战役历史默认, 提为常量供断言/文档引用)
AB_DEFAULT_RELEASE_BBOX = (3.5, 8.5, 51.2, 55.3)

SOUTHERN_NORTH_SEA_ESTUARIES = [
    {"name": "Rhine",    "lon": 4.05, "lat": 51.95, "weight": 1.00},
    {"name": "Scheldt",  "lon": 3.55, "lat": 51.45, "weight": 0.55},
    {"name": "Ems",      "lon": 7.20, "lat": 53.42, "weight": 0.25},
    {"name": "Weser",    "lon": 8.20, "lat": 53.55, "weight": 0.35},
    {"name": "Elbe",     "lon": 8.90, "lat": 53.85, "weight": 0.45},
]


def run_ospar_beaching_campaign(
    region: str = "3. Southern North Sea",
    release_bbox: tuple[float, float, float, float] | None = None,
    release_points: list[tuple[float, float, float]] | None = None,
    # release_bbox=None 且无 release_points → 退回 AB 默认释放区
    # (3.5, 8.5, 51.2, 55.3) — 旧调用方 (只传区域) 逐位不变
    field_bbox: tuple[float, float, float, float] | None = None,
    start: str = "2024-06-01",
    duration_h: float = 336.0,
    n_particles: int = 1200,
    p_beach: float = 1.0,
    seed: int = 42,
    layer_name: str | None = None,
    cache_dir=None,
    verbose: bool = True,
    onshore_speed_ms: float = 0.0,
    onshore_band_km: float = 0.0,
) -> dict:
    """OSPAR 真实海滩垃圾 vs 概率搁浅模型验证战役.

    流程: 拉 OSPAR 观测 (region 过滤) → 聚合逐海滩 → 拉 HYCOM 历史流场
    (覆盖释放区+海滩) → 均匀离岸释放 → 概率搁浅 → 逐海滩最近邻计数 →
    Spearman vs 观测 items/100m.

    诚实边界 (继承 beaching_validation 模块): 均匀离岸代理源、存量非增量、
    只比相对排序。另加: 单一代表流场窗口 (start 起 duration_h), 不含
    季节/年际变化; 海滩点最近邻分配存在尺度匹配误差。

    Args:
        region: OSPAR 海域 (默认 Southern North Sea)
        release_bbox: 离岸释放区
        field_bbox: 流场拉取域 (默认 = 释放区 ∪ 海滩外扩 0.5°)
        start: 流场窗口起始日 (YYYY-MM-DD, 须在 HYCOM 存档内)
        duration_h, n_particles, p_beach, seed: 同 run_beaching_validation
        layer_name: OSPAR 图层 (默认 DEFAULT_LAYER)
        cache_dir: HYCOM 缓存目录
        onshore_speed_ms, onshore_band_km: AL3 向岸输运参数化 (默认关闭;
            扫描见 onshore_sweep 模块)

    Returns:
        dict: error / region / n_beaches / counts / observed / n_beached /
              n_released / ledger_ok / score / meta
    """
    from .beach_litter_io import aggregate_by_beach

    out: dict = {"error": None, "region": region, "n_beaches": 0}

    # AC2: 都未给 → AB 默认释放区 (旧调用方兼容; 都给 → 互斥 error)
    if release_bbox is None and release_points is None:
        release_bbox = AB_DEFAULT_RELEASE_BBOX
    # AC2: 口径互斥 — 与 beaching_risk_by_beach 同语义, 战役层给可读 error
    if release_bbox is not None and release_points is not None:
        out["error"] = (
            "release_points 与 release_bbox 互斥 — 逐河口点源 (AC 口径) "
            "与均匀离岸 (AB 口径) 不能同给, 二选一"
        )
        return out

    # ---- 1. OSPAR 观测 ----
    try:
        kw = {"region": region, "timeout": 90.0}
        if layer_name is not None:
            kw["layer_name"] = layer_name
        surveys = _fetch_ospar(**kw)
    except (RuntimeError, OSError) as e:
        out["error"] = f"OSPAR 拉取失败: {e}"
        return out
    agg = aggregate_by_beach(surveys)
    if not agg:
        out["error"] = f"region {region!r} 无 OSPAR 观测"
        return out

    # ---- 2. 流场域 = 释放域 ∪ 海滩, 外扩 0.5° ----
    # (点源模式: 释放点并入; bbox 模式: 释放区角点并入 — AC2 两种口径同构)
    if release_bbox is not None:
        lon_min, lon_max, lat_min, lat_max = release_bbox
        ext_lon = [lon_min, lon_max]
        ext_lat = [lat_min, lat_max]
    else:
        ext_lon = [p[0] for p in release_points]
        ext_lat = [p[1] for p in release_points]
    all_lon = [a["lon"] for a in agg.values()] + ext_lon
    all_lat = [a["lat"] for a in agg.values()] + ext_lat
    if field_bbox is None:
        m = 0.5
        field_bbox = (
            min(all_lon) - m,
            max(all_lon) + m,
            min(all_lat) - m,
            max(all_lat) + m,
        )
    beaches = []
    observed: dict[str, float] = {}
    for bid, a in agg.items():
        if (
            field_bbox[0] <= a["lon"] <= field_bbox[1]
            and field_bbox[2] <= a["lat"] <= field_bbox[3]
        ):
            beaches.append({"id": bid, "lon": a["lon"], "lat": a["lat"]})
            observed[bid] = a["mean_items_per_100m"]
    if len(beaches) < 3:
        out["error"] = f"流场域内海滩不足 3 个 (仅 {len(beaches)})"
        return out
    out["n_beaches"] = len(beaches)
    if verbose:
        print(f"  [ospar] {region}: {len(beaches)} 海滩")

    # ---- 3. HYCOM 历史流场 ----
    t0 = pd.Timestamp(start, tz="UTC").timestamp()
    try:
        field = _load_field(
            lon_min=field_bbox[0],
            lon_max=field_bbox[1],
            lat_min=field_bbox[2],
            lat_max=field_bbox[3],
            start_unix=t0,
            duration_h=duration_h,
            cache_dir=cache_dir,
            verbose=verbose,
        )
    except RuntimeError as e:
        out["error"] = f"HYCOM 流场拉取失败: {e}"
        return out

    # ---- 4. 搁浅验证 ----
    res = run_beaching_validation(
        field,
        beaches=beaches,
        observed_items=observed,
        release_bbox=release_bbox,
        release_points=release_points,
        duration_h=duration_h,
        n_particles=n_particles,
        p_beach=p_beach,
        seed=seed,
        onshore_speed_ms=onshore_speed_ms,
        onshore_band_km=onshore_band_km,
    )
    out.update(
        {
            "counts": res["counts"],
            "observed": observed,
            "n_beached": res["n_beached"],
            "n_floating": res["n_floating"],
            "n_exited": res["n_exited"],
            "n_released": res["n_released"],
            "ledger_ok": res["ledger_ok"],
            "score": res["score"],
            "meta": {**res["meta"], "start": start, "field_bbox": field_bbox},
        }
    )
    # AC2: 预注册判据 (AC1 固化) — 如实记录通过与否, 不预断言
    _rho = (res.get("score") or {}).get("spearman_rho")
    _p = (res.get("score") or {}).get("p_value")
    out["pass_criteria"] = campaign_pass_criteria(_rho, _p)
    if verbose:
        rho = res["score"]["spearman_rho"]
        p = res["score"]["p_value"]
        print(
            f"  [ospar] 搁浅 {res['n_beached']}/{res['n_released']}, "
            f"Spearman rho={rho if rho is None else round(rho, 3)}, "
            f"p={p if p is None else round(p, 3)}"
        )
    return out


def render_beaching_report(res: dict) -> str:
    """OSPAR 搁浅验证战役 → markdown 报告."""
    lines = [
        "# 搁浅预测 vs 真实海滩垃圾验证报告 (OSPAR)",
        "",
        f"> 海域：{res.get('region', '—')}"
        f" ｜ 数据源：OSPAR ODIMS Marine Litter Beach Monitoring 2024"
        f" ｜ 流场：HYCOM GLBy0.08 1/12° 历史分析",
        "",
    ]
    if res.get("error"):
        lines += [f"**战役失败**: {res['error']}", ""]
        return "\n".join(lines)

    score = res.get("score", {})
    rho = score.get("spearman_rho")
    p = score.get("p_value")
    lines += [
        f"均匀离岸释放 {res.get('n_released', 0)} 粒子"
        f"（{res.get('meta', {}).get('duration_h', 0):.0f} h, "
        f"p_beach={res.get('meta', {}).get('p_beach', 1.0)}）→ "
        f"搁浅 {res.get('n_beached', 0)} 粒"
        f"（{res.get('n_beached', 0) / max(res.get('n_released', 1), 1) * 100:.0f}%）, "
        f"逐海滩最近邻分配, 与 OSPAR 塑料件数/100m 做 Spearman 秩相关。",
        "",
        f"**Spearman rho = {rho if rho is None else round(rho, 3)}**"
        f"（n={score.get('n_common', 0)} 海滩, "
        f"p={p if p is None else round(p, 3)}）",
        "",
        "## 逐海滩: 模型搁浅计数 vs 观测塑料件数/100m",
        "",
        "| 海滩 | 模型搁浅(粒) | 观测(items/100m) |",
        "|---|---|---|",
    ]
    counts = res.get("counts", {})
    observed = res.get("observed", {})
    for bid in sorted(counts, key=lambda k: -counts[k]):
        obs = observed.get(bid)
        obs_s = f"{obs:.0f}" if obs is not None else "—"
        lines.append(f"| {bid} | {counts[bid]} | {obs_s} |")

    lines += [
        "",
        "---",
        "**诚实边界**: ① OSPAR 计数是调查日垃圾**存量** (含本地丢弃/河流/"
        "历史累积), 非近期海漂搁浅**增量** — 对照的是空间相对风险排序, "
        "非绝对件数. ② 模型释放源是均匀离岸代理源 (真实垃圾源未知), "
        "相关度量的是流场+搁浅的空间输运结构, 非源归因. ③ 单一代表流场"
        "窗口, 不含季节/年际变化. ④ 海滩点最近邻分配存在尺度匹配误差. "
        "⑤ p 值为 t 近似双尾检验, 样本量有限时置信区间宽.",
    ]
    return "\n".join(lines)


def render_beaching_figure(res: dict, path):
    """OSPAR 搁浅验证 → 案例图 (逐海滩模型计数 vs 观测散点)."""
    import matplotlib

    matplotlib.use("Agg")
    try:
        from .report import _setup_cjk_font

        _setup_cjk_font()
    except Exception:  # noqa: BLE001 - 字体缺失不阻塞
        pass
    import matplotlib.pyplot as plt

    counts = res.get("counts", {})
    observed = res.get("observed", {})
    common = [k for k in counts if k in observed]
    xs = [counts[k] for k in common]
    ys = [observed[k] for k in common]
    score = res.get("score", {})
    rho = score.get("spearman_rho")

    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.tick_params(colors="#8b949e", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.scatter(
        xs, ys, s=60, color="#58a6ff", edgecolors="#e6edf3", linewidths=0.8, zorder=5
    )
    for k, x, y in zip(common, xs, ys):
        ax.annotate(
            k,
            (x, y),
            textcoords="offset points",
            xytext=(5, 4),
            color="#8b949e",
            fontsize=7,
        )
    ax.set_xlabel("模型搁浅计数 (粒, 均匀离岸代理源)", color="#8b949e", fontsize=10)
    ax.set_ylabel("OSPAR 观测塑料 (items/100m)", color="#8b949e", fontsize=10)
    rho_s = "—" if rho is None else f"{rho:.3f}"
    ax.set_title(
        f"搁浅预测 vs 真实海滩垃圾 — {res.get('region', '')} "
        f"(Spearman ρ={rho_s}, n={score.get('n_common', 0)})",
        color="#e6edf3",
        fontsize=11,
    )
    ax.grid(True, color="#21262d", linewidth=0.5, alpha=0.5)
    fig.text(
        0.99,
        0.01,
        "对照空间相对排序, 非绝对量; OSPAR 为存量非增量",
        ha="right",
        color="#8b949e",
        fontsize=7,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
