"""
flotsam_watershed.land_prior — L1-A 农村露天垃圾空间风险先验场
==============================================================

将公开地理与历史治理特征映射为与 flotsam_pipeline.models.ProbabilityField
完全同构的空间风险先验场, 直接复用 flotsam_pipeline.eig_planner.cell_eig
进行无人机主动巡检选点:

    logit(p0(x, t)) = β0
                    + β1 * f_road(d_road)         # 乡道可达性偏态钟形响应
                    + β2 * f_settle(d_village)    # 村缘“三不管”环带效应
                    + β3 * S_conceal(TPI, land)   # 洼地/坑塘/河堤背坡隐蔽度
                    + β4 * I_gap(d_transfer)      # 正规垃圾转运设施缺口
                    + β5 * H_rebound(x, t)        # 历史偷倒点清后反弹记忆

诚实边界:
- 默认权重 β 为基于 GeoAI 非法倾倒文献的**启发式工程先验 (C 级)**,
  首次在真实县域部署前须用本地历史巡飞标注做逻辑回归交叉验证校准.
- 河道像元 (reach_mask >= 0) 的陆域堆放先验置零, 避免与水面漂浮物混淆.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from flotsam_pipeline.eig_planner import binary_entropy, cell_eig
from flotsam_pipeline.models import ProbabilityField

from .models import (
    LANDUSE_BARE,
    LANDUSE_FARMLAND,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
    LANDUSE_SHRUB,
    WatershedGraph,
)


@dataclass
class LandPriorWeights:
    """农村露天垃圾空间风险逻辑回归权重 (工程先验, 支持外场拟合覆盖)."""

    intercept: float = -4.25
    w_road: float = 1.45
    w_settle: float = 1.05
    w_conceal: float = 1.35
    w_gap: float = 0.85
    w_rebound: float = 2.25
    road_peak_m: float = 90.0
    road_log_sigma: float = 1.05
    settle_min_m: float = 140.0
    settle_peak_m: float = 650.0
    settle_sigma_m: float = 550.0
    transfer_scale_m: float = 2500.0
    rebound_shape_k: float = 1.6


def compute_tpi(dem_m: np.ndarray, window: int = 5) -> np.ndarray:
    """地形位置指数 TPI = 局部高程 - 邻域均值高程 (负值 = 洼地/沟壑/坑塘)."""
    dem = np.asarray(dem_m, dtype=np.float64)
    local_mean = uniform_filter(dem, size=window, mode="nearest")
    return dem - local_mean


def compute_rebound_risk(
    days_since_clean: float,
    rebound_period_days: float,
    shape_k: float = 1.6,
) -> float:
    """韦布尔反弹曲线 H(t) = 1 - exp(-(t / τ)^k) ∈ [0, 1]."""
    if days_since_clean <= 0.0:
        return 0.0
    tau = max(float(rebound_period_days), 1.0)
    return float(1.0 - np.exp(-((days_since_clean / tau) ** shape_k)))


def build_land_risk_prior(
    wg: WatershedGraph,
    *,
    weights: LandPriorWeights | None = None,
    rebound_history: dict[tuple[int, int], tuple[float, float]] | None = None,
) -> ProbabilityField:
    """构建陆域露天垃圾风险先验场, 输出标准 ProbabilityField.

    Args:
        wg: 流域地形与 GIS 网格
        weights: 逻辑回归先验权重 (None = 文献启发式先验)
        rebound_history: {(row, col): (days_since_clean, rebound_period_days)}

    Returns:
        ProbabilityField:
            - prob: 归一化空间风险分布 (sum == 1, 河道像元为 0)
            - uncertainty: 逐格二元先验熵 H(p0) (nats)
            - meta["prior_presence_prob"]: (nlat, nlon) 原始先验存在概率 p0 ∈ [0, 1]
    """
    w = weights or LandPriorWeights()
    land_mask = wg.reach_mask < 0

    # 1. 道路可达性钟形响应 (紧贴乡道太显眼、离路太远车进不去)
    d_road = np.maximum(wg.road_dist_m, 1.0)
    f_road = np.exp(
        -0.5 * ((np.log(d_road) - np.log(w.road_peak_m)) / w.road_log_sigma) ** 2
    )

    # 2. 聚落边缘环带 (避开村中心保洁区, 聚焦村际结合部)
    d_vil = wg.village_dist_m
    f_settle = np.where(
        d_vil >= w.settle_min_m,
        np.exp(-0.5 * ((d_vil - w.settle_peak_m) / w.settle_sigma_m) ** 2),
        0.15 * (d_vil / max(w.settle_min_m, 1.0)),
    )

    # 3. 地形与地物隐蔽度 (洼地/坑塘 TPI<0 + 裸土荒地/草坡)
    tpi = compute_tpi(wg.dem_m, window=5)
    tpi_scale = max(float(np.std(tpi)), 1.0)
    depress = np.clip(-tpi / (2.0 * tpi_scale), 0.0, 1.5)
    lu_conceal = np.zeros_like(wg.dem_m, dtype=np.float64)
    lu_conceal[wg.landuse == LANDUSE_BARE] = 1.0
    lu_conceal[wg.landuse == LANDUSE_GRASS] = 0.50
    lu_conceal[wg.landuse == LANDUSE_SHRUB] = 0.40
    lu_conceal[wg.landuse == LANDUSE_PAVED] = -0.15
    lu_conceal[wg.landuse == LANDUSE_FARMLAND] = -0.35
    lu_conceal[wg.landuse == LANDUSE_GREENHOUSE] = -0.55
    s_conceal = 0.55 * depress + 0.45 * lu_conceal

    # 4. 正规垃圾转运站服务缺口
    i_gap = np.clip(
        wg.transfer_station_dist_m / max(w.transfer_scale_m, 100.0), 0.0, 1.5
    )

    # 5. 历史清扫点反弹记忆
    h_rebound = np.zeros_like(wg.dem_m, dtype=np.float64)
    if rebound_history:
        for (r, c), (days_ago, tau_days) in rebound_history.items():
            if 0 <= r < wg.nlat and 0 <= c < wg.nlon and land_mask[r, c]:
                h_rebound[r, c] = compute_rebound_risk(
                    days_ago, tau_days, w.rebound_shape_k
                )

    logits = (
        w.intercept
        + w.w_road * f_road
        + w.w_settle * f_settle
        + w.w_conceal * s_conceal
        + w.w_gap * i_gap
        + w.w_rebound * h_rebound
    )
    # 工程硬纪律 (与 flotsam_pipeline 对齐): 未经观测确认前, 先验概率封顶 0.55,
    # 绝不允许纯靠先验越过 0.70 派单确认线 (先巡航确认, 再谈清扫).
    p0 = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    p0 = np.where(land_mask, np.minimum(p0, 0.55), 0.0)

    total = float(p0.sum())
    prob = p0 / total if total > 0 else np.zeros_like(p0)
    uncertainty = np.where(land_mask, binary_entropy(p0), 0.0)

    return ProbabilityField(
        lon=wg.lon.copy(),
        lat=wg.lat.copy(),
        prob=prob,
        uncertainty=uncertainty,
        meta={
            "watershed_id": wg.watershed_id,
            "domain": "land",
            "maturity_level": "C_heuristic_prior",
            "prior_presence_prob": p0,
            "rebound_field": h_rebound,
        },
    )


def rank_survey_cells_eig(
    pf: ProbabilityField,
    *,
    p_detect: float = 0.80,
    p_false_alarm: float | np.ndarray = 0.06,
    top_k: int = 80,
) -> list[tuple[int, int, float]]:
    """复用 flotsam_pipeline.eig_planner.cell_eig 对陆域格按期望信息增益排序."""
    p0 = np.asarray(pf.meta.get("prior_presence_prob", pf.prob), dtype=np.float64)
    p_fa_arr = np.broadcast_to(np.asarray(p_false_alarm, dtype=np.float64), p0.shape)

    # 逐格按上下文虚警率计算精确 EIG (保持与 eig_planner.cell_eig 数值完全一致)
    eig = np.zeros_like(p0, dtype=np.float64)
    unique_fa = np.unique(p_fa_arr)
    for fa in unique_fa:
        mask = p_fa_arr == fa
        eig[mask] = cell_eig(p0[mask], p_detect=p_detect, p_false_alarm=float(fa))
    eig = np.where(pf.prob > 0, eig, 0.0)

    flat_idx = np.argsort(eig.ravel())[::-1]
    out: list[tuple[int, int, float]] = []
    for idx in flat_idx:
        score = float(eig.ravel()[idx])
        if score <= 0.0 or len(out) >= top_k:
            break
        r, c = divmod(int(idx), pf.nlon)
        out.append((r, c, score))
    return out
