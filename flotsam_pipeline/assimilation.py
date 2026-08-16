"""
④ assimilation — 先验概率场 + 观测 → 后验分布场
================================================

v0.2 轻量核密度同化:
- 每个 detection 以高斯核 (σ = 观测幅宽) 摊回网格累加
- 后验 = 先验 × (1 + α × 观测证据), 归一化
- confidence = 观测覆盖度驱动

设计参考: docs/agentic_pipeline_architecture.md §2.④
"""

from __future__ import annotations

import numpy as np

from .models import DistributionField, Observation, ProbabilityField


def assimilate(
    prior: ProbabilityField,
    observations: list[Observation],
    alpha: float = 2.0,
    sigma_km: float | None = None,
    swath_width_m: float = 200.0,
) -> DistributionField:
    """把观测同化进先验概率场, 产出后验分布场.

    Args:
        prior: 漂移概率场 (先验)
        observations: 无人机观测列表
        alpha: 观测证据的放大系数
        sigma_km: 高斯核标准差 (km); None = 2 × 幅宽
        swath_width_m: 观测幅宽 (m), 用于默认 sigma
    """
    nlat, nlon = prior.nlat, prior.nlon
    evidence = np.zeros((nlat, nlon))

    if sigma_km is None:
        sigma_km = max(swath_width_m * 2 / 1000.0, 0.5)

    # 网格间距 (km)
    dlon_km = (
        np.abs(np.diff(prior.lon)).mean()
        * 111.32
        * np.cos(np.deg2rad(prior.lat.mean()))
        if nlon > 1
        else 1.0
    )
    dlat_km = np.abs(np.diff(prior.lat)).mean() * 111.32 if nlat > 1 else 1.0

    # 高斯核半径 (格数)
    rx = max(1, int(np.ceil(sigma_km * 3 / max(dlon_km, 1e-6))))
    ry = max(1, int(np.ceil(sigma_km * 3 / max(dlat_km, 1e-6))))

    for obs in observations:
        # 观测落格
        xi = int(np.clip(np.argmin(np.abs(prior.lon - obs.lon)), 0, nlon - 1))
        yi = int(np.clip(np.argmin(np.abs(prior.lat - obs.lat)), 0, nlat - 1))
        w = obs.count * obs.confidence

        # 局部高斯核累加 (只算核半径内, 高效)
        y0, y1 = max(0, yi - ry), min(nlat, yi + ry + 1)
        x0, x1 = max(0, xi - rx), min(nlon, xi + rx + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        dy_km = (prior.lat[gy] - obs.lat) * 111.32
        dx_km = (prior.lon[gx] - obs.lon) * 111.32 * np.cos(np.deg2rad(obs.lat))
        kernel = np.exp(-(dx_km**2 + dy_km**2) / (2 * sigma_km**2))
        evidence[y0:y1, x0:x1] += w * kernel

    # 归一化证据: 按峰值归一到 [0,1], 使 alpha 给出有界的乘性增益.
    # (旧实现按总和归一再乘 prior.prob.size, 稀疏观测时增益 ~O(格数) 倍,
    #  会把未观测的先验质量几乎全部压掉, 导致后验过度自信、
    #  mass_covered 收敛判据在首轮即虚高. 峰值归一保留未观测先验质量,
    #  让"高密度×低置信"的下一轮目标始终有实质得分.)
    if evidence.max() > 0:
        evidence = evidence / evidence.max()

    # 后验 = 先验 × (1 + α × 证据), 归一化. 观测格最多被抬升 (1+α) 倍.
    posterior = prior.prob * (1.0 + alpha * evidence)
    # 观测证据也注入零先验但有观测的格 (允许发现先验外的聚集), 幅度受控
    posterior = posterior + alpha * evidence * 0.05
    s = posterior.sum()
    if s > 0:
        posterior = posterior / s

    # confidence: 观测覆盖度 — 有证据的格置信度高
    conf = np.zeros_like(posterior)
    has_obs = evidence > (evidence.max() * 1e-3 if evidence.max() > 0 else 0)
    conf[has_obs] = 0.8
    # 先验高但无观测 = 低置信 (值得下一轮去看)
    high_prior = (
        prior.prob > np.percentile(prior.prob[prior.prob > 0], 75)
        if prior.prob.sum() > 0
        else np.zeros_like(prior.prob, dtype=bool)
    )
    conf[high_prior & ~has_obs] = 0.3
    conf[~high_prior & ~has_obs] = 0.1

    return DistributionField(
        lon=prior.lon,
        lat=prior.lat,
        density=posterior,
        confidence=conf,
        meta={
            "n_observations": len(observations),
            "total_detected": sum(o.count for o in observations),
            "alpha": alpha,
            "sigma_km": sigma_km,
            "prior_meta": prior.meta,
        },
    )
