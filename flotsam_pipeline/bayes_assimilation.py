"""
④b bayes_assimilation — 贝叶斯数据同化 (W5)
============================================

把 assimilation.py 的乘性启发式升级为**显式贝叶斯 log-odds 更新**:

- 每格视为二元状态 "有塑料 / 无塑料", 先验存在概率由先验概率场经
  **odds 映射**得到: odds = prob × scale, p = odds/(1+odds) —
  相比直接 p = prob×scale, 高密度端保留动态范围 (不饱和)
- **检出** (detection): 近邻格 log-odds += log(p_d / p_fa) × 高斯核权重
- **未检出** (non-detection): 已巡查但无检出的格 log-odds +=
  log((1−p_d) / (1−p_fa)) — 这是启发式完全丢弃的信息.
  plan 可传**列表** (历史全部轮次的计划), 未检出证据跨轮累积 —
  每次独立巡查通过都是一份独立的负证据
- 后验存在概率 = sigmoid(先验 log-odds + 观测 log-odds 增量)
- 后验密度场 = 存在概率归一化; confidence 从更新次数与后验方差导出

似然参数:
- p_d = p(detect | present): 检出概率 (传感器灵敏度)
- p_fa = p(detect | absent): 虚警概率 (误检率)
默认 p_d=0.75, p_fa=0.05 → 检出 log-odds 增益 = ln(0.75/0.05) ≈ +2.71,
未检出 = ln((1−0.75)/(1−0.05)) = ln(0.25/0.95) ≈ −1.34.
(一次未检出即显著下调 — 若真有塑料, 75% 会被检出, 没检到是较强的反证据;
 多次未检出累积, 把强先验的"应有"格压到"确无".)

与启发式的关键差异 (测试验证):
1. 未检出降低后验 (启发式不变)
2. 重复观测饱和 (log-odds 有界增长, 启发式乘性无限放大)
3. confidence 从后验自然导出 (启发式硬编码三档)

诚实边界:
- 二元"有/无"是对连续密度的简化; 真实塑料是连续面密度场
- p_d / p_fa 是假设常数, 真实传感器随海况/光照变化 (观测 confidence
  已部分捕获, 此处用作权重)
- 未检出信息依赖 plan 航迹; 无 plan 时退化为仅检出更新
"""

from __future__ import annotations

import numpy as np

from .models import DistributionField, MissionPlan, Observation, ProbabilityField


def _cell_km(prior: ProbabilityField) -> tuple[float, float]:
    nlon, nlat = prior.nlon, prior.nlat
    dlon_km = (
        np.abs(np.diff(prior.lon)).mean()
        * 111.32
        * np.cos(np.deg2rad(prior.lat.mean()))
        if nlon > 1
        else 1.0
    )
    dlat_km = np.abs(np.diff(prior.lat)).mean() * 111.32 if nlat > 1 else 1.0
    return float(dlon_km), float(dlat_km)


def _prior_presence_prob(prior: ProbabilityField, scale: float = 50.0) -> np.ndarray:
    """先验概率密度 → 逐格存在概率 (0,1), 经 odds 映射.

    prob 是归一化密度 (sum=1). 映射: odds = prob × scale,
    p = odds / (1 + odds). 相比直接 clip(prob × scale):
    - 低密度端两者近似相等 (odds ≈ p)
    - 高密度端 p 渐近 1 但**不饱和** — 检出仍能继续抬升 log-odds,
      保留动态范围 (直接 clip 会把高密度格钉死在 1−eps)
    scale 控制"多大概率密度视为 odds=1 (即 p=0.5)".
    下界 odds≥1e-4 (p≈1e-4, log-odds≈−9.2): 零先验格保持强负先验但**有限**,
    重复检出仍可翻转 (−inf 则永远不可, 违背贝叶斯可更新性).
    """
    odds = np.clip(prior.prob * scale, 1e-4, None)
    return odds / (1.0 + odds)


def _to_log_odds(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def _from_log_odds(lo: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-lo))


def surveyed_mask(
    prior: ProbabilityField,
    plans: MissionPlan | list[MissionPlan],
    swath_km: float,
) -> np.ndarray:
    """从 plan 航迹推导已巡查格掩码 (航点 ± swath/2 覆盖).

    plans 可为单个 MissionPlan 或列表 (多轮累积巡查).
    """
    if isinstance(plans, MissionPlan):
        plans = [plans]
    nlat, nlon = prior.nlat, prior.nlon
    mask = np.zeros((nlat, nlon), dtype=bool)
    dlon_km, dlat_km = _cell_km(prior)
    rx = max(1, int(np.ceil(swath_km / 2 / max(dlon_km, 1e-6))))
    ry = max(1, int(np.ceil(swath_km / 2 / max(dlat_km, 1e-6))))
    for plan in plans:
        for s in plan.sorties:
            for wp in s.waypoints:
                xi = int(np.clip(np.argmin(np.abs(prior.lon - wp.lon)), 0, nlon - 1))
                yi = int(np.clip(np.argmin(np.abs(prior.lat - wp.lat)), 0, nlat - 1))
                y0, y1 = max(0, yi - ry), min(nlat, yi + ry + 1)
                x0, x1 = max(0, xi - rx), min(nlon, xi + rx + 1)
                mask[y0:y1, x0:x1] = True
    return mask


def assimilate_bayesian(
    prior: ProbabilityField,
    observations: list[Observation],
    plan: MissionPlan | list[MissionPlan] | None = None,
    p_detect: float = 0.75,
    p_false_alarm: float = 0.05,
    sigma_km: float | None = None,
    swath_width_m: float = 200.0,
    prior_scale: float = 50.0,
) -> DistributionField:
    """贝叶斯 log-odds 同化.

    Args:
        prior: 先验概率场
        observations: 观测列表 (count≥1 为检出)
        plan: 任务计划 (提供航迹 → 未检出负似然); 可传列表 = 多轮计划,
            每轮独立巡查各贡献一份负证据; None = 仅检出更新
        p_detect: 检出概率 p(detect|present)
        p_false_alarm: 虚警概率 p(detect|absent)
        sigma_km: 检出高斯核标准差 (km); None = 2×幅宽
        swath_width_m: 幅宽 (m)
        prior_scale: 先验密度→存在 odds 的映射系数
    """
    if not (0.0 < p_false_alarm < p_detect < 1.0):
        raise ValueError(
            f"需 0 < p_fa < p_d < 1, 得到 p_d={p_detect}, p_fa={p_false_alarm}"
        )
    nlat, nlon = prior.nlat, prior.nlon
    if sigma_km is None:
        sigma_km = max(swath_width_m * 2 / 1000.0, 0.5)
    dlon_km, dlat_km = _cell_km(prior)
    rx = max(1, int(np.ceil(sigma_km * 3 / max(dlon_km, 1e-6))))
    ry = max(1, int(np.ceil(sigma_km * 3 / max(dlat_km, 1e-6))))

    # 先验 log-odds
    p0 = _prior_presence_prob(prior, prior_scale)
    lo = _to_log_odds(p0)

    # log-likelihood ratios
    llr_detect = np.log(p_detect / p_false_alarm)  # > 0
    llr_nondetect = np.log((1 - p_detect) / (1 - p_false_alarm))  # < 0

    update_count = np.zeros((nlat, nlon))

    # ---- 检出: 正 log-odds 增量 (高斯核加权) ----
    for obs in observations:
        if obs.count <= 0:
            continue
        xi = int(np.clip(np.argmin(np.abs(prior.lon - obs.lon)), 0, nlon - 1))
        yi = int(np.clip(np.argmin(np.abs(prior.lat - obs.lat)), 0, nlat - 1))
        w = float(obs.count * obs.confidence)
        y0, y1 = max(0, yi - ry), min(nlat, yi + ry + 1)
        x0, x1 = max(0, xi - rx), min(nlon, xi + rx + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        dy_km = (prior.lat[gy] - obs.lat) * 111.32
        dx_km = (prior.lon[gx] - obs.lon) * 111.32 * np.cos(np.deg2rad(obs.lat))
        kernel = np.exp(-(dx_km**2 + dy_km**2) / (2 * sigma_km**2))
        lo[y0:y1, x0:x1] += w * llr_detect * kernel
        update_count[y0:y1, x0:x1] += kernel

    # ---- 未检出: 已巡查但无检出的格, 负 log-odds 增量 ----
    # 多轮计划: 每轮独立巡查各贡献一份负证据 (跨轮累积).
    # 近似: 有检出的格不再叠加负证据 (检出视为消耗了该格的巡查证据,
    # 避免对同一格既记检出又记未检出的双重计数).
    n_plans = 0
    if plan is not None:
        plans = plan if isinstance(plan, list) else [plan]
        n_plans = len(plans)
        swath_km = swath_width_m / 1000.0
        detected_mask = update_count > 1e-6
        for p in plans:
            surv = surveyed_mask(prior, p, swath_km)
            nondetect = surv & ~detected_mask
            lo[nondetect] += llr_nondetect
            update_count[nondetect] += 1.0

    # ---- 后验 ----
    p_post = _from_log_odds(lo)
    # 密度场 = 存在概率归一化
    s = p_post.sum()
    density = p_post / s if s > 0 else np.full_like(p_post, 1.0 / p_post.size)

    # confidence: 从更新强度与后验确定性导出 (非硬编码)
    # 高更新次数 + 后验远离 0.5 → 高置信
    certainty = np.abs(p_post - 0.5) * 2.0  # 0=完全不确定, 1=确定
    updates_norm = update_count / max(update_count.max(), 1e-9)
    conf = np.clip(0.1 + 0.8 * certainty * np.clip(updates_norm, 0, 1), 0.0, 1.0)

    return DistributionField(
        lon=prior.lon,
        lat=prior.lat,
        density=density,
        confidence=conf,
        meta={
            "method": "bayesian_log_odds",
            "n_observations": len(observations),
            "total_detected": sum(o.count for o in observations),
            "p_detect": p_detect,
            "p_false_alarm": p_false_alarm,
            "sigma_km": sigma_km,
            "prior_scale": prior_scale,
            "used_nondetection": n_plans > 0,
            "n_survey_plans": n_plans,
            # 逐格后验存在概率 (未归一化) — W6 EIG 规划器直接消费
            "posterior_presence_prob": p_post,
            "prior_meta": prior.meta,
        },
    )
