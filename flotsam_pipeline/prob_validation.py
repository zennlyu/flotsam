"""
prob_validation — 概率预报的统一验证框架 (W7)
=============================================

把 W3 集合预报与 W5 贝叶斯同化的输出, 用**proper scoring rules**
(严格评分规则) 统一评估. 与 external_validation 的确定性
separation/skill 互补: 那里评"点预报准不准", 这里评"概率预报校准不校准".

三类指标 (概率预报文献标准, Gneiting & Raftery 2007; Brier 1950):

1. **CRPS** (Continuous Ranked Probability Score): 连续分布的整体精度,
   同时惩罚偏差与过/欠离散. 越小越好. 复用 ensemble.crps_grid.
2. **Brier score**: 二元事件 (有/无塑料) 的概率平方误差, ∈[0,1], 越小越好.
   配 skill score 相对气候态基线 (BS=0 完美, BSS=0 等于气候态).
3. **Reliability** (校准/可靠性): 预报概率 p 的事件, 实际发生频率应 ≈ p.
   reliability diagram 的对角线偏差量化 (加权平均 |观测频率−预报概率|).

统一入口 score_probabilistic_field:
    - 观测点 → CRPS (相对网格分布) + 气候态 (均匀分布) 对照
    - 真值存在场 (可选) → 逐格 Brier + reliability

诚实边界:
- 二元"有/无"沿用 W5 的简化; 真值存在场需外部提供 (孪生实验可生成)
- reliability 需足够样本量才有意义; 样本过少时返回的偏差仅作诊断,
  不构成校准结论 (n_per_bin 一并返回供判断)
"""

from __future__ import annotations

import numpy as np

from .ensemble import _haversine_km, crps_grid


# ============================================================
# Brier score — 二元事件概率评分
# ============================================================
def brier_score(p_forecast: np.ndarray, o_observed: np.ndarray) -> float:
    """Brier score = mean((p − o)²), p∈[0,1] 预报概率, o∈{0,1} 观测.

    0 = 完美; base_rate·(1−base_rate) = 永远报气候态; 越大越差.
    """
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {o.shape}")
    if p.size == 0:
        raise ValueError("空数组无 Brier 定义")
    if not (np.all(p >= 0) and np.all(p <= 1)):
        raise ValueError("p_forecast 必须在 [0,1]")
    return float(np.mean((p - o) ** 2))


def brier_skill_score(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    climatology: float | None = None,
) -> float:
    """Brier skill score = 1 − BS/BS_clim, 相对气候态基线.

    1 = 完美; 0 = 等于气候态; <0 = 比气候态还差.
    climatology 缺省 = 观测基准率 (样本内气候态).
    """
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    bs = brier_score(p_forecast, o_observed)
    base = float(o.mean()) if climatology is None else float(climatology)
    bs_clim = base * (1.0 - base)
    if bs_clim <= 0:
        # 观测全 0 或全 1: 气候态即完美, skill 无定义 → 返回 0 若也完美, 否则负
        return 0.0 if bs <= 1e-12 else -1.0
    return float(1.0 - bs / bs_clim)


# ============================================================
# Reliability — 校准/可靠性
# ============================================================
def reliability_bins(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """reliability diagram 数据: 按预报概率等宽分箱.

    Returns:
        dict: bin_center (各箱中点), obs_freq (箱内观测频率),
              count (箱内样本数), forecast_mean (箱内平均预报概率)
    """
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_observed, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {o.shape}")
    if not (0 < n_bins <= 100):
        raise ValueError(f"n_bins 须在 (0,100], 得到 {n_bins}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)

    centers, obs_freq, counts, fmean = [], [], [], []
    for b in range(n_bins):
        m = idx == b
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        counts.append(int(m.sum()))
        if m.sum() > 0:
            obs_freq.append(float(o[m].mean()))
            fmean.append(float(p[m].mean()))
        else:
            obs_freq.append(np.nan)
            fmean.append(np.nan)
    return {
        "bin_center": np.array(centers),
        "obs_freq": np.array(obs_freq),
        "forecast_mean": np.array(fmean),
        "count": np.array(counts),
        "n_bins": n_bins,
    }


def reliability_deviation(
    p_forecast: np.ndarray,
    o_observed: np.ndarray,
    n_bins: int = 10,
) -> float:
    """reliability 对角线偏差 = 按样本数加权的 |观测频率 − 预报概率|.

    0 = 完全校准 (对角线); 越大越失准. ∈[0,1].
    用箱内平均预报概率 (而非中点) 对齐观测频率, 对小样本更稳健.
    """
    b = reliability_bins(p_forecast, o_observed, n_bins)
    counts = b["count"]
    total = counts.sum()
    if total == 0:
        raise ValueError("空数组无 reliability 定义")
    dev = 0.0
    for i in range(b["n_bins"]):
        if counts[i] > 0 and np.isfinite(b["obs_freq"][i]):
            dev += counts[i] * abs(b["obs_freq"][i] - b["forecast_mean"][i])
    return float(dev / total)


# ============================================================
# CRPS — 样本型 (集合点值) 与气候态对照
# ============================================================
def crps_ensemble_sample(
    members: np.ndarray, obs: float
) -> float:
    """一维集合 CRPS (成员为标量点值):
    CRPS = (1/M)Σ|x_m−y| − (1/(2M²))Σ_mΣ_m'|x_m−x_m'|.

    用于把每个成员的"代表位置"(如质心) 当作集合样本时的快速评分;
    网格分布的完整 CRPS 用 ensemble.crps_grid.
    """
    x = np.asarray(members, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("空集合无 CRPS 定义")
    term1 = float(np.mean(np.abs(x - obs)))
    term2 = 0.5 * float(np.mean(np.abs(x[:, None] - x[None, :])))
    return term1 - term2


def crps_climatology_grid(
    lon: np.ndarray, lat: np.ndarray, obs_lon: float, obs_lat: float
) -> float:
    """气候态基线 CRPS: 均匀分布在整个网格上 (最无信息的预报).

    任何有技能的概率预报 CRPS 应 < 此值.
    """
    n = len(lon) * len(lat)
    uniform = np.full((len(lat), len(lon)), 1.0 / n)
    return crps_grid(uniform, lon, lat, obs_lon, obs_lat)


# ============================================================
# 统一入口
# ============================================================
def score_probabilistic_field(
    prob: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    obs_points: list[tuple[float, float]],
    truth_presence: np.ndarray | None = None,
    posterior_presence_prob: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict:
    """概率场统一评分: CRPS (+气候态对照) [+ Brier + reliability].

    Args:
        prob: 预报概率场 (网格, sum≈1)
        lon, lat: 网格坐标
        obs_points: [(lon, lat)] 观测终点 (CRPS 用)
        truth_presence: 逐格真值存在 (0/1), 提供则算 Brier/reliability
        posterior_presence_prob: 逐格预报存在概率 (W5 后验);
            None 时用 prob 归一化值近似
        n_bins: reliability 分箱数

    Returns:
        dict: crps_mean_km / crps_climatology_km / crps_skill /
              n_obs / (brier / brier_skill / reliability_dev / n_cells)
    """
    if not obs_points:
        raise ValueError("obs_points 为空")
    p = np.asarray(prob, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        raise ValueError("概率场全零")
    p = p / s

    crps_vals = [crps_grid(p, lon, lat, olon, olat) for olon, olat in obs_points]
    clim_vals = [
        crps_climatology_grid(lon, lat, olon, olat) for olon, olat in obs_points
    ]
    crps_mean = float(np.mean(crps_vals))
    crps_clim = float(np.mean(clim_vals))

    out = {
        "n_obs": len(obs_points),
        "crps_mean_km": crps_mean,
        "crps_climatology_km": crps_clim,
        # skill: 相对气候态, 1=完美, 0=等于气候态
        "crps_skill": float(1.0 - crps_mean / crps_clim) if crps_clim > 0 else 0.0,
    }

    if truth_presence is not None:
        o = np.asarray(truth_presence, dtype=np.float64)
        if posterior_presence_prob is not None:
            pf = np.asarray(posterior_presence_prob, dtype=np.float64)
        else:
            pf = p  # 无显式存在概率时用归一化密度近似
        pf = np.clip(pf, 0.0, 1.0)
        if pf.shape != o.shape:
            raise ValueError(f"truth/presence 形状不一致: {o.shape} vs {pf.shape}")
        out["brier"] = brier_score(pf, o)
        out["brier_skill"] = brier_skill_score(pf, o)
        out["reliability_dev"] = reliability_deviation(pf, o, n_bins)
        out["n_cells"] = int(o.size)

    return out
