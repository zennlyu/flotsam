"""
⑥b eig_planner — 期望信息增益 (EIG) 目标选择 (W6)
==================================================

把 adaptive_loop 的启发式目标得分 density×(1−confidence)^penalty 升级为
**next-best-view**: 每个候选格的 EIG = H[prior] − E_obs[H[posterior]],
即在 W5 贝叶斯观测模型下, 一次观测期望能消除多少不确定性 (二元熵, nats).

解析形式 (二元检测模型, 无需蒙特卡洛):
    q        = p·p_d + (1−p)·p_fa          (检出边际概率)
    p_det    = p·p_d / q                    (检出后后验)
    p_nod    = p·(1−p_d) / (1−q)            (未检出后后验)
    EIG(p)   = H(p) − q·H(p_det) − (1−q)·H(p_nod)

性质 (数值验证):
- EIG ≥ 0 恒成立 (观测在期望上只会减少不确定性)
- EIG 在 p≈0.5 处取峰值 (~0.29 nats @ p_d=0.75, p_fa=0.05):
  最不确定处信息增益最大
- p→0 或 p→1 (已确无/已确认) 时 EIG→0: 不重访已定论的格

与启发式的本质区别:
- 启发式 density×(1−conf) 混淆了"密度"与"不确定性"两个量,
  且 confidence 是硬编码档位
- EIG 直接在贝叶斯后验存在概率上计算, 自动瞄准"证据前沿"
  (先验中等 + 尚未巡查的格), 已定论格得分趋零

诚实边界:
- 逐格独立 (mean-field) 近似: 忽略观测高斯核引入的格间相关,
  相邻格的 EIG 被重复计数 — 贪心 top-K 选择下会轻微高估簇内价值,
  但排序语义不受影响 (簇间比较仍正确)
- 未检出也是信息: EIG 公式同时计入检出与未检出两种结果的期望,
  这是它相对"只看检出收益"的规划器的关键优势
- p 的来源: 贝叶斯后验 (meta["posterior_presence_prob"]) 优先;
  启发式后验无此量时, 用 density 经 odds 映射近似 (与 W5 先验映射一致)
"""

from __future__ import annotations

import numpy as np

from .models import DistributionField


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """二元熵 H(p) = −p·ln(p) − (1−p)·ln(1−p) (nats), 向量化.

    H(0)=H(1)=0, H(0.5)=ln2≈0.693. 端点用 clip 保护 (极限即 0).
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def cell_eig(
    p: np.ndarray,
    p_detect: float = 0.75,
    p_false_alarm: float = 0.05,
) -> np.ndarray:
    """单次观测的期望信息增益 (nats), 解析式.

    Args:
        p: 逐格当前存在概率 (0,1)
        p_detect: 检出概率 p(detect|present)
        p_false_alarm: 虚警概率 p(detect|absent)
    """
    if not (0.0 < p_false_alarm < p_detect < 1.0):
        raise ValueError(
            f"需 0 < p_fa < p_d < 1, 得到 p_d={p_detect}, p_fa={p_false_alarm}"
        )
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    q = p * p_detect + (1.0 - p) * p_false_alarm  # P(detect), ∈ (p_fa, p_d)
    p_det = p * p_detect / q
    p_nod = p * (1.0 - p_detect) / (1.0 - q)
    return (
        binary_entropy(p)
        - q * binary_entropy(p_det)
        - (1.0 - q) * binary_entropy(p_nod)
    )


def presence_prob_from_dist(
    dist: DistributionField, prior_scale: float = 50.0
) -> np.ndarray:
    """从后验分布场提取/近似逐格存在概率.

    贝叶斯后验 (W5) 在 meta 里存了 posterior_presence_prob, 直接用;
    启发式后验无此量, 用 density 经 odds 映射近似 (与 W5 先验映射同形).
    """
    p = dist.meta.get("posterior_presence_prob")
    if p is not None:
        return np.asarray(p, dtype=np.float64)
    odds = np.clip(dist.density * prior_scale, 1e-4, None)
    return odds / (1.0 + odds)


def eig_target_score(
    dist: DistributionField,
    p_detect: float = 0.75,
    p_false_alarm: float = 0.05,
    prior_scale: float = 50.0,
) -> np.ndarray:
    """逐格 EIG 得分场 (nats)."""
    p = presence_prob_from_dist(dist, prior_scale)
    return cell_eig(p, p_detect, p_false_alarm)


def select_eig_targets(
    dist: DistributionField,
    top_k: int = 20,
    p_detect: float = 0.75,
    p_false_alarm: float = 0.05,
    prior_scale: float = 50.0,
) -> list[tuple[int, int, float]]:
    """按 EIG 选下一轮目标格 (next-best-view).

    与 adaptive_loop.high_value_cells 同签名同返回格式
    ([(lat_idx, lon_idx, score)] 降序), 可经 target_fn 直接注入.

    已定论格 (p→0/1) EIG→0, 自动排除重访.
    """
    score = eig_target_score(dist, p_detect, p_false_alarm, prior_scale)
    flat = score.ravel()
    order = np.argsort(flat)[::-1]
    targets = []
    for idx in order:
        if len(targets) >= top_k or flat[idx] <= 0:
            break
        yi, xi = divmod(int(idx), dist.nlon)
        targets.append((yi, xi, float(flat[idx])))
    return targets
