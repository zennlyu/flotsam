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

虚警可证伪性 (AW 波修复):
- 检出证据双重封顶 max_count_evidence (默认 5):
  (a) 单条观测的有效 count 封顶 — 二元存在模型下, 同一样本内 count>1
      是冗余证据 (同斑块/同传感器/同时刻, 强相关);
  (b) 逐格累计检出证据封顶 (≤ max_count_evidence × llr_detect) —
      格子一旦累积到"确认存在"的等效证据量, 更多检出 (含同格反复
      堆积的**相关虚警**: 同一传感器偏差/海况沿航迹每 30s 采样一次,
      虚警在格内强相关而非独立) 不再增加信息. 不封顶时, 高虚警率下
      25 条 count=1 虚警堆在同一格可把 p 推到 0.97.
  封顶后虚警可被多次未检出证伪.
- 未检出屏蔽域从"检出核全域 (3σ)"收紧为"归属航次的检出核心
  (核权 ≥ core_kernel_weight)": 原实现把整个 3σ 核排除出负证据,
  虚警连带 ~3km 邻域获得永久豁免. 现按 (drone_id, 时间窗) 把观测
  归属到产生它的航次, 只有该航次的未检出更新回避检出核心 (避免同一
  航次既记检出又记未检出的双重计数); 后续独立航次的复飞零检出对
  核心及邻域照常累积负证据 — 虚警原则上可证伪. 无法归属的观测
  (回放/卫星) 保守处理: 其核心对所有计划屏蔽 (保持旧语义).

先验模型误差稳健化 (BD 波):
- 问题: 先验场是模型输出 (源清单 × 输运). 模型错时 (BB/BC 源错位情景),
  真值落在零先验支撑区, 而零支撑格 odds 下界 1e-4 (−9.2 nat) 太深 —
  单次检出证据 +ln(p_d/p_fa)≈+2.7 nat 无法翻转, 与先验矛盾的真实检出
  被贝叶斯更新当作虚警丢弃 (BC 孪生实测: 检出格后验存在概率 ≈0).
  先验错时丢掉的恰是最宝贵的证据.
- 修复: ε-污染稳健先验 (prior_robustness): odds = (1−ε)×odds_model +
  ε×baseline_odds — "以概率 ε 模型整体失效". ε=0.1 时零支撑格
  odds≈0.01 (−4.6 nat), 1-2 次检出即可抬到 p≥0.5; 未检出负证据不受
  ε 影响, 虚警仍可被多次复飞零检出证伪 (AW 保证保留).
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


def _prior_presence_prob(
    prior: ProbabilityField,
    scale: float = 50.0,
    robustness: float = 0.0,
    baseline_odds: float = 0.1,
) -> np.ndarray:
    """先验概率密度 → 逐格存在概率 (0,1), 经 odds 映射.

    prob 是归一化密度 (sum=1). 映射: odds = prob × scale,
    p = odds / (1 + odds). 相比直接 clip(prob × scale):
    - 低密度端两者近似相等 (odds ≈ p)
    - 高密度端 p 渐近 1 但**不饱和** — 检出仍能继续抬升 log-odds,
      保留动态范围 (直接 clip 会把高密度格钉死在 1−eps)
    scale 控制"多大概率密度视为 odds=1 (即 p=0.5)".
    下界 odds≥1e-4 (p≈1e-4, log-odds≈−9.2): 零先验格保持强负先验但**有限**,
    重复检出仍可翻转 (−inf 则永远不可, 违背贝叶斯可更新性).

    robustness (BD): ε-污染稳健先验. 先验场是模型输出 (源清单 × 输运),
    模型本身可能错 — BB/BC 的错位情景即如此. 纯模型先验下, 零支撑格
    odds=1e-4 (−9.2 nat), 单次检出证据 +ln(p_d/p_fa)≈+2.7 nat 无法翻转,
    **与先验矛盾的真实检出被当作虚警丢弃** — 先验错时恰恰丢失最宝贵的
    证据. ε-污染: odds = (1−ε)×odds_model + ε×baseline_odds, 即"以概率 ε
    模型失效, 此时存在 odds 为 baseline_odds". ε=0 逐位退化为旧行为.
    ε=0.1, baseline_odds=0.1 时零支撑格 odds≈0.01 (−4.6 nat): 1-2 次检出
    即可抬到 p≥0.5, 而虚警仍可被多次未检出证伪 (负证据不受 ε 影响).
    """
    odds = np.clip(prior.prob * scale, 1e-4, None)
    if robustness > 0.0:
        odds = (1.0 - robustness) * odds + robustness * baseline_odds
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


def _owning_plan_index(
    obs: Observation, plans: list[MissionPlan]
) -> int | None:
    """把观测归属到产生它的计划 (drone_id + 时间窗匹配).

    DroneSimulator 的观测继承架次 drone_id 且 t ∈ [t_start, t_end],
    可精确归属; 无法归属 (回放/卫星观测, drone_id 为负或时间窗外)
    返回 None — 调用方对其核心做保守全屏蔽.
    """
    for i, p in enumerate(plans):
        for s in p.sorties:
            if s.drone_id == obs.drone_id and s.t_start <= obs.t <= s.t_end:
                return i
    return None


def assimilate_bayesian(
    prior: ProbabilityField,
    observations: list[Observation],
    plan: MissionPlan | list[MissionPlan] | None = None,
    p_detect: float = 0.75,
    p_false_alarm: float = 0.05,
    sigma_km: float | None = None,
    swath_width_m: float = 200.0,
    prior_scale: float = 50.0,
    max_count_evidence: float = 5.0,
    core_kernel_weight: float = 0.5,
    prior_robustness: float = 0.0,
    prior_baseline_odds: float = 0.1,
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
        max_count_evidence: 检出证据封顶 (默认 5), 双重作用:
            (a) 单条观测有效 count ≤ 此值; (b) 单格累计检出 log-odds
            增量 ≤ 此值 × llr_detect. 二元存在模型下超出部分为冗余证据
            (含同格堆积的相关虚警), 封顶防止虚警格钉死 p≈1 不可证伪
        core_kernel_weight: "检出核心"的核权阈值 (默认 0.5, 即 ~1.2σ 内).
            产生该检出的航次不再对核心叠加未检出负证据 (避免双重计数);
            核心之外与其他航次不受屏蔽 — 虚警可被复飞零检出证伪
        prior_robustness: ε-污染系数 (BD) — "先验模型可能错"的稳健化.
            0 = 旧行为逐位; >0 时零支撑格先验 odds 抬升到 ε×baseline,
            与先验矛盾的稀疏检出不再被当虚警丢弃 (见 _prior_presence_prob)
        prior_baseline_odds: 模型失效时的存在 odds 基线 (ε-污染用)
    """
    if not (0.0 < p_false_alarm < p_detect < 1.0):
        raise ValueError(
            f"需 0 < p_fa < p_d < 1, 得到 p_d={p_detect}, p_fa={p_false_alarm}"
        )
    if max_count_evidence <= 0:
        raise ValueError(f"max_count_evidence 须 > 0, 得到 {max_count_evidence}")
    if not (0.0 < core_kernel_weight <= 1.0):
        raise ValueError(f"core_kernel_weight 须 ∈ (0,1], 得到 {core_kernel_weight}")
    if not (0.0 <= prior_robustness < 1.0):
        raise ValueError(f"prior_robustness 须 ∈ [0,1), 得到 {prior_robustness}")
    if prior_baseline_odds <= 0:
        raise ValueError(f"prior_baseline_odds 须 > 0, 得到 {prior_baseline_odds}")
    nlat, nlon = prior.nlat, prior.nlon
    if sigma_km is None:
        sigma_km = max(swath_width_m * 2 / 1000.0, 0.5)
    dlon_km, dlat_km = _cell_km(prior)
    rx = max(1, int(np.ceil(sigma_km * 3 / max(dlon_km, 1e-6))))
    ry = max(1, int(np.ceil(sigma_km * 3 / max(dlat_km, 1e-6))))

    # 先验 log-odds
    p0 = _prior_presence_prob(
        prior, prior_scale,
        robustness=prior_robustness, baseline_odds=prior_baseline_odds,
    )
    lo = _to_log_odds(p0)

    # log-likelihood ratios
    llr_detect = np.log(p_detect / p_false_alarm)  # > 0
    llr_nondetect = np.log((1 - p_detect) / (1 - p_false_alarm))  # < 0

    update_count = np.zeros((nlat, nlon))

    # ---- 检出: 正 log-odds 增量 (高斯核加权, 有效 count 封顶) ----
    # 先累入 lo_det 再逐格封顶: 二元存在模型下, 单格累计检出证据超过
    # "确认存在"等效量后即为冗余 (含同格堆积的相关虚警), 封顶防止
    # 高虚警率把虚警格钉死在 p≈1.
    # 同时记录每条检出观测的核心掩码, 供未检出屏蔽用
    lo_det = np.zeros((nlat, nlon))
    detected_obs: list[Observation] = []
    cores: list[np.ndarray] = []
    for obs in observations:
        if obs.count <= 0:
            continue
        xi = int(np.clip(np.argmin(np.abs(prior.lon - obs.lon)), 0, nlon - 1))
        yi = int(np.clip(np.argmin(np.abs(prior.lat - obs.lat)), 0, nlat - 1))
        eff_count = min(float(obs.count), max_count_evidence)
        w = eff_count * float(obs.confidence)
        y0, y1 = max(0, yi - ry), min(nlat, yi + ry + 1)
        x0, x1 = max(0, xi - rx), min(nlon, xi + rx + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        dy_km = (prior.lat[gy] - obs.lat) * 111.32
        dx_km = (prior.lon[gx] - obs.lon) * 111.32 * np.cos(np.deg2rad(obs.lat))
        kernel = np.exp(-(dx_km**2 + dy_km**2) / (2 * sigma_km**2))
        lo_det[y0:y1, x0:x1] += w * llr_detect * kernel
        update_count[y0:y1, x0:x1] += kernel
        core = np.zeros((nlat, nlon), dtype=bool)
        core[y0:y1, x0:x1] = kernel >= core_kernel_weight
        detected_obs.append(obs)
        cores.append(core)
    np.clip(lo_det, None, max_count_evidence * llr_detect, out=lo_det)
    lo += lo_det

    # ---- 未检出: 已巡查但无检出的格, 负 log-odds 增量 ----
    # 多轮计划: 每轮独立巡查各贡献一份负证据 (跨轮累积).
    # 屏蔽规则 (虚警可证伪, AW 波): 仅"产生该检出的航次"回避检出核心
    # (同一航次既检出又未检出是双重计数); 核心之外 (核权 < 阈值) 与
    # 其他航次照常叠加负证据 — 复飞零检出可逐步压低虚警后验.
    # 无法归属的观测 (回放/卫星): 核心对所有计划屏蔽 (保守, 旧语义).
    n_plans = 0
    if plan is not None:
        plans = plan if isinstance(plan, list) else [plan]
        n_plans = len(plans)
        swath_km = swath_width_m / 1000.0
        # 观测归属 + 逐计划屏蔽掩码
        exclude: list[np.ndarray] = [
            np.zeros((nlat, nlon), dtype=bool) for _ in plans
        ]
        global_core = np.zeros((nlat, nlon), dtype=bool)
        for obs, core in zip(detected_obs, cores):
            idx = _owning_plan_index(obs, plans)
            if idx is None:
                global_core |= core  # 无法归属 → 全屏蔽 (保守)
            else:
                exclude[idx] |= core
        for i, p in enumerate(plans):
            surv = surveyed_mask(prior, p, swath_km)
            nondetect = surv & ~(exclude[i] | global_core)
            lo[nondetect] += llr_nondetect
            update_count[nondetect] += 1.0

    # ---- 后验 ----
    p_post = _from_log_odds(lo)
    # 密度场 = 存在概率归一化
    s = p_post.sum()
    density = p_post / s if s > 0 else np.full_like(p_post, 1.0 / p_post.size)

    # confidence: 从后验确定性与更新强度导出 (非硬编码)
    # 后验远离 0.5 + 获得过实质更新 → 高置信
    certainty = np.abs(p_post - 0.5) * 2.0  # 0=完全不确定, 1=确定
    # 更新门控用**绝对**更新强度 (clip 到 1), 不用全局最大值归一:
    # 旧实现除以 update_count.max(), 一旦某格叠加了多次检出, 其余仅经
    # 单次更新即确认 (p→0/1) 的格 conf 被相对压低、系统性到不了 0.7,
    # 收敛判据 mass_covered 随之系统性低估 (AW 修复)
    updates_gate = np.clip(update_count, 0.0, 1.0)
    conf = np.clip(0.1 + 0.8 * certainty * updates_gate, 0.0, 1.0)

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
            "max_count_evidence": max_count_evidence,
            "core_kernel_weight": core_kernel_weight,
            "prior_robustness": prior_robustness,
            "prior_baseline_odds": prior_baseline_odds,
            "used_nondetection": n_plans > 0,
            "n_survey_plans": n_plans,
            # 逐格后验存在概率 (未归一化) — W6 EIG 规划器直接消费
            "posterior_presence_prob": p_post,
            "prior_meta": prior.meta,
        },
    )
