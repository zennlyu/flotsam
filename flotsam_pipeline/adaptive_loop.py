"""
⑥ adaptive_loop — 多轮自适应巡航循环
====================================

把五层管线闭合成真正的 agentic 循环:

    预测 → [规划 → 巡航 → 同化] × N 轮 → 报告

每轮同化后评估"高密度区的置信质量": 已确认的质量占比达标则收敛停止;
否则下一轮规划器瞄准"高密度 × 低置信"格 — 信息增益贪心策略.

收敛判据 (v0.2):
    mass_covered = Σ density[confidence >= conf_target]
    (后验密度质量中被高置信观测覆盖的比例; 对单格主导的尖锐分布更稳健)

设计参考: docs/agentic_pipeline_architecture.md, RFC 0002 "Future work"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assimilation import assimilate
from .mission_planner import plan_mission
from .models import (
    DistributionField,
    DroneSpec,
    MissionPlan,
    Observation,
    ProbabilityField,
)


@dataclass
class RoundStats:
    """单轮巡航统计."""

    round: int
    n_sorties: int
    distance_km: float
    n_observations: int
    n_detected: int
    mass_covered: float  # 高置信格承载的后验密度质量比例 (0-1)
    converged: bool
    plateau: bool = False  # 连续无实质进展而提前停止 (区别于达标收敛)


@dataclass
class AdaptiveSurveyResult:
    """多轮自适应巡航的完整结果."""

    dist: DistributionField
    plans: list[MissionPlan]
    observations: list[Observation]
    rounds: list[RoundStats] = field(default_factory=list)

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)

    @property
    def total_distance_km(self) -> float:
        return sum(r.distance_km for r in self.rounds)


def high_value_cells(
    dist: DistributionField,
    top_k: int = 20,
    conf_penalty: float = 1.0,
) -> list[tuple[int, int, float]]:
    """下一轮目标格: 按 density × (1 - conf)^penalty 排序取 top-K.

    高密度低置信格得分最高 — 去确认它信息增益最大;
    已高置信确认的格得分趋零 — 不重复巡航.

    Returns:
        [(lat_idx, lon_idx, score)] 降序
    """
    score = dist.density * (1.0 - dist.confidence) ** conf_penalty
    flat = score.ravel()
    order = np.argsort(flat)[::-1]
    targets = []
    for idx in order:
        if len(targets) >= top_k or flat[idx] <= 0:
            break
        yi, xi = divmod(int(idx), dist.nlon)
        targets.append((yi, xi, float(flat[idx])))
    return targets


def mass_covered(dist: DistributionField, conf_target: float = 0.7) -> float:
    """后验密度质量中被高置信格覆盖的比例 (0-1)."""
    total = dist.density.sum()
    if total <= 0:
        return 0.0
    return float(dist.density[dist.confidence >= conf_target].sum() / total)


def run_adaptive_loop(
    pf: ProbabilityField,
    spec: DroneSpec,
    executor,
    t_start: float,
    max_rounds: int = 3,
    conf_target: float = 0.7,
    mass_target: float = 0.8,
    top_k: int = 20,
    cluster_radius_km: float = 30.0,
    round_interval_h: float = 2.0,
    alpha: float = 2.0,
    wind_uv_fn=None,
    plateau_patience: int = 2,
    plateau_min_gain: float = 0.005,
    path_mode: str = "boustrophedon",
    assimilate_fn=None,
    target_fn=None,
) -> AdaptiveSurveyResult:
    """多轮自适应巡航: 规划→巡航→同化→评估→(重规划), 直到收敛.

    Args:
        pf: 先验漂移概率场
        spec: 无人机队规格
        executor: SurveyExecutor 实现 (DroneSimulator 或真实硬件适配器)
        t_start: 首轮起始时刻 (unix seconds)
        max_rounds: 最大轮数
        conf_target: 单格"已确认"置信阈值
        mass_target: 收敛判据 — 已确认质量占比达到即停止
        top_k: 每轮目标格数量
        cluster_radius_km: 目标聚类半径
        round_interval_h: 轮间隔 (小时, 用于下一轮 t_start)
        alpha: 同化证据放大系数 (仅默认启发式同化器使用)
        wind_uv_fn: 风场函数 (风窗口判定); None = 无风约束
        plateau_patience: 连续多少轮无实质进展即提前停止 (避免空转)
        plateau_min_gain: 单轮已确认质量增益低于此值视为"无进展"
        path_mode: 覆盖路径模式 (boustrophedon | nearest)
        assimilate_fn: 可注入同化器 fn(prior, observations, plans, spec)
            → DistributionField; plans 为截至本轮的全部计划列表.
            None = 默认启发式 assimilate (向后兼容).
            贝叶斯同化器 (bayes_assimilation.assimilate_bayesian) 经此接入.
        target_fn: 可注入目标选择器 fn(dist, top_k) → [(lat_idx, lon_idx, score)]
            降序. None = 默认启发式 high_value_cells (density×(1−conf)).
            EIG 规划器 (eig_planner.select_eig_targets) 经此接入.

    Returns:
        AdaptiveSurveyResult: 最终分布场 + 各轮计划/观测/统计
    """
    observations: list[Observation] = []
    plans: list[MissionPlan] = []
    rounds: list[RoundStats] = []
    if assimilate_fn is None:

        def assimilate_fn(prior, obs, all_plans, drone_spec):
            return assimilate(
                prior, obs, alpha=alpha, swath_width_m=drone_spec.swath_width_m
            )

    if target_fn is None:

        def target_fn(d, k):
            return high_value_cells(d, top_k=k)

    dist = assimilate_fn(pf, [], [], spec)
    prev_mc = 0.0
    stagnant = 0  # 连续无实质进展的轮数

    for r in range(1, max_rounds + 1):
        t_round = t_start + (r - 1) * round_interval_h * 3600

        # 规划: 首轮用先验概率场, 后续轮用后验信息增益
        if r == 1:
            plan = plan_mission(
                pf,
                spec,
                t_round,
                top_k=top_k,
                cluster_radius_km=cluster_radius_km,
                wind_uv_fn=wind_uv_fn,
                path_mode=path_mode,
            )
        else:
            targets = target_fn(dist, top_k)
            plan = _plan_from_targets(
                targets,
                dist,
                spec,
                t_round,
                cluster_radius_km,
                wind_uv_fn,
                path_mode=path_mode,
            )
        # 跨轮全局唯一 drone_id (观测继承此 id, 报告按 id 统计)
        for s in plan.sorties:
            s.drone_id += (r - 1) * spec.n_drones
        plans.append(plan)

        # 巡航
        new_obs = executor.execute_plan(plan)
        observations.extend(new_obs)

        # 同化 (累积全部观测 + 全部计划航迹)
        dist = assimilate_fn(pf, observations, plans, spec)

        # 收敛评估
        mc = mass_covered(dist, conf_target)
        converged = mc >= mass_target
        # 平台期检测: 本轮增益过小 → 累计; 连续 plateau_patience 轮 → 停止
        # (剩余质量在传感器够不到的地方, 继续飞无信息增益, 应如实汇报而非空转)
        gain = mc - prev_mc
        if r > 1 and gain < plateau_min_gain:
            stagnant += 1
        else:
            stagnant = 0
        plateau = stagnant >= plateau_patience
        rounds.append(
            RoundStats(
                round=r,
                n_sorties=plan.n_sorties,
                distance_km=plan.total_distance_km,
                n_observations=len(new_obs),
                n_detected=sum(o.count for o in new_obs),
                mass_covered=mc,
                converged=converged,
                plateau=plateau,
            )
        )
        prev_mc = mc
        if converged or plateau or not new_obs:
            break  # 达标收敛 / 平台期无进展 / 本轮零观测

    return AdaptiveSurveyResult(
        dist=dist, plans=plans, observations=observations, rounds=rounds
    )


def _plan_from_targets(
    targets: list[tuple[int, int, float]],
    dist: DistributionField,
    spec: DroneSpec,
    t_start: float,
    cluster_radius_km: float,
    wind_uv_fn,
    path_mode: str = "boustrophedon",
) -> MissionPlan:
    """用后验目标格构造 MissionPlan (复用首轮规划器的聚类/航线/风窗口逻辑).

    把 DistributionField 的目标格包装成 ProbabilityField 传入 plan_mission:
    prob=density 保持排序语义一致, uncertainty=(1-confidence) 不影响
    select_target_cells (它只按 prob×面积 排序).
    """
    from .mission_planner import cluster_targets, find_wind_windows, plan_sortie

    if not targets:
        return MissionPlan(sorties=[], wind_windows=[], meta={"round": "adaptive"})

    # 航程可行性过滤: 距基地直线距离 > range/2 的目标 (需预留返航) 无法被
    # plan_sortie 的逐段航程约束纳入, 会退化为基地原地航点 → 整轮零观测
    # 空转. 预先滤除; 全部滤除 → 空计划 → 循环以零观测停止 (AW).
    def _dist_to_base_km(yi, xi):
        dlat = (dist.lat[yi] - spec.base_lat) * 111.32
        dlon = (dist.lon[xi] - spec.base_lon) * 111.32 * np.cos(
            np.deg2rad(dist.lat[yi])
        )
        return float(np.hypot(dlat, dlon))

    targets = [t for t in targets if _dist_to_base_km(t[0], t[1]) <= spec.range_km / 2]
    if not targets:
        return MissionPlan(
            sorties=[],
            wind_windows=[],
            meta={"round": "adaptive", "all_targets_out_of_range": True},
        )

    pseudo = ProbabilityField(
        lon=dist.lon,
        lat=dist.lat,
        prob=dist.density,
        uncertainty=1.0 - dist.confidence,
    )
    windows = find_wind_windows(
        t_start,
        t_start + 24 * 3600,
        wind_uv_fn,
        float(dist.lat.mean()),
        float(dist.lon.mean()),
        spec.max_wind_ms,
    )
    clusters = cluster_targets(targets, pseudo, cluster_radius_km)
    clusters.sort(key=lambda c: sum(t[2] for t in c), reverse=True)

    s_t = windows[0].t_start if windows else t_start
    sorties = []
    for i, cluster in enumerate(clusters[: spec.n_drones]):
        sortie = plan_sortie(i, cluster, pseudo, spec, s_t, path_mode=path_mode)
        if sortie:
            sorties.append(sortie)

    return MissionPlan(
        sorties=sorties,
        wind_windows=windows,
        meta={"round": "adaptive", "n_targets": len(targets)},
    )
