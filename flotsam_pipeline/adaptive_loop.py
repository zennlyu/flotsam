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
from .mission_planner import haversine_km, plan_mission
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
    explored: bool = False  # 本轮使用探索目标 (BC: 零检出触发的源假设探索)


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


def confirmation_dominance(
    dist: DistributionField,
    conf_target: float = 0.7,
    cluster_radius_km: float = 15.0,
) -> tuple[float, int]:
    """空间集中度: 已确认格 (confidence≥conf_target) 最大聚类的质量占比.

    物理判据 (BM): 真值羽流的检出是空间相关的 — 确认格聚成少数**优势簇**;
    虚警是空间独立的误检 — 确认格散布成多个小簇, 无优势簇. 故 dominance
    (最大簇质量 / 已确认总质量) 能在不依赖检出计数的前提下区分'找到真羽流'与
    '虚警散布'. 返回 (dominance, n_confirmed); 无确认格时 dominance=0.

    聚类口径与 recovery.identify_recovery_zones 完全一致 (贪心距离聚类, 密度
    降序取种子), 保证探索触发与回收分区对'什么是一个羽流簇'用同一几何定义.
    """
    confirmed = dist.confidence >= conf_target
    n_confirmed = int(confirmed.sum())
    total = dist.density.sum()
    if n_confirmed == 0 or total <= 0:
        return 0.0, 0
    confirmed_mass = float(dist.density[confirmed].sum())
    if confirmed_mass <= 0:
        return 0.0, n_confirmed
    ys, xs = np.where(confirmed)
    cells = [
        (int(yi), int(xi), float(dist.density[yi, xi]))
        for yi, xi in zip(ys, xs)
        if dist.density[yi, xi] > 0
    ]
    if not cells:
        return 0.0, n_confirmed
    cells.sort(key=lambda c: c[2], reverse=True)
    largest = 0.0
    remaining = list(cells)
    while remaining:
        seed = remaining.pop(0)
        slat, slon = float(dist.lat[seed[0]]), float(dist.lon[seed[1]])
        cluster_mass = seed[2]
        for c in list(remaining):
            clat, clon = float(dist.lat[c[0]]), float(dist.lon[c[1]])
            if haversine_km(clon, clat, slon, slat) <= cluster_radius_km:
                cluster_mass += c[2]
                remaining.remove(c)
        largest = max(largest, cluster_mass)
    return largest / confirmed_mass, n_confirmed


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
    explore_fn=None,
    explore_false_alarm_robust: bool = False,
    dominance_min: float = 0.35,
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
        explore_fn: 可注入探索目标器 fn(dist, top_k) → [(lat_idx, lon_idx, score)]
            降序. None = 无探索机制 (旧行为: 零观测即停止). 给定时:
            某轮**飞了但零检出** (观测与先验矛盾) → 下一轮改用探索目标
            (源假设探索, BC) 而不是停止; 探索目标耗尽 (空计划) 才停止.
            首轮永远用先验规划; 有检出的轮次之后仍用 target_fn 开发.
        explore_false_alarm_robust: BM 虚警鲁棒探索触发 (默认 False = BC 旧行为,
            仅'零检出'触发探索). True = 触发条件改为'未形成优势确认簇' —
            本轮零检出 **或** 已确认格空间散布 (confirmation_dominance <
            dominance_min). 修复 BL 假阳性: 虚警使每轮非零观测 (零检出触发永不
            成立) 并在偏移先验上伪造散布确认, 导致蜂群困死错误先验; 虚警无法
            形成优势簇, 故 dominance 判据能在真实虚警下恢复探索. 对无虚警情形
            行为不变 (真羽流 dominance 高, 不触发多余探索).
        dominance_min: '找到真羽流'的优势簇质量占比下限 (仅
            explore_false_alarm_robust=True 时生效). 真羽流实测 0.44-0.56, 虚警
            散布实测 ≤0.26 (BL Δ36km 剂量-响应); 0.35 取两者之间留 ~0.09 余量.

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
    explore_next = False  # 上一轮飞了但零检出 → 本轮切换探索目标 (BC)

    for r in range(1, max_rounds + 1):
        t_round = t_start + (r - 1) * round_interval_h * 3600

        # 规划: 首轮用先验概率场; 后续轮默认用后验信息增益,
        # 上一轮零检出且有探索机制时切换探索目标 (BC)
        used_explore = r > 1 and explore_next and explore_fn is not None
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
        elif used_explore:
            targets = explore_fn(dist, top_k)
            plan = _plan_from_targets(
                targets,
                dist,
                spec,
                t_round,
                cluster_radius_km,
                wind_uv_fn,
                path_mode=path_mode,
                spread_ties=True,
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
            s.round = r  # 轮次归属 (CA4): 实体图据此建 sortie→round 边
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
        # 例外 (BC): 探索轮的价值是检验备择源假设 (证伪假设区), 不体现在
        # 即时质量增益上 — 探索轮不计入平台期, 否则盲区中探索被提前掐断.
        gain = mc - prev_mc
        if r > 1 and gain < plateau_min_gain and not used_explore:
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
                explored=used_explore,
            )
        )
        prev_mc = mc
        # 下一轮触发条件: 本轮飞了 (有计划) 但零检出 → 观测与先验矛盾,
        # 切换探索 (BC); 有检出则回到开发 (explore_next=False).
        # BM 虚警鲁棒 (explore_false_alarm_robust=True): 零检出 **或** 已确认格
        # 空间散布 (无优势簇) 都视为'未找到真羽流' → 探索. 虚警使每轮非零观测,
        # 裸计数判据失效; dominance 判据对虚警免疫 (虚警成不了优势簇).
        zero_detect = sum(o.count for o in new_obs) == 0
        if explore_false_alarm_robust and explore_fn is not None and not zero_detect:
            dominance, _ = confirmation_dominance(
                dist, conf_target, cluster_radius_km
            )
            explore_next = bool(plan.sorties) and dominance < dominance_min
        else:
            explore_next = bool(plan.sorties) and zero_detect
        if converged or plateau:
            break  # 达标收敛 / 平台期无进展
        if not plan.sorties:
            break  # 无可飞目标 (目标耗尽或全部超航程) — 避免空转
        if not new_obs and explore_fn is None:
            break  # 本轮零观测且无探索机制 (旧行为)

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
    spread_ties: bool = False,
) -> MissionPlan:
    """用后验目标格构造 MissionPlan (复用首轮规划器的聚类/航线/风窗口逻辑).

    把 DistributionField 的目标格包装成 ProbabilityField 传入 plan_mission:
    prob=density 保持排序语义一致, uncertainty=(1-confidence) 不影响
    select_target_cells (它只按 prob×面积 排序).

    spread_ties (BC 探索轮): 同分簇按质心 maximin 距离分散选择 — 探索
    目标大量同分, 蜂群应覆盖多个假设区而非挤在一处. 开发轮保持旧行为
    (得分降序 + 索引序), 与历史波次逐位可比.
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

    if not spread_ties:
        # 旧行为 (开发轮): 得分降序, 同分按索引序 — 与历史波次逐位可比
        clusters.sort(key=lambda c: sum(t[2] for t in c), reverse=True)
        selected = clusters[: spec.n_drones]
    else:
        # 探索轮 (BC): 得分优先, **同分簇空间最大化分散**. 探索场景下大量
        # 目标同分 (备择假设归一化), 按索引序取会让多架次挤进同一假设区;
        # 蜂群的价值在于覆盖 — 同分簇按质心间 maximin 距离散开.
        def _cluster_score(c):
            return sum(t[2] for t in c)

        def _cluster_centroid(c):
            lats = [float(dist.lat[t[0]]) for t in c]
            lons = [float(dist.lon[t[1]]) for t in c]
            return (float(np.mean(lons)), float(np.mean(lats)))

        def _km(a, b):
            dlat = (a[1] - b[1]) * 111.32
            dlon = (a[0] - b[0]) * 111.32 * np.cos(np.deg2rad(a[1]))
            return float(np.hypot(dlat, dlon))

        selected = []
        remaining = list(clusters)
        while remaining and len(selected) < spec.n_drones:
            best = max(_cluster_score(c) for c in remaining)
            pool = [c for c in remaining if _cluster_score(c) == best]
            if len(pool) == 1 or not selected:
                choice = pool[0]
            else:
                sel_centroids = [_cluster_centroid(c) for c in selected]
                choice = max(
                    pool,
                    key=lambda c: min(
                        _km(_cluster_centroid(c), sc) for sc in sel_centroids
                    ),
                )
            selected.append(choice)
            remaining.remove(choice)

    s_t = windows[0].t_start if windows else t_start
    sorties = []
    for i, cluster in enumerate(selected):
        sortie = plan_sortie(i, cluster, pseudo, spec, s_t, path_mode=path_mode)
        if sortie:
            sorties.append(sortie)

    return MissionPlan(
        sorties=sorties,
        wind_windows=windows,
        meta={"round": "adaptive", "n_targets": len(targets)},
    )
