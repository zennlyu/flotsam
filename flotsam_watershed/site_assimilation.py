"""
flotsam_watershed.site_assimilation — 联合贝叶斯同化 (防农田地膜误报 + 3D 估方量)
===================================================================================

升级海洋版二元同化 (flotsam_pipeline.bayes_assimilation) 为农村/流域适用的
Zero-Inflated 联合后验场:

    P(M_i | O_{1:t}) = (1 - p_i) δ_0(M_i) + p_i · LogNormal(M_i; μ_i, σ_i²)

两个直击农村落地痛点的核心机制:
1. **地物上下文虚警似然** p_fa(landuse, altitude_mode):
   - 在塑料大棚/白色地膜区高空巡检 (p_fa = 0.26), 单次检出对数似然比仅
     ln(0.80 / 0.26) ≈ +1.12, 不足以跨过派单确认阈值 (p >= 0.70), 自动落入
     高熵歧义带并触发 Stage-2 低空 3D 倾斜摄影复核;
   - 低空复核阶段若为真堆点则高似然确诊 (p > 0.90), 若为大棚/地膜误报则
     收到负似然证据 ln((1-0.94)/(1-0.03)) ≈ -2.78, 立即被压回“确无”状态,
     杜绝“环卫车白跑去清农户蔬菜大棚”的误派事故.
2. **3D 体积 → 质量共轭更新**:
   - 每次带 volume_m3 与 volume_sigma_m3 的观测按垃圾类别堆积密度 ρ_c 转为
     对数质量观测, 与对数正态先验共轭融合, 自动收缩 90% 吨位置信区间.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flotsam_pipeline.eig_planner import cell_eig
from flotsam_pipeline.models import ProbabilityField

from .models import (
    LANDUSE_PAVED,
    WASTE_BULK_DENSITY_T_PER_M3,
    DumpSite,
    SiteObservation,
    WatershedGraph,
)
from .watershed_simulator import false_alarm_rate_for_cell

# 堆积密度对数先验不确定度 (~22% 相对标准差, 反映混杂垃圾压缩率差异)
DENSITY_LOG_SIGMA = 0.22


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class WatershedBeliefField:
    """流域陆域联合贝叶斯后验状态场."""

    wg: WatershedGraph
    presence_prob: np.ndarray  # (nlat, nlon) 存在后验概率 p_i ∈ [0, 1]
    log_odds: np.ndarray  # (nlat, nlon) 对数几率
    log_mass_mu: np.ndarray  # (nlat, nlon) ln(mass_t) 后验均值
    log_mass_sigma: np.ndarray  # (nlat, nlon) ln(mass_t) 后验标准差
    n_visits: np.ndarray  # (nlat, nlon) int 巡检次数
    n_detections: np.ndarray  # (nlat, nlon) int 累计检出次数
    cell_waste_class: dict[tuple[int, int], str] = field(default_factory=dict)
    cell_site_ref: dict[tuple[int, int], str] = field(default_factory=dict)

    @classmethod
    def from_prior(
        cls,
        wg: WatershedGraph,
        pf: ProbabilityField,
        *,
        prior_mass_median_t: float = 2.0,
        prior_mass_sigma_log: float = 0.85,
    ) -> WatershedBeliefField:
        p0 = np.asarray(pf.meta.get("prior_presence_prob", pf.prob), dtype=np.float64)
        p0 = np.where(wg.reach_mask < 0, np.clip(p0, 1e-5, 0.99), 0.0)
        shape = p0.shape
        return cls(
            wg=wg,
            presence_prob=p0.copy(),
            log_odds=np.where(wg.reach_mask < 0, _logit(p0), -30.0),
            log_mass_mu=np.full(
                shape, float(np.log(max(prior_mass_median_t, 0.05))), dtype=np.float64
            ),
            log_mass_sigma=np.full(
                shape, float(prior_mass_sigma_log), dtype=np.float64
            ),
            n_visits=np.zeros(shape, dtype=np.int32),
            n_detections=np.zeros(shape, dtype=np.int32),
        )

    def update(
        self,
        surveyed_cells: list[tuple[int, int]],
        observations: list[SiteObservation],
        *,
        altitude_mode: str = "high_scan",
        p_detect: float | None = None,
        use_context_p_fa: bool = True,
        global_p_fa: float = 0.05,
        max_llr_per_cell: float = 6.0,
    ) -> None:
        """按本轮巡检网格与观测列表执行联合贝叶斯更新 (检出正似然 + 未检出负似然 + 体积共轭)."""
        p_d = (
            float(p_detect)
            if p_detect is not None
            else (0.94 if altitude_mode == "low_3d_verify" else 0.80)
        )

        # 将观测映射到最近网格
        obs_by_cell: dict[tuple[int, int], list[SiteObservation]] = {}
        for o in observations:
            r = int(np.argmin(np.abs(self.wg.lat - o.lat)))
            c = int(np.argmin(np.abs(self.wg.lon - o.lon)))
            obs_by_cell.setdefault((r, c), []).append(o)

        visited_set = set(surveyed_cells) | set(obs_by_cell.keys())
        for r, c in visited_set:
            if not (0 <= r < self.wg.nlat and 0 <= c < self.wg.nlon):
                continue
            if self.wg.reach_mask[r, c] >= 0:
                continue

            self.n_visits[r, c] += 1
            lu = int(self.wg.landuse[r, c])
            p_fa = (
                false_alarm_rate_for_cell(lu, altitude_mode)
                if use_context_p_fa
                else (
                    global_p_fa * 0.15
                    if altitude_mode == "low_3d_verify"
                    else global_p_fa
                )
            )
            p_fa = float(np.clip(p_fa, 1e-4, 0.90))

            cell_obs = obs_by_cell.get((r, c), [])
            if cell_obs:
                # 检出正似然 (封顶防单次相关虚警把概率瞬间推爆)
                llr_pos = float(np.log(max(p_d, 1e-4) / p_fa))
                self.log_odds[r, c] = min(
                    self.log_odds[r, c] + min(llr_pos, max_llr_per_cell),
                    12.0,
                )
                self.n_detections[r, c] += len(cell_obs)

                # 对数质量共轭更新 (融合 3D 体积测误差 + 堆积密度不确定度)
                for o in cell_obs:
                    self.cell_waste_class[(r, c)] = o.waste_class
                    if o.site_ref:
                        self.cell_site_ref[(r, c)] = o.site_ref
                    if o.volume_m3 > 0.0:
                        rho = WASTE_BULK_DENSITY_T_PER_M3.get(o.waste_class, 0.5)
                        m_obs = max(o.volume_m3 * rho, 0.02)
                        rel_v = (
                            (o.volume_sigma_m3 / o.volume_m3)
                            if o.volume_sigma_m3 > 0.0
                            else 0.40
                        )
                        sigma_obs = float(np.hypot(rel_v, DENSITY_LOG_SIGMA))
                        prec_prior = 1.0 / (self.log_mass_sigma[r, c] ** 2)
                        prec_obs = 1.0 / (sigma_obs**2)
                        prec_post = prec_prior + prec_obs
                        mu_post = (
                            self.log_mass_mu[r, c] * prec_prior
                            + np.log(m_obs) * prec_obs
                        ) / prec_post
                        self.log_mass_mu[r, c] = float(mu_post)
                        self.log_mass_sigma[r, c] = float(np.sqrt(1.0 / prec_post))
            else:
                # 关键: 飞过但未检出 = 严格负证据, 迅速压掉先验高估或初筛虚警
                llr_neg = float(np.log(max(1.0 - p_d, 1e-4) / max(1.0 - p_fa, 1e-4)))
                self.log_odds[r, c] = max(self.log_odds[r, c] + llr_neg, -12.0)

            self.presence_prob[r, c] = float(
                _sigmoid(np.array([self.log_odds[r, c]]))[0]
            )

    def select_low_verify_targets(
        self,
        *,
        prob_lo: float = 0.20,
        prob_hi: float = 0.98,
        min_sigma_for_reverify: float = 0.35,
        max_targets: int = 30,
    ) -> list[tuple[int, int]]:
        """筛选需要 Stage-2 低空 3D 复核的候选格 (复用 flotsam_pipeline.eig_planner.cell_eig).

        入选条件 (满足其一即值得低空 3D 悬停复核):
        1. 已有初筛检出、存在概率落在歧义带 [prob_lo, prob_hi];
        2. 仅高空初检 1 次且质量方差仍大 (log_mass_sigma >= min_sigma_for_reverify),
           既可压缩吨位置信区间, 又可证伪单次高空误报.
        """
        ambiguous = (self.presence_prob >= prob_lo) & (self.presence_prob <= prob_hi)
        needs_3d_mass = (self.n_visits < 2) & (
            self.log_mass_sigma >= min_sigma_for_reverify
        )
        mask = (
            (self.wg.reach_mask < 0)
            & (self.n_detections > 0)
            & (ambiguous | needs_3d_mass)
        )
        candidates: list[tuple[float, int, int]] = []
        rows, cols = np.where(mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            lu = int(self.wg.landuse[r, c])
            p_fa_low = false_alarm_rate_for_cell(lu, "low_3d_verify")
            eig_val = float(
                cell_eig(
                    np.array([self.presence_prob[r, c]]),
                    p_detect=0.94,
                    p_false_alarm=p_fa_low,
                )[0]
            )
            # 综合存在信息增益 + 体积不确定度收缩收益
            score = eig_val + 0.20 * float(self.log_mass_sigma[r, c])
            candidates.append((score, r, c))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [(r, c) for _, r, c in candidates[:max_targets]]

    def extract_confirmed_sites(
        self,
        *,
        conf_threshold: float = 0.70,
        site_catalog: dict[tuple[int, int], DumpSite] | None = None,
    ) -> list[DumpSite]:
        """从后验场提取确认堆点 (p >= conf_threshold) 供 L1-B 逃逸与 L3 运筹使用."""
        mask = (self.wg.reach_mask < 0) & (self.presence_prob >= conf_threshold)
        rows, cols = np.where(mask)
        confirmed: list[DumpSite] = []

        # 预构建路网节点坐标数组, 便于无目录时自动绑定最近路网接入点
        node_coords = np.array(
            [[n.lon, n.lat] for n in self.wg.road_nodes], dtype=np.float64
        )
        node_ids = [n.node_id for n in self.wg.road_nodes]
        truck_nodes = {e.u for e in self.wg.road_edges if e.truck_accessible} | {
            e.v for e in self.wg.road_edges if e.truck_accessible
        }

        for k, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
            p_val = float(self.presence_prob[r, c])
            mu = float(self.log_mass_mu[r, c])
            sigma = float(self.log_mass_sigma[r, c])
            # 对数正态中位数作为稳健质量点估计 (配套 mass_ci90_t 呈现区间)
            mass_est = float(np.exp(mu))
            wclass = self.cell_waste_class.get((r, c), "bulky_mixed")
            rho = WASTE_BULK_DENSITY_T_PER_M3.get(wclass, 0.5)
            vol_est = mass_est / rho

            if site_catalog and (r, c) in site_catalog:
                ref = site_catalog[(r, c)]
                confirmed.append(
                    DumpSite(
                        site_id=ref.site_id,
                        lon=ref.lon,
                        lat=ref.lat,
                        row=r,
                        col=c,
                        mass_t=round(mass_est, 3),
                        volume_m3=round(vol_est, 2),
                        waste_class=wclass,
                        access_mode=ref.access_mode,
                        road_node_id=ref.road_node_id,
                        land_cleanup_cost=ref.land_cleanup_cost,
                        rebound_period_days=ref.rebound_period_days,
                        last_cleaned_days_ago=ref.last_cleaned_days_ago,
                        presence_prob=round(p_val, 4),
                        mass_sigma_log=round(sigma, 4),
                    )
                )
            else:
                lon_c = float(self.wg.lon[c])
                lat_c = float(self.wg.lat[r])
                d2 = (node_coords[:, 0] - lon_c) ** 2 + (node_coords[:, 1] - lat_c) ** 2
                nearest_nid = node_ids[int(np.argmin(d2))]
                road_d = float(self.wg.road_dist_m[r, c])
                truck_ok = (nearest_nid in truck_nodes) and (
                    road_d <= 650.0 or int(self.wg.landuse[r, c]) == LANDUSE_PAVED
                )
                access_mode = "truck" if truck_ok else "manual"
                base_cost = (
                    (550.0 + 90.0 * mass_est)
                    if truck_ok
                    else (2400.0 + 420.0 * mass_est)
                )
                sid = self.cell_site_ref.get((r, c), f"INF_SITE_{k:02d}_R{r}C{c}")
                confirmed.append(
                    DumpSite(
                        site_id=sid,
                        lon=lon_c,
                        lat=lat_c,
                        row=r,
                        col=c,
                        mass_t=round(mass_est, 3),
                        volume_m3=round(vol_est, 2),
                        waste_class=wclass,
                        access_mode=access_mode,
                        road_node_id=nearest_nid,
                        land_cleanup_cost=round(base_cost, 1),
                        presence_prob=round(p_val, 4),
                        mass_sigma_log=round(sigma, 4),
                    )
                )

        confirmed.sort(key=lambda s: s.site_id)
        return confirmed
