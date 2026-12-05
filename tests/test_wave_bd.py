"""Wave BD 测试 — 回收截断负结果 + ε-污染稳健先验 (先验模型误差稳健化).

BD 的两条线索都来自对 BC 胜出情景的深挖 (防自嗨审计):

1. **截断负结果**: BB 预注册"零质量区填充浪费拦截位"为靶点. 实现累计
   质量覆盖截断 (mass_coverage) 后实测: Δ36km@6 胜出情景下 96% 已确认
   质量集中在 2 个检出区, 截断保留它们、丢弃 3 个填充区 — 命中率反而
   崩塌 (R15 37.0%→4.5%, 胜出→失效): 逐区归因显示承载拦截价值的恰是
   落在真值丝状体上的"填充区" (0.1% 质量区独占 R15 的 32.5pp). 稀疏检出
   下已确认质量 ≠ 真值分布, 质量截断把空间多样性裁掉了. 结论: 截断
   机制保留为可选参数 (默认 1.0 = 旧行为), 预注册判据"无情景恶化才
   切换默认"未达成 — 负结果如实记录.

2. **ε-污染稳健先验**: 同诊断暴露同化缺陷 — 检出格后验存在概率 ≈0:
   零支撑格先验 odds 下界 1e-4 (−9.2 nat), 单次检出证据 +2.7 nat 无法
   翻转, 与先验矛盾的真实检出被当虚警丢弃. 修复: odds ε-污染
   (prior_robustness), "以概率 ε 模型整体失效". 实测 ε=0.1: BA 逐位
   不变, Δ12km 中性, Δ36km@6 胜出幅度提升且截断不再崩塌; AW 虚警
   保证 (默认 ε=0) 不受影响. 检出格 p 仍被后续航次未检出压低 —
   幅宽尺度负证据建模是下一波次靶点 (诚实边界).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    _prior_presence_prob,
    assimilate_bayesian,
)
from flotsam_pipeline.models import (  # noqa: E402
    Observation,
    ProbabilityField,
    ReleaseSource,
)
from flotsam_pipeline.recovery import (  # noqa: E402
    _truncate_zones,
    identify_recovery_zones,
    plan_recovery,
)


def _zones(*fracs):
    return [
        {"mass_fraction": f, "lon": 121.0 + i * 0.1, "lat": 30.0, "zone": i}
        for i, f in enumerate(fracs)
    ]


# ============================================================
# ① 回收区截断策略 (mass_coverage)
# ============================================================
class TestTruncateZones:
    def test_full_coverage_keeps_top_k(self):
        """mass_coverage=1.0 → 旧行为: 取满 top_k."""
        zones = _zones(0.5, 0.3, 0.15, 0.05)
        assert _truncate_zones(zones, top_k=3, mass_coverage=1.0) == zones[:3]
        assert _truncate_zones(zones, top_k=10, mass_coverage=1.0) == zones

    def test_cumulative_coverage_stops_early(self):
        """累计覆盖达标即停: 0.5+0.3=0.8 < 0.9 → 再取 0.15 → 停."""
        zones = _zones(0.5, 0.3, 0.15, 0.05)
        kept = _truncate_zones(zones, top_k=10, mass_coverage=0.9)
        assert [z["zone"] for z in kept] == [0, 1, 2]

    def test_always_keeps_at_least_one_zone(self):
        zones = _zones(0.2, 0.2, 0.2)
        kept = _truncate_zones(zones, top_k=5, mass_coverage=0.1)
        assert len(kept) == 1

    def test_identify_zones_mass_coverage_param(self):
        from flotsam_pipeline.models import DistributionField

        lon = np.round(np.arange(121.0, 121.6, 0.1), 6)
        lat = np.round(np.arange(30.0, 30.6, 0.1), 6)
        density = np.zeros((6, 6))
        density[1, 1] = 0.6  # 簇 A
        density[4, 4] = 0.35  # 簇 B (远于聚类半径)
        density[1, 4] = 0.05  # 簇 C
        conf = np.where(density > 0, 0.9, 0.1)
        dist = DistributionField(lon=lon, lat=lat, density=density, confidence=conf)
        full = identify_recovery_zones(dist, top_k=5, mass_coverage=1.0)
        assert len(full) == 3
        trunc = identify_recovery_zones(dist, top_k=5, mass_coverage=0.9)
        assert len(trunc) == 2  # 0.6+0.35=0.95 ≥ 0.9 → 两簇即停

    def test_plan_recovery_meta_self_attestation(self):
        from flotsam_pipeline.models import DistributionField

        lon = np.round(np.arange(121.0, 121.6, 0.1), 6)
        lat = np.round(np.arange(30.0, 30.6, 0.1), 6)
        density = np.zeros((6, 6))
        density[1, 1] = 0.6
        density[4, 4] = 0.35
        density[1, 4] = 0.05
        conf = np.where(density > 0, 0.9, 0.1)
        dist = DistributionField(lon=lon, lat=lat, density=density, confidence=conf)
        plan = plan_recovery(dist, current_field=None, mass_coverage=0.9)
        m = plan.meta
        assert m["mass_coverage_target"] == 0.9
        assert m["n_zones_available"] == 3
        assert m["n_zones_kept"] == 2
        assert m["mass_coverage_achieved"] == pytest.approx(0.95)
        # 1.0 口径: 不截断, kept == available
        plan_full = plan_recovery(dist, current_field=None, mass_coverage=1.0)
        assert plan_full.meta["n_zones_kept"] == 3
        assert plan_full.meta["n_zones_available"] == 3


# ============================================================
# ② ε-污染稳健先验
# ============================================================
def _two_cell_prior():
    """一格有先验质量, 一格零支撑 (检出矛盾情景的最小模型)."""
    lon = np.array([121.0, 121.1, 121.2])
    lat = np.array([30.0, 30.1])
    prob = np.zeros((2, 3))
    prob[0, 0] = 1.0  # 全部先验质量在 (30.0, 121.0)
    return ProbabilityField(lon=lon, lat=lat, prob=prob, uncertainty=np.ones_like(prob))


class TestPriorRobustness:
    def test_zero_robustness_is_bit_identical_legacy(self):
        pf = _two_cell_prior()
        p_default = _prior_presence_prob(pf)
        p_eps0 = _prior_presence_prob(pf, robustness=0.0)
        assert np.array_equal(p_default, p_eps0)

    def test_epsilon_raises_zero_support_odds(self):
        """零支撑格存在概率从 ≈1e-4 抬到 ≈ε×baseline (模型可错)."""
        pf = _two_cell_prior()
        p0 = _prior_presence_prob(pf, robustness=0.0)
        p1 = _prior_presence_prob(pf, robustness=0.1, baseline_odds=0.1)
        # 零支撑格 (如 [1,1]): odds 1e-4 → 0.9e-4 + 0.01 ≈ 0.0101
        assert p0[1, 1] == pytest.approx(1e-4, rel=1e-3)
        assert p1[1, 1] == pytest.approx(0.0100, abs=2e-4)
        # 高先验格基本不受影响 (模型可信处 ε 扰动可忽略)
        assert abs(p1[0, 0] - p0[0, 0]) < 0.02

    def test_detection_on_zero_support_cell_not_dismissed(self):
        """核心缺陷回归: 零支撑格的真实检出不再被当虚警丢弃.

        ε=0: 先验 odds 1e-4 (−9.2 nat) + 单次检出 +2.7 nat → p≈0.0015;
        ε=0.1: odds ≈0.01 (−4.6 nat) + 2.7 nat → p≈0.13, 高下近一个量级.
        """
        pf = _two_cell_prior()
        obs = [Observation(t=0.0, lon=121.2, lat=30.1, count=1, confidence=1.0)]
        d0 = assimilate_bayesian(pf, obs, plan=None, prior_robustness=0.0)
        d1 = assimilate_bayesian(pf, obs, plan=None, prior_robustness=0.1)
        p0 = d0.meta["posterior_presence_prob"][1, 2]
        p1 = d1.meta["posterior_presence_prob"][1, 2]
        assert p0 < 0.01  # 旧行为: 检出被丢弃
        assert p1 > 5 * p0  # ε-污染: 证据被采信
        assert p1 > 0.05

    def test_meta_self_attestation(self):
        pf = _two_cell_prior()
        dist = assimilate_bayesian(pf, [], prior_robustness=0.1)
        assert dist.meta["prior_robustness"] == 0.1
        assert dist.meta["prior_baseline_odds"] == 0.1

    def test_validation_guards(self):
        pf = _two_cell_prior()
        with pytest.raises(ValueError):
            assimilate_bayesian(pf, [], prior_robustness=1.0)
        with pytest.raises(ValueError):
            assimilate_bayesian(pf, [], prior_robustness=-0.1)
        with pytest.raises(ValueError):
            assimilate_bayesian(pf, [], prior_baseline_odds=0.0)

    def test_false_alarm_still_falsifiable_with_epsilon(self):
        """AW 保证在 ε>0 下仍成立: 虚警格可被多次未检出压低.

        虚警格 (无真值, 但有一条虚警观测) 经多轮复飞零检出后,
        后验存在概率必须显著回落 — ε 抬升的先验不豁免负证据.
        """
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint

        pf = _two_cell_prior()
        fa = Observation(
            t=100.0, lon=121.2, lat=30.1, count=1, confidence=1.0, drone_id=0
        )

        def sortie_over(t, drone_id):
            return Sortie(
                drone_id=drone_id,
                t_start=t - 10,
                t_end=t + 10,
                waypoints=[
                    Waypoint(lon=121.18, lat=30.08, t_arrive=t - 5),
                    Waypoint(lon=121.22, lat=30.12, t_arrive=t + 5),
                ],
                distance_km=10.0,
            )

        plans = [
            MissionPlan(sorties=[sortie_over(100 + 1000 * i, i)], wind_windows=[])
            for i in range(6)
        ]
        dist = assimilate_bayesian(
            pf,
            [fa],
            plan=plans,
            swath_width_m=2000.0,
            p_detect=0.75,
            p_false_alarm=0.05,
            prior_robustness=0.1,
        )
        p_fa_cell = dist.meta["posterior_presence_prob"][1, 2]
        # 单次虚警抬升后, 5 次独立复飞零检出把后验压回低处
        assert p_fa_cell < 0.05


# ============================================================
# ③ 孪生 E2E: ε-污染让 Δ36km 胜出对截断稳健 (预注册)
# ============================================================
class TestTwinBDE2E:
    def test_epsilon_win_survives_truncation(self, tmp_path, monkeypatch, capsys):
        """预注册: Δ36km@6轮 ε=0.1 时 (a) 胜出保持; (b) 截断 mc=0.9 不
        恶化命中率 (BC 时代 ε=0 的截断崩塌被修复); (c) BA 逐位不变.
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=6,
            horizon_h=12.0,
            radii_km=(5.0, 10.0, 15.0),
            n_truth=8000,
            n_random=30,
            truth_source_offset_deg=(0.3, -0.2),
            verbose=False,
        )
        full = run_twin_experiment(prior_robustness=0.1, mass_coverage=1.0, **common)
        trunc = run_twin_experiment(prior_robustness=0.1, mass_coverage=0.9, **common)
        capsys.readouterr()

        radii = ("R=5.0km", "R=10.0km", "R=15.0km")
        # (a) ε=0.1 胜出保持: 全半径 plan > prior_top 且 > 随机 P95
        for r in radii:
            h = full["hit_rates"][r]
            assert h["plan"] > h["prior_top"], r
            assert h["plan"] > h["random_p95"], r
        # (b) 截断不再崩塌: mc=0.9 与 mc=1.0 命中率一致 (填充区已非必需)
        for r in radii:
            assert trunc["hit_rates"][r]["plan"] == pytest.approx(
                full["hit_rates"][r]["plan"], abs=1e-9
            ), r
        assert full["meta"]["prior_robustness"] == 0.1

    def test_ba_epsilon_effect_bounded(self, tmp_path, monkeypatch, capsys):
        """BA 口径 (真值=先验采样) ε 的影响有界, 不破坏回收.

        BE 起 (swath_scale_nondetect=True) 未检出负证据按实际覆盖稀释,
        不再把低先验格的 ε 差异 (odds 下界 −9.2 vs −4.6 nat) 冲刷掉, 故
        ε=0 与 ε=0.1 的 EIG 巡航路径不再逐位一致 — 这是移除整格虚构的
        诚实代价. 守护判据相应放宽为: 两臂都能检出且拦截命中率差有界
        (ε 不得在 BA 口径造成灾难性回退).
        """
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=2000,
            n_random=20,
            verbose=False,
        )
        a = run_twin_experiment(prior_robustness=0.0, **common)
        b = run_twin_experiment(prior_robustness=0.1, **common)
        capsys.readouterr()
        # 两臂都脱离失明 (有检出)
        assert a["n_observations"] > 0
        assert b["n_observations"] > 0
        pa = a["hit_rates"]["R=10.0km"]["plan"]
        pb = b["hit_rates"]["R=10.0km"]["plan"]
        # ε 的 BA 影响有界: 命中率差 < 5pp, 且 ε 臂不显著劣化
        assert abs(pa - pb) < 0.05, f"ε 影响超界: {pa:.3f} vs {pb:.3f}"
        assert pb >= pa - 0.05, f"ε=0.1 不得显著劣化 BA: {pb:.3f} vs {pa:.3f}"
