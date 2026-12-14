"""Wave BM 测试 — 虚警鲁棒探索触发 (BL 假阳性的修复).

BL 发现: 虚警 × 错误先验交集下, 虚警掩盖'零检出'探索触发 (sum(count)==0 永不
成立) 并在偏移先验上伪造散布确认 → 蜂群困死错误先验, R10 悬崖归零.

BM 修复: 探索触发改为虚警鲁棒判据 — 零检出 **或** 已确认格空间散布
(confirmation_dominance < dominance_min, 无优势簇) 都视为'未找到真羽流' → 探索.
依据 (BL 诊断): 真值羽流检出空间相关 → 确认格聚成优势簇 (dominance 0.44-0.56);
虚警空间独立 → 散布无优势簇 (dominance ≤0.26). 虚警伪造得出'非零观测'与'散布
确认', 伪造不出优势簇 — dominance 判据对虚警免疫. 新触发是旧触发的严格超集,
无虚警/先验正确情形行为逐位不变.

预注册判据 (与 BL 修复方向一致): p_fa=0.05 (标定率) 下 R10 恢复到 ≥70% 基线 且
高于随机零分布. 实测 0.439 = 88% 基线, 达标; p_fa=0.10 高于零分布; p_fa=0.20
(=4× 标定) 仍失效 — 诚实边界, 非任意剂量鲁棒.

测试钉住:
- confirmation_dominance 单元行为: 集中簇 → dominance 高; 散布孤立格 → dominance 低;
  无确认格 → 0.
- 修复端到端 (反转 BL 失效测试): 同 BL 口径 (Δ36km, p_fa=0.05, seed=1), 开启
  false_alarm_robust_explore 后探索被触发、真检出>0、R10 恢复到 >随机零分布.
- 基线不变性: p_fa=0.0 下开关两侧 R10/观测逐位一致 (严格超集, 不误伤无虚警情形).
"""

import pytest

pytestmark = pytest.mark.slow

import numpy as np


def _grid_dist(density, confidence):
    """构造 10×10、0.1° 间距的合成 DistributionField (单元用)."""
    from flotsam_pipeline.models import DistributionField

    lon = 122.0 + 0.1 * np.arange(10)
    lat = 30.0 + 0.1 * np.arange(10)
    return DistributionField(
        lon=lon,
        lat=lat,
        density=np.asarray(density, dtype=float),
        confidence=np.asarray(confidence, dtype=float),
        meta={},
    )


class TestConfirmationDominance:
    def test_no_confirmed_cells_returns_zero(self):
        from flotsam_pipeline.adaptive_loop import confirmation_dominance

        density = np.ones((10, 10)) * 0.01
        confidence = np.full((10, 10), 0.1)  # 全部低于 conf_target=0.7
        d, n = confirmation_dominance(_grid_dist(density, confidence), 0.7, 15.0)
        assert d == 0.0
        assert n == 0

    def test_single_concentrated_cluster_dominance_one(self):
        from flotsam_pipeline.adaptive_loop import confirmation_dominance

        density = np.zeros((10, 10))
        confidence = np.full((10, 10), 0.1)
        # 2×2 集中簇 (间距 0.1°≈11km < 50km 聚类半径 → 一簇)
        for yi in (0, 1):
            for xi in (0, 1):
                density[yi, xi] = 1.0
                confidence[yi, xi] = 0.9
        d, n = confirmation_dominance(_grid_dist(density, confidence), 0.7, 50.0)
        assert n == 4
        assert d > 0.99, f"集中簇应 dominance≈1, 得到 {d}"

    def test_scattered_isolated_cells_low_dominance(self):
        from flotsam_pipeline.adaptive_loop import confirmation_dominance

        density = np.zeros((10, 10))
        confidence = np.full((10, 10), 0.1)
        # 4 个孤立格, 相互 0.6°≈66km > 15km 聚类半径 → 各自成簇
        for yi, xi in ((0, 0), (0, 6), (6, 0), (6, 6)):
            density[yi, xi] = 1.0
            confidence[yi, xi] = 0.9
        d, n = confirmation_dominance(_grid_dist(density, confidence), 0.7, 15.0)
        assert n == 4
        assert abs(d - 0.25) < 1e-9, f"4 个等大孤立簇 dominance 应=0.25, 得到 {d}"


class TestBMFixEndToEnd:
    """反转 BL 失效测试: 同口径开启修复后, 探索恢复、真检出恢复、R10 恢复."""

    def test_fix_restores_localization_under_false_alarms(
        self, tmp_path, monkeypatch, capsys
    ):
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=50,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            sensor_false_alarm=0.05,
        )
        broken = run_twin_experiment(false_alarm_robust_explore=False, **common)
        fixed = run_twin_experiment(false_alarm_robust_explore=True, **common)
        capsys.readouterr()

        # 修复前 (BL 失效): 不探索, 真检出=0
        assert broken["n_explored_rounds"] == 0
        assert broken["n_observations"] - broken["n_false_alarms"] == 0

        # 修复后: 探索被触发 (虚警掩盖不了'无优势簇'判据)
        assert fixed["meta"]["false_alarm_robust_explore"] is True
        assert fixed["n_explored_rounds"] >= 1, "修复后应触发源假设探索"
        # 真检出恢复 (蜂群脱离错误先验, 找到真值羽流)
        true_det = fixed["n_observations"] - fixed["n_false_alarms"]
        assert true_det > 0, "修复后应有真检出"
        # R10 恢复到高于随机零分布 (预注册判据)
        h = fixed["hit_rates"]["R=10.0km"]
        assert h["plan"] > h["random_p95"], (
            f"修复后拦截方案应优于随机: plan {h['plan']:.3f} vs "
            f"随机P95 {h['random_p95']:.3f}"
        )

    def test_fix_does_not_alter_clean_baseline(self, tmp_path, monkeypatch, capsys):
        """无虚警 (p_fa=0.0) 下开关两侧逐位一致 — 严格超集, 不误伤."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        common = dict(
            region_key="yangtze",
            duration_h=24.0,
            rounds=3,
            n_drones=4,
            horizon_h=12.0,
            radii_km=(10.0,),
            n_truth=8000,
            n_random=20,
            truth_source_offset_deg=(0.3, -0.2),
            seed=1,
            verbose=False,
            sensor_false_alarm=0.0,
        )
        off = run_twin_experiment(false_alarm_robust_explore=False, **common)
        on = run_twin_experiment(false_alarm_robust_explore=True, **common)
        capsys.readouterr()

        assert on["n_observations"] == off["n_observations"]
        assert on["n_explored_rounds"] == off["n_explored_rounds"]
        assert (
            on["hit_rates"]["R=10.0km"]["plan"] == off["hit_rates"]["R=10.0km"]["plan"]
        )
