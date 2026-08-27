"""Wave BP 测试 — 成本模型最优拦截装置部署数 (低成本回收方案).

BP 把 BH 证据曲线 (expected_interception_tradeoff: 部署 k 个装置 → 期望捕获份额)
转成**部署决策**: 给定无量纲价值-成本比 rho = V/c, 净收益 net(k)=rho*capture(k)-k
(k=0 为不部署), 推荐 k* = argmax net(k). 系统因此能如实说"此处拦截不划算, 不放",
而不是永远 top_k 拉满 — '低成本被动回收'的量化依据.

钉住:
- argmax 正确性 (合成凹曲线, 手算 k*).
- rho 单调性: rho 增大 → k* 不减.
- 边界: rho 极小 → k*=0 (不部署); rho 极大 → k*=k_max (全部署).
- 凹曲线下 k* = 边际净收益跨零处 (marginal(k)=rho*dcapture-1 最后一个 ≥0 的 k).
- 平局取较小 k (低成本保守).
- plan_recovery 接入: 给定 value_cost_ratio 且 expected_interception 开 → meta
  含 asset_recommendation; 未给定 → 无该键 (默认逐位不变).
- 负 rho 抛错.
"""

import numpy as np
import pytest


def _tradeoff(capture_fn, k_max=5, radius_key="10km"):
    """合成 BH 曲线: capture(k) 由 capture_fn 给出."""
    return [
        {"k": k, "capture": {radius_key: float(capture_fn(k))}}
        for k in range(1, k_max + 1)
    ]


def _concave(k):
    # 凹、单调增、饱和: capture(k)=k/(k+2)
    return k / (k + 2.0)


class TestOptimalAssetCountCorrectness:
    def test_argmax_matches_hand_computed(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        # rho=7, capture=k/(k+2): net(1)=1.33, net(2)=1.5(最大), net(3)=1.2...
        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 7.0)
        assert rec["k_star"] == 2
        assert rec["k_max"] == 5
        assert rec["capture_at_k_star"] == pytest.approx(0.5)
        assert rec["net_benefit_at_k_star"] == pytest.approx(7 * 0.5 - 2)

    def test_net_benefit_curve_is_rho_capture_minus_k(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 7.0)
        for k in range(0, 6):
            expected = 7.0 * _concave(k) - k if k > 0 else 0.0
            assert rec["net_benefit_curve"][str(k)] == pytest.approx(expected)

    def test_tie_breaks_to_smaller_k(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        # rho=6: net(1)=net(2)=1.0 并列最大 → 取较小 k=1 (低成本保守)
        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 6.0)
        assert rec["k_star"] == 1


class TestOptimalAssetCountMonotonicity:
    def test_k_star_nondecreasing_in_rho(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        ks = [
            optimal_asset_count(_tradeoff(_concave), 10.0, rho)["k_star"]
            for rho in (1.0, 5.0, 7.0, 50.0)
        ]
        assert all(a <= b for a, b in zip(ks, ks[1:])), f"k* 应随 rho 不减: {ks}"

    def test_concave_k_star_equals_marginal_crossing(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 7.0)
        marg = rec["marginal_net_benefit"]
        # 凹曲线: k* = 最后一个 marginal>=0 的 k
        nonneg = [int(k) for k, v in marg.items() if v >= 0]
        assert rec["k_star"] == max(nonneg)


class TestOptimalAssetCountBoundaries:
    def test_tiny_rho_deploys_nothing(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 0.5)
        assert rec["k_star"] == 0
        assert rec["net_benefit_at_k_star"] == 0.0

    def test_huge_rho_deploys_all(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 1000.0)
        assert rec["k_star"] == rec["k_max"] == 5

    def test_zero_rho_deploys_nothing(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count(_tradeoff(_concave), 10.0, 0.0)
        assert rec["k_star"] == 0

    def test_negative_rho_raises(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        with pytest.raises(ValueError):
            optimal_asset_count(_tradeoff(_concave), 10.0, -1.0)

    def test_empty_tradeoff_deploys_nothing(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        rec = optimal_asset_count([], 10.0, 7.0)
        assert rec["k_star"] == 0
        assert rec["k_max"] == 0

    def test_missing_radius_key_deploys_nothing(self):
        from flotsam_pipeline.recovery import optimal_asset_count

        # 曲线只有 "10km", 评估 99km → capture 全 0 → k*=0
        rec = optimal_asset_count(_tradeoff(_concave), 99.0, 7.0)
        assert rec["k_star"] == 0


class TestPlanRecoveryIntegration:
    def _blob_dist(self):
        from flotsam_pipeline.models import DistributionField

        lon = 122.0 + 0.1 * np.arange(20)
        lat = 30.0 + 0.1 * np.arange(20)
        density = np.zeros((20, 20))
        confidence = np.full((20, 20), 0.1)
        # 一个集中已确认簇 (5x5), 归一化
        density[5:10, 5:10] = 1.0
        confidence[5:10, 5:10] = 0.9
        density = density / density.sum()
        return DistributionField(
            lon=lon, lat=lat, density=density, confidence=confidence, meta={}
        )

    def test_recommendation_present_when_ratio_set(
        self, tmp_path, monkeypatch, capsys
    ):
        from flotsam_pipeline.recovery import plan_recovery
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.regions import get_region
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        region = get_region("yangtze")
        field, _ = load_current_field(source="ecco", bbox=region.bbox)

        plan = plan_recovery(
            self._blob_dist(),
            current_field=field,
            t_start=float(field.time[0]),
            horizon_h=12.0,
            expected_interception=True,
            expected_interception_radii_km=(10.0,),
            value_cost_ratio=10.0,
        )
        capsys.readouterr()
        assert "asset_recommendation" in plan.meta
        ar = plan.meta["asset_recommendation"]
        assert ar["value_cost_ratio"] == 10.0
        assert "10km" in ar["by_radius"]
        assert ar["by_radius"]["10km"]["k_star"] >= 0

    def test_recommendation_absent_by_default(
        self, tmp_path, monkeypatch, capsys
    ):
        from flotsam_pipeline.recovery import plan_recovery
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.regions import get_region
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
        region = get_region("yangtze")
        field, _ = load_current_field(source="ecco", bbox=region.bbox)

        plan = plan_recovery(
            self._blob_dist(),
            current_field=field,
            t_start=float(field.time[0]),
            horizon_h=12.0,
            expected_interception=True,
            expected_interception_radii_km=(10.0,),
        )
        capsys.readouterr()
        assert "asset_recommendation" not in plan.meta, (
            "未给定 value_cost_ratio 时不得改变 meta (默认逐位不变)"
        )
