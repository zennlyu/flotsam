"""Wave AT 测试 — 拖伞战役稳健性 / 区域异质性诊断.

AS 把观测 Δ 推到接近检测阈 (p=0.146)。近阈效应必须回答: 它是稳健的
组间差异, 还是被少数极端段或单一区域驱动? AT 给 robustness_analysis:

1. 离群稳健: 剔除 |skill| > 阈值的极端段后重算中位 + MW-U;
2. 区域异质性: 按窗口前缀分组, 逐窗口 Δ 与全池化方向比对.

全离线合成 ValidationResult, 不碰网络.
"""

import numpy as np
import pandas as pd
import pytest

from flotsam_pipeline.drogue_campaign import (
    DrogueWindow,
    WindowResult,
    render_drogue_campaign_report,
    robustness_analysis,
    run_drogue_campaign,
)
from flotsam_pipeline.external_validation import ValidationResult


def _vr(did: str, skill: float) -> ValidationResult:
    return ValidationResult(
        drifter_id=did, forecast_h=24.0,
        separation_km=(1.0 - skill) * 10.0, baseline_km=10.0,
        skill=skill, predicted=(0.0, 0.0), observed=(0.0, 0.0),
    )


def _pooled(d_skills, u_skills, prefix="wina"):
    return {
        "drogued": {0.0: [_vr(f"{prefix}:d{i}", s)
                          for i, s in enumerate(d_skills)]},
        "undrogued": {0.0: [_vr(f"{prefix}:u{i}", s)
                            for i, s in enumerate(u_skills)]},
    }


class TestRobustnessAnalysis:
    def test_outlier_exclusion_counts_and_medians(self):
        rb = robustness_analysis(_pooled([0.1, 0.2, 0.3], [0.5, 9.9, 0.7]))
        o = rb["outlier"]
        assert o["n_excluded_drogued"] == 0
        assert o["n_excluded_undrogued"] == 1
        assert o["median_drogued"] == pytest.approx(0.2)
        assert o["median_undrogued"] == pytest.approx(0.6)

    def test_outlier_driven_median_flip_detected(self):
        """n=2 时极端值本身成为中位 → 剔除后 Δ 翻转 (flip 检出)."""
        rb = robustness_analysis(_pooled([0.1, 0.3], [-0.3, 40.0]))
        assert rb["pool_delta"] > 0                      # 全样本 Δ 被离群拉正
        assert rb["outlier"]["observed_delta"] < 0       # 剔除后翻负

    def test_by_region_prefix_grouping_and_consistency(self):
        pooled = {
            "drogued": {0.0: [_vr("wina:d0", 0.1), _vr("winb:d0", 0.3)]},
            "undrogued": {0.0: [_vr("wina:u0", 0.5), _vr("winb:u0", 0.7)]},
        }
        rb = robustness_analysis(pooled)
        assert set(rb["by_region"]) == {"wina", "winb"}
        assert rb["n_regions_total"] == 2
        assert rb["n_regions_consistent"] == 2           # 两窗同号
        for r in rb["by_region"].values():
            assert r["delta"] == pytest.approx(0.4, abs=1e-9)

    def test_region_missing_one_group_skipped(self):
        pooled = {
            "drogued": {0.0: [_vr("wina:d0", 0.1), _vr("winb:d0", 0.3)]},
            "undrogued": {0.0: [_vr("wina:u0", 0.5)]},   # winb 无脱落段
        }
        rb = robustness_analysis(pooled)
        assert "wina" in rb["by_region"]
        assert "winb" not in rb["by_region"]
        assert rb["n_regions_total"] == 1

    def test_empty_groups_nan_safe(self):
        rb = robustness_analysis({"drogued": {0.0: []},
                                  "undrogued": {0.0: []}})
        assert np.isnan(rb["outlier"]["median_drogued"])
        assert rb["outlier"]["p"] is None                # 样本不足不虚构
        assert rb["n_regions_total"] == 0
        assert rb["by_region"] == {}

    def test_nonfinite_skills_filtered(self):
        """非有限技巧被 _skills 过滤 (不计入剔除数); 有限离群段才计入."""
        pooled = _pooled([0.1, float("nan"), 0.3], [0.4, 9.9, 0.6])
        rb = robustness_analysis(pooled)
        assert rb["outlier"]["n_excluded_undrogued"] == 1   # 9.9 为有限离群
        assert rb["outlier"]["median_drogued"] == pytest.approx(0.2)  # NaN 不影响
        assert rb["outlier"]["median_undrogued"] == pytest.approx(0.5)

    def test_inf_skill_never_crashes(self):
        rb = robustness_analysis(_pooled([0.1, 0.3], [0.4, float("inf"), 0.6]))
        assert np.isfinite(rb["outlier"]["median_undrogued"])


class TestCampaignIntegration:
    W1 = DrogueWindow(key="k1", name="K1",
                      bbox=(140.0, 165.0, 30.0, 42.0),
                      start="2024-06-01", days=14)

    @staticmethod
    def _fake_runner(w, **kw):
        result = {
            "drogued": {0.0: [_vr(f"{w.key}:d{i}", s)
                              for i, s in enumerate([0.1, 0.2, 0.3])]},
            "undrogued": {0.0: [_vr(f"{w.key}:u{i}", s)
                                for i, s in enumerate([0.5, 0.7, 0.9])]},
            "honest_boundary": "synthetic",
        }
        return WindowResult(window=w, n_tracks=3, wind_source="era5",
                            result=result, error=None)

    def test_campaign_carries_robustness(self):
        campaign = run_drogue_campaign(windows=[self.W1],
                                       run_window_fn=self._fake_runner,
                                       verbose=False)
        rb = campaign["robustness"]
        assert rb["n_regions_total"] == 1
        assert rb["n_regions_consistent"] == 1
        assert rb["pool_delta"] == pytest.approx(0.5, abs=1e-9)  # 中位差 0.7−0.2

    def test_report_renders_robustness_section(self):
        campaign = run_drogue_campaign(windows=[self.W1],
                                       run_window_fn=self._fake_runner,
                                       verbose=False)
        md = render_drogue_campaign_report(campaign)
        assert "稳健性" in md and "区域一致性" in md
        assert "k1" in md
        assert "剔除" in md