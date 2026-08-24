"""Wave AR 测试 — 拖伞战役可检测效应量 (最小可检测 Δskill, MDE).

AM 把拖伞天然风滑实验扩到 n=24/54, 预注册判据判为 citable_null_result
("有统计力的负结果")。但"有统计力"只是 n≥20 的**样本量口径**。AR 把它
落成**效应量口径**: `min_detectable_shift` 用 bootstrap-MW-U 估计给定
样本量与经验分布下, 80% 统计力可检测的最小 Δskill (MDE)。负结果因此可
表述为"排除 |Δ|≥MDE 的效应", 而非笼统的"无效应"。

本测试全部离线 (合成技巧值, 不触网络):
    1. min_detectable_shift 纯函数性质 (确定性 / 键齐全 / 小样本 NaN /
       样本量越小 MDE 越大 / 观测 Δ 正确 / power_curve 填充);
    2. pool_campaign_results 在 windage=0 主判别档挂上 mde;
    3. assess_citability 的负结果 reason 含 MDE 表述, 返回 mde/observed_delta;
    4. 报告渲染含"可检测效应量"行。

诚实边界: MDE 是事后 (基于观测分布) 估计, 用于解读而非改变预注册判据;
bootstrap-MW-U 检测的是分布位移, 形态差异 (非平移) 下 MDE 偏保守。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from flotsam_pipeline.drogue_campaign import (  # noqa: E402
    DrogueWindow,
    WindowResult,
    assess_citability,
    min_detectable_shift,
    pool_campaign_results,
    render_drogue_campaign_report,
)
from flotsam_pipeline.external_validation import ValidationResult  # noqa: E402


# ============================================================
# 合成 fixture (与 test_wave_am 同构)
# ============================================================
def _vr(did, skill, w=0.0):
    return ValidationResult(
        drifter_id=did, forecast_h=24.0, separation_km=10.0,
        baseline_km=20.0, skill=skill,
        predicted=(122.0, 31.0), observed=(122.1, 31.0),
    )


def _window(key="w1"):
    return DrogueWindow(key=key, name=key,
                        bbox=(140.0, 165.0, 30.0, 42.0),
                        start="2024-06-01", days=14)


def _fake_window_result(key, drogued_skills, undrogued_skills,
                        levels=(0.0, 0.01)):
    wr = WindowResult(window=_window(key), n_tracks=5, wind_source="era5")
    res = {"drogued": {}, "undrogued": {}}
    for w in levels:
        res["drogued"][w] = [_vr(f"{key}:d{i}", s, w)
                             for i, s in enumerate(drogued_skills)]
        res["undrogued"][w] = [_vr(f"{key}:u{i}", s, w)
                               for i, s in enumerate(undrogued_skills)]
    res["summary"] = {}
    res["comparison"] = {}
    res["honest_boundary"] = "test"
    wr.result = res
    return wr


def _skills(n, mean, seed):
    return np.random.default_rng(seed).normal(mean, 1.0, n).tolist()


# ============================================================
# 1. min_detectable_shift 纯函数
# ============================================================
class TestMinDetectableShift:
    def test_returns_expected_keys(self):
        r = min_detectable_shift(_skills(10, 0.2, 1), _skills(10, 0.2, 2),
                                 n_boot=60, n_grid=11)
        for k in ("mde", "observed_delta", "delta_max", "power_curve",
                  "n_a", "n_b", "alpha", "power", "n_boot"):
            assert k in r

    def test_deterministic(self):
        a, b = _skills(12, 0.2, 1), _skills(15, 0.3, 2)
        r1 = min_detectable_shift(a, b, n_boot=60, n_grid=11)
        r2 = min_detectable_shift(a, b, n_boot=60, n_grid=11)
        assert r1["mde"] == r2["mde"]
        assert r1["power_curve"] == r2["power_curve"]

    def test_tiny_sample_returns_nan(self):
        r = min_detectable_shift([0.1, 0.2], [0.3, 0.4])
        assert np.isnan(r["mde"])
        assert r["n_a"] == 2 and r["n_b"] == 2

    def test_filters_nonfinite(self):
        a = [0.1, 0.2, 0.3, float("nan"), float("inf")]
        b = [0.4, 0.5, 0.6, 0.7]
        r = min_detectable_shift(a, b, n_boot=50, n_grid=9)
        assert r["n_a"] == 3 and r["n_b"] == 4

    def test_mde_finite_for_reasonable_sample(self):
        r = min_detectable_shift(_skills(20, 0.2, 1), _skills(20, 0.2, 2),
                                 n_boot=120, n_grid=21)
        assert np.isfinite(r["mde"])
        assert r["mde"] > 0.0

    def test_smaller_sample_larger_mde(self):
        # 同一分布, 样本量越小 → 可检测效应量越大
        big_a, big_b = _skills(60, 0.2, 1), _skills(60, 0.2, 2)
        small_a = big_a[:8]
        small_b = big_b[:8]
        r_big = min_detectable_shift(big_a, big_b, n_boot=120, n_grid=21)
        r_small = min_detectable_shift(small_a, small_b, n_boot=120, n_grid=21)
        assert r_small["mde"] > r_big["mde"]

    def test_observed_delta_is_median_diff(self):
        a = [0.0, 0.1, 0.2, 0.3]
        b = [0.5, 0.6, 0.7, 0.8, 0.9]
        r = min_detectable_shift(a, b, n_boot=50, n_grid=9)
        assert r["observed_delta"] == pytest.approx(
            float(np.median(b) - np.median(a)))

    def test_power_curve_starts_at_zero_delta(self):
        r = min_detectable_shift(_skills(12, 0.2, 1), _skills(12, 0.2, 2),
                                 n_boot=60, n_grid=11)
        assert 0.0 in r["power_curve"]
        # δ=0 (无位移) 时经验统计力应接近 α (假阳性率), 远低于 0.8
        assert r["power_curve"][0.0] < 0.5


# ============================================================
# 2. pool_campaign_results 接入
# ============================================================
class TestPoolWiring:
    def test_mde_attached_at_base_windage(self):
        w1 = _fake_window_result("w1", _skills(6, 0.2, 1), _skills(6, 0.3, 2))
        pooled = pool_campaign_results([w1])
        assert "mde" in pooled["comparison"][0.0]
        mde = pooled["comparison"][0.0]["mde"]
        assert mde["n_a"] == 6 and mde["n_b"] == 6

    def test_mde_only_at_base_level(self):
        w1 = _fake_window_result("w1", _skills(6, 0.2, 1), _skills(6, 0.3, 2),
                                 levels=(0.0, 0.01))
        pooled = pool_campaign_results([w1])
        assert "mde" in pooled["comparison"][0.0]
        assert "mde" not in pooled["comparison"][0.01]


# ============================================================
# 3. assess_citability + 报告 (citable 样本, 一次 MDE 计算复用)
# ============================================================
class TestCitabilityAndReport:
    def _citable_campaign(self):
        # n=24 drogued / 54 undrogued → 满足预注册判据 (各 ≥ 20);
        # 两组同均值 → 保证 MW-U 不显著 (null), verdict=citable_null_result
        d = _skills(24, 0.20, 11)
        u = _skills(54, 0.20, 22)
        w1 = _fake_window_result("w1", d, u, levels=(0.0,))
        pooled = pool_campaign_results([w1])
        cit = assess_citability(pooled)
        return pooled, cit

    def test_null_result_reason_mentions_mde(self):
        pooled, cit = self._citable_campaign()
        assert cit["verdict"] == "citable_null_result"
        assert np.isfinite(cit["mde"])
        assert np.isfinite(cit["observed_delta"])
        assert "最小可检测" in cit["reason"]
        assert "不能断言无效应" in cit["reason"]

    def test_report_renders_mde_line(self):
        pooled, cit = self._citable_campaign()
        campaign = {
            **pooled,
            "citability": cit,
            "honest_boundary": "test boundary",
            "windows": [],
        }
        md = render_drogue_campaign_report(campaign)
        assert "可检测效应量 (AR)" in md
        assert "最小可检测 Δskill" in md

    def test_hypothesis_generating_no_mde_claim(self):
        # n < 20 → 不可引用; MDE 字段仍在但 verdict 不变
        w1 = _fake_window_result("w1", _skills(5, 0.2, 1), _skills(5, 0.3, 2),
                                 levels=(0.0,))
        pooled = pool_campaign_results([w1])
        cit = assess_citability(pooled)
        assert cit["verdict"] == "hypothesis_generating"
        assert cit["citable"] is False
