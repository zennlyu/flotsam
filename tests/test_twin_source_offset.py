"""Wave BB 测试 — 真值≠先验: 源定位误差下闭环增量价值的公正检验.

BA 孪生实验的真值从名义先验采样, "先验 top-k 不巡航"基线天然拥有真值
起点的上帝视角, 对闭环不公平 (BA 报告已按预注册口径如实记录). BB 增加
扰动源真值模式: 真值从"源清单整体位移 Δ"的先验采样 (模拟源定位误差),
先验基线不再享有特权. 本文件验证:

1. perturb_sources: 位移构造 + bbox 越界显式失败
2. 扰动先验的支撑确实位移 + 错位诊断能分辨真值来源
3. 孪生实验 offset 口径 E2E 结构完整 (离线合成场, 小规模)
4. 报告判读分支由预注册规则驱动 (胜出/负结果两分支均可达)
"""

import pytest

pytestmark = pytest.mark.slow

import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.models import ReleaseSource  # noqa: E402
from flotsam_pipeline.recovery_validation import (  # noqa: E402
    perturb_sources,
    prior_truth_overlap,
)
from flotsam_pipeline.recovery_validation_report import (  # noqa: E402
    _interpret_offset,
    render_report,
)


def _make_field(lon, lat, n_time=3):
    """合成均匀流场 (无陆地): u=0.2, v=0.1."""
    times = np.arange(n_time, dtype=np.float64) * 3600 + 1.7e9
    shape = (n_time, len(lat), len(lon))
    ds = xr.Dataset(
        {
            "U": (["time", "lat", "lon"], np.full(shape, 0.2)),
            "V": (["time", "lat", "lon"], np.full(shape, 0.1)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    from flotsam_pipeline.numpy_advector import CurrentField2D

    return CurrentField2D(ds)


# ============================================================
# ① 扰动源构造
# ============================================================
class TestPerturbSources:
    def test_shift_preserves_strength_and_labels(self):
        srcs = [
            ReleaseSource(
                lon=121.9, lat=32.0, strength=1.0, n_particles=1200, label="苏北口"
            ),
            ReleaseSource(
                lon=122.3, lat=31.2, strength=0.6, n_particles=800, label="长江口"
            ),
        ]
        out = perturb_sources(srcs, 0.3, -0.2)
        assert len(out) == 2
        assert abs(out[0].lon - 122.2) < 1e-9
        assert abs(out[0].lat - 31.8) < 1e-9
        assert out[0].label == "苏北口*"
        assert out[0].strength == 1.0
        assert out[0].n_particles == 1200
        assert out[1].strength == 0.6
        assert out[1].n_particles == 800

    def test_bbox_guard_raises_on_out_of_range(self):
        srcs = [ReleaseSource(lon=124.9, lat=32.0, label="近边界")]
        bbox = (121.0, 125.0, 29.5, 33.0)
        with pytest.raises(ValueError, match="移出区域 bbox"):
            perturb_sources(srcs, 0.3, -0.2, bbox=bbox)

    def test_no_bbox_allows_any_shift(self):
        srcs = [ReleaseSource(lon=124.9, lat=32.0, label="近边界")]
        out = perturb_sources(srcs, 5.0, 0.0)  # 无 bbox → 不校验
        assert abs(out[0].lon - 129.9) < 1e-9


# ============================================================
# ② 扰动先验支撑位移 + 错位诊断可分辨
# ============================================================
class TestOffsetPriorSupport:
    @pytest.fixture(scope="class")
    def twin_priors(self):
        """均匀流场上的名义先验 + 扰动先验 (确定性, 类级共享)."""
        from flotsam_pipeline.probability_field import build_probability_field

        lon = np.round(np.arange(121.0, 123.0 + 0.05, 0.1), 6)
        lat = np.round(np.arange(30.0, 32.0 + 0.05, 0.1), 6)
        field = _make_field(lon, lat)
        src = [ReleaseSource(lon=121.9, lat=31.0, n_particles=400, label="测试源")]
        kw = dict(
            duration_h=6.0,
            grid_res_deg=0.1,
            bbox=(121.0, 123.0, 30.0, 32.0),
            seed=42,
        )
        pf_nom = build_probability_field(field, src, **kw)
        pf_pert = build_probability_field(field, perturb_sources(src, 0.3, -0.2), **kw)
        return pf_nom, pf_pert

    @staticmethod
    def _centroid(pf):
        lon_c = float((pf.prob.sum(axis=0) * pf.lon).sum() / pf.prob.sum())
        lat_c = float((pf.prob.sum(axis=1) * pf.lat).sum() / pf.prob.sum())
        return lon_c, lat_c

    def test_perturbed_prior_centroid_shifted(self, twin_priors):
        """扰动先验的质量质心相对名义先验位移 ≈ 源位移."""
        pf_nom, pf_pert = twin_priors
        c_nom = self._centroid(pf_nom)
        c_pert = self._centroid(pf_pert)
        assert abs((c_pert[0] - c_nom[0]) - 0.3) < 0.05
        assert abs((c_pert[1] - c_nom[1]) - (-0.2)) < 0.05

    def test_overlap_diagnostic_detects_mismatch(self, twin_priors):
        """从扰动先验采样的真值: 名义先验的质量盒覆盖显著低于同源先验."""
        from flotsam_pipeline.drone_simulator import GroundTruthField

        pf_nom, pf_pert = twin_priors
        gt = GroundTruthField.from_probability_field(pf_pert, n_particles=3000, seed=7)
        ov_nom = prior_truth_overlap(pf_nom, gt.lons, gt.lats)
        ov_pert = prior_truth_overlap(pf_pert, gt.lons, gt.lats)
        # 同源先验覆盖应接近质量盒名义值 0.7; 错位先验显著更低
        assert ov_pert["mass_box_70"] > 0.55
        assert ov_nom["mass_box_70"] < ov_pert["mass_box_70"] - 0.1
        for v in (*ov_nom.values(), *ov_pert.values()):
            assert 0.0 <= v <= 1.0


# ============================================================
# ③ 孪生实验 offset 口径 E2E (离线合成场, 小规模)
# ============================================================
class TestTwinOffsetE2E:
    def test_twin_offset_runs_and_meta_complete(self, tmp_path, monkeypatch, capsys):
        """结构完整 + meta 自证 truth_mode/错位诊断 (性能结论归全量实验)."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        result = run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            rounds=2,
            horizon_h=12.0,
            radii_km=(5.0, 10.0),
            n_truth=1500,
            n_random=30,
            truth_source_offset_deg=(0.3, -0.2),
            verbose=False,
        )
        capsys.readouterr()

        meta = result["meta"]
        assert meta["truth_mode"] == "offset_source"
        assert meta["truth_source_offset_deg"] == [0.3, -0.2]
        assert meta["truth_source_offset_km"] == pytest.approx(36.2, abs=1.0)
        ov = meta["prior_truth_overlap"]
        assert 0.0 <= ov["mass_box_70"] <= 1.0
        assert 0.0 <= ov["mass_box_90"] <= 1.0
        assert ov["mass_box_90"] >= ov["mass_box_70"]

        assert result["n_zones"] >= 0
        for key in ("R=5.0km", "R=10.0km"):
            h = result["hit_rates"][key]
            for m in ("plan", "centroid", "prior_top", "random_mean", "random_p95"):
                assert 0.0 <= h[m] <= 1.0, f"{key} {m}={h[m]}"

    def test_twin_prior_mode_meta_unchanged(self, tmp_path, monkeypatch, capsys):
        """BA 口径 (offset=None) meta 兼容: truth_mode=prior_sample, 无位移."""
        from flotsam_pipeline.recovery_validation import run_twin_experiment
        from flotsam_pipeline.sample_data import generate_sample_data

        sample_nc = tmp_path / "sample.nc"
        generate_sample_data(sample_nc, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))

        result = run_twin_experiment(
            region_key="yangtze",
            duration_h=24.0,
            rounds=1,
            horizon_h=6.0,
            radii_km=(10.0,),
            n_truth=800,
            n_random=10,
            verbose=False,
        )
        capsys.readouterr()
        assert result["meta"]["truth_mode"] == "prior_sample"
        assert result["meta"]["truth_source_offset_deg"] is None
        assert result["meta"]["truth_source_offset_km"] is None
        # 真值采自先验本身 → 90% 质量盒覆盖应显著高 (上帝视角的量化)
        assert result["meta"]["prior_truth_overlap"]["mass_box_90"] > 0.5


# ============================================================
# ④ 报告判读: 预注册规则驱动, 两分支均可达
# ============================================================
def _fake_twin_offset(plan, prior_top, overlap70=0.3, n_obs=12):
    def mk(p, c, pt):
        return {
            "plan": p,
            "centroid": c,
            "prior_top": pt,
            "random_mean": 0.01,
            "random_p95": 0.04,
        }

    return {
        "region": "yangtze",
        "duration_h": 24.0,
        "horizon_h": 12.0,
        "n_rounds": 3,
        "converged": True,
        "n_observations": n_obs,
        "n_zones": 2,
        "beached_mass_fraction": 0.1,
        "n_land_cells_excluded": 1,
        "zones": [],
        "hit_rates": {
            "R=5.0km": mk(plan[0], 0.10, prior_top[0]),
            "R=10.0km": mk(plan[1], 0.20, prior_top[1]),
        },
        "meta": {
            "n_truth": 8000,
            "seed": 7,
            "n_random": 200,
            "assimilator": "bayes",
            "targeter": "eig",
            "truth_mode": "offset_source",
            "truth_source_offset_deg": [0.3, -0.2],
            "truth_source_offset_km": 36.2,
            "prior_truth_overlap": {
                "mass_box_70": overlap70,
                "mass_box_90": min(overlap70 + 0.25, 1.0),
            },
            "truth_transport": "test",
        },
    }


class TestReportBB:
    def test_interpretation_win_branch(self):
        """全半径 plan > prior_top 且 > 随机 P95 → '闭环胜出' 分支."""
        twin = _fake_twin_offset(plan=(0.50, 0.70), prior_top=(0.30, 0.40))
        text = "\n".join(_interpret_offset(twin))
        assert "闭环胜出" in text
        assert "不能声称巡航闭环" not in text
        assert "盲区失效" not in text

    def test_interpretation_beats_null_not_prior_branch(self):
        """plan 高于随机 P95 但不敌先验基线 → 负结果分支 (不回避)."""
        twin = _fake_twin_offset(plan=(0.20, 0.30), prior_top=(0.40, 0.50))
        text = "\n".join(_interpret_offset(twin))
        assert "胜过零分布但不敌纯预测" in text
        assert "不能声称巡航闭环" in text
        assert "闭环胜出" not in text

    def test_interpretation_blind_regime_branch(self):
        """全半径 plan ≤ 随机 P95 → '盲区失效': 噪声级比较不算胜出.

        预注册规则 v2 的核心修订: 0.5% vs 0.0% 的'胜出'是假阳性 —
        闭环与基线同处噪声水平时必须判失效, 而非部分胜出.
        BC 措辞修订: 区分 0 检出 (完全失明) 与有检出但不足以拦截.
        """
        # 0 检出: 完全失明
        twin0 = _fake_twin_offset(plan=(0.001, 0.003), prior_top=(0.0, 0.0), n_obs=0)
        text0 = "\n".join(_interpret_offset(twin0))
        assert "盲区失效" in text0
        assert "部分胜出" not in text0
        assert "闭环胜出" not in text0
        assert "**完全失明**" in text0
        # 有检出但仍全半径不高于随机 P95: 已脱离失明, 拦截不足
        twin1 = _fake_twin_offset(plan=(0.001, 0.003), prior_top=(0.0, 0.0), n_obs=3)
        text1 = "\n".join(_interpret_offset(twin1))
        assert "盲区失效" in text1
        assert "已脱离完全失明" in text1
        assert "部分胜出" not in text1
        assert "闭环胜出" not in text1

    def test_interpretation_partial_branch(self):
        """部分半径 (胜出且高于随机 P95) → '部分胜出' 分支."""
        twin = _fake_twin_offset(plan=(0.50, 0.03), prior_top=(0.30, 0.50))
        text = "\n".join(_interpret_offset(twin))
        assert "部分胜出" in text
        assert "R=5.0km" in text

    def test_fairness_note_depends_on_overlap(self):
        """先验-真值重叠 ≥0.5 → 保守性注记; <0.5 → 公正性确认."""
        hi = _fake_twin_offset((0.5, 0.7), (0.3, 0.4), overlap70=0.6)
        lo = _fake_twin_offset((0.5, 0.7), (0.3, 0.4), overlap70=0.3)
        assert "偏保守" in "\n".join(_interpret_offset(hi))
        assert "比较是公正的" in "\n".join(_interpret_offset(lo))

    def test_render_report_includes_bb_section(self):
        twin_off = _fake_twin_offset((0.5, 0.7), (0.3, 0.4))
        twin_off["zones"] = [
            {
                "zone_id": 0,
                "lon": 122.35,
                "lat": 31.05,
                "intercept_lon": 122.38,
                "intercept_lat": 30.96,
                "drift_km": 10.4,
                "mass_fraction": 0.5,
            }
        ]
        report = render_report(None, None, twin_offsets=[twin_off])
        assert "真值≠先验" in report
        assert "BB" in report
        assert "36 km" in report  # 位移距离自证
        assert "30.0%" in report  # overlap70 数字入报告
        assert "(122.35, 31.05)" in report  # 区表自证
        assert "50.0%" in report  # 质量份额自证

    def test_render_report_multiple_offset_scenarios(self):
        """多个错位情景各占一节 (剂量-响应), 节号递增."""
        a = _fake_twin_offset((0.5, 0.7), (0.3, 0.4))
        b = _fake_twin_offset((0.001, 0.003), (0.0, 0.0))
        report = render_report(None, None, twin_offsets=[a, b])
        assert "结果一" in report and "结果二" in report
        assert report.count("真值≠先验") == 2

    def test_render_report_backward_compatible(self):
        """BA 两参调用仍可用; 无 BB 数据则不出现 BB 节."""
        report = render_report(None, None)
        assert report.startswith("# 回收拦截有效性验证报告")
        assert "真值≠先验" not in report
