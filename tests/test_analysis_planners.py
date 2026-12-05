"""分析子系统: 集合/贝叶斯/信息增益/航线/溯源/多源观测适配.

从 test_pipeline.py 按领域拆出 (E-31): 一个文件 = 一个领域,
便于并行修改.
"""

"""Flotsam agentic pipeline 测试.

覆盖五层模块的核心行为 + 端到端冒烟测试 (合成流场, 不依赖 ECCO 数据文件).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent

from flotsam_pipeline.numpy_advector import CurrentField2D, advect_2d  # noqa: E402

from flotsam_pipeline.assimilation import assimilate  # noqa: E402
from flotsam_pipeline.bayes_assimilation import (  # noqa: E402
    _prior_presence_prob,
    assimilate_bayesian,
    surveyed_mask,
)
from flotsam_pipeline.eig_planner import (  # noqa: E402
    binary_entropy,
    cell_eig,
    select_eig_targets,
)
from flotsam_pipeline.adaptive_loop import (  # noqa: E402
    high_value_cells,
    mass_covered,
    run_adaptive_loop,
)
from flotsam_pipeline.drone_simulator import (  # noqa: E402
    DroneSimulator,
    GroundTruthField,
)
from flotsam_pipeline.mission_planner import (  # noqa: E402
    cluster_targets,
    plan_mission,
    plan_sortie,
    select_target_cells,
)
from flotsam_pipeline.models import (  # noqa: E402
    DroneSpec,
    Observation,
    ProbabilityField,
    ReleaseSource,
)
from flotsam_pipeline.probability_field import build_probability_field  # noqa: E402
from flotsam_pipeline.report import generate_report  # noqa: E402
from flotsam_pipeline.plan_io import (  # noqa: E402
    SCHEMA,
    plan_from_dict,
    plan_from_json,
    plan_to_dict,
    plan_to_json,
)
from flotsam_pipeline.wind import get_wind_uv_fn  # noqa: E402


from tests.pipeline_helpers import (
    START,
    START_S,  # noqa: E402
    make_current_field,
    make_prob_field,
)


class TestEnsemble:
    """ensemble.py — 扰动物理集合预报与概率评分"""

    def _field_and_sources(self):
        field = make_current_field()
        sources = [ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="ens")]
        kw = dict(
            duration_h=24.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            eddy_diffusivity=10.0,
            seed=42,
        )
        return field, sources, kw

    def test_config_validation(self):
        from flotsam_pipeline.ensemble import EnsembleConfig

        with pytest.raises(ValueError):
            EnsembleConfig(n_members=0)
        with pytest.raises(ValueError):
            EnsembleConfig(windage_rel_spread=1.5)
        with pytest.raises(ValueError):
            EnsembleConfig(diffusivity_rel_spread=-0.1)

    def test_member_count_and_shapes(self):
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field, sources, kw = self._field_and_sources()
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=4), **kw)
        assert ens.n_members == 4
        assert len(ens.members) == 4
        for m in ens.members:
            assert m.shape == ens.mean.shape == ens.spread.shape
            np.testing.assert_allclose(m.sum(), 1.0, rtol=1e-6)
        np.testing.assert_allclose(ens.mean.sum(), 1.0, rtol=1e-6)

    def test_degenerate_single_member_matches_deterministic(self):
        """退化性质: 1 成员 + 零扰动 → 与确定性 build_probability_field 一致."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field, sources, kw = self._field_and_sources()
        cfg = EnsembleConfig(
            n_members=1, windage_rel_spread=0.0, diffusivity_rel_spread=0.0
        )
        ens = build_ensemble(field, sources, cfg, **kw)
        det = build_probability_field(field, sources, **kw)
        np.testing.assert_allclose(ens.members[0], det.prob, rtol=1e-12)
        # 单成员离散度为零
        np.testing.assert_allclose(ens.spread, 0.0, atol=1e-15)

    def test_perturbation_creates_spread(self):
        """扰动配置下成员间出现非零离散度."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field, sources, kw = self._field_and_sources()
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=4), **kw)
        assert float(ens.spread.sum()) > 0.0

    def test_deterministic_given_same_config(self):
        """同 config 两次构建 → 逐成员 bit-identical."""
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field, sources, kw = self._field_and_sources()
        a = build_ensemble(field, sources, EnsembleConfig(n_members=3), **kw)
        b = build_ensemble(field, sources, EnsembleConfig(n_members=3), **kw)
        for ma, mb in zip(a.members, b.members):
            np.testing.assert_array_equal(ma, mb)

    def test_crps_point_mass_properties(self):
        """CRPS 解析性质: 点质量在观测处=0; 点质量距观测 d → CRPS=d."""
        from flotsam_pipeline.ensemble import crps_grid

        lon = np.linspace(0, 2, 21)  # 0.1° 网格
        lat = np.linspace(0, 2, 21)
        prob = np.zeros((21, 21))
        prob[10, 10] = 1.0  # 点质量在 (1.0, 1.0)
        # 观测恰在点质量处 → 0
        assert crps_grid(prob, lon, lat, 1.0, 1.0) == pytest.approx(0.0, abs=1e-9)
        # 观测在东侧 1° (赤道 ~111.2 km) → CRPS ≈ 该距离
        d = crps_grid(prob, lon, lat, 2.0, 1.0)
        assert d == pytest.approx(111.2, rel=0.01)

    def test_crps_dispersed_forecast_positive(self):
        from flotsam_pipeline.ensemble import crps_grid

        lon = np.linspace(0, 2, 21)
        lat = np.linspace(0, 2, 21)
        prob = np.ones((21, 21))
        assert crps_grid(prob, lon, lat, 1.0, 1.0) > 0.0

    def test_crps_zero_field_raises(self):
        from flotsam_pipeline.ensemble import crps_grid

        lon = np.linspace(0, 2, 5)
        lat = np.linspace(0, 2, 5)
        with pytest.raises(ValueError):
            crps_grid(np.zeros((5, 5)), lon, lat, 1.0, 1.0)

    def test_credible_region_hit_at_peak(self):
        """观测在概率峰 → 任何 level 的最小可信区都命中."""
        from flotsam_pipeline.ensemble import credible_region_hit

        lon = np.linspace(0, 2, 21)
        lat = np.linspace(0, 2, 21)
        prob = np.zeros((21, 21))
        prob[10, 10] = 0.9
        prob[11, 10] = 0.1
        for lv in (0.5, 0.9, 0.99):
            assert credible_region_hit(prob, 1.0, 1.0, lon, lat, lv)

    def test_credible_region_miss_far_outside(self):
        """观测远离所有概率质量 → 低 level 可信区不命中."""
        from flotsam_pipeline.ensemble import credible_region_hit

        lon = np.linspace(0, 2, 21)
        lat = np.linspace(0, 2, 21)
        prob = np.zeros((21, 21))
        prob[10, 10] = 1.0
        assert not credible_region_hit(prob, 1.9, 1.9, lon, lat, 0.5)

    def test_credible_region_invalid_level(self):
        from flotsam_pipeline.ensemble import credible_region_hit

        lon = np.linspace(0, 2, 5)
        lat = np.linspace(0, 2, 5)
        prob = np.ones((5, 5))
        with pytest.raises(ValueError):
            credible_region_hit(prob, 1.0, 1.0, lon, lat, 1.5)

    def test_twin_coverage_reasonable(self):
        """孪生实验: 95% 可信区经验覆盖率应显著高于 50% 水平.

        (参数扰动 + 1.5× 真值扩散下不要求精确校准, 只要求有序:
        高 level 覆盖率 ≥ 低 level 覆盖率, 且 95% 区覆盖大多数真值.)
        """
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            score_ensemble,
            twin_truth_endpoints,
        )

        field, sources, kw = self._field_and_sources()
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=6), **kw)
        truth_kw = {k: v for k, v in kw.items() if k != "seed"}
        truth = twin_truth_endpoints(field, sources, n_truth=40, seed=777, **truth_kw)
        assert len(truth) == 40
        score = score_ensemble(ens, truth, levels=(0.5, 0.95))
        cov50 = score["coverage"]["coverage_0.5"]
        cov95 = score["coverage"]["coverage_0.95"]
        assert cov95 >= cov50, "高可信区覆盖率不应低于低可信区"
        assert cov95 >= 0.8, f"95% 可信区应覆盖大多数孪生真值, 实际 {cov95:.0%}"
        assert score["crps_mean_km"] > 0.0
        assert score["n_obs"] == 40

    def test_score_ensemble_empty_raises(self):
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            score_ensemble,
        )

        field, sources, kw = self._field_and_sources()
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=2), **kw)
        with pytest.raises(ValueError):
            score_ensemble(ens, [])

    def test_demo_cli_runs(self):
        """python -m flotsam_pipeline.ensemble 冒烟 (孪生评分卡)."""
        import subprocess

        r = subprocess.run(
            ["python3", "-m", "flotsam_pipeline.ensemble"],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(Path(__file__).parent.parent),
        )
        assert r.returncode == 0, r.stderr
        assert "CRPS" in r.stdout
        assert "可信区覆盖率" in r.stdout

    # ---- N2: 集合默认接入 (A/B 评估 → 默认 N=4) ----
    def test_ab_crps_ensemble_no_skill_loss(self):
        """N2 决策依据固化为回归: 孪生实验 CRPS 集合均值场不显著差于确定性.

        A/B 设计: 同一合成流场, 集合 (N=4, windage/扩散扰动) vs 确定性
        单场, 对孪生真值点 (独立种子 + 1.5× 扩散) 评分. 断言集合 CRPS ≤
        确定性 CRPS × 1.05 (5% 容差覆盖抽样噪声) 且集合离散度 > 0 —
        即"默认开启小集合不损失技巧, 但显式量化不确定性".
        """
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            crps_grid,
            twin_truth_endpoints,
        )

        field = make_current_field(u_const=0.25, v_const=0.08)
        sources = [ReleaseSource(lon=122.0, lat=31.0, n_particles=600, label="ab")]
        kw = dict(
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            eddy_diffusivity=10.0,
            windage=0.02,
            seed=42,
        )
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=4), **kw)
        det = build_probability_field(field, sources, **kw)
        truth = twin_truth_endpoints(
            field,
            sources,
            n_truth=30,
            seed=777,
            **{k: v for k, v in kw.items() if k != "seed"},
        )
        crps_e = float(
            np.mean([crps_grid(ens.mean, ens.lon, ens.lat, o, a) for o, a in truth])
        )
        crps_d = float(
            np.mean([crps_grid(det.prob, det.lon, det.lat, o, a) for o, a in truth])
        )
        assert float(ens.spread.sum()) > 0.0, "集合应有非零离散度"
        assert (
            crps_e <= crps_d * 1.05
        ), f"集合 CRPS {crps_e:.2f}km 不应显著差于确定性 {crps_d:.2f}km"

    def test_default_run_archives_ensemble_nc(self, tmp_path, monkeypatch):
        """N2: 默认运行 (不传 --ensemble) 归档 ensemble.nc 并提升根 latest."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--rounds",
                "1",
                "--drones",
                "1",
            ],
        )
        rp.main()
        po = tmp_path / "pipeline_output"
        assert (po / "ensemble.nc").exists(), "默认运行应归档 ensemble.nc (N2)"
        runs = list((po / "runs").glob("yangtze_*"))
        assert (runs[0] / "ensemble.nc").exists()

    def test_ensemble_zero_disables(self, tmp_path, monkeypatch):
        """N2: --ensemble 0 显式关闭 → 无 ensemble.nc (成本敏感场景)."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--rounds",
                "1",
                "--drones",
                "1",
                "--ensemble",
                "0",
            ],
        )
        rp.main()
        po = tmp_path / "pipeline_output"
        assert not (po / "ensemble.nc").exists(), "--ensemble 0 应关闭集合"

    def test_json_summary_includes_ensemble_artifact(
        self, tmp_path, monkeypatch, capsys
    ):
        """N2: --json 摘要 artifacts 含 ensemble 键且文件真实存在."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--currents",
                "ecco",
                "--wind",
                "climate",
                "--rounds",
                "1",
                "--drones",
                "1",
                "--json",
            ],
        )
        rp.main()
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        assert "ensemble" in payload["artifacts"]
        assert (tmp_path / payload["artifacts"]["ensemble"]).exists()

    def test_dry_run_previews_ensemble(self, tmp_path, monkeypatch, capsys):
        """N2: dry-run 预览显示默认集合配置; --ensemble 0 显示关闭."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys, "argv", ["run_pipeline", "--region", "yangtze", "--dry-run"]
        )
        rp.main()
        out = capsys.readouterr().out
        assert "[集合] 4 成员" in out and "ensemble.nc" in out

        monkeypatch.setattr(
            rp.sys,
            "argv",
            ["run_pipeline", "--region", "yangtze", "--ensemble", "0", "--dry-run"],
        )
        rp.main()
        out = capsys.readouterr().out
        assert "[集合] 关闭" in out


class TestBacktrack:
    """backtrack.py — 反向积分 + 源归因"""

    def _uniform_field(self):
        return make_current_field()  # 0.3 m/s 东 + 0.1 m/s 北

    def test_roundtrip_uniform_flow(self):
        """均匀流场往返: 正向 advect_2d 48h → 反向 backtrack 48h,
        回收误差应在米级 (双线性采样 + 二阶中点法)."""
        from flotsam_pipeline.backtrack import _haversine_km, backtrack_2d

        field = self._uniform_field()
        t0 = float(field.time[0])
        src_lon, src_lat = 122.0, 31.0
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.array([src_lon])),
                "lat": ("p_id", np.array([src_lat])),
                "release_date": (
                    "p_id",
                    np.array(
                        [pd.Timestamp(t0, unit="s").to_datetime64()],
                        dtype="datetime64[s]",
                    ),
                ),
            },
            coords={"p_id": np.arange(1)},
        )
        fwd = advect_2d(field, p0, t0, dt=1800.0, num_timesteps=96, save_every=96)
        end_lon = float(fwd.lon.values[0, -1])
        end_lat = float(fwd.lat.values[0, -1])

        blon, blat = backtrack_2d(
            field,
            np.array([end_lon]),
            np.array([end_lat]),
            t0 + 48 * 3600,
            duration_h=48.0,
        )
        sep_km = float(_haversine_km(blon[0], blat[0], src_lon, src_lat))
        assert sep_km < 0.5, f"往返误差 {sep_km:.3f} km 应 < 0.5 km"

    def test_roundtrip_shear_flow_second_order(self):
        """线性剪切流场往返: 中点法二阶精度, 误差应远小于网格尺度."""
        from flotsam_pipeline.backtrack import _haversine_km, backtrack_2d

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = 0.05 * (LAT - 31.5)  # 南北向剪切
        V = np.full_like(U, 0.05)
        times = pd.date_range("2000-01-01", periods=5, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        t0 = float(field.time[0])
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.array([122.5])),
                "lat": ("p_id", np.array([31.5])),
                "release_date": (
                    "p_id",
                    np.array(
                        [pd.Timestamp(t0, unit="s").to_datetime64()],
                        dtype="datetime64[s]",
                    ),
                ),
            },
            coords={"p_id": np.arange(1)},
        )
        fwd = advect_2d(field, p0, t0, dt=1800.0, num_timesteps=48, save_every=48)
        end_lon = float(fwd.lon.values[0, -1])
        end_lat = float(fwd.lat.values[0, -1])
        blon, blat = backtrack_2d(
            field,
            np.array([end_lon]),
            np.array([end_lat]),
            t0 + 24 * 3600,
            duration_h=24.0,
        )
        sep_km = float(_haversine_km(blon[0], blat[0], 122.5, 31.5))
        assert sep_km < 1.0, f"剪切场往返误差 {sep_km:.3f} km 应 < 1 km"

    def test_zero_duration_returns_input(self):
        from flotsam_pipeline.backtrack import backtrack_2d

        field = self._uniform_field()
        t0 = float(field.time[0])
        lons = np.array([122.0, 123.0])
        lats = np.array([31.0, 32.0])
        blon, blat = backtrack_2d(field, lons, lats, t0 + 3600, duration_h=0.0)
        np.testing.assert_array_equal(blon, lons)
        np.testing.assert_array_equal(blat, lats)

    def test_nan_points_propagate(self):
        from flotsam_pipeline.backtrack import backtrack_2d

        field = self._uniform_field()
        t0 = float(field.time[0])
        lons = np.array([122.0, np.nan])
        lats = np.array([31.0, 32.0])
        blon, blat = backtrack_2d(field, lons, lats, t0 + 3600, duration_h=1.0)
        assert np.isnan(blon[1])
        assert not np.isnan(blon[0])

    def test_attribution_near_source(self):
        """回溯终点在源半径内 → 100% 归因."""
        from flotsam_pipeline.backtrack import attribute_sources

        sources = [
            ReleaseSource(lon=122.0, lat=31.0, label="长江口"),
            ReleaseSource(lon=114.0, lat=22.0, label="珠江口"),
        ]
        back_lon = np.array([122.1, 121.95, 122.05])
        back_lat = np.array([31.05, 30.95, 31.0])
        attr = attribute_sources(back_lon, back_lat, sources, radius_km=50.0)
        assert attr.fractions[0] == pytest.approx(1.0)
        assert attr.fractions[1] == pytest.approx(0.0)
        assert attr.unattributed == pytest.approx(0.0)
        assert attr.dominant_source == "长江口"

    def test_attribution_split_between_sources(self):
        """两组点分别靠近两个源 → 份额 50/50."""
        from flotsam_pipeline.backtrack import attribute_sources

        sources = [
            ReleaseSource(lon=122.0, lat=31.0, label="A"),
            ReleaseSource(lon=124.0, lat=33.0, label="B"),
        ]
        back_lon = np.array([122.0, 122.05, 124.0, 123.95])
        back_lat = np.array([31.0, 31.02, 33.0, 32.98])
        attr = attribute_sources(back_lon, back_lat, sources, radius_km=50.0)
        assert attr.fractions[0] == pytest.approx(0.5)
        assert attr.fractions[1] == pytest.approx(0.5)

    def test_attribution_unattributed_when_far(self):
        """回溯终点远离所有源 → 未归因 (不强行分配)."""
        from flotsam_pipeline.backtrack import attribute_sources

        sources = [ReleaseSource(lon=122.0, lat=31.0, label="A")]
        back_lon = np.array([130.0])  # ~800 km 外
        back_lat = np.array([35.0])
        attr = attribute_sources(back_lon, back_lat, sources, radius_km=50.0)
        assert attr.fractions[0] == pytest.approx(0.0)
        assert attr.unattributed == pytest.approx(1.0)
        assert attr.dominant_source is None

    def test_attribution_nearest_wins(self):
        """点在两源之间 → 归给更近的源."""
        from flotsam_pipeline.backtrack import attribute_sources

        sources = [
            ReleaseSource(lon=122.0, lat=31.0, label="近"),
            ReleaseSource(lon=123.0, lat=31.0, label="远"),
        ]
        back_lon = np.array([122.2])  # 距"近"~19km, 距"远"~75km
        back_lat = np.array([31.0])
        attr = attribute_sources(back_lon, back_lat, sources, radius_km=100.0)
        assert attr.dominant_source == "近"
        assert attr.fractions[0] == pytest.approx(1.0)

    def test_attribution_empty_points(self):
        from flotsam_pipeline.backtrack import attribute_sources

        sources = [ReleaseSource(lon=122.0, lat=31.0, label="A")]
        attr = attribute_sources(np.array([]), np.array([]), sources)
        assert attr.n_points == 0

    def test_backtrack_and_attribute_e2e(self):
        """一站式: 均匀流场正向漂移终点 → 反向溯源 → 归因到源."""
        from flotsam_pipeline.backtrack import backtrack_and_attribute

        field = self._uniform_field()
        t0 = float(field.time[0])
        src = ReleaseSource(lon=122.0, lat=31.0, label="源")
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.array([src.lon])),
                "lat": ("p_id", np.array([src.lat])),
                "release_date": (
                    "p_id",
                    np.array(
                        [pd.Timestamp(t0, unit="s").to_datetime64()],
                        dtype="datetime64[s]",
                    ),
                ),
            },
            coords={"p_id": np.arange(1)},
        )
        fwd = advect_2d(field, p0, t0, dt=1800.0, num_timesteps=96, save_every=96)
        end_lon = float(fwd.lon.values[0, -1])
        end_lat = float(fwd.lat.values[0, -1])
        attr = backtrack_and_attribute(
            field,
            np.array([end_lon]),
            np.array([end_lat]),
            t0 + 48 * 3600,
            [src],
            duration_h=48.0,
            radius_km=50.0,
        )
        assert attr.fractions[0] == pytest.approx(1.0)
        assert attr.dominant_source == "源"

    def test_demo_cli_runs(self):
        """python -m flotsam_pipeline.backtrack 冒烟."""
        import subprocess

        r = subprocess.run(
            ["python3", "-m", "flotsam_pipeline.backtrack"],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(Path(__file__).parent.parent),
        )
        assert r.returncode == 0, r.stderr
        assert "往返自洽" in r.stdout
        assert "源归因" in r.stdout


class TestEIGPlanner:
    """W6: next-best-view — 二元熵 EIG 解析式 + 目标选择 + 注入."""

    def test_binary_entropy_properties(self):
        """H(0)=H(1)=0, H(0.5)=ln2, 对称性, 非负."""
        assert binary_entropy(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-9)
        assert binary_entropy(np.array([1.0]))[0] == pytest.approx(0.0, abs=1e-9)
        assert binary_entropy(np.array([0.5]))[0] == pytest.approx(np.log(2), rel=1e-9)
        # 对称: H(p) == H(1-p)
        ps = np.array([0.1, 0.3, 0.7])
        np.testing.assert_allclose(binary_entropy(ps), binary_entropy(1 - ps))
        assert np.all(binary_entropy(np.linspace(0, 1, 101)) >= 0)

    def test_eig_nonnegative_and_peaked(self):
        """EIG ≥ 0 恒成立; 峰值在 p≈0.5; 两端趋零 (解析性质)."""
        ps = np.linspace(0.001, 0.999, 999)
        eigs = cell_eig(ps)
        assert np.all(eigs >= -1e-12), "EIG 不应为负 (观测期望上减少不确定性)"
        # 峰值接近 0.5
        assert abs(ps[np.argmax(eigs)] - 0.5) < 0.05
        # 两端远小于峰值
        assert eigs[0] < 0.01 and eigs[-1] < 0.01
        assert eigs.max() > 0.25  # p_d=0.75, p_fa=0.05 下峰值 ~0.29

    def test_eig_param_validation(self):
        """0 < p_fa < p_d < 1 之外应抛 ValueError."""
        with pytest.raises(ValueError):
            cell_eig(np.array([0.5]), p_detect=0.05, p_false_alarm=0.5)
        with pytest.raises(ValueError):
            cell_eig(np.array([0.5]), p_detect=0.5, p_false_alarm=0.5)

    def test_eig_confirmed_cell_low(self):
        """已定论格 (p→1 或 p→0) EIG 趋零 — 不重访."""
        assert cell_eig(np.array([0.999]))[0] < 0.01
        assert cell_eig(np.array([0.001]))[0] < 0.01
        # 未确认格 (p=0.5) 显著更高
        assert cell_eig(np.array([0.5]))[0] > 20 * cell_eig(np.array([0.999]))[0]

    def test_select_targets_prefers_uncertain(self):
        """EIG 选未确认格而非已确认的高密度格 (启发式失败场景).

        A=(15,15): 高密度 0.9 + 已确认 (p=0.99) → 启发式得分高, EIG 低
        B=(5,25):  低密度 0.1 + 未确认 (p=0.4)  → 启发式得分低, EIG 高
        EIG 应选 B 为首目标 (信息增益最大), 启发式会错选 A.
        """
        from flotsam_pipeline.models import DistributionField

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        density = np.zeros((31, 31))
        density[15, 15] = 0.9
        density[5, 25] = 0.1
        p_post = np.full((31, 31), 1e-4)
        p_post[15, 15] = 0.99
        p_post[5, 25] = 0.4
        conf = np.zeros((31, 31))
        conf[15, 15] = 0.75
        conf[5, 25] = 0.1
        dist = DistributionField(
            lon=lon,
            lat=lat,
            density=density / density.sum(),
            confidence=conf,
            meta={"posterior_presence_prob": p_post},
        )
        eig_targets = select_eig_targets(dist, top_k=2)
        assert eig_targets[0][:2] == (5, 25), f"EIG 应首选未确认格 B: {eig_targets}"
        # 对照: 启发式在此场景错选已确认格 A
        heur_targets = high_value_cells(dist, top_k=2)
        assert heur_targets[0][:2] == (15, 15), "启发式应错选 A (测试前提)"

    def test_select_targets_format_and_order(self):
        """返回格式 [(lat_idx, lon_idx, score)] 降序, 与 high_value_cells 兼容."""
        from flotsam_pipeline.models import DistributionField

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        density = np.zeros((31, 31))
        density[10, 10] = 0.5
        density[20, 20] = 0.5
        dist = DistributionField(
            lon=lon,
            lat=lat,
            density=density / density.sum(),
            confidence=np.zeros((31, 31)),
            meta={},
        )
        targets = select_eig_targets(dist, top_k=5)
        assert len(targets) <= 5
        scores = [t[2] for t in targets]
        assert scores == sorted(scores, reverse=True), "应降序"
        for yi, xi, s in targets:
            assert 0 <= yi < 31 and 0 <= xi < 31
            assert s > 0

    def test_presence_prob_fallback_for_heuristic_dist(self):
        """启发式后验 (无 posterior_presence_prob) 用 density odds 映射近似."""
        from flotsam_pipeline.models import DistributionField

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        density = np.zeros((31, 31))
        density[15, 15] = 1.0
        dist = DistributionField(
            lon=lon,
            lat=lat,
            density=density,
            confidence=np.zeros((31, 31)),
            meta={},  # 无 posterior_presence_prob
        )
        targets = select_eig_targets(dist, top_k=3)
        assert targets, "启发式后验也应能选目标"
        assert targets[0][:2] == (15, 15)

    def test_adaptive_loop_with_eig_runs(self):
        """E2E: EIG 目标选择器 + 贝叶斯同化器注入 run_adaptive_loop."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=3, range_km=200.0, base_lon=121.8, base_lat=31.3)
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)

        def bayes_fn(prior, obs, all_plans, drone_spec):
            return assimilate_bayesian(
                prior, obs, plan=all_plans, swath_width_m=drone_spec.swath_width_m
            )

        result = run_adaptive_loop(
            pf,
            spec,
            executor=sim,
            t_start=START_S,
            max_rounds=3,
            mass_target=0.5,
            assimilate_fn=bayes_fn,
            target_fn=select_eig_targets,
        )
        assert result.n_rounds >= 1
        assert result.dist.meta["method"] == "bayesian_log_odds"
        assert sum(r.n_detected for r in result.rounds) > 0


class TestProbValidation:
    """W7: proper scoring rules — Brier / reliability / CRPS 统一评分."""

    def test_brier_perfect_and_climatology(self):
        """Brier: 完美=0; 气候态预报 = base×(1−base)."""
        from flotsam_pipeline.prob_validation import brier_score

        assert brier_score(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
        o = np.array([1, 1, 0, 0])
        assert brier_score(np.full(4, 0.5), o) == pytest.approx(0.25)
        # 形状不一致 / 空 / 越界 抛错
        with pytest.raises(ValueError):
            brier_score(np.array([0.5]), np.array([1, 0]))
        with pytest.raises(ValueError):
            brier_score(np.array([]), np.array([]))
        with pytest.raises(ValueError):
            brier_score(np.array([1.5]), np.array([1]))

    def test_brier_skill_score(self):
        """BSS: 完美=1, 气候态=0, 比气候态差<0."""
        from flotsam_pipeline.prob_validation import brier_skill_score

        o = np.array([1, 1, 0, 0])
        assert brier_skill_score(np.array([1.0, 1.0, 0.0, 0.0]), o) == pytest.approx(
            1.0
        )
        assert brier_skill_score(np.full(4, 0.5), o) == pytest.approx(0.0)
        # 反向预报 (总是报错) → 负 skill
        assert brier_skill_score(np.array([0.0, 0.0, 1.0, 1.0]), o) < 0

    def test_reliability_calibrated_vs_overconfident(self):
        """校准预报 dev≈0; 系统性过自信 dev 显著 (>0.3)."""
        from flotsam_pipeline.prob_validation import reliability_deviation

        rng = np.random.default_rng(0)
        # 完美校准: 观测按预报概率发生
        p_cal = rng.uniform(0, 1, 2000)
        o_cal = (rng.uniform(0, 1, 2000) < p_cal).astype(float)
        assert reliability_deviation(p_cal, o_cal) < 0.06
        # 过自信: 预报 0.9 但实际 50% 发生
        p_over = np.full(1000, 0.9)
        o_over = (rng.uniform(0, 1, 1000) < 0.5).astype(float)
        assert reliability_deviation(p_over, o_over) > 0.3

    def test_reliability_bins_structure(self):
        """reliability_bins: 分箱结构完整, 计数总和 = 样本数."""
        from flotsam_pipeline.prob_validation import reliability_bins

        rng = np.random.default_rng(1)
        p = rng.uniform(0, 1, 500)
        o = (rng.uniform(0, 1, 500) < p).astype(float)
        b = reliability_bins(p, o, n_bins=5)
        assert b["n_bins"] == 5
        assert len(b["bin_center"]) == 5
        assert b["count"].sum() == 500
        # 空箱 obs_freq 为 NaN
        b2 = reliability_bins(np.array([0.1, 0.2]), np.array([0, 1]), n_bins=10)
        assert np.isnan(b2["obs_freq"]).sum() == 8  # 8 个空箱

    def test_crps_sample_properties(self):
        """样本型 CRPS: 点质量在观测处=0; 偏移 d → d; 非负."""
        from flotsam_pipeline.prob_validation import crps_ensemble_sample

        assert crps_ensemble_sample(np.array([5.0, 5.0, 5.0]), 5.0) == pytest.approx(
            0.0
        )
        assert crps_ensemble_sample(np.array([5.0, 5.0]), 8.0) == pytest.approx(3.0)
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, 50)
        assert crps_ensemble_sample(x, 0.0) >= 0
        with pytest.raises(ValueError):
            crps_ensemble_sample(np.array([]), 0.0)

    def test_score_probabilistic_field_point_mass(self):
        """点质量恰在观测: CRPS=0, skill=1; 配真值时 Brier=0, BSS=1."""
        from flotsam_pipeline.prob_validation import score_probabilistic_field

        lon = np.linspace(0, 2, 21)
        lat = np.linspace(0, 2, 21)
        prob = np.zeros((21, 21))
        prob[10, 10] = 1.0
        r = score_probabilistic_field(prob, lon, lat, [(1.0, 1.0)])
        assert r["crps_mean_km"] == pytest.approx(0.0, abs=1e-6)
        assert r["crps_skill"] == pytest.approx(1.0, abs=1e-6)
        assert r["crps_climatology_km"] > 0

        truth = np.zeros((21, 21))
        truth[10, 10] = 1
        r2 = score_probabilistic_field(
            prob, lon, lat, [(1.0, 1.0)], truth_presence=truth
        )
        assert r2["brier"] == pytest.approx(0.0, abs=1e-9)
        assert r2["brier_skill"] == pytest.approx(1.0, abs=1e-9)
        assert r2["reliability_dev"] == pytest.approx(0.0, abs=1e-9)
        assert r2["n_cells"] == 441

    def test_score_probabilistic_field_beats_climatology(self):
        """有信息的预报 CRPS < 气候态 (skill > 0)."""
        from flotsam_pipeline.prob_validation import score_probabilistic_field

        lon = np.linspace(0, 2, 21)
        lat = np.linspace(0, 2, 21)
        # 预报集中在 (1.0, 1.0) 附近 (高斯), 观测就在 (1.0, 1.0)
        LON, LAT = np.meshgrid(lon, lat)
        prob = np.exp(-((LON - 1.0) ** 2 + (LAT - 1.0) ** 2) / 0.1)
        r = score_probabilistic_field(prob, lon, lat, [(1.0, 1.0)])
        assert r["crps_skill"] > 0.5, f"集中预报应显著优于气候态: {r['crps_skill']}"

    def test_score_probabilistic_field_validation(self):
        """空观测 / 全零场 / 形状不一致 抛错."""
        from flotsam_pipeline.prob_validation import score_probabilistic_field

        lon = np.linspace(0, 2, 5)
        lat = np.linspace(0, 2, 5)
        prob = np.ones((5, 5))
        with pytest.raises(ValueError):
            score_probabilistic_field(prob, lon, lat, [])
        with pytest.raises(ValueError):
            score_probabilistic_field(np.zeros((5, 5)), lon, lat, [(1.0, 1.0)])
        with pytest.raises(ValueError):
            score_probabilistic_field(
                prob,
                lon,
                lat,
                [(1.0, 1.0)],
                truth_presence=np.zeros((3, 3)),
            )

    def test_score_ensemble_deterministic_contrast(self):
        """score_ensemble 确定性对照 = member 0 单场 (修复: 原与集合相同)."""
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            score_ensemble,
            twin_truth_endpoints,
        )

        field, sources, kw = TestEnsemble()._field_and_sources()
        ens = build_ensemble(field, sources, EnsembleConfig(n_members=4), **kw)
        truth_kw = {k: v for k, v in kw.items() if k != "seed"}
        truth = twin_truth_endpoints(field, sources, n_truth=20, seed=777, **truth_kw)
        score = score_ensemble(ens, truth, levels=(0.5, 0.95))
        assert "crps_deterministic_km" in score
        assert score["crps_deterministic_km"] > 0
        # 集合与确定性对照一般不同 (扰动产生离散度)
        # 不强制谁更优 (取决于扰动是否匹配真值误差), 只验证两者都被计算
        assert score["crps_mean_km"] > 0


class TestVRPPlanner:
    """W8: PCA 主轴扫描线 + 多风窗口调度."""

    def _diagonal_band(self):
        """致密斜向带: 3 格宽 × 10 格长, 沿 ~45° 旋转."""
        lon = np.linspace(120, 126, 61)
        lat = np.linspace(29, 35, 61)
        prob = np.zeros((61, 61))
        cluster = []
        for k in range(10):
            cy, cx = 20 + k, 20 + k
            for dy in (-1, 0, 1):
                yi, xi = cy + dy, cx - dy
                if 0 <= yi < 61 and 0 <= xi < 61:
                    prob[yi, xi] = 1.0
                    cluster.append((yi, xi, 1.0))
        prob /= prob.sum()
        pf = ProbabilityField(
            lon=lon,
            lat=lat,
            prob=prob,
            uncertainty=np.zeros_like(prob),
            meta={"grid_res_deg": 0.1},
        )
        return pf, cluster

    def test_principal_axis_diagonal(self):
        """斜向带的 PCA 主轴应接近 45°."""
        from flotsam_pipeline.vrp_planner import cluster_principal_axis

        pf, cluster = self._diagonal_band()
        theta = cluster_principal_axis(cluster, pf)
        deg = np.rad2deg(theta) % 180
        assert 30 < deg < 60, f"主轴应接近 45°, 实际 {deg:.1f}°"

    def test_principal_axis_single_cell(self):
        """单格簇主轴 = 0 (东西向, 无定义时的安全默认)."""
        from flotsam_pipeline.vrp_planner import cluster_principal_axis

        pf, _ = self._diagonal_band()
        assert cluster_principal_axis([(20, 20, 1.0)], pf) == 0.0

    def test_pca_saves_route_on_diagonal_band(self):
        """致密斜向带: PCA 完整航程 (含转场) 显著短于东西向."""
        pf, cluster = self._diagonal_band()
        spec = DroneSpec(n_drones=1, range_km=800.0, base_lon=121.0, base_lat=30.0)
        s_ew = plan_sortie(0, cluster, pf, spec, 0.0, path_mode="boustrophedon")
        s_pca = plan_sortie(0, cluster, pf, spec, 0.0, path_mode="boustrophedon_pca")
        assert (
            s_pca.distance_km < s_ew.distance_km
        ), f"PCA 应更短: {s_pca.distance_km:.0f} vs {s_ew.distance_km:.0f} km"
        # 节省幅度应显著 (>10%)
        saving = (s_ew.distance_km - s_pca.distance_km) / s_ew.distance_km
        assert saving > 0.10, f"节省应 >10%, 实际 {saving:.0%}"

    def test_pca_covers_cluster_cells(self):
        """PCA 扫描线应覆盖簇内绝大多数格."""
        from flotsam_pipeline.vrp_planner import cells_under_segments, pca_sweep_lines

        pf, cluster = self._diagonal_band()
        spec = DroneSpec(n_drones=1, range_km=800.0, base_lon=121.0, base_lat=30.0)
        lines = pca_sweep_lines(cluster, pf, spec)
        covered = cells_under_segments(lines, cluster, pf, spec)
        # 覆盖 ≥ 2/3 的簇内格
        assert (
            len(covered) >= len(cluster) * 2 / 3
        ), f"覆盖 {len(covered)}/{len(cluster)} 格过少"

    def test_pca_not_worse_on_axis_aligned_band(self):
        """东西向对齐的带: PCA 不应显著更差 (主轴≈0 时退化为东西向)."""
        lon = np.linspace(120, 126, 61)
        lat = np.linspace(29, 35, 61)
        prob = np.zeros((61, 61))
        cluster = []
        for xi in range(15, 35):  # 东西向一条带
            for dy in (-1, 0, 1):
                yi = 30 + dy
                prob[yi, xi] = 1.0
                cluster.append((yi, xi, 1.0))
        prob /= prob.sum()
        pf = ProbabilityField(
            lon=lon,
            lat=lat,
            prob=prob,
            uncertainty=np.zeros_like(prob),
            meta={"grid_res_deg": 0.1},
        )
        spec = DroneSpec(n_drones=1, range_km=800.0, base_lon=121.0, base_lat=30.0)
        s_ew = plan_sortie(0, cluster, pf, spec, 0.0, path_mode="boustrophedon")
        s_pca = plan_sortie(0, cluster, pf, spec, 0.0, path_mode="boustrophedon_pca")
        # PCA 不应比东西向差超过 15%
        assert (
            s_pca.distance_km <= s_ew.distance_km * 1.15
        ), f"轴对齐带 PCA 不应显著更差: {s_pca.distance_km:.0f} vs {s_ew.distance_km:.0f}"

    def test_schedule_across_windows_spreads(self):
        """多窗口调度: 架次铺到不同窗口, 不全塞第一个."""
        from flotsam_pipeline.models import WindWindow
        from flotsam_pipeline.vrp_planner import schedule_across_windows

        w1 = WindWindow(t_start=0.0, t_end=2 * 3600)
        w2 = WindWindow(t_start=5 * 3600, t_end=8 * 3600)
        starts = schedule_across_windows(
            3, [w1, w2], 0.0, sortie_duration_h=1.5, turnaround_h=0.25
        )
        assert len(starts) == 3
        # 第一个架次在 w1
        assert starts[0] == 0.0
        # 至少一个架次被推到 w2 (w1 只够 1 个 1.5h 架次)
        assert any(s >= 5 * 3600 for s in starts), f"应有架次进 w2: {starts}"

    def test_schedule_no_windows_sequential(self):
        """无窗口 (无风约束): 架次从 t_start 依次排."""
        from flotsam_pipeline.vrp_planner import schedule_across_windows

        starts = schedule_across_windows(
            3, [], 100.0, sortie_duration_h=1.0, turnaround_h=0.0
        )
        assert starts == [100.0, 100.0 + 3600, 100.0 + 7200]

    def test_plan_mission_multi_window_opt_in(self):
        """plan_mission(multi_window=True) 正常运行, 默认行为不变."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2)
        # 默认 (multi_window=False) 仍单窗口
        plan_default = plan_mission(pf, spec, t_start=START_S)
        assert len(plan_default.wind_windows) == 1
        # multi_window=True 不报错
        plan_mw = plan_mission(pf, spec, t_start=START_S, multi_window=True)
        assert plan_mw.n_sorties >= 0

    def test_plan_mission_pca_mode_runs(self):
        """plan_mission(path_mode='boustrophedon_pca') 正常运行."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0)
        plan = plan_mission(pf, spec, t_start=START_S, path_mode="boustrophedon_pca")
        assert plan.n_sorties >= 0
        for s in plan.sorties:
            assert s.distance_km <= spec.range_km + 1e-6


class TestSatelliteIO:
    """W11: 卫星检测 → observations/v1 契约适配 + 同化通路."""

    def _det(self, **kw):
        from flotsam_pipeline.satellite_io import SatelliteDetection

        base = dict(
            t=1000.0,
            lon=122.0,
            lat=31.0,
            area_m2=50.0,
            classifier_confidence=0.9,
            cloud_fraction=0.2,
        )
        base.update(kw)
        return SatelliteDetection(**base)

    def test_area_to_count_conversion(self):
        """面积 → 代理件数: round(area/item_area), 至少 1."""
        from flotsam_pipeline.satellite_io import detection_to_observation

        obs = detection_to_observation(self._det(), item_area_m2=1.0)
        assert obs.count == 50
        # 小面积也至少记 1 件 (检测到即非零证据)
        obs_small = detection_to_observation(self._det(area_m2=0.3), item_area_m2=1.0)
        assert obs_small.count == 1
        # item_area 更大 → 件数更少
        obs_big = detection_to_observation(self._det(), item_area_m2=10.0)
        assert obs_big.count == 5

    def test_cloud_penalty_on_confidence(self):
        """云量惩罚: conf = classifier_conf × (1−cloud)^sensitivity."""
        from flotsam_pipeline.satellite_io import detection_to_observation

        obs = detection_to_observation(self._det(), cloud_sensitivity=1.0)
        assert obs.confidence == pytest.approx(0.9 * 0.8, rel=1e-9)
        obs2 = detection_to_observation(self._det(), cloud_sensitivity=2.0)
        assert obs2.confidence == pytest.approx(0.9 * 0.64, rel=1e-9)
        # 全云 → 置信度 0
        obs_cloudy = detection_to_observation(self._det(cloud_fraction=1.0))
        assert obs_cloudy.confidence == pytest.approx(0.0)

    def test_satellite_source_id(self):
        """卫星观测用专用负 drone_id, 与无人机 (≥0) 区分."""
        from flotsam_pipeline.satellite_io import (
            SATELLITE_SOURCE_ID,
            detection_to_observation,
        )

        obs = detection_to_observation(self._det())
        assert obs.drone_id == SATELLITE_SOURCE_ID
        assert SATELLITE_SOURCE_ID < 0

    def test_param_validation(self):
        """越界参数抛 ValueError."""
        from flotsam_pipeline.satellite_io import detection_to_observation

        with pytest.raises(ValueError):
            detection_to_observation(self._det(classifier_confidence=1.5))
        with pytest.raises(ValueError):
            detection_to_observation(self._det(cloud_fraction=-0.1))
        with pytest.raises(ValueError):
            detection_to_observation(self._det(area_m2=-5))
        with pytest.raises(ValueError):
            detection_to_observation(self._det(), item_area_m2=0)

    def test_synthetic_detections_and_roundtrip(self):
        """模拟检测批量转换 + 经 observations/v1 契约校验往返."""
        from flotsam_pipeline.satellite_io import (
            SATELLITE_SOURCE_ID,
            make_synthetic_satellite_detections,
            satellite_observations_roundtrip,
            satellite_to_observations,
        )

        dets = make_synthetic_satellite_detections(122.0, 31.0, 1000.0, n=12)
        assert len(dets) == 12
        obss = satellite_to_observations(dets)
        assert len(obss) == 12
        assert all(o.drone_id == SATELLITE_SOURCE_ID for o in obss)
        assert all(o.count >= 1 for o in obss)
        assert all(0.0 <= o.confidence <= 1.0 for o in obss)
        # 契约往返 (经 observation_io 校验闸门)
        rt = satellite_observations_roundtrip(obss, region_name="test")
        assert len(rt) == 12
        by_t = sorted(obss, key=lambda o: o.t)
        assert all(a.count == b.count for a, b in zip(by_t, rt))
        assert all(a.drone_id == b.drone_id for a, b in zip(by_t, rt))

    def test_satellite_obs_feed_both_assimilators(self):
        """卫星观测喂给启发式与贝叶斯同化器都正常."""
        from flotsam_pipeline.satellite_io import (
            make_synthetic_satellite_detections,
            satellite_to_observations,
        )

        dets = make_synthetic_satellite_detections(122.5, 31.5, 1000.0, n=8)
        obss = satellite_to_observations(dets)
        pf = make_prob_field()
        heur = assimilate(pf, obss)
        assert heur.meta["n_observations"] == 8
        bayes = assimilate_bayesian(pf, obss)
        assert bayes.meta["method"] == "bayesian_log_odds"
        assert bayes.meta["n_observations"] == 8


class TestCitizenIO:
    """W12: 公民报告 → observations/v1 契约适配 + 同化通路."""

    def _rep(self, **kw):
        from flotsam_pipeline.citizen_io import CitizenReport

        base = dict(
            t=1000.0,
            lon=122.0,
            lat=31.0,
            abundance=3,
            report_quality=0.8,
            location_radius_m=0.0,
        )
        base.update(kw)
        return CitizenReport(**base)

    def test_abundance_to_count_mapping(self):
        """丰度等级 → 保守件数 (默认映射 1/5/20/100)."""
        from flotsam_pipeline.citizen_io import (
            DEFAULT_ABUNDANCE_SCALE,
            report_to_observation,
        )

        for level, expected in DEFAULT_ABUNDANCE_SCALE.items():
            obs = report_to_observation(self._rep(abundance=level))
            assert obs.count == expected, f"等级 {level} 应映射 {expected} 件"

    def test_location_penalty(self):
        """位置不确定半径 → 置信度指数衰减惩罚."""
        from flotsam_pipeline.citizen_io import report_to_observation

        # 精确位置: 无惩罚
        obs0 = report_to_observation(self._rep(location_radius_m=0.0))
        assert obs0.confidence == pytest.approx(0.8, rel=1e-9)
        # 500m 半径: × exp(-1) ≈ 0.368
        obs500 = report_to_observation(self._rep(location_radius_m=500.0))
        assert obs500.confidence == pytest.approx(0.8 * np.exp(-1.0), rel=1e-6)
        # 半径越大置信度越低
        obs1000 = report_to_observation(self._rep(location_radius_m=1000.0))
        assert obs1000.confidence < obs500.confidence < obs0.confidence

    def test_citizen_source_id(self):
        """公民观测用专用负 drone_id, 与无人机/卫星区分."""
        from flotsam_pipeline.citizen_io import (
            CITIZEN_SOURCE_ID,
            report_to_observation,
        )
        from flotsam_pipeline.satellite_io import SATELLITE_SOURCE_ID

        obs = report_to_observation(self._rep())
        assert obs.drone_id == CITIZEN_SOURCE_ID
        assert CITIZEN_SOURCE_ID < 0
        assert CITIZEN_SOURCE_ID != SATELLITE_SOURCE_ID

    def test_param_validation(self):
        """越界参数抛 ValueError."""
        from flotsam_pipeline.citizen_io import report_to_observation

        with pytest.raises(ValueError):
            report_to_observation(self._rep(abundance=9))
        with pytest.raises(ValueError):
            report_to_observation(self._rep(report_quality=1.5))
        with pytest.raises(ValueError):
            report_to_observation(self._rep(location_radius_m=-10))

    def test_synthetic_reports_and_roundtrip(self):
        """模拟报告批量转换 + 经 observations/v1 契约校验往返."""
        from flotsam_pipeline.citizen_io import (
            CITIZEN_SOURCE_ID,
            citizen_observations_roundtrip,
            citizen_to_observations,
            make_synthetic_citizen_reports,
        )

        reps = make_synthetic_citizen_reports(122.0, 31.0, 1000.0, n=10)
        assert len(reps) == 10
        obss = citizen_to_observations(reps)
        assert len(obss) == 10
        assert all(o.drone_id == CITIZEN_SOURCE_ID for o in obss)
        assert all(o.count >= 1 for o in obss)
        assert all(0.0 <= o.confidence <= 1.0 for o in obss)
        rt = citizen_observations_roundtrip(obss, region_name="test")
        assert len(rt) == 10
        by_t = sorted(obss, key=lambda o: o.t)
        assert all(a.count == b.count for a, b in zip(by_t, rt))

    def test_citizen_obs_feed_both_assimilators(self):
        """公民观测喂给启发式与贝叶斯同化器都正常."""
        from flotsam_pipeline.citizen_io import (
            citizen_to_observations,
            make_synthetic_citizen_reports,
        )

        reps = make_synthetic_citizen_reports(122.5, 31.5, 1000.0, n=8)
        obss = citizen_to_observations(reps)
        pf = make_prob_field()
        heur = assimilate(pf, obss)
        assert heur.meta["n_observations"] == 8
        bayes = assimilate_bayesian(pf, obss)
        assert bayes.meta["method"] == "bayesian_log_odds"
        assert bayes.meta["n_observations"] == 8


class TestParticleClasses:
    """W13: 类别化概率场 — 风场下类别质心按 windage 分离."""

    def _north_wind(self, speed=10.0):
        """恒定北风 (向北 speed m/s), 静水流下驱动类别分离."""

        def wind_uv(lat, lon, t):
            return np.zeros_like(lat), np.full_like(lat, speed)

        return wind_uv

    def test_default_classes_valid(self):
        """默认四类参数合法: windage 非负, fraction 和为 1."""
        from flotsam_pipeline.particle_classes import DEFAULT_CLASSES, validate_classes

        v = validate_classes(DEFAULT_CLASSES)
        assert len(v) == 4
        assert sum(c.fraction for c in v.values()) == pytest.approx(1.0)
        assert all(c.windage >= 0 for c in v.values())
        # windage 排序: pellet < film < fragment < macro
        assert (
            v["pellet"].windage
            < v["film"].windage
            < v["fragment"].windage
            < v["macro"].windage
        )

    def test_validate_rejects_bad(self):
        """空表 / 全零占比 / 负参数 抛错."""
        from flotsam_pipeline.particle_classes import ParticleClass, validate_classes

        with pytest.raises(ValueError):
            validate_classes({})
        with pytest.raises(ValueError):
            validate_classes({"a": ParticleClass("a", "A", 0.01, 10.0, 0.0)})
        with pytest.raises(ValueError):
            validate_classes({"a": ParticleClass("a", "A", -0.01, 10.0, 1.0)})
        with pytest.raises(ValueError):
            validate_classes({"a": ParticleClass("a", "A", 0.01, -5.0, 1.0)})

    def test_validate_normalizes_fractions(self):
        """fraction 总和≠1 时归一化 (不改输入)."""
        from flotsam_pipeline.particle_classes import ParticleClass, validate_classes

        c = {
            "a": ParticleClass("a", "A", 0.01, 10.0, 2.0),
            "b": ParticleClass("b", "B", 0.02, 10.0, 2.0),
        }
        v = validate_classes(c)
        assert v["a"].fraction == pytest.approx(0.5)
        assert v["b"].fraction == pytest.approx(0.5)
        # 输入未被修改
        assert c["a"].fraction == 2.0

    def test_class_separation_under_wind(self):
        """恒定风场: 高 windage 类别质心顺风漂移更远 (类别分离)."""
        from flotsam_pipeline.particle_classes import (
            ParticleClass,
            build_class_probability_field,
            class_centroids,
        )

        field = make_current_field(u_const=0.0, v_const=0.0)  # 静水
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=600, label="src")
        classes = {
            "low": ParticleClass("low", "低风漂", 0.001, 10.0, 0.5),
            "high": ParticleClass("high", "高风漂", 0.03, 10.0, 0.5),
        }
        res = build_class_probability_field(
            field,
            [src],
            classes=classes,
            duration_h=24.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            wind_uv_fn=self._north_wind(10.0),
        )
        cent = class_centroids(res)
        assert (
            cent["high"][1] > cent["low"][1]
        ), f"高 windage 应更偏北: {cent['high']} vs {cent['low']}"
        # 分离量级: (0.03−0.001)×10m/s×24h ≈ 20 km ≈ 0.18°
        sep = cent["high"][1] - cent["low"][1]
        assert sep > 0.1, f"类别分离应 >0.1°, 实际 {sep:.3f}°"

    def test_four_class_centroid_order(self):
        """默认四类: 质心纬度按 windage 升序排列 (pellet<film<fragment<macro)."""
        from flotsam_pipeline.particle_classes import (
            build_class_probability_field,
            class_centroids,
        )

        field = make_current_field(u_const=0.0, v_const=0.0)
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=600, label="src")
        res = build_class_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            wind_uv_fn=self._north_wind(10.0),
        )
        cent = class_centroids(res)
        order = sorted(cent.items(), key=lambda kv: kv[1][1])
        keys = [k for k, _ in order]
        assert keys == [
            "pellet",
            "film",
            "fragment",
            "macro",
        ], f"质心应按 windage 升序: {keys}"

    def test_total_field_normalized_and_weighted(self):
        """总概率场归一化 (sum≈1), 且为类别加权叠加."""
        from flotsam_pipeline.particle_classes import (
            ParticleClass,
            build_class_probability_field,
        )

        field = make_current_field(u_const=0.0, v_const=0.0)
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="src")
        classes = {
            "a": ParticleClass("a", "A", 0.001, 10.0, 0.7),
            "b": ParticleClass("b", "B", 0.02, 10.0, 0.3),
        }
        res = build_class_probability_field(
            field,
            [src],
            classes=classes,
            duration_h=12.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            wind_uv_fn=self._north_wind(10.0),
        )
        np.testing.assert_allclose(res.total.prob.sum(), 1.0, rtol=1e-6)
        assert res.total.meta["class_weighted"] is True
        assert set(res.fields.keys()) == {"a", "b"}
        assert res.meta["n_classes"] == 2

    def test_no_wind_still_separates_by_diffusion(self):
        """无风: 各类仅扩散系数不同, 总场仍归一化 (不崩溃)."""
        from flotsam_pipeline.particle_classes import build_class_probability_field

        field = make_current_field(u_const=0.1, v_const=0.0)
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="src")
        res = build_class_probability_field(
            field,
            [src],
            duration_h=12.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
            wind_uv_fn=None,
        )
        np.testing.assert_allclose(res.total.prob.sum(), 1.0, rtol=1e-6)
        assert res.meta["n_classes"] == 4


class TestNesting:
    """W15: 粗→细嵌套融合 — 边界=粗场, 内部=细场, 过渡带平滑."""

    def _coarse_fine(self):
        """粗场 (均匀东向 0.2 m/s, 1°) + 细场 (涡旋, 0.1°, 域 [121,124]x[30,33])."""
        clon = np.linspace(118, 128, 11)
        clat = np.linspace(27, 37, 11)
        cU = np.full((len(clat), len(clon)), 0.2)
        cV = np.zeros_like(cU)
        times = pd.date_range("2000-01-01", periods=2, freq="D").values
        coarse = CurrentField2D(
            xr.Dataset(
                {
                    "U": (["lat", "lon", "time"], np.repeat(cU[:, :, None], 2, axis=2)),
                    "V": (["lat", "lon", "time"], np.repeat(cV[:, :, None], 2, axis=2)),
                },
                coords={"lon": clon, "lat": clat, "time": times},
            )
        )

        flon = np.linspace(121, 124, 31)
        flat = np.linspace(30, 33, 31)
        LON, LAT = np.meshgrid(flon, flat)
        cx, cy = 122.5, 31.5
        r_km = np.hypot(
            (LON - cx) * 111.32 * np.cos(np.deg2rad(cy)), (LAT - cy) * 111.32
        )
        theta = np.arctan2(
            (LAT - cy) * 111.32, (LON - cx) * 111.32 * np.cos(np.deg2rad(cy))
        )
        speed = 0.5 * np.exp(-r_km / 50)
        fU = -speed * np.sin(theta)
        fV = speed * np.cos(theta)
        fine = CurrentField2D(
            xr.Dataset(
                {
                    "U": (["lat", "lon", "time"], np.repeat(fU[:, :, None], 2, axis=2)),
                    "V": (["lat", "lon", "time"], np.repeat(fV[:, :, None], 2, axis=2)),
                },
                coords={"lon": flon, "lat": flat, "time": times},
            )
        )
        return coarse, fine, fU, fV

    def test_weight_boundary_zero_interior_one(self):
        """融合权重: bbox 边界=0, 内部 (距边≥transition)=1, 值域 [0,1]."""
        from flotsam_pipeline.nesting import nesting_weight

        flon = np.linspace(121, 124, 31)
        flat = np.linspace(30, 33, 31)
        bbox = (121.0, 124.0, 30.0, 33.0)
        w = nesting_weight(flon, flat, bbox, transition_deg=0.5)
        assert w.shape == (31, 31)
        assert w[0, 0] == pytest.approx(0.0)  # 角落在边界
        assert w[15, 15] == pytest.approx(1.0)  # 中心在内部
        assert w.min() >= 0.0 and w.max() <= 1.0

    def test_weight_transition_monotonic(self):
        """过渡带权重从边界向内部单调递增 (余弦缓坡)."""
        from flotsam_pipeline.nesting import nesting_weight

        flon = np.linspace(121, 124, 31)
        flat = np.linspace(30, 33, 31)
        bbox = (121.0, 124.0, 30.0, 33.0)
        w = nesting_weight(flon, flat, bbox, transition_deg=1.0)
        # 沿中线 (lat=31.5, row 15) 从西边界向东: 权重应非递减到中心
        row = w[15, :]
        center = 15
        for i in range(center):
            assert row[i] <= row[i + 1] + 1e-9, f"过渡带应单调: {row}"

    def test_weight_invalid_transition(self):
        """transition_deg ≤ 0 抛错."""
        from flotsam_pipeline.nesting import nesting_weight

        flon = np.linspace(121, 124, 5)
        flat = np.linspace(30, 33, 5)
        with pytest.raises(ValueError):
            nesting_weight(flon, flat, (121, 124, 30, 33), transition_deg=0.0)

    def test_boundary_consistency(self):
        """嵌套场在 bbox 边界上 ≈ 粗场插值 (RMS ≈ 0)."""
        from flotsam_pipeline.nesting import (
            boundary_consistency_error,
            build_nested_field,
        )

        coarse, fine, _, _ = self._coarse_fine()
        bbox = (121.0, 124.0, 30.0, 33.0)
        nds = build_nested_field(coarse, fine, bbox=bbox, transition_deg=0.5)
        err = boundary_consistency_error(nds, coarse, bbox)
        assert (
            err["boundary_rms_ms"] < 1e-6
        ), f"边界应严格等于粗场, RMS={err['boundary_rms_ms']}"
        assert err["n_boundary_points"] > 0

    def test_interior_consistency(self):
        """嵌套场在内部 (w=1) 严格等于细场."""
        from flotsam_pipeline.nesting import build_nested_field, nesting_weight

        coarse, fine, fU, fV = self._coarse_fine()
        bbox = (121.0, 124.0, 30.0, 33.0)
        nds = build_nested_field(coarse, fine, bbox=bbox, transition_deg=0.5)
        w = nesting_weight(fine.lon, fine.lat, bbox, 0.5)
        # 所有 w==1 的格, 嵌套场应 == 细场
        interior = w == 1.0
        assert interior.any()
        Un = nds.U.isel(time=0).values
        Vn = nds.V.isel(time=0).values
        np.testing.assert_allclose(Un[interior], fU[interior], atol=1e-9)
        np.testing.assert_allclose(Vn[interior], fV[interior], atol=1e-9)

    def test_nested_field_shape_and_coords(self):
        """嵌套场网格/时刻 = 细场."""
        from flotsam_pipeline.nesting import build_nested_field

        coarse, fine, _, _ = self._coarse_fine()
        nds = build_nested_field(coarse, fine, transition_deg=0.5)
        assert nds.U.shape == (2, 31, 31)
        np.testing.assert_allclose(nds.lon.values, fine.lon)
        np.testing.assert_allclose(nds.lat.values, fine.lat)
        assert len(nds.time) == 2

    def test_nested_field_usable_by_advector(self):
        """嵌套场可建 CurrentField2D 并驱动平流 (不崩溃, 粒子移动)."""
        from flotsam_pipeline.nesting import build_nested_field

        coarse, fine, _, _ = self._coarse_fine()
        nds = build_nested_field(coarse, fine, transition_deg=0.5)
        nested_field = CurrentField2D(nds)
        t0 = float(nested_field.time[0])
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.array([122.5])),
                "lat": ("p_id", np.array([31.5])),
                "release_date": (
                    "p_id",
                    np.array(
                        [pd.Timestamp(t0, unit="s").to_datetime64()],
                        dtype="datetime64[s]",
                    ),
                ),
            },
            coords={"p_id": np.arange(1)},
        )
        out = advect_2d(
            nested_field, p0, t0, dt=1800.0, num_timesteps=24, save_every=24
        )
        end_lon = float(out.lon.values[0, -1])
        end_lat = float(out.lat.values[0, -1])
        assert np.isfinite(end_lon) and np.isfinite(end_lat)


class TestFateStats:
    """W17: 跨月搁浅累积 + 跨盆地输运矩阵 + 质量账本闭合."""

    def _slow_coast_field(self, u_const=0.03):
        """合成海岸: 东侧 lon>123 陆地, 慢速东向流 (到岸时间跨月)."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _particles(self, field, n=100):
        """释放经度展开 (120.5-122.5) → 到岸时间跨月."""
        t0 = float(field.time[0])
        return (
            xr.Dataset(
                {
                    "lon": ("p_id", np.linspace(120.5, 122.5, n)),
                    "lat": ("p_id", np.full(n, 31.5)),
                    "release_date": (
                        "p_id",
                        np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                    ),
                },
                coords={"p_id": np.arange(n, dtype=np.int64)},
            ),
            t0,
        )

    def test_conservation_closed_long_horizon(self):
        """150 天长期积分: 每步账本恒等式 violation == 0."""
        from flotsam_pipeline.fate_stats import run_long_term_fate

        field = self._slow_coast_field()
        p0, t0 = self._particles(field)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=150,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
        )
        assert fate.conservation["conserved"] is True
        assert fate.conservation["max_violation"] == 0
        assert fate.conservation["n_total"] == 100

    def test_beaching_curve_monotonic_no_resuspend(self):
        """无再悬浮: 搁浅累积曲线单调不减, 终态 ∈ (0, 1]."""
        from flotsam_pipeline.fate_stats import run_long_term_fate

        field = self._slow_coast_field()
        p0, t0 = self._particles(field)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=150,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            p_resuspend=0.0,
            seed=42,
        )
        d = np.diff(fate.beached_fraction_curve)
        assert np.all(d >= -1e-12)
        assert 0.0 < fate.beached_fraction_final <= 1.0
        # 时间轴与步长一致
        assert fate.time_h[0] == pytest.approx(6 * 4)  # dt*save_every 小时

    def test_monthly_accumulation_gradual(self):
        """月度累积: 非递减, 首月 < 1 (慢流不立即全搁浅), 跨月增长."""
        from flotsam_pipeline.fate_stats import (
            monthly_beaching_accumulation,
            run_long_term_fate,
        )

        field = self._slow_coast_field()
        p0, t0 = self._particles(field)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=150,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
        )
        mon = monthly_beaching_accumulation(fate)
        assert mon["n_full_months"] >= 3
        fr = mon["beached_fraction"]
        assert all(fr[i] <= fr[i + 1] + 1e-12 for i in range(len(fr) - 1))
        assert fr[0] < 1.0
        assert fr[-1] > fr[0]
        assert mon["month_index"] == list(range(1, len(fr) + 1))

    def test_monthly_accumulation_empty(self):
        """空曲线返回空结构."""
        from flotsam_pipeline.fate_stats import (
            FateStatistics,
            monthly_beaching_accumulation,
        )

        from flotsam_pipeline.beaching import BeachingResult

        res = BeachingResult(
            lon=np.zeros((1, 0)),
            lat=np.zeros((1, 0)),
            state=np.zeros((1, 0), dtype=np.int8),
            exit_code=np.zeros(1, dtype=np.int8),
            ledger={},
            meta={"n_particles": 1},
        )
        fate = FateStatistics(
            result=res, time_h=np.array([]), beached_fraction_curve=np.array([])
        )
        mon = monthly_beaching_accumulation(fate)
        assert mon["n_full_months"] == 0 and mon["month_index"] == []

    def test_basin_transport_conserved(self):
        """输运矩阵行和 == n_total; west 释放的粒子到达 east 岸区."""
        from flotsam_pipeline.fate_stats import (
            basin_transport_matrix,
            run_long_term_fate,
        )

        field = self._slow_coast_field()
        p0, t0 = self._particles(field)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=150,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
        )
        basins = {
            "west_release": (120.0, 122.0, 29.0, 34.0),
            "east_coast": (122.0, 123.1, 29.0, 34.0),
        }
        tm = basin_transport_matrix(fate, basins)
        assert tm["conserved"] is True
        assert sum(tm["row_sums"].values()) == tm["n_total"] == 100
        assert "west_release" in tm["origins"]
        # 从 west 释放的粒子最终到达 east 岸区
        assert tm["matrix"].get(("west_release", "east_coast"), 0) > 0

    def test_basin_transport_uses_real_release_origin(self):
        """origin 用真实释放位置 (不是第一个 save 步的已平流位置)."""
        from flotsam_pipeline.fate_stats import (
            basin_transport_matrix,
            run_long_term_fate,
        )

        field = self._slow_coast_field(u_const=0.3)  # 快流: 首 save 步已近岸
        p0, t0 = self._particles(field, n=40)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=60,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.8,
            seed=42,
        )
        basins = {
            "west_release": (120.0, 122.0, 29.0, 34.0),
            "east_coast": (122.0, 123.1, 29.0, 34.0),
        }
        tm = basin_transport_matrix(fate, basins)
        # 释放经度 120.5-122.5: 前 ~30 个在 west_release
        assert tm["row_sums"].get("west_release", 0) >= 20

    def test_basin_transport_explicit_origin_and_validation(self):
        """显式 origin 参数生效; 长度不匹配抛错."""
        from flotsam_pipeline.fate_stats import (
            basin_transport_matrix,
            run_long_term_fate,
        )

        field = self._slow_coast_field()
        p0, t0 = self._particles(field, n=20)
        fate = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=60,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
        )
        basins = {"west_release": (120.0, 122.0, 29.0, 34.0)}
        # 显式 origin: 全部指定在 west
        tm = basin_transport_matrix(
            fate,
            basins,
            origin_lon=np.full(20, 121.0),
            origin_lat=np.full(20, 31.5),
        )
        assert tm["origins"] == ["west_release"]
        assert tm["row_sums"]["west_release"] == 20
        # 长度不匹配
        with pytest.raises(ValueError):
            basin_transport_matrix(
                fate, basins, origin_lon=np.full(5, 121.0), origin_lat=np.full(5, 31.5)
            )

    def test_horizon_too_short_raises(self):
        """horizon 不足一个 dt 步抛错."""
        from flotsam_pipeline.fate_stats import run_long_term_fate

        field = self._slow_coast_field()
        p0, t0 = self._particles(field, n=5)
        with pytest.raises(ValueError):
            run_long_term_fate(field, p0, t0, horizon_days=0.001, dt_s=6 * 3600)


class TestClassFate:
    """逐类长期搁浅归趋: 物理排序 + 加权期望 + 逐类守恒."""

    def _coast_field(self, u_const=0.05):
        """合成海岸: 东侧 lon>123 陆地, 弱东向流."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _particles(self, field, n=80):
        t0 = float(field.time[0])
        return (
            xr.Dataset(
                {
                    "lon": ("p_id", np.linspace(121.0, 122.0, n)),
                    "lat": ("p_id", np.full(n, 31.5)),
                    "release_date": (
                        "p_id",
                        np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                    ),
                },
                coords={"p_id": np.arange(n, dtype=np.int64)},
            ),
            t0,
        )

    @staticmethod
    def _onshore_wind(lat, lon, t):
        """恒定向岸 (东向) 风 5 m/s."""
        return (
            np.full_like(np.asarray(lat, dtype=np.float64), 5.0),
            np.zeros_like(np.asarray(lat, dtype=np.float64)),
        )

    def _two_classes(self):
        from flotsam_pipeline.particle_classes import ParticleClass

        return {
            "pellet": ParticleClass(
                "pellet", "颗粒", windage=0.001, eddy_diffusivity=5.0, fraction=0.5
            ),
            "macro": ParticleClass(
                "macro", "大件", windage=0.03, eddy_diffusivity=15.0, fraction=0.5
            ),
        }

    def test_windage_ordering_under_onshore_wind(self):
        """向岸风场: 高 windage 类别搁浅比例严格更高 (物理排序)."""
        from flotsam_pipeline.class_fate import run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field)
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=20,
            classes=self._two_classes(),
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
            wind_uv_fn=self._onshore_wind,
        )
        fp = cf.class_beached_fraction_final("pellet")
        fm = cf.class_beached_fraction_final("macro")
        assert fm > fp

    def test_overall_curve_is_weighted_expectation(self):
        """总体曲线 = Σ fraction × 类别曲线 (期望意义, 逐点成立)."""
        from flotsam_pipeline.class_fate import run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field)
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=20,
            classes=self._two_classes(),
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
            wind_uv_fn=self._onshore_wind,
        )
        expect = (
            0.5 * cf.class_results["pellet"].beached_fraction_curve
            + 0.5 * cf.class_results["macro"].beached_fraction_curve
        )
        np.testing.assert_allclose(cf.overall_beached_fraction_curve, expect)

    def test_per_class_mass_conservation(self):
        """每个类别的账本恒等式 violation == 0."""
        from flotsam_pipeline.class_fate import run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field)
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=20,
            classes=self._two_classes(),
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
            wind_uv_fn=self._onshore_wind,
        )
        for key, fate in cf.class_results.items():
            assert fate.conservation["conserved"] is True, key
            assert fate.conservation["max_violation"] == 0, key

    def test_fraction_normalization(self):
        """fraction 总和 != 1 时自动归一化 (加权曲线仍正确)."""
        from flotsam_pipeline.class_fate import run_class_fate
        from flotsam_pipeline.particle_classes import ParticleClass

        field = self._coast_field()
        p0, t0 = self._particles(field, n=40)
        # fraction 总和 = 2.0 → 归一化为各 0.5
        classes = {
            "a": ParticleClass(
                "a", "A", windage=0.001, eddy_diffusivity=5.0, fraction=1.0
            ),
            "b": ParticleClass(
                "b", "B", windage=0.03, eddy_diffusivity=15.0, fraction=1.0
            ),
        }
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=10,
            classes=classes,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
            wind_uv_fn=self._onshore_wind,
        )
        assert cf.classes["a"].fraction == pytest.approx(0.5)
        assert cf.classes["b"].fraction == pytest.approx(0.5)

    def test_p_beach_by_class_override(self):
        """逐类 p_beach 覆盖生效; 未知类别键抛错."""
        from flotsam_pipeline.class_fate import run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field, n=40)
        # 无风: 两类漂移相同, 差异只来自 p_beach 覆盖
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=30,
            classes=self._two_classes(),
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.2,
            p_beach_by_class={"macro": 1.0},
            seed=42,
        )
        # macro p_beach=1.0 → 撞岸必搁浅, 应 >= pellet (p_beach=0.2)
        assert cf.class_beached_fraction_final(
            "macro"
        ) >= cf.class_beached_fraction_final("pellet")
        with pytest.raises(ValueError):
            run_class_fate(
                field,
                p0,
                t0,
                horizon_days=5,
                classes=self._two_classes(),
                dt_s=6 * 3600,
                save_every=4,
                p_beach_by_class={"nonexistent": 0.5},
            )

    def test_class_basin_transport_conserved(self):
        """逐类输运矩阵行和 == n_total."""
        from flotsam_pipeline.class_fate import class_basin_transport, run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field)
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=20,
            classes=self._two_classes(),
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
            wind_uv_fn=self._onshore_wind,
        )
        basins = {
            "west": (120.0, 122.0, 29.0, 34.0),
            "east_coast": (122.0, 123.1, 29.0, 34.0),
        }
        tm = class_basin_transport(cf, basins)
        assert set(tm) == {"pellet", "macro"}
        for key, m in tm.items():
            assert m["conserved"] is True, key
            assert sum(m["row_sums"].values()) == m["n_total"], key

    def test_default_classes_run(self):
        """classes=None 用 DEFAULT_CLASSES (四类) 正常运行."""
        from flotsam_pipeline.class_fate import run_class_fate

        field = self._coast_field()
        p0, t0 = self._particles(field, n=40)
        cf = run_class_fate(
            field,
            p0,
            t0,
            horizon_days=10,
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            seed=42,
        )
        assert set(cf.class_results) == {"film", "fragment", "pellet", "macro"}
        assert 0.0 <= cf.overall_beached_fraction_final <= 1.0


class TestDynamicBasins:
    """fate map: 逐格示踪 → 三态归趋盆地 + 份额 + 动力学输运."""

    def _coast_field(self, u_const=0.05):
        """合成海岸: 东侧 lon>123 陆地, 东向流."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_fate_map_structure_and_fractions(self):
        """归趋图: 形状正确, 陆地 -1, 三态份额和 = 1, 混合归趋."""
        from flotsam_pipeline.dynamic_basins import build_fate_map, fate_map_summary

        field = self._coast_field()
        fm = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        assert fm.basin_id.shape == (17, 17)
        assert (fm.basin_id < 0).sum() > 0  # 东侧陆地
        s = fate_map_summary(fm)
        assert s["n_ocean"] > 0
        assert s["beached"]["cells"] > 0 and s["floating"]["cells"] > 0
        fr = (
            s["beached"]["fraction"]
            + s["exited"]["fraction"]
            + s["floating"]["fraction"]
        )
        assert fr == pytest.approx(1.0)

    def test_nearshore_beaches_more_than_offshore(self):
        """动力学结构: 近岸列搁浅比例严格高于远岸列 (东向流推向岸)."""
        from flotsam_pipeline.beaching import BEACHED
        from flotsam_pipeline.dynamic_basins import build_fate_map

        field = self._coast_field()
        fm = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )

        def col_beach_frac(col_idx):
            col = fm.basin_id[:, col_idx]
            oc = col >= 0
            return (col[oc] == BEACHED).sum() / oc.sum() if oc.sum() else None

        west = col_beach_frac(0)
        east = col_beach_frac(-8)  # 近岸但仍在海
        assert west is not None and east is not None
        assert east > west

    def test_no_flow_all_floating(self):
        """零流场 (无搁浅无出界): 所有海洋单元归趋 FLOATING."""
        from flotsam_pipeline.beaching import FLOATING
        from flotsam_pipeline.dynamic_basins import build_fate_map, fate_map_summary

        field = self._coast_field(u_const=0.0)
        fm = build_fate_map(
            field,
            bbox=(120.5, 122.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=10,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        s = fate_map_summary(fm)
        assert s["floating"]["fraction"] == pytest.approx(1.0)
        ocean = fm.ocean_mask
        assert np.all(fm.basin_id[ocean] == FLOATING)

    def test_certain_beaching_near_coast(self):
        """p_beach=1 + 强向岸流: 近岸单元全部 BEACHED."""
        from flotsam_pipeline.beaching import BEACHED
        from flotsam_pipeline.dynamic_basins import build_fate_map

        field = self._coast_field(u_const=0.5)
        fm = build_fate_map(
            field,
            bbox=(122.0, 122.9, 30.0, 33.0),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=1.0,
            seed=42,
        )
        ocean = fm.ocean_mask
        assert ocean.sum() > 0
        assert np.all(fm.basin_id[ocean] == BEACHED)

    def test_basin_transport_from_fate_map(self):
        """释放点 → 动力学盆地 dest 份额; 份额和 = 1 (已分配点)."""
        from flotsam_pipeline.dynamic_basins import (
            basin_transport_from_fate_map,
            build_fate_map,
        )

        field = self._coast_field()
        fm = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        # 近岸释放点 → beached; 远岸释放点 → floating
        res = basin_transport_from_fate_map(
            fm, np.array([122.75, 120.75]), np.array([31.5, 31.5])
        )
        assert res["n_points"] == 2
        assert res["n_unassigned"] == 0
        assert res["dest_counts"]["beached"] == 1
        assert res["dest_counts"]["floating"] == 1
        fr = sum(res["dest_fractions"].values())
        assert fr == pytest.approx(1.0)

    def test_transport_unassigned_on_land(self):
        """释放点落在陆地单元 → 未分配."""
        from flotsam_pipeline.dynamic_basins import (
            basin_transport_from_fate_map,
            build_fate_map,
        )

        field = self._coast_field()
        fm = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        res = basin_transport_from_fate_map(
            fm, np.array([124.0]), np.array([31.5])  # 陆地 (lon>123)
        )
        assert res["n_unassigned"] == 1
        assert sum(res["dest_counts"].values()) == 0


class TestEnsembleSeasonalFate:
    """G4: 集合化季节归趋 (G1 × W3) — 搁浅份额的参数不确定性区间."""

    def _coast_field(self, u_const=0.0):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _sources(self):
        from flotsam_pipeline.models import ReleaseSource

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="g4_src")]

    def test_degenerate_single_member_zero_spread(self):
        """退化: 1 成员 + 零扰动 → 与确定性月度情景逐位一致."""
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import (
            ensemble_seasonal_fate,
            monthly_release_fate_scenarios,
        )

        field = self._coast_field(u_const=0.03)
        kw = dict(
            year=2000,
            horizon_days=30,
            months=[1, 7],
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0},
            seed=5,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        det = monthly_release_fate_scenarios(field, self._sources(), **kw)
        ens = ensemble_seasonal_fate(
            field,
            self._sources(),
            cfg=EnsembleConfig(
                n_members=1, windage_rel_spread=0.0, diffusivity_rel_spread=0.0
            ),
            **kw,
        )
        for m in (1, 7):
            assert ens["monthly_median"][m] == pytest.approx(
                det[m].beached_fraction_final, abs=1e-12
            )
            assert ens["monthly_members"][m] == [det[m].beached_fraction_final]

    def test_interval_ordering_and_structure(self):
        """区间有序 q25 ≤ median ≤ q75; 季节/年度聚合 = 月度中位均值."""
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_seasonal_fate

        field = self._coast_field()
        ens = ensemble_seasonal_fate(
            field,
            self._sources(),
            year=2000,
            horizon_days=45,
            months=[1, 4, 7, 10],
            cfg=EnsembleConfig(
                n_members=4, windage_rel_spread=0.5, diffusivity_rel_spread=0.0
            ),
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=15,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        for m in (1, 4, 7, 10):
            q = ens["monthly_q"][m]
            med = ens["monthly_median"][m]
            assert q[0.25] <= med <= q[0.75]
            assert len(ens["monthly_members"][m]) == 4
            assert (
                min(ens["monthly_members"][m]) <= med <= max(ens["monthly_members"][m])
            )
        # 季节中位 = 该季月度中位均值 (1 月独属 winter)
        assert ens["season_median"]["winter"] == pytest.approx(ens["monthly_median"][1])
        assert ens["season_median"]["summer"] == pytest.approx(ens["monthly_median"][7])
        assert ens["annual_median"] == pytest.approx(
            np.mean([ens["monthly_median"][m] for m in (1, 4, 7, 10)])
        )

    def test_spread_grows_with_perturbation(self):
        """敏感性: 扰动半宽 0.5 的 spread_index 严格大于零扰动 (=0).

        场景调在 windage 敏感窗口 (先数值核算: horizon=3d 时搁浅阈值在
        windage≈0.021; base=0.015 的 ±50% 扰动成员落在 0.019-0.022,
        跨越阈值 → IQR>0): 零扰动全成员同值 → IQR = 0.
        """
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_seasonal_fate

        field = self._coast_field()  # 纯风驱, 搁浅对 windage 敏感
        kw = dict(
            year=2000,
            horizon_days=3,
            months=[7],
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=12,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        zero = ensemble_seasonal_fate(
            field,
            self._sources(),
            cfg=EnsembleConfig(
                n_members=4, windage_rel_spread=0.0, diffusivity_rel_spread=0.0
            ),
            **kw,
        )
        pert = ensemble_seasonal_fate(
            field,
            self._sources(),
            cfg=EnsembleConfig(
                n_members=4, windage_rel_spread=0.5, diffusivity_rel_spread=0.0
            ),
            **kw,
        )
        assert zero["spread_index"] == 0.0  # 全成员相同 → IQR=0
        assert pert["spread_index"] > 0.0  # windage 扰动 → 成员分散
        # 成员确实不同 (非全同)
        assert len(set(pert["monthly_members"][7])) > 1

    def test_meta_honest_boundary(self):
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_seasonal_fate

        field = self._coast_field(u_const=0.03)
        ens = ensemble_seasonal_fate(
            field,
            self._sources(),
            year=2000,
            horizon_days=10,
            months=[1],
            cfg=EnsembleConfig(n_members=2),
            windage=0.03,
            seed=3,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.5,
        )
        assert ens["meta"]["n_members"] == 2
        assert "parameter" in ens["meta"]["honest_boundary"]


class TestEnsembleMultiyearFate:
    """N1: 多年集合预报 + 年际/参数方差分解 (G4 × J1)."""

    def _coast_field(self, u_const=0.0):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), u_const)
        V = np.zeros_like(U)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _sources(self, n=60):
        from flotsam_pipeline.models import ReleaseSource

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="n1_src")]

    def test_degenerate_single_member(self):
        """退化: n_members=1 零扰动 → 与确定性 multiyear_seasonal_fate 逐位一致."""
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import (
            ensemble_multiyear_fate,
            multiyear_seasonal_fate,
        )

        field = self._coast_field()
        kw = dict(
            start_year=2000,
            n_years=2,
            months=[1],
            horizon_days=30,
            eps=0.5,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        det = multiyear_seasonal_fate(field, self._sources(), **kw)
        cfg = EnsembleConfig(
            n_members=1, windage_rel_spread=0.0, diffusivity_rel_spread=0.0
        )
        ens = ensemble_multiyear_fate(field, self._sources(), cfg=cfg, **kw)
        for y in (2000, 2001):
            assert ens["annual_median"][y] == pytest.approx(
                det["annual_beached_by_year"][y], abs=1e-12
            )
        assert ens["param_var"] == pytest.approx(0.0, abs=1e-12)

    def test_variance_properties(self):
        """方差分解性质: 两分量 ≥ 0, ratio ∈ [0, 1]."""
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_multiyear_fate

        field = self._coast_field()
        cfg = EnsembleConfig(
            n_members=3, windage_rel_spread=0.3, diffusivity_rel_spread=0.0
        )
        ens = ensemble_multiyear_fate(
            field,
            self._sources(),
            start_year=2000,
            n_years=2,
            months=[1],
            horizon_days=20,
            eps=0.4,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0},
            cfg=cfg,
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        assert ens["interannual_var"] >= 0.0
        assert ens["param_var"] >= 0.0
        assert 0.0 <= ens["variance_ratio"] <= 1.0

    def test_interannual_dominated(self):
        """方向性 A (数值预验证): eps 大 + 零参数扰动 → ratio → 1.

        1 月释放, 纯风驱, 强年离岸/弱年向岸 → 年际摆动大; 无参数扰动 →
        param_var 仅剩成员种子偏移的 Monte Carlo 噪声 (≪ 年际方差) →
        ratio > 0.9. (严格 param_var==0 只在 n_members=1 退化时成立, 见上:
        成员种子偏移会扰动搁浅掷骰, 这是集合设计的固有性质.)
        """
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_multiyear_fate

        field = self._coast_field()
        cfg = EnsembleConfig(
            n_members=3, windage_rel_spread=0.0, diffusivity_rel_spread=0.0
        )
        ens = ensemble_multiyear_fate(
            field,
            self._sources(),
            start_year=2000,
            n_years=4,
            months=[1],
            horizon_days=30,
            eps=0.6,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            cfg=cfg,
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        assert ens["interannual_var"] > 0.0
        # 种子噪声远小于年际方差 (数值核算: param ~1e-5 vs inter ~0.25)
        assert ens["param_var"] < 1e-3
        assert ens["variance_ratio"] > 0.9

    def test_param_dominated(self):
        """方向性 B (数值预验证): eps=0 + 大参数扰动 → ratio → 0.

        7 月释放 + 东向背景流 + 短时长 (4d) + windage 0.015 ± 50% 跨搁浅
        阈值 (G4 同思路); start_year=2001 (非闰年, 7 月 doy 跨年一致) →
        eps=0 时逐年相同 → interannual_var = 0, param_var > 0.
        """
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_multiyear_fate

        field = self._coast_field(u_const=0.03)
        cfg = EnsembleConfig(
            n_members=4, windage_rel_spread=0.5, diffusivity_rel_spread=0.0
        )
        ens = ensemble_multiyear_fate(
            field,
            self._sources(),
            start_year=2001,
            n_years=3,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            cfg=cfg,
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        assert ens["interannual_var"] == pytest.approx(0.0, abs=1e-12)
        assert ens["param_var"] > 0.0
        assert ens["variance_ratio"] < 0.1

    def test_deterministic_same_seed(self):
        """确定性: 同 seed 两次 annual_median 逐位一致."""
        from flotsam_pipeline.ensemble import EnsembleConfig
        from flotsam_pipeline.seasonal_fate import ensemble_multiyear_fate

        field = self._coast_field()
        cfg = EnsembleConfig(
            n_members=2, windage_rel_spread=0.3, diffusivity_rel_spread=0.0
        )
        kw = dict(
            start_year=2000,
            n_years=2,
            months=[1],
            horizon_days=15,
            eps=0.4,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0},
            cfg=cfg,
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        a = ensemble_multiyear_fate(field, self._sources(), **kw)
        b = ensemble_multiyear_fate(field, self._sources(), **kw)
        for y in (2000, 2001):
            assert a["annual_median"][y] == pytest.approx(
                b["annual_median"][y], abs=1e-12
            )
