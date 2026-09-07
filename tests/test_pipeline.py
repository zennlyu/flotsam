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
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D, advect_2d  # noqa: E402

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

START = np.datetime64("2000-01-01")
START_S = START.astype("datetime64[s]").astype(np.float64)


def make_current_field(u_const=0.3, v_const=0.1):
    """合成均匀流场 (0.3 m/s 东 + 0.1 m/s 北)."""
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), u_const)
    V = np.full_like(U, v_const)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def make_prob_field():
    """手工构造一个小概率场 (不跑粒子)."""
    lon = np.linspace(121, 124, 31)
    lat = np.linspace(30, 33, 31)
    prob = np.zeros((31, 31))
    prob[15, 15] = 0.5  # 主热点
    prob[16, 15] = 0.2
    prob[5, 25] = 0.3  # 次热点 (远处)
    prob /= prob.sum()
    return ProbabilityField(
        lon=lon, lat=lat, prob=prob, uncertainty=np.zeros_like(prob)
    )


# ============================================================
# ① 概率场
# ============================================================
class TestProbabilityField:
    def test_normalized_and_downstream(self):
        """均匀东北向流: 概率质量应出现在释放点的东北侧."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="test")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        np.testing.assert_allclose(pf.prob.sum(), 1.0, rtol=1e-6)
        # 质心应在释放点东北方向
        cy = np.average(pf.lat, weights=pf.prob.sum(axis=1))
        cx = np.average(pf.lon, weights=pf.prob.sum(axis=0))
        assert cx > 122.0, "概率质心应向东漂移"
        assert cy > 31.0, "概率质心应向北漂移"

    def test_multi_source_weighting(self):
        """双源叠加: 强源附近概率质量更大."""
        field = make_current_field(u_const=0.0, v_const=0.0)  # 静水
        sources = [
            ReleaseSource(
                lon=122.0, lat=31.0, strength=1.0, n_particles=600, label="A"
            ),
            ReleaseSource(
                lon=123.0, lat=31.0, strength=0.5, n_particles=600, label="B"
            ),
        ]
        pf = build_probability_field(
            field,
            sources,
            duration_h=12.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.0),
        )
        # A 源 (strength 1.0) 附近概率应约为 B 源 (0.5) 的两倍
        ia = (np.abs(pf.lat - 31.0).argmin(), np.abs(pf.lon - 122.0).argmin())
        ib = (np.abs(pf.lat - 31.0).argmin(), np.abs(pf.lon - 123.0).argmin())
        assert pf.prob[ia] > pf.prob[ib] * 1.5


# ============================================================
# ② 任务规划
# ============================================================
class TestMissionPlanner:
    def test_select_targets_sorted(self):
        pf = make_prob_field()
        targets = select_target_cells(pf, top_k=5)
        values = [t[2] for t in targets]
        assert values == sorted(values, reverse=True)
        assert targets[0][:2] == (15, 15)  # 主热点排第一

    def test_clustering_separates_distant_hotspots(self):
        pf = make_prob_field()
        targets = select_target_cells(pf, top_k=10)
        clusters = cluster_targets(targets, pf, cluster_radius_km=30.0)
        # 两个相距 ~150km 的热点应分成至少 2 簇
        assert len(clusters) >= 2

    def test_range_constraint_respected(self):
        """每架次总航程 (含返航) 不超过 range_km."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=3, range_km=80.0, base_lon=121.5, base_lat=30.5)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=15)
        assert plan.n_sorties > 0
        for s in plan.sorties:
            assert (
                s.distance_km <= spec.range_km + 1e-6
            ), f"sortie #{s.drone_id} 航程 {s.distance_km:.1f} km 超限"

    def test_no_wind_constraint_gives_single_window(self):
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2)
        plan = plan_mission(pf, spec, t_start=START_S)
        assert len(plan.wind_windows) == 1  # 无风函数 = 全程可飞


# ============================================================
# ③ 无人机仿真
# ============================================================
class TestDroneSimulator:
    def test_detects_particles_on_track(self):
        """航迹正下方有粒子时应产生观测."""
        gt = GroundTruthField(lons=np.full(50, 122.0), lats=np.linspace(31.0, 31.5, 50))
        spec = DroneSpec(
            swath_width_m=500.0, p_detect=1.0, base_lon=122.0, base_lat=30.8
        )
        plan = plan_mission(make_prob_field(), spec, t_start=START_S, top_k=5)
        # 手工构造一条穿过粒子带的 sortie
        from flotsam_pipeline.models import Sortie, Waypoint

        sortie = Sortie(
            drone_id=0,
            waypoints=[
                Waypoint(lon=122.0, lat=30.9, t_arrive=START_S),
                Waypoint(lon=122.0, lat=31.6, t_arrive=START_S + 3600),
            ],
            t_start=START_S,
            t_end=START_S + 3600,
        )
        sim = DroneSimulator(gt, spec, sample_interval_s=60.0, seed=3)
        obs = sim.execute(sortie)
        assert len(obs) > 0
        assert sum(o.count for o in obs) > 0

    def test_no_detection_far_from_particles(self):
        """粒子在远处时不应有观测."""
        gt = GroundTruthField(lons=np.array([123.5]), lats=np.array([32.5]))
        spec = DroneSpec(swath_width_m=300.0, p_detect=1.0)
        from flotsam_pipeline.models import Sortie, Waypoint

        sortie = Sortie(
            drone_id=0,
            waypoints=[
                Waypoint(lon=122.0, lat=31.0, t_arrive=START_S),
                Waypoint(lon=122.1, lat=31.1, t_arrive=START_S + 1800),
            ],
            t_start=START_S,
            t_end=START_S + 1800,
        )
        sim = DroneSimulator(gt, spec, sample_interval_s=60.0, seed=3)
        assert sim.execute(sortie) == []


# ============================================================
# ④ 同化
# ============================================================
class TestAssimilation:
    def test_posterior_normalized_and_boosted_at_observations(self):
        pf = make_prob_field()
        obs = [Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0)]
        dist = assimilate(pf, obs, alpha=2.0)
        np.testing.assert_allclose(dist.density.sum(), 1.0, rtol=1e-6)
        # 观测点附近后验应被抬升
        xi = np.abs(pf.lon - 122.5).argmin()
        yi = np.abs(pf.lat - 31.5).argmin()
        assert dist.density[yi, xi] > pf.prob[yi, xi]

    def test_confidence_marks_observed_cells(self):
        pf = make_prob_field()
        obs = [Observation(t=START_S, lon=122.5, lat=31.5, count=5, confidence=1.0)]
        dist = assimilate(pf, obs)
        xi = np.abs(pf.lon - 122.5).argmin()
        yi = np.abs(pf.lat - 31.5).argmin()
        assert dist.confidence[yi, xi] >= 0.7


# ============================================================
# ⑤ 报告 + 端到端
# ============================================================
class TestReportAndE2E:
    def test_end_to_end_smoke(self, tmp_path):
        """合成流场全流程: 预测→规划→巡航→同化→报告."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="长江口")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=3, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=12)
        assert plan.n_sorties > 0

        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)

        dist = assimilate(pf, obs)
        report = generate_report(dist, plan, obs, tmp_path, region_name="测试海域")

        assert report.total_estimated >= 0
        assert 0 <= report.coverage_percent <= 100
        assert (tmp_path / "pollution_report.md").exists()
        assert (tmp_path / "distribution_field.nc").exists()
        assert "测试海域" in report.markdown
        # NetCDF 可被 xarray 读回
        ds = xr.open_dataset(tmp_path / "distribution_field.nc")
        assert "plastic_density" in ds
        assert ds.plastic_density.shape == dist.density.shape


# ============================================================
# ⑥ 多轮自适应循环
# ============================================================
class TestAdaptiveLoop:
    def test_high_value_cells_prefer_low_confidence(self):
        """同密度下, 低置信格得分应高于已确认格 (信息增益优先)."""
        from flotsam_pipeline.models import DistributionField

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        density = np.zeros((31, 31))
        confidence = np.zeros((31, 31))
        # 两个等密度格: A 已确认 (conf 0.8), B 未确认 (conf 0.1)
        density[15, 15] = 0.5
        confidence[15, 15] = 0.8
        density[5, 25] = 0.5
        confidence[5, 25] = 0.1
        dist = DistributionField(
            lon=lon, lat=lat, density=density, confidence=confidence
        )

        targets = high_value_cells(dist, top_k=5)
        assert targets, "应有候选目标"
        # B (低置信) 应排在 A (已确认) 之前
        order = [(t[0], t[1]) for t in targets]
        assert order.index((5, 25)) < order.index((15, 15)), f"低置信格应优先: {order}"

    def test_mass_covered_monotonic(self):
        """观测越多, 已确认质量占比不应下降."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        result = run_adaptive_loop(
            pf,
            spec,
            executor=sim,
            t_start=START_S,
            max_rounds=3,
            mass_target=0.99,  # 高门槛, 逼出多轮
        )
        masses = [r.mass_covered for r in result.rounds]
        for a, b in zip(masses, masses[1:]):
            assert b >= a - 1e-9, f"已确认质量不应下降: {masses}"

    def test_multi_round_unique_drone_ids(self):
        """跨轮 drone_id 全局唯一 (报告按 id 统计的前提)."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        gt = GroundTruthField.from_probability_field(pf, n_particles=2000, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        result = run_adaptive_loop(
            pf,
            spec,
            executor=sim,
            t_start=START_S,
            max_rounds=3,
            mass_target=0.99,
        )
        ids = [s.drone_id for p in result.plans for s in p.sorties]
        assert len(ids) == len(set(ids)), f"drone_id 重复: {ids}"

    def test_convergence_stops_early(self):
        """达到 mass_target 后不再飞下一轮."""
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
        result = run_adaptive_loop(
            pf,
            spec,
            executor=sim,
            t_start=START_S,
            max_rounds=5,
            mass_target=0.5,  # 低门槛, 应提前收敛
        )
        assert result.n_rounds < 5
        assert result.rounds[-1].converged
        assert mass_covered(result.dist) >= 0.5


# ============================================================
# ⑦ 计划序列化 (plan_io)
# ============================================================
class TestPlanIO:
    def test_round_trip_preserves_plan(self, tmp_path):
        """导出 → 回读: 架次/航点/风窗口/航程全部一致."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=3, range_km=120.0, base_lon=121.5, base_lat=30.5)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=15)
        assert plan.n_sorties > 0

        path = tmp_path / "plan.json"
        plan_to_json(plan, path, region_name="测试海域")
        assert path.exists()

        back = plan_from_json(path)
        assert back.n_sorties == plan.n_sorties
        assert len(back.wind_windows) == len(plan.wind_windows)
        for a, b in zip(plan.sorties, back.sorties):
            assert a.drone_id == b.drone_id
            assert len(a.waypoints) == len(b.waypoints)
            assert abs(a.distance_km - b.distance_km) < 1e-9
            for wa, wb in zip(a.waypoints, b.waypoints):
                assert abs(wa.lon - wb.lon) < 1e-9
                assert abs(wa.lat - wb.lat) < 1e-9
                assert abs(wa.t_arrive - wb.t_arrive) < 1e-6

    def test_schema_versioned(self):
        """导出 dict 带 schema 字段; 未知/异版本 schema 拒绝回读."""
        pf = make_prob_field()
        plan = plan_mission(pf, DroneSpec(n_drones=1), t_start=START_S, top_k=3)
        d = plan_to_dict(plan)
        assert d["schema"] == SCHEMA
        assert d["schema"].startswith("flotsam.mission-plan/")

        with pytest.raises(ValueError):
            plan_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            plan_from_dict({"schema": "flotsam.mission-plan/v99"})

    def test_iso_fields_human_readable(self):
        """JSON 同时含 unix (机器) 与 ISO (人类) 时间字段."""
        pf = make_prob_field()
        plan = plan_mission(pf, DroneSpec(n_drones=1), t_start=START_S, top_k=3)
        d = plan_to_dict(plan)
        assert d["sorties"][0]["start_iso"].endswith("Z")
        assert d["sorties"][0]["waypoints"][0]["t_arrive_iso"].endswith("Z")


# ============================================================
# ⑧ 风场接入 (wind)
# ============================================================
class TestWind:
    def test_climate_source_never_fails(self):
        """climate 风源零依赖, 返回可调用风函数."""
        fn, used = get_wind_uv_fn(
            31.0, 122.0, START_S, START_S + 3600, source="climate"
        )
        assert used == "climate"
        u, v = fn(np.array([31.0]), np.array([122.0]), np.array([START_S]))
        assert u.shape == (1,) and v.shape == (1,)
        assert np.isfinite(u[0]) and np.isfinite(v[0])

    def test_era5_fallback_to_climate_offline(self, monkeypatch):
        """ERA5 获取失败时自动降级气候态 (不抛异常)."""
        import flotsam_pipeline.wind_era5 as era5_mod

        def _fail(*a, **k):
            raise RuntimeError("network down")

        # AY 起 wind.py 经 _era5_fn_cached 懒加载 fetch_era5_wind — 缝位在
        # wind_era5 模块属性上 (缓存未命中才触网, 此处不传 cache_dir)
        monkeypatch.setattr(era5_mod, "fetch_era5_wind", _fail)
        fn, used = get_wind_uv_fn(31.0, 122.0, START_S, START_S + 3600, source="era5")
        assert used == "climate"  # 降级成功
        u, v = fn(np.array([31.0]), np.array([122.0]), np.array([START_S]))
        assert np.isfinite(u[0])

    def test_unknown_source_rejected(self):
        with pytest.raises(ValueError):
            get_wind_uv_fn(31.0, 122.0, START_S, START_S + 3600, source="bogus")


# ============================================================
# ⑨ HYCOM 近实时流场接入 (hycom_currents)
# ============================================================
class TestHycomCurrents:
    def test_norm_lon_180(self):
        """[0,360) → [-180,180) 归一."""
        from flotsam_pipeline.hycom_currents import _norm_lon_180

        out = _norm_lon_180(np.array([0.0, 90.0, 180.0, 270.0, 359.9]))
        np.testing.assert_allclose(out, [0.0, 90.0, -180.0, -90.0, -0.1], atol=1e-6)

    def test_decode_hycom_time(self):
        """手工解码 'hours since <ref>' 时间轴 → unix seconds."""
        from flotsam_pipeline.hycom_currents import _decode_hycom_time

        class FakeVar:
            attrs = {"units": "hours since 2026-08-07 12:00:00.000 UTC"}
            values = np.array([0.0, 3.0, 6.0])

        t = _decode_hycom_time(FakeVar())
        assert len(t) == 3
        assert t[1] - t[0] == 3 * 3600  # 3 小时步长
        # 基准时刻对齐
        ref = pd.Timestamp("2026-08-07 12:00:00").timestamp()
        assert abs(t[0] - ref) < 1.0

    def test_ecco_source_loads_offline(self):
        """ecco 源离线可用 (读本地 NetCDF)."""
        from flotsam_pipeline.hycom_currents import load_current_field

        field, src = load_current_field(source="ecco")
        assert src == "ecco"
        assert field.U.ndim == 3  # (time, lat, lon)

    def test_unknown_current_source_rejected(self):
        from flotsam_pipeline.hycom_currents import load_current_field

        with pytest.raises(ValueError):
            load_current_field(source="bogus")


# ============================================================
# ⑩ ERA5 端点选择 (近期 → Forecast, 历史 → Archive)
# ============================================================
class TestEra5Endpoint:
    def _capture_url(self, monkeypatch):
        """拦截 urlopen, 记录请求 URL 后抛错 (不真正联网)."""
        import urllib.request

        captured = {}

        def fake_urlopen(url, timeout=None):
            captured["url"] = url
            raise RuntimeError("stop-before-network")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        return captured

    def test_recent_window_uses_forecast_api(self, monkeypatch):
        """触及近 5 天/未来的时间窗 → Forecast API (Archive 会 400)."""
        captured = self._capture_url(monkeypatch)
        now = pd.Timestamp.now(tz="UTC").timestamp()
        fn, used = get_wind_uv_fn(31.0, 122.0, now, now + 3600, source="era5")
        assert "api.open-meteo.com/v1/forecast" in captured["url"]
        assert used == "climate"  # 拦截后降级, 但端点选择已验证

    def test_historical_window_uses_archive_api(self, monkeypatch):
        """远早于近 5 天的时间窗 → Archive API (ERA5 再分析)."""
        captured = self._capture_url(monkeypatch)
        hist = pd.Timestamp("2015-01-09", tz="UTC").timestamp()
        fn, used = get_wind_uv_fn(31.0, 122.0, hist, hist + 3600, source="era5")
        assert "archive-api.open-meteo.com" in captured["url"]
        assert used == "climate"


# ============================================================
# ⑪ 自适应循环平台期检测
# ============================================================
class TestPlateauDetection:
    def test_plateau_stops_when_no_progress(self):
        """重复观测同一位置 → 已确认质量不再增长 → 平台期提前停止."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)

        # 假执行器: 每轮都返回同一批观测 → 质量平台期
        fixed_obs = [
            Observation(t=START_S, lon=122.5, lat=31.5, count=5, confidence=1.0)
        ]

        class StalledExecutor:
            def execute_plan(self, plan):
                return list(fixed_obs)

        result = run_adaptive_loop(
            pf,
            spec,
            executor=StalledExecutor(),
            t_start=START_S,
            max_rounds=6,
            mass_target=0.99,  # 高门槛, 不会达标收敛
            plateau_patience=2,
        )
        # 应在远少于 max_rounds 时因平台期停止
        assert result.n_rounds < 6
        assert result.rounds[-1].plateau
        assert not result.rounds[-1].converged


# ============================================================
# ⑫ Stokes 漂移 (stokes_drift)
# ============================================================
class TestStokesDrift:
    def test_stokes_speed_physics(self):
        """深水 Stokes 速度: u_s = 4π³H²/(gT³); 非法输入为 0."""
        from flotsam_pipeline.stokes_drift import stokes_speed_ms

        # H=2m, T=8s → ~0.099 m/s
        assert abs(stokes_speed_ms(2.0, 8.0) - 0.0988) < 0.001
        assert stokes_speed_ms(0.0, 8.0) == 0.0
        assert stokes_speed_ms(2.0, 0.0) == 0.0

    def test_compass_to_uv(self):
        """罗盘方向 → (u, v): 北=+v, 东=+u."""
        from flotsam_pipeline.stokes_drift import _compass_to_uv

        u, v = _compass_to_uv(np.array([0.1]), np.array([0.0]))  # 北向
        assert abs(u[0]) < 1e-9 and abs(v[0] - 0.1) < 1e-9
        u, v = _compass_to_uv(np.array([0.1]), np.array([90.0]))  # 东向
        assert abs(u[0] - 0.1) < 1e-9 and abs(v[0]) < 1e-9

    def test_grid_sample_interpolation(self):
        """StokesDriftGrid 双线性+时间插值: 均匀场采样应还原."""
        from flotsam_pipeline.stokes_drift import StokesDriftGrid

        lat = np.array([30.0, 31.0, 32.0])
        lon = np.array([121.0, 122.0, 123.0])
        time = np.array([0.0, 3600.0, 7200.0])
        u = np.full((3, 3, 3), 0.05)
        v = np.full((3, 3, 3), 0.02)
        grid = StokesDriftGrid(lat, lon, time, u, v)
        su, sv = grid.sample(31.5, 122.5, 1800.0)
        assert abs(su[0] - 0.05) < 1e-9
        assert abs(sv[0] - 0.02) < 1e-9


# ============================================================
# ⑬ 河流动态输入 (river_forcing)
# ============================================================
class TestRiverForcing:
    def test_runoff_recession(self):
        """线性水库: 降雨后径流指数退水."""
        from flotsam_pipeline.river_forcing import runoff_from_precipitation

        precip = np.zeros(48)
        precip[10] = 10.0  # 单场暴雨
        runoff = runoff_from_precipitation(precip, recession_h=12.0)
        assert runoff[10] == 10.0  # 降雨当时刻 = 降雨量
        assert runoff[11] < runoff[10]  # 之后退水
        # 12h 后应衰减到 ~1/e
        assert abs(runoff[22] - 10.0 * np.exp(-1)) < 0.5

    def test_dynamic_release_times_within_window(self):
        """分批释放时刻全部落在模拟窗口内."""
        from flotsam_pipeline.river_forcing import dynamic_release_times

        t0 = 1_000_000.0
        runoff = np.array([1.0, 5.0, 2.0, 1.0])
        t_runoff = t0 + np.array([0, 3600, 7200, 10800], dtype=float)
        times = dynamic_release_times(t0, 3.0, 500, runoff, t_runoff, seed=1)
        assert len(times) == 500
        assert times.min() >= t0
        assert times.max() <= t0 + 3 * 3600
        assert np.all(np.diff(times) >= 0)  # 升序

    def test_dynamic_release_follows_runoff(self):
        """高径流时段释放的粒子更多."""
        from flotsam_pipeline.river_forcing import dynamic_release_times

        t0 = 1_000_000.0
        runoff = np.array([0.1, 10.0, 0.1, 0.1])  # 第 2 小时暴雨
        t_runoff = t0 + np.array([0, 3600, 7200, 10800], dtype=float)
        times = dynamic_release_times(
            t0, 3.0, 2000, runoff, t_runoff, base_fraction=0.1, seed=2
        )
        in_storm = ((times >= t0 + 3600) & (times < t0 + 7200)).sum()
        assert in_storm > 2000 * 0.4  # 暴雨时段应占显著多数

    def test_strength_multiplier_bounded(self):
        """源强缩放因子截断在 [1/max, max]."""
        from flotsam_pipeline.river_forcing import strength_multiplier

        t0 = 0.0
        runoff = np.array([1.0, 1.0, 100.0, 1.0])
        t_runoff = np.array([0.0, 3600.0, 7200.0, 10800.0])
        mult = strength_multiplier(runoff, t_runoff, t0, 3.0, max_multiplier=3.0)
        assert 1.0 / 3.0 <= mult <= 3.0

    def test_batched_release_in_probability_field(self):
        """时变释放源: 晚释放粒子漂移距离更短 (概率场质心后移)."""
        field = make_current_field(u_const=0.3, v_const=0.0)
        # 全部 t=0 释放 vs 全部 t=24h 释放
        src_early = ReleaseSource(
            lon=122.0,
            lat=31.0,
            n_particles=400,
            label="early",
            release_times=np.full(400, START_S),
        )
        src_late = ReleaseSource(
            lon=122.0,
            lat=31.0,
            n_particles=400,
            label="late",
            release_times=np.full(400, START_S + 24 * 3600),
        )
        pf_e = build_probability_field(
            field,
            [src_early],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.0),
        )
        pf_l = build_probability_field(
            field,
            [src_late],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.0),
        )
        cx_e = np.average(pf_e.lon, weights=pf_e.prob.sum(axis=0))
        cx_l = np.average(pf_l.lon, weights=pf_l.prob.sum(axis=0))
        assert cx_e > cx_l, "早释放源应漂移更远 (质心更东)"


# ============================================================
# ⑭ 预测验证基准 (benchmark)
# ============================================================
class TestBenchmark:
    def test_all_cases_pass(self):
        """6 个解析解标准案例全部通过."""
        from flotsam_pipeline.benchmark import run_benchmark

        results = run_benchmark()
        assert len(results) == 6
        for r in results:
            assert r["pass"], f"{r['name']}: {r['metric']} = {r['value']} {r['unit']}"

    def test_scorecard_renders(self):
        from flotsam_pipeline.benchmark import render_scorecard, run_benchmark

        md = render_scorecard(run_benchmark())
        assert "总分: 6/6 通过" in md
        assert "| uniform_flow |" in md


# ============================================================
# ⑮ 外部验证 (external_validation)
# ============================================================
class TestExternalValidation:
    def test_haversine(self):
        from flotsam_pipeline.external_validation import haversine_km

        # 1 度纬度 ≈ 111.32 km
        d = haversine_km(31.0, 122.0, 32.0, 122.0)
        assert abs(d - 111.32) < 1.0
        # 同点 = 0
        assert haversine_km(31.0, 122.0, 31.0, 122.0) == 0.0

    def test_score_prediction_perfect(self):
        """预测命中观测 → 分离 0, 技巧 1."""
        from flotsam_pipeline.external_validation import (
            DrifterTrack,
            score_prediction,
        )

        track = DrifterTrack(
            drifter_id="t",
            time=np.array([0.0, 3600.0, 7200.0]),
            lon=np.array([122.0, 122.1, 122.2]),
            lat=np.array([31.0, 31.0, 31.0]),
        )
        # 预测 = 2h 后的观测位置
        obs_lon, obs_lat = track.position_at(7200.0)
        res = score_prediction(track, (obs_lon, obs_lat), forecast_h=2.0)
        assert res.separation_km < 1e-6
        assert abs(res.skill - 1.0) < 1e-6

    def test_score_prediction_skill_bounds(self):
        """技巧评分: 原地不动预测 → skill=0; 反向 → 负."""
        from flotsam_pipeline.external_validation import (
            DrifterTrack,
            score_prediction,
        )

        track = DrifterTrack(
            drifter_id="t",
            time=np.array([0.0, 3600.0]),
            lon=np.array([122.0, 122.2]),
            lat=np.array([31.0, 31.0]),
        )
        # 预测原地不动 (起点) → 分离 = 基线 → skill = 0
        res = score_prediction(track, (122.0, 31.0), forecast_h=1.0)
        assert abs(res.skill) < 1e-6
        assert res.separation_km > 0

    def test_synthetic_drifters_generated(self):
        """合成孪生: 生成非空轨迹, 时间升序, 位置有限."""
        from flotsam_pipeline.external_validation import make_synthetic_drifters

        field = make_current_field()
        tracks = make_synthetic_drifters(
            field,
            n_drifters=6,
            duration_h=24.0,
            lon_range=(121.5, 123.5),
            lat_range=(30.5, 32.5),
            seed=5,
        )
        assert len(tracks) > 0
        for tr in tracks:
            assert len(tr.time) >= 3
            assert np.all(np.diff(tr.time) > 0)  # 升序
            assert np.all(np.isfinite(tr.lon)) and np.all(np.isfinite(tr.lat))

    def test_validate_against_drifters(self):
        """端到端: 合成浮标 → 预测 → 评分, 产出有效结果."""
        from flotsam_pipeline.external_validation import (
            make_synthetic_drifters,
            validate_against_drifters,
        )

        field = make_current_field()
        tracks = make_synthetic_drifters(
            field,
            n_drifters=5,
            duration_h=24.0,
            lon_range=(121.5, 123.5),
            lat_range=(30.5, 32.5),
            seed=9,
        )
        results = validate_against_drifters(field, tracks, forecast_h=12.0)
        assert len(results) > 0
        for r in results:
            assert r.separation_km >= 0
            assert np.isfinite(r.skill)

    def test_validation_report_renders(self):
        from flotsam_pipeline.external_validation import (
            ValidationResult,
            render_validation_report,
        )

        results = [
            ValidationResult("a", 24.0, 5.0, 20.0, 0.75, (122.0, 31.0), (122.1, 31.0)),
            ValidationResult("b", 24.0, 10.0, 10.0, 0.0, (122.0, 31.0), (122.2, 31.0)),
        ]
        md = render_validation_report(results, "测试源", "测试区域")
        assert "验证浮标数：**2**" in md
        assert "平均技巧评分" in md
        assert "| a |" in md

    def test_empty_results_report(self):
        from flotsam_pipeline.external_validation import render_validation_report

        md = render_validation_report([], "空源")
        assert "无有效验证样本" in md


class TestRegions:
    """regions.py — 河口区域注册表"""

    def test_registry_has_expected_regions(self):
        from flotsam_pipeline.regions import list_regions

        keys = list_regions()
        for expected in (
            "yangtze",
            "pearl",
            "yellow",
            "mekong",
            "ganges",
            "mississippi",
            "nile",
            "amazon",
            "rhine",
        ):
            assert expected in keys
        assert keys == sorted(keys)

    def test_get_region_returns_spec(self):
        from flotsam_pipeline.regions import get_region

        r = get_region("yangtze")
        assert r.name == "长江口—杭州湾海域"
        assert len(r.sources) == 3
        lon_min, lon_max, lat_min, lat_max = r.bbox
        assert lon_min < lon_max and lat_min < lat_max
        # 所有源都在 bbox 内
        for s in r.sources:
            assert lon_min <= s.lon <= lon_max
            assert lat_min <= s.lat <= lat_max
        # 基地在 bbox 内
        assert lon_min <= r.base_lon <= lon_max
        assert lat_min <= r.base_lat <= lat_max

    def test_get_region_unknown_raises(self):
        from flotsam_pipeline.regions import get_region

        with pytest.raises(KeyError, match="可用区域"):
            get_region("atlantis")

    def test_center_defaults_to_bbox_center(self):
        from flotsam_pipeline.regions import get_region

        r = get_region("pearl")
        lon_min, lon_max, lat_min, lat_max = r.bbox
        clon, clat = r.center
        assert clon == pytest.approx((lon_min + lon_max) / 2)
        assert clat == pytest.approx((lat_min + lat_max) / 2)

    def test_all_regions_have_valid_sources_and_base(self):
        from flotsam_pipeline.regions import REGIONS

        for key, r in REGIONS.items():
            assert len(r.sources) >= 1, f"{key}: 至少一个释放源"
            lon_min, lon_max, lat_min, lat_max = r.bbox
            assert -180 <= lon_min < lon_max <= 180, f"{key}: lon 范围"
            assert -90 <= lat_min < lat_max <= 90, f"{key}: lat 范围"
            for s in r.sources:
                assert s.n_particles > 0, f"{key}/{s.label}: 粒子数"
                assert s.strength > 0, f"{key}/{s.label}: 强度"
            assert lon_min <= r.base_lon <= lon_max, f"{key}: 基地经度"
            assert lat_min <= r.base_lat <= lat_max, f"{key}: 基地纬度"

    def test_package_exports(self):
        import flotsam_pipeline as fp

        assert "yangtze" in fp.list_regions()
        assert fp.get_region("yangtze").key == "yangtze"
        assert "yangtze" in fp.REGIONS


class TestRiverFlux:
    """river_flux.py — 河流塑料入海通量文献数据 (W2)"""

    def test_all_registered_regions_have_flux_records(self):
        """9 个注册区域全部有通量记录 (无数据的也要有记录并如实标注)."""
        from flotsam_pipeline.regions import REGIONS
        from flotsam_pipeline.river_flux import RIVER_FLUX

        for key in REGIONS:
            assert key in RIVER_FLUX, f"{key}: 缺通量记录"
            assert RIVER_FLUX[key].region_key == key

    def test_flux_values_positive(self):
        from flotsam_pipeline.river_flux import RIVER_FLUX

        for key, f in RIVER_FLUX.items():
            if f.lebreton_2017_t_yr is not None:
                assert f.lebreton_2017_t_yr > 0, key
            if f.meijer_2021_t_yr is not None:
                assert f.meijer_2021_t_yr > 0, key

    def test_primary_flux_prefers_lebreton(self):
        from flotsam_pipeline.river_flux import primary_flux_t_yr

        # 长江: Lebreton 333,000 (第1位) 优先于 Meijer 口径
        assert primary_flux_t_yr("yangtze") == 333_000.0
        # 恒河: Lebreton 115,000
        assert primary_flux_t_yr("ganges") == 115_000.0

    def test_primary_flux_falls_back_to_meijer(self):
        from flotsam_pipeline.river_flux import primary_flux_t_yr

        # 莱茵河: Lebreton 未收录 → 退回 Meijer 正文值 ~5.4
        assert primary_flux_t_yr("rhine") == 5.4

    def test_primary_flux_none_when_no_data(self):
        from flotsam_pipeline.river_flux import primary_flux_t_yr

        # 黄河/密西西比/尼罗: 两套口径都无数据 → None (不编造)
        assert primary_flux_t_yr("yellow") is None
        assert primary_flux_t_yr("mississippi") is None
        assert primary_flux_t_yr("nile") is None
        assert primary_flux_t_yr("atlantis") is None

    def test_rank_regions_by_flux_descending_and_data_only(self):
        from flotsam_pipeline.river_flux import rank_regions_by_flux

        ranked = rank_regions_by_flux()
        # 只含有数据的区域
        keys = [k for k, _ in ranked]
        assert "yangtze" in keys
        assert "yellow" not in keys  # 无数据不参与排序
        # 降序
        values = [v for _, v in ranked]
        assert values == sorted(values, reverse=True)
        # 长江第一 (Lebreton 口径最大)
        assert ranked[0][0] == "yangtze"

    def test_get_flux_unknown_returns_none(self):
        from flotsam_pipeline.river_flux import get_flux

        assert get_flux("atlantis") is None

    def test_references_string(self):
        from flotsam_pipeline.river_flux import REFERENCES

        assert "Lebreton" in REFERENCES
        assert "Meijer" in REFERENCES

    def test_lebreton_ranking_order(self):
        """Lebreton 2017 口径的相对排序与文献一致:
        长江(1) > 恒河(2) > 珠江(3) > 亚马逊(7) > 湄公河(11)."""
        from flotsam_pipeline.river_flux import RIVER_FLUX

        def leb(key):
            return RIVER_FLUX[key].lebreton_2017_t_yr

        assert leb("yangtze") > leb("ganges") > leb("pearl")
        assert leb("pearl") > leb("amazon") > leb("mekong")


class TestBoustrophedon:
    """boustrophedon 覆盖路径 (割草机往返测绘线)"""

    def test_lines_pass_through_cell_centers(self):
        """覆盖线纬度 = 目标格纬度 (穿过格中心, 保证探测)."""
        from flotsam_pipeline.mission_planner import boustrophedon_lines

        pf = make_prob_field()
        spec = DroneSpec(n_drones=1, swath_width_m=500.0)
        # 手工簇: 两个纬度带
        cluster = [(15, 15, 0.5), (15, 16, 0.2), (16, 15, 0.3)]
        lines = boustrophedon_lines(cluster, pf, spec)
        assert len(lines) == 2  # 两个纬度带 → 两条线
        line_lats = sorted(w[1] for w, _ in lines)
        assert line_lats == [float(pf.lat[15]), float(pf.lat[16])]

    def test_lines_alternate_direction_in_route(self):
        """plan_sortie 航点中相邻线方向交替 (割草机往返)."""
        from flotsam_pipeline.mission_planner import plan_sortie

        pf = make_prob_field()
        spec = DroneSpec(
            n_drones=1,
            range_km=500.0,
            swath_width_m=500.0,
            base_lon=121.5,
            base_lat=30.5,
        )
        cluster = [(15, 15, 0.5), (15, 16, 0.2), (16, 15, 0.3), (16, 16, 0.1)]
        sortie = plan_sortie(0, cluster, pf, spec, START_S, path_mode="boustrophedon")
        assert sortie is not None
        # 去掉首尾基地点, 中间是覆盖线端点
        inner = sortie.waypoints[1:-1]
        assert len(inner) == 4  # 2 条线 × 2 端点
        # 第一条线西→东, 第二条线东→西 (交替)
        assert inner[0].lon < inner[1].lon
        assert inner[2].lon > inner[3].lon

    def test_single_cell_row_gets_nonzero_line(self):
        """单格行不退化为点 (最小线长保护)."""
        from flotsam_pipeline.mission_planner import boustrophedon_lines

        pf = make_prob_field()
        spec = DroneSpec(n_drones=1, swath_width_m=500.0)
        cluster = [(15, 15, 0.5)]  # 单格
        lines = boustrophedon_lines(cluster, pf, spec)
        assert len(lines) == 1
        w, e = lines[0]
        assert e[0] > w[0]  # 非零长度

    def test_range_constraint_with_boustrophedon(self):
        """boustrophedon 模式下航程约束仍被遵守."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=3, range_km=80.0, base_lon=121.5, base_lat=30.5)
        plan = plan_mission(
            pf, spec, t_start=START_S, top_k=15, path_mode="boustrophedon"
        )
        assert plan.n_sorties > 0
        for s in plan.sorties:
            assert s.distance_km <= spec.range_km + 1e-6

    def test_path_mode_in_plan_meta(self):
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2)
        plan = plan_mission(pf, spec, t_start=START_S, path_mode="nearest")
        assert plan.meta["path_mode"] == "nearest"

    def test_unknown_path_mode_raises(self):
        from flotsam_pipeline.mission_planner import plan_sortie

        pf = make_prob_field()
        spec = DroneSpec(n_drones=1)
        with pytest.raises(ValueError, match="path_mode"):
            plan_sortie(0, [(15, 15, 0.5)], pf, spec, START_S, path_mode="spiral")


class TestReproducibility:
    """跨进程可复现性 — 概率场不得依赖 PYTHONHASHSEED"""

    def test_probability_field_hash_seed_invariant(self):
        """同一输入在不同 PYTHONHASHSEED 下概率场逐字节一致.

        回归: 曾用内置 hash(src.label) 做 RNG 种子, 受 PYTHONHASHSEED
        影响导致跨运行不可复现 (已改用 hashlib).
        """
        import hashlib
        import os
        import subprocess

        code = (
            "import sys; sys.path.insert(0,'web_demo')\n"
            "import numpy as np, pandas as pd, xarray as xr\n"
            "from numpy_advector import CurrentField2D\n"
            "from flotsam_pipeline.models import ReleaseSource\n"
            "from flotsam_pipeline.probability_field import build_probability_field\n"
            "lon=np.linspace(120,125,51); lat=np.linspace(29,34,51)\n"
            "U=np.full((51,51),0.3); V=np.full_like(U,0.1)\n"
            "times=pd.date_range('2000-01-01',periods=5,freq='D').values\n"
            "ds=xr.Dataset({'U':(['lat','lon','time'],np.repeat(U[:,:,None],5,axis=2)),"
            "'V':(['lat','lon','time'],np.repeat(V[:,:,None],5,axis=2))},"
            "coords={'lon':lon,'lat':lat,'time':times})\n"
            "field=CurrentField2D(ds)\n"
            "src=ReleaseSource(lon=122.0,lat=31.0,n_particles=400,label='src')\n"
            "pf=build_probability_field(field,[src],duration_h=24.0,"
            "grid_res_deg=0.2,bbox=(121.0,124.5,30.0,33.5))\n"
            "import hashlib\n"
            "print(hashlib.md5(pf.prob.tobytes()).hexdigest())\n"
        )
        repo_root = Path(__file__).parent.parent
        digests = set()
        for seed in ("0", "18", "29"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert out.returncode == 0, out.stderr
            digests.add(out.stdout.strip())
        assert len(digests) == 1, f"概率场随 PYTHONHASHSEED 变化: {digests}"


class TestPreflight:
    """preflight — 区域定义校验 (离线, 不碰网络)"""

    def test_valid_region_passes(self):
        from flotsam_pipeline.preflight import validate_region
        from flotsam_pipeline.regions import get_region

        for key in ("yangtze", "pearl", "mekong"):
            assert validate_region(get_region(key)) == []

    def test_source_outside_bbox_flagged(self):
        from flotsam_pipeline.preflight import validate_region
        from flotsam_pipeline.regions import RegionSpec
        from flotsam_pipeline.models import ReleaseSource

        bad = RegionSpec(
            key="bad",
            name="bad",
            bbox=(120.0, 121.0, 30.0, 31.0),
            sources=[
                ReleaseSource(
                    lon=125.0, lat=30.5, strength=1.0, n_particles=100, label="外"
                )
            ],
            base_lon=120.5,
            base_lat=30.5,
        )
        errors = validate_region(bad)
        assert any("不在 bbox 内" in e for e in errors)

    def test_base_outside_bbox_flagged(self):
        from flotsam_pipeline.preflight import validate_region
        from flotsam_pipeline.regions import RegionSpec
        from flotsam_pipeline.models import ReleaseSource

        bad = RegionSpec(
            key="bad",
            name="bad",
            bbox=(120.0, 121.0, 30.0, 31.0),
            sources=[
                ReleaseSource(
                    lon=120.5, lat=30.5, strength=1.0, n_particles=100, label="内"
                )
            ],
            base_lon=130.0,
            base_lat=30.5,
        )
        errors = validate_region(bad)
        assert any("基地" in e for e in errors)

    def test_empty_sources_flagged(self):
        from flotsam_pipeline.preflight import validate_region
        from flotsam_pipeline.regions import RegionSpec

        bad = RegionSpec(
            key="bad",
            name="bad",
            bbox=(120.0, 121.0, 30.0, 31.0),
            sources=[],
            base_lon=120.5,
            base_lat=30.5,
        )
        errors = validate_region(bad)
        assert any("释放源" in e for e in errors)

    def test_invalid_bbox_flagged(self):
        from flotsam_pipeline.preflight import validate_region
        from flotsam_pipeline.regions import RegionSpec
        from flotsam_pipeline.models import ReleaseSource

        bad = RegionSpec(
            key="bad",
            name="bad",
            bbox=(121.0, 120.0, 30.0, 31.0),  # lon_min > lon_max
            sources=[
                ReleaseSource(
                    lon=120.5, lat=30.5, strength=1.0, n_particles=100, label="x"
                )
            ],
            base_lon=120.5,
            base_lat=30.5,
        )
        errors = validate_region(bad)
        assert any("经度" in e for e in errors)


class TestGdpDrifterFetch:
    """fetch_gdp_drifters — ERDDAP 查询格式与解析 (离线, monkeypatch 网络)"""

    def _mock_urlopen(self, monkeypatch, payload, captured):
        import urllib.request

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            import json

            return FakeResp(json.dumps(payload).encode("utf-8"))

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    def test_query_url_encodes_operators_no_parens(self, monkeypatch):
        """操作符 URL 编码 (%3E%3D), 无括号, time 为秒."""
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": []}}, captured)
        fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 1.7e9, 1.7e9 + 86400)
        url = captured["url"]
        assert "%3E%3D" in url and "%3C%3D" in url  # >= <= 已编码
        assert ">=" not in url and "<=" not in url  # 无原始操作符
        assert "(" not in url.split("?")[1]  # 约束无括号
        assert "time%3E%3D1700000000" in url  # 秒, 非天

    def test_parses_iso_time_and_groups_tracks(self, monkeypatch):
        """ISO-8601 时间解析 + 按 ID 分组为轨迹."""
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        rows = []
        for i in range(25):  # 一条浮标 25 个点 (>= min_track_points=20)
            rows.append(
                ["123", f"2024-06-01T{i % 24:02d}:00:00Z", 30.0 + i * 0.01, 122.0]
            )
        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": rows}}, captured)
        tracks = fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9)
        assert len(tracks) == 1
        t = tracks[0]
        assert t.drifter_id == "123"
        assert len(t.time) == 25
        # ISO 2024-06-01T00:00:00Z = 1717200000
        assert abs(t.time.min() - 1717200000.0) < 1.0
        assert np.all(np.diff(t.time) >= 0)  # 按时间排序

    def test_short_tracks_filtered(self, monkeypatch):
        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        rows = [["9", "2024-06-01T00:00:00Z", 30.0, 122.0]] * 5  # 仅 5 点
        captured = {}
        self._mock_urlopen(monkeypatch, {"table": {"rows": rows}}, captured)
        tracks = fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9)
        assert tracks == []

    def test_http_404_returns_empty(self, monkeypatch):
        """ERDDAP 无匹配返回 404 → 空列表 (非异常)."""
        import urllib.error
        import urllib.request

        from flotsam_pipeline.external_validation import fetch_gdp_drifters

        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 404, "no match", {}, None)

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert fetch_gdp_drifters(120.0, 126.0, 29.0, 33.5, 0.0, 2e9) == []


class TestHycomHistorical:
    """fetch_hycom_historical — GLBy0.08 历史存档 (离线, monkeypatch)"""

    def _fake_dataset(self):
        import xarray as xr

        time = xr.DataArray(
            np.array([0.0, 3.0, 6.0]),
            dims="time",
            attrs={"units": "hours since 2024-06-01 00:00:00"},
        )
        u = np.zeros((3, 2, 2, 2))
        ds = xr.Dataset(
            {
                "water_u": (["time", "depth", "lat", "lon"], u),
                "water_v": (["time", "depth", "lat", "lon"], u.copy()),
            },
            coords={
                "time": time,
                "depth": [0.0, 2.0],
                "lat": [30.0, 31.0],
                "lon": [122.0, 123.0],
            },
        )
        return ds

    def test_out_of_window_raises(self, monkeypatch):
        """start_unix 超出存档窗口 → RuntimeError."""
        import flotsam_pipeline.hycom_currents as hc

        monkeypatch.setattr(hc.xr, "open_dataset", lambda *a, **k: self._fake_dataset())
        with pytest.raises(RuntimeError, match="超出 GLBy0.08 存档窗口"):
            hc.fetch_hycom_historical(122.0, 123.0, 30.0, 31.0, 0.0, 6.0)

    def test_cache_hit_skips_network(self, monkeypatch, tmp_path):
        """缓存命中时不打开远端数据集."""
        import flotsam_pipeline.hycom_currents as hc

        # 预写缓存文件
        out = xr.Dataset(
            {
                "U": (["time", "lat", "lon"], np.zeros((2, 2, 2))),
                "V": (["time", "lat", "lon"], np.zeros((2, 2, 2))),
            },
            coords={
                "lon": [122.0, 123.0],
                "lat": [30.0, 31.0],
                "time": pd.date_range("2024-06-01", periods=2, freq="3h").values,
            },
        )
        cache = tmp_path / "glby_122.00_123.00_30.00_31.00_1717200000_6h.nc"
        out.to_netcdf(cache)

        real_open = hc.xr.open_dataset

        def guarded_open(path, **kwargs):
            if "dodsC" in str(path):
                raise AssertionError("缓存命中时不应访问网络")
            return real_open(path, **kwargs)

        monkeypatch.setattr(hc.xr, "open_dataset", guarded_open)
        result = hc.fetch_hycom_historical(
            122.0,
            123.0,
            30.0,
            31.0,
            1717200000.0,
            6.0,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert "U" in result


class TestValidationCampaign:
    """validation_campaign — 统计与报告渲染 (离线, 不碰网络)"""

    def _results(self):
        from flotsam_pipeline.external_validation import ValidationResult

        return [
            ValidationResult("a", 24.0, 10.0, 50.0, 0.8, (0, 0), (0, 0)),
            ValidationResult("b", 24.0, 20.0, 40.0, 0.5, (0, 0), (0, 0)),
            ValidationResult("c", 24.0, 30.0, 2.0, -14.0, (0, 0), (0, 0)),  # 近静止
        ]

    def _campaign_result(self):
        from flotsam_pipeline.validation_campaign import Campaign, CampaignResult

        camp = Campaign(
            key="test",
            name="测试海域",
            bbox=(120.0, 125.0, 30.0, 33.0),
            start="2024-06-01",
        )
        cr = CampaignResult(campaign=camp, n_drifters=3)
        cr.currents_only = self._results()
        return cr

    def test_median_skill_robust_to_near_stationary(self):
        """近静止浮标 (skill→−∞) 拉低均值但不影响中位."""
        cr = self._campaign_result()
        _, mean_skill, _ = cr.co_stats
        assert mean_skill < 0  # 均值被 -14 拖负
        assert cr.co_median_skill == pytest.approx(0.5)  # 中位稳健

    def test_empty_result_stats_nan(self):
        from flotsam_pipeline.validation_campaign import Campaign, CampaignResult

        camp = Campaign(key="e", name="空", bbox=(0, 1, 0, 1), start="2024-01-01")
        cr = CampaignResult(campaign=camp, n_drifters=0)
        sep, skill, pos = cr.co_stats
        assert np.isnan(sep) and np.isnan(skill) and np.isnan(pos)
        assert np.isnan(cr.co_median_skill)

    def test_report_renders_median_and_detail(self):
        from flotsam_pipeline.validation_campaign import render_campaign_report

        md = render_campaign_report([self._campaign_result()], forecast_h=24.0)
        assert "中位技巧" in md
        assert "逐浮标明细" in md
        assert "| a |" in md
        assert "近静止" in md or "分母" in md  # 方法论注释

    def test_report_handles_error_campaign(self):
        from flotsam_pipeline.validation_campaign import (
            Campaign,
            CampaignResult,
            render_campaign_report,
        )

        camp = Campaign(
            key="bad", name="失败海域", bbox=(0, 1, 0, 1), start="2024-01-01"
        )
        cr = CampaignResult(campaign=camp, n_drifters=0, error="无浮标")
        md = render_campaign_report([cr])
        assert "无浮标" in md

    def test_campaigns_in_glby_window(self):
        """所有预置战役的窗口落在 GLBy0.08 存档 (2018-12 ~ 2024-09) 内."""
        from flotsam_pipeline.validation_campaign import CAMPAIGNS

        for key, c in CAMPAIGNS.items():
            start = pd.Timestamp(c.start)
            end = start + pd.Timedelta(days=c.days)
            assert start >= pd.Timestamp("2018-12-04"), f"{key}: 早于存档起点"
            assert end <= pd.Timestamp("2024-09-05"), f"{key}: 晚于存档终点"


class TestEstuarySelfcheck:
    """run_estuary_selfcheck — 目标河口合成孪生自洽性检查 (离线)"""

    def test_selfcheck_runs_offline(self, monkeypatch):
        """monkeypatch 流场后离线可跑, 返回每区域验证结果."""
        import flotsam_pipeline.validation_campaign as vc

        field = make_current_field()
        monkeypatch.setattr(vc, "CACHE_DIR", None)
        import flotsam_pipeline.hycom_currents as hc

        monkeypatch.setattr(
            hc,
            "load_current_field",
            lambda source="hycom", bbox=None, **kw: (field, "mock"),
        )
        # 也 patch validation_campaign 内部 import 的 load_current_field
        out = vc.run_estuary_selfcheck(
            region_keys=["yangtze"], forecast_h=12.0, n_drifters=6, verbose=False
        )
        assert "yangtze" in out
        # 均匀流场下合成孪生应产生有效验证结果
        assert len(out["yangtze"]) > 0
        for r in out["yangtze"]:
            assert np.isfinite(r.separation_km)

    def test_selfcheck_default_regions(self):
        """默认检查 yangtze + pearl."""
        import flotsam_pipeline.validation_campaign as vc
        import inspect

        src = inspect.getsource(vc.run_estuary_selfcheck)
        assert "yangtze" in src and "pearl" in src


class TestLeadtimeStudy:
    """run_leadtime_study — 预报时长敏感性 (离线, monkeypatch 网络)"""

    def test_leadtime_study_offline(self, monkeypatch):
        """monkeypatch 浮标+流场后离线可跑, 返回各 lead time 结果."""
        import flotsam_pipeline.validation_campaign as vc
        from flotsam_pipeline.external_validation import DrifterTrack

        # 合成一条 96h 轨迹 (足够 72h lead)
        t0 = 1717200000.0
        n = 49  # 每 2h 一个点
        track = DrifterTrack(
            drifter_id="lt1",
            time=t0 + np.arange(n) * 7200.0,
            lon=130.0 + np.arange(n) * 0.02,
            lat=32.0 + np.arange(n) * 0.01,
            meta={"source": "mock"},
        )
        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: [track])

        field = make_current_field()
        import flotsam_pipeline.hycom_currents as hc

        # 构造覆盖轨迹的 mock 历史流场 Dataset
        import xarray as xr

        lon = np.linspace(128, 134, 31)
        lat = np.linspace(30, 35, 31)
        times = pd.date_range("2024-06-01", periods=49, freq="2h").values
        U = np.full((49, 31, 31), 0.3)
        V = np.full((49, 31, 31), 0.1)
        ds = xr.Dataset(
            {"U": (["time", "lat", "lon"], U), "V": (["time", "lat", "lon"], V)},
            coords={"lon": lon, "lat": lat, "time": times},
        )
        monkeypatch.setattr(vc, "fetch_hycom_historical", lambda *a, **k: ds)

        camp = vc.Campaign(
            key="lt",
            name="leadtime测试",
            bbox=(128.0, 134.0, 30.0, 35.0),
            start="2024-06-01",
            days=7,
        )
        out = vc.run_leadtime_study(camp, lead_times_h=[24.0, 48.0], verbose=False)
        assert set(out.keys()) == {24.0, 48.0}
        # 均匀流场下两个 lead time 都应有有效结果
        assert len(out[24.0]) >= 1
        assert len(out[48.0]) >= 1
        # 更长 lead → 分离距离更大 (均匀流场下近似线性)
        sep24 = out[24.0][0].separation_km
        sep48 = out[48.0][0].separation_km
        assert sep48 > sep24

    def test_leadtime_study_no_drifters_returns_empty(self, monkeypatch):
        import flotsam_pipeline.validation_campaign as vc

        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: [])
        camp = vc.Campaign(key="e", name="空", bbox=(0, 1, 0, 1), start="2024-01-01")
        assert vc.run_leadtime_study(camp, verbose=False) == {}


# ============================================================
# Wave AA — windage 敏感性扫描 (离线合成核心 + monkeypatch 编排)
# ============================================================
class TestWindageSweep:
    """sweep_windage / run_windage_sweep / render_windage_report.

    方向性数值已探针预验证 (2026-08-23): 均匀流场 0.3E+0.1N m/s + 恒定
    北风 −8 m/s, 24h 终点纬度偏移随 windage 严格线性 (0.5%→−0.0312°,
    1%→−0.0623°, 5%→−0.3117°), 与 −8m/s×24h×windage/111km 解析一致.
    """

    WINDAGES = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]

    @staticmethod
    def _wind_fn(lat, lon, t):
        """恒定北风 −8 m/s (与探针一致)."""
        return np.array([0.0]), np.array([-8.0])

    def _twin_tracks(self, field, w_true, n=6, forecast_h=24.0):
        """以 windage=w_true + 恒定风生成"真值"轨迹 (无扩散, 确定性).

        生成时长取 forecast_h × 1.5 — 真实浮标轨迹总比预报窗更长, 且
        save_every 会丢掉末点, 须留余量保证 t_end−t_start ≥ forecast_h.
        """
        from flotsam_pipeline.external_validation import DrifterTrack
        from flotsam_pipeline.numpy_advector import advect_2d

        t0 = float(pd.Timestamp("2000-01-01").timestamp())
        duration_h = forecast_h * 1.5
        n_steps = int(duration_h * 3600 / 1800.0)
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.full(n, 122.5)),
                "lat": ("p_id", 31.0 + 0.3 * np.arange(n)),
                "release_date": (
                    "p_id",
                    np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                ),
            },
            coords={"p_id": np.arange(n, dtype=np.int64)},
        )
        out = advect_2d(
            field=field,
            p0=p0,
            start_time=t0,
            dt=1800.0,
            num_timesteps=n_steps,
            save_every=2,
            advection_scheme="taylor2",
            eddy_diffusivity=0.0,
            seed=0,
            windage=w_true,
            wind_uv_fn=self._wind_fn,
        )
        times = t0 + np.arange(out.lon.shape[1]) * 3600.0
        return [
            DrifterTrack(
                drifter_id=f"twin-{i}",
                time=times,
                lon=out.lon.values[i],
                lat=out.lat.values[i],
                meta={"synthetic": True},
            )
            for i in range(n)
        ]

    def test_sweep_structure_and_determinism(self):
        """返回 dict 含全部 windage 键; 各档有效浮标数一致; 两次调用逐位一致."""
        from flotsam_pipeline.validation_campaign import sweep_windage

        field = make_current_field()
        tracks = self._twin_tracks(field, w_true=0.02)
        out1 = sweep_windage(
            field, tracks, self.WINDAGES, forecast_h=24.0, wind_uv_fn=self._wind_fn
        )
        assert set(out1.keys()) == set(self.WINDAGES)
        counts = {len(v) for v in out1.values()}
        assert counts == {len(tracks)}  # 确定性平流无失败, 各档样本一致
        out2 = sweep_windage(
            field, tracks, self.WINDAGES, forecast_h=24.0, wind_uv_fn=self._wind_fn
        )
        for w in self.WINDAGES:
            for r1, r2 in zip(out1[w], out2[w]):
                assert r1.separation_km == pytest.approx(r2.separation_km, abs=1e-12)
                assert r1.skill == pytest.approx(r2.skill, abs=1e-12)

    def test_sweep_twin_recovers_true_windage(self):
        """孪生恢复: 真值以 w_true=2% 生成 → 中位技巧在 w_true 严格最大,
        随 |w − w_true| 单调下降 (V 形), best = 0.02."""
        from flotsam_pipeline.validation_campaign import sweep_windage

        field = make_current_field()
        tracks = self._twin_tracks(field, w_true=0.02)
        out = sweep_windage(
            field, tracks, self.WINDAGES, forecast_h=24.0, wind_uv_fn=self._wind_fn
        )
        med = {w: float(np.median([r.skill for r in out[w]])) for w in self.WINDAGES}
        assert med[0.02] == pytest.approx(1.0, abs=1e-6)  # 完全命中真值机制
        for w in [0.0, 0.005, 0.01, 0.03, 0.05]:
            assert med[w] < med[0.02]
        # 与 0.02 的距离越大技巧越低 (逐档单调)
        assert med[0.01] > med[0.0]
        assert med[0.03] > med[0.05]
        best = max(med, key=med.get)
        assert best == pytest.approx(0.02)

    def test_sweep_no_wind_fn_all_windages_identical(self):
        """退化: wind_uv_fn=None → 风漂项未激活, 各档结果逐位一致."""
        from flotsam_pipeline.validation_campaign import sweep_windage

        field = make_current_field()
        tracks = self._twin_tracks(field, w_true=0.02)
        out = sweep_windage(
            field, tracks, self.WINDAGES, forecast_h=24.0, wind_uv_fn=None
        )
        base = [r.separation_km for r in out[0.0]]
        for w in self.WINDAGES[1:]:
            got = [r.separation_km for r in out[w]]
            assert got == pytest.approx(base, abs=1e-12)

    def test_run_windage_sweep_offline(self, monkeypatch):
        """monkeypatch 浮标/流场/风后离线可跑; best_windage 恢复真值;
        wind_source 如实记录."""
        import flotsam_pipeline.validation_campaign as vc

        field = make_current_field()
        tracks = self._twin_tracks(field, w_true=0.02)
        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: tracks)

        lon = np.linspace(120, 125, 31)
        lat = np.linspace(29, 34, 31)
        times = pd.date_range("2000-01-01", periods=5, freq="D").values
        ds = xr.Dataset(
            {
                "U": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((31, 31), 0.3)[:, :, None], 5, axis=2),
                ),
                "V": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((31, 31), 0.1)[:, :, None], 5, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        monkeypatch.setattr(vc, "fetch_hycom_historical", lambda *a, **k: ds)
        monkeypatch.setattr(
            vc,
            "get_wind_uv_fn",
            lambda *a, **k: (self._wind_fn, "era5"),
        )

        camp = vc.Campaign(
            key="aa",
            name="windage测试",
            bbox=(120.0, 125.0, 29.0, 34.0),
            start="2024-06-01",
            days=7,
        )
        res = vc.run_windage_sweep(camp, windages=self.WINDAGES, verbose=False)
        assert res.error is None
        assert res.n_drifters == len(tracks)
        assert set(res.results.keys()) == set(self.WINDAGES)
        assert res.wind_source == "era5"
        assert res.best_windage == pytest.approx(0.02)
        assert res.median_skills[0.02] == pytest.approx(1.0, abs=1e-6)

    def test_run_windage_sweep_no_drifters(self, monkeypatch):
        import flotsam_pipeline.validation_campaign as vc

        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: [])
        camp = vc.Campaign(key="e", name="空", bbox=(0, 1, 0, 1), start="2024-01-01")
        res = vc.run_windage_sweep(camp, verbose=False)
        assert res.error is not None
        assert res.results == {}

    def test_run_windage_sweep_wind_failure_degrades(self, monkeypatch):
        """ERA5 失败 → 降级: wind_source=None, 扫描仍完成 (各档同纯洋流)."""
        import flotsam_pipeline.validation_campaign as vc

        def boom(*a, **k):
            raise RuntimeError("网络不可用")

        field = make_current_field()
        tracks = self._twin_tracks(field, w_true=0.0)  # 纯洋流真值
        monkeypatch.setattr(vc, "fetch_gdp_drifters", lambda *a, **k: tracks)

        lon = np.linspace(120, 125, 31)
        lat = np.linspace(29, 34, 31)
        times = pd.date_range("2000-01-01", periods=5, freq="D").values
        ds = xr.Dataset(
            {
                "U": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((31, 31), 0.3)[:, :, None], 5, axis=2),
                ),
                "V": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((31, 31), 0.1)[:, :, None], 5, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        monkeypatch.setattr(vc, "fetch_hycom_historical", lambda *a, **k: ds)
        monkeypatch.setattr(vc, "get_wind_uv_fn", boom)

        camp = vc.Campaign(
            key="aa2",
            name="降级测试",
            bbox=(120.0, 125.0, 29.0, 34.0),
            start="2024-06-01",
            days=7,
        )
        res = vc.run_windage_sweep(camp, windages=self.WINDAGES, verbose=False)
        assert res.error is None  # 风失败不崩
        assert res.wind_source is None
        # 无风 → 各档技巧逐位一致, best 取首档 0.0
        skills = [res.median_skills[w] for w in self.WINDAGES]
        assert all(s == pytest.approx(skills[0]) for s in skills)
        assert res.best_windage == pytest.approx(0.0)

    def _sweep_result(self):
        from flotsam_pipeline.validation_campaign import (
            Campaign,
            WindageSweepResult,
        )

        camp = Campaign(
            key="k", name="测试海域", bbox=(120, 125, 29, 34), start="2024-06-01"
        )
        # 完整 6 档网格 → 表头含 0.5%/1%/2%/3%/5% 全部列
        skills_by_w = {
            0.0: 0.30,
            0.005: 0.55,
            0.01: 0.75,
            0.02: 0.90,
            0.03: 0.40,
            0.05: -0.10,
        }
        results = {w: self._results_for(s) for w, s in skills_by_w.items()}
        return WindageSweepResult(
            campaign=camp,
            n_drifters=3,
            results=results,
            best_windage=0.02,
            wind_source="era5",
        )

    @staticmethod
    def _results_for(skill):
        from flotsam_pipeline.external_validation import ValidationResult

        return [
            ValidationResult(f"d{i}", 24.0, 10.0, 50.0, skill, (0, 0), (0, 0))
            for i in range(3)
        ]

    def test_render_windage_report(self):
        from flotsam_pipeline.validation_campaign import render_windage_report

        md = render_windage_report([self._sweep_result()], forecast_h=24.0)
        assert "windage" in md
        assert "测试海域" in md
        assert "0.5%" in md and "2%" in md and "5%" in md  # windage 列
        assert "最优" in md  # 最优 windage 列
        assert "浮标" in md and "塑料" in md  # honest boundary: 浮标≠塑料

    def test_render_windage_report_handles_error(self):
        from flotsam_pipeline.validation_campaign import (
            Campaign,
            WindageSweepResult,
            render_windage_report,
        )

        camp = Campaign(
            key="bad", name="失败海域", bbox=(0, 1, 0, 1), start="2024-01-01"
        )
        res = WindageSweepResult(
            campaign=camp,
            n_drifters=0,
            results={},
            best_windage=None,
            wind_source=None,
            error="无浮标",
        )
        md = render_windage_report([res])
        assert "无浮标" in md

    def test_render_windage_figure(self, tmp_path):
        """案例图离线渲染: 文件存在且非空; 错误战役被跳过不崩."""
        from flotsam_pipeline.validation_campaign import (
            Campaign,
            WindageSweepResult,
            render_windage_figure,
        )

        good = self._sweep_result()
        bad_camp = Campaign(
            key="bad", name="失败海域", bbox=(0, 1, 0, 1), start="2024-01-01"
        )
        bad = WindageSweepResult(
            campaign=bad_camp,
            n_drifters=0,
            results={},
            best_windage=None,
            wind_source=None,
            error="无浮标",
        )
        out = tmp_path / "fig.png"
        got = render_windage_figure([good, bad], out, forecast_h=24.0)
        assert got == out
        assert out.exists() and out.stat().st_size > 1000

    def test_default_windage_grid(self):
        """默认扫描档位 = 任务书规格 0/0.5%/1%/2%/3%/5%."""
        import flotsam_pipeline.validation_campaign as vc

        assert vc.DEFAULT_WINDAGES == [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]


# ============================================================
# Wave AB — OSPAR 海滩垃圾数据接入 (beach_litter_io)
# ============================================================
class TestBeachLitterIO:
    """parse_ospar_wfs / BeachLitterSurvey / aggregate_by_beach / fetch.

    夹具按 OSPAR ODIMS WFS 实测结构构造 (2026-08-23 探针:
    ospar_marine_litter_2024_02_001 图层, 174 属性, 71 个 Plastic__*
    计数字段, 几何 MultiLineString [lon, lat], 日期 DD/MM/YYYY).
    """

    @staticmethod
    def _feature(
        beach_id="DE001",
        lon=8.283,
        lat=54.791,
        date="18/01/2024",
        period=1,
        plastic=None,
        extra=None,
    ):
        props = {
            "RefNo": 1,
            "Beach_ID": beach_id,
            "Beach_name": "Sylt (island)",
            "Country": "Germany",
            "Region": "3. Southern North Sea",
            "Survey_ID": 100,
            "Survey_dat": date,
            "Period": period,
            # 塑料分类计数 (真实字段名前缀 Plastic__)
            "Plastic__Y": 0,
            "Plastic__6": 29,
            "Plastic_20": 30,
            "Plastic_35": 58,
            # 非塑料类别 — 不得计入 plastic_items
            "Rubber__Ba": 2,
            "Wood__Othe": 15,
            "Metal__Oth": 0,
            "Glass__Bot": 0,
            "Paper__Bag": 0,
        }
        if plastic is not None:
            props.update(plastic)
        if extra is not None:
            props.update(extra)
        return {
            "type": "Feature",
            "geometry": {
                "type": "MultiLineString",
                "coordinates": [[[lon, lat], [lon, lat + 0.001]]],
            },
            "properties": props,
        }

    def _fc(self, features):
        return {"type": "FeatureCollection", "features": features}

    def test_parse_basic_fields(self):
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        surveys = parse_ospar_wfs(self._fc([self._feature()]))
        assert len(surveys) == 1
        s = surveys[0]
        assert s.beach_id == "DE001"
        assert s.country == "Germany"
        assert s.region == "3. Southern North Sea"
        assert s.lon == pytest.approx(8.283)
        assert s.lat == pytest.approx(54.791)
        assert s.survey_date == "2024-01-18"  # DD/MM/YYYY → ISO
        assert s.period == 1

    def test_plastic_items_sums_only_plastic_categories(self):
        """plastic_items = 71 个 Plastic__* 计数求和; 橡胶/木/金属不计入."""
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        s = parse_ospar_wfs(self._fc([self._feature()]))[0]
        # 0 + 29 + 30 + 58 = 117 (Rubber 2 / Wood 15 不计入)
        assert s.plastic_items == 117
        assert s.items_per_100m == pytest.approx(117.0)  # 单元即 100m

    def test_parse_skips_invalid_features(self):
        """无几何 / 无日期 / 经纬度缺失的特征被跳过, 不崩."""
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        no_geom = self._feature(beach_id="X1")
        no_geom["geometry"] = None
        no_date = self._feature(beach_id="X2")
        no_date["properties"]["Survey_dat"] = ""
        bad_coord = self._feature(beach_id="X3")
        bad_coord["geometry"]["coordinates"] = []
        good = self._feature(beach_id="OK")
        surveys = parse_ospar_wfs(self._fc([no_geom, no_date, bad_coord, good]))
        assert [s.beach_id for s in surveys] == ["OK"]

    def test_parse_empty_collection(self):
        from flotsam_pipeline.beach_litter_io import parse_ospar_wfs

        assert parse_ospar_wfs(self._fc([])) == []

    def test_aggregate_by_beach(self):
        """同海滩多单元/多次调查 → 平均 items/100m + 调查次数 + 坐标均值."""
        from flotsam_pipeline.beach_litter_io import (
            aggregate_by_beach,
            parse_ospar_wfs,
        )

        zero = {"Plastic__Y": 0, "Plastic_20": 0, "Plastic_35": 0}
        f1 = self._feature(
            beach_id="DE001", plastic={**zero, "Plastic__6": 100}
        )  # 总 100
        f2 = self._feature(
            beach_id="DE001",
            date="18/04/2024",
            period=2,
            plastic={**zero, "Plastic__6": 200},
        )  # 总 200
        f3 = self._feature(
            beach_id="NL001", lon=4.5, lat=52.0, plastic={**zero, "Plastic__6": 50}
        )  # 总 50
        agg = aggregate_by_beach(parse_ospar_wfs(self._fc([f1, f2, f3])))
        assert set(agg) == {"DE001", "NL001"}
        de = agg["DE001"]
        assert de["n_surveys"] == 2
        assert de["mean_items_per_100m"] == pytest.approx(150.0)
        assert de["max_items_per_100m"] == pytest.approx(200.0)
        assert agg["NL001"]["n_surveys"] == 1
        assert agg["NL001"]["mean_items_per_100m"] == pytest.approx(50.0)

    def test_fetch_ospar_beach_litter_online(self):
        """在线拉 OSPAR ODIMS WFS (免登录); 不可达时 skip — 离线基线不受影响.

        实测锚点 (2026-08-23 探针): ospar_marine_litter_2024_02_001 图层
        Southern North Sea 94 单元 / 25 海滩, DE001 (Sylt) 四季齐全.
        """
        from flotsam_pipeline.beach_litter_io import fetch_ospar_beach_litter

        try:
            surveys = fetch_ospar_beach_litter(
                layer_name="ospar_marine_litter_2024_02_001",
                region="3. Southern North Sea",
                timeout=60,
            )
        except (RuntimeError, OSError) as e:
            pytest.skip(f"OSPAR ODIMS 不可达 (离线): {e}")
        assert len(surveys) >= 50  # 探针实测 94 单元
        assert all(s.region == "3. Southern North Sea" for s in surveys)
        assert all(s.plastic_items >= 0 for s in surveys)
        assert any(s.beach_id == "DE001" for s in surveys)
        de001 = [s for s in surveys if s.beach_id == "DE001"]
        assert len(de001) >= 3  # 探针实测 DE001 四季序列


# ============================================================
# Wave AB — 搁浅风险场 vs 观测评分核心 (beaching_validation)
# ============================================================
class TestBeachingValidation:
    """beaching_risk_by_segment / score_beaching_vs_litter.

    方向性场景 (先探针预验证再断言): 东海岸 (lon>123 陆地 NaN) +
    东向流 u=0.5 + 经向收敛流 v=−0.3·(lat−31.5)/1.5 → 粒子向 lat=31.5
    汇聚并搁浅, 含 31.5 的岸段计数严格高于南北段.
    """

    def _converging_coast_field(self):
        """东海岸 + 东向流 + 向 lat=31.5 的经向收敛."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.8)
        V = -0.3 * (LAT - 31.5) / 1.5
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    @staticmethod
    def _segments():
        """东海岸三段 (北/中/南), 中段含收敛纬度 31.5."""
        return [
            {
                "id": "north",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 32.5,
                "lat_max": 34.0,
            },
            {
                "id": "mid",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 30.5,
                "lat_max": 32.5,
            },
            {
                "id": "south",
                "lon_min": 122.5,
                "lon_max": 125.0,
                "lat_min": 29.0,
                "lat_max": 30.5,
            },
        ]

    def test_directionality_convergence_segment_dominates(self):
        """孪生方向性: 收敛纬度所在岸段搁浅计数严格最高."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert res["n_beached"] > 0
        assert counts["mid"] > counts["north"]
        assert counts["mid"] > counts["south"]
        # 收敛强: 中段占绝对多数 (探针预验证 80%)
        assert counts["mid"] > 0.6 * res["n_beached"]

    def test_conservation_ledger(self):
        """守恒: 搁浅 + 漂浮 + 出界 == 释放总数 (复用 W10 账本)."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=200,
            p_beach=0.5,
            seed=7,
        )
        assert (
            res["n_beached"] + res["n_floating"] + res["n_exited"]
            == res["n_released"]
            == 200
        )
        assert res["ledger_ok"] is True
        # 段内计数 + outside == 总搁浅
        seg_sum = sum(v for k, v in res["counts"].items() if k != "outside")
        assert seg_sum + res["counts"]["outside"] == res["n_beached"]

    def test_no_land_zero_beaching(self):
        """退化: 无陆地掩码场 → 全段计数 0."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (
                    ["lat", "lon", "time"],
                    np.repeat(np.full((51, 51), 0.3)[:, :, None], 3, axis=2),
                ),
                "V": (
                    ["lat", "lon", "time"],
                    np.repeat(np.zeros((51, 51))[:, :, None], 3, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        res = beaching_risk_by_segment(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=48.0,
            n_particles=100,
            p_beach=1.0,
            seed=1,
        )
        assert res["n_beached"] == 0
        assert all(v == 0 for v in res["counts"].values())

    def test_determinism(self):
        """同 seed 两次调用逐位一致."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_segment,
        )

        field = self._converging_coast_field()
        kw = dict(
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            segments=self._segments(),
            duration_h=96.0,
            n_particles=150,
            p_beach=0.7,
            seed=99,
        )
        r1 = beaching_risk_by_segment(field, **kw)
        r2 = beaching_risk_by_segment(field, **kw)
        assert r1["counts"] == r2["counts"]
        assert r1["n_beached"] == r2["n_beached"]

    def test_score_spearman_perfect_and_reversed(self):
        """评分: 完全一致排序 → rho=1; 反向 → −1; 样本数如实."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        model = {"a": 10, "b": 20, "c": 30, "d": 40}
        obs_same = {"a": 5.0, "b": 15.0, "c": 25.0, "d": 35.0}
        s1 = score_beaching_vs_litter(model, obs_same)
        assert s1["spearman_rho"] == pytest.approx(1.0, abs=1e-12)
        assert s1["n_common"] == 4

        obs_rev = {"a": 40.0, "b": 30.0, "c": 20.0, "d": 10.0}
        s2 = score_beaching_vs_litter(model, obs_rev)
        assert s2["spearman_rho"] == pytest.approx(-1.0, abs=1e-12)

    def test_score_pvalue_present_and_sane(self):
        """p 值: 强相关 p 小, 弱相关 p 大; 样本不足 → p=None."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        # 强单调相关 (n=12) → p 应小
        model = {f"s{i}": i for i in range(12)}
        obs = {f"s{i}": float(i) + 0.1 for i in range(12)}
        s = score_beaching_vs_litter(model, obs)
        assert s["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert s["p_value"] is not None
        assert s["p_value"] < 0.01

        # 弱/无相关 → p 大
        obs_shuffled = {f"s{i}": float((i * 5) % 12) for i in range(12)}
        s2 = score_beaching_vs_litter(model, obs_shuffled)
        assert s2["p_value"] is not None
        assert 0.0 <= s2["p_value"] <= 1.0

        # 样本不足 → p=None
        s3 = score_beaching_vs_litter({"a": 1, "b": 2}, {"a": 1.0, "b": 2.0})
        assert s3["p_value"] is None

    def test_score_common_segments_only(self):
        """只对共同段评分; outside/缺失段不参与; 样本不足 → rho=None."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        model = {"a": 10, "b": 20, "outside": 99}
        obs = {"a": 1.0, "b": 2.0, "zz": 5.0}
        s = score_beaching_vs_litter(model, obs)
        assert s["n_common"] == 2
        assert s["spearman_rho"] is None  # n<3 样本不足, 诚实返回 None

        model3 = {"a": 10, "b": 20, "c": 30, "outside": 99}
        obs3 = {"a": 3.0, "b": 2.0, "c": 1.0}
        s3 = score_beaching_vs_litter(model3, obs3)
        assert s3["n_common"] == 3
        assert s3["spearman_rho"] == pytest.approx(-1.0, abs=1e-12)

    def test_score_honest_boundary_present(self):
        """评分结果携带诚实边界 (存量≠增量 / 相对排序非绝对量)."""
        from flotsam_pipeline.beaching_validation import (
            score_beaching_vs_litter,
        )

        s = score_beaching_vs_litter(
            {"a": 1, "b": 2, "c": 3}, {"a": 1.0, "b": 2.0, "c": 3.0}
        )
        assert "honest_boundary" in s
        assert "存量" in s["honest_boundary"] or "stock" in s["honest_boundary"]

    def test_beaching_risk_by_beach_nearest_assignment(self):
        """点海滩最近邻分配: 收敛纬度处的海滩计数严格最高 (探针 57%)."""
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_beach,
        )

        field = self._converging_coast_field()
        # 3 个沿海点海滩 (lon=122.9 恰在陆地掩码 lon>123 的海上侧)
        beaches = [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]
        res = beaching_risk_by_beach(
            field,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            beaches=beaches,
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert res["n_beached"] > 0
        assert counts["B_mid"] > counts["B_south"]
        assert counts["B_mid"] > counts["B_north"]
        # 收敛强: 中海滩占多数 (探针预验证 57%)
        assert counts["B_mid"] > 0.4 * res["n_beached"]
        # 守恒: 逐海滩计数和 == 总搁浅 (最近邻全覆盖, 无 outside)
        assert sum(counts.values()) == res["n_beached"]

    def test_beaching_risk_by_beach_determinism(self):
        from flotsam_pipeline.beaching_validation import (
            beaching_risk_by_beach,
        )

        field = self._converging_coast_field()
        beaches = [{"id": f"B{i}", "lon": 122.9, "lat": 30.0 + i} for i in range(4)]
        kw = dict(
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            beaches=beaches,
            duration_h=96.0,
            n_particles=150,
            p_beach=0.8,
            seed=5,
        )
        r1 = beaching_risk_by_beach(field, **kw)
        r2 = beaching_risk_by_beach(field, **kw)
        assert r1["counts"] == r2["counts"]
        assert r1["n_beached"] == r2["n_beached"]

    def test_run_beaching_validation_end_to_end(self):
        """战役核心: 模型逐海滩计数 vs 观测 items/100m → Spearman.

        构造观测与模型排序一致 → rho≈1; 反向观测 → rho≈−1.
        """
        from flotsam_pipeline.beaching_validation import (
            run_beaching_validation,
        )

        field = self._converging_coast_field()
        beaches = [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]
        # 先跑一次拿模型计数, 再据此构造一致/反向观测
        res = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items={},
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        counts = res["counts"]
        assert counts["B_mid"] == max(counts.values())

        # 观测与模型排序一致 (中海滩最多)
        obs_same = {k: float(v) + 1.0 for k, v in counts.items()}
        res_same = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items=obs_same,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        assert res_same["score"]["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert res_same["score"]["n_common"] == 3

        # 反向观测
        obs_rev = {k: float(max(counts.values()) - v) + 1.0 for k, v in counts.items()}
        res_rev = run_beaching_validation(
            field,
            beaches=beaches,
            observed_items=obs_rev,
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
        )
        assert res_rev["score"]["spearman_rho"] == pytest.approx(-1.0, abs=1e-9)
        # 诚实边界透传
        assert "honest_boundary" in res_same["score"]


# ============================================================
# Wave AB — OSPAR 真实战役编排 (run_ospar_beaching_campaign)
# ============================================================
class TestOsparBeachingCampaign:
    """run_ospar_beaching_campaign / render_beaching_report / figure.

    离线 monkeypatch OSPAR 拉取 + HYCOM 流场, 验证编排链路; 真实战役
    需网络 (OSPAR + HYCOM), 不可达时 skip.
    """

    def _converging_coast_field(self):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.8)
        V = -0.3 * (LAT - 31.5) / 1.5
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _fake_beaches(self):
        return [
            {"id": "B_south", "lon": 122.9, "lat": 30.0},
            {"id": "B_mid", "lon": 122.9, "lat": 31.5},
            {"id": "B_north", "lon": 122.9, "lat": 33.0},
        ]

    def test_campaign_offline_orchestration(self, monkeypatch):
        """monkeypatch OSPAR + HYCOM 后离线可跑; 结构齐全; 守恒."""
        import flotsam_pipeline.beaching_validation as bv

        from flotsam_pipeline.beach_litter_io import BeachLitterSurvey

        surveys = [
            BeachLitterSurvey(
                beach_id="B_south",
                beach_name="s",
                country="X",
                region="R",
                lon=122.9,
                lat=30.0,
                survey_date="2024-06-01",
                period=2,
                plastic_items=50,
                items_per_100m=50.0,
            ),
            BeachLitterSurvey(
                beach_id="B_mid",
                beach_name="m",
                country="X",
                region="R",
                lon=122.9,
                lat=31.5,
                survey_date="2024-06-01",
                period=2,
                plastic_items=300,
                items_per_100m=300.0,
            ),
            BeachLitterSurvey(
                beach_id="B_north",
                beach_name="n",
                country="X",
                region="R",
                lon=122.9,
                lat=33.0,
                survey_date="2024-06-01",
                period=2,
                plastic_items=50,
                items_per_100m=50.0,
            ),
        ]
        monkeypatch.setattr(bv, "_fetch_ospar", lambda **k: surveys)
        monkeypatch.setattr(
            bv, "_load_field", lambda **k: self._converging_coast_field()
        )

        res = bv.run_ospar_beaching_campaign(
            region="R",
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            seed=42,
            verbose=False,
        )
        assert res["error"] is None
        assert res["n_beaches"] == 3
        assert res["n_beached"] > 0
        assert res["ledger_ok"] is True
        # 观测与模型排序一致 (中海滩最多) → rho≈1
        assert res["score"]["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
        assert res["score"]["n_common"] == 3
        assert res["score"]["p_value"] is not None

    def test_campaign_no_beaches_error(self, monkeypatch):
        import flotsam_pipeline.beaching_validation as bv

        monkeypatch.setattr(bv, "_fetch_ospar", lambda **k: [])
        monkeypatch.setattr(
            bv, "_load_field", lambda **k: self._converging_coast_field()
        )
        res = bv.run_ospar_beaching_campaign(
            region="R",
            release_bbox=(120.5, 121.5, 29.5, 33.5),
            verbose=False,
        )
        assert res["error"] is not None

    def test_render_beaching_report(self):
        import flotsam_pipeline.beaching_validation as bv

        res = {
            "error": None,
            "region": "3. Southern North Sea",
            "n_beaches": 3,
            "n_beached": 100,
            "n_released": 300,
            "ledger_ok": True,
            "counts": {"B_mid": 60, "B_south": 20, "B_north": 20},
            "observed": {"B_mid": 300.0, "B_south": 50.0, "B_north": 50.0},
            "score": {
                "spearman_rho": 0.9,
                "p_value": 0.05,
                "n_common": 3,
                "common_segments": ["B_mid", "B_south", "B_north"],
                "honest_boundary": "存量 stock",
            },
            "meta": {
                "release_bbox": (120.5, 121.5, 29.5, 33.5),
                "duration_h": 96.0,
                "n_particles": 300,
                "seed": 42,
            },
        }
        md = bv.render_beaching_report(res)
        assert "搁浅" in md
        assert "B_mid" in md
        assert "Spearman" in md or "spearman" in md
        assert "存量" in md or "stock" in md  # honest boundary

    def test_render_beaching_report_handles_error(self):
        import flotsam_pipeline.beaching_validation as bv

        res = {"error": "OSPAR 不可达", "region": "R", "n_beaches": 0}
        md = bv.render_beaching_report(res)
        assert "OSPAR 不可达" in md

    def test_render_beaching_figure(self, tmp_path):
        import flotsam_pipeline.beaching_validation as bv

        res = {
            "error": None,
            "region": "R",
            "n_beaches": 3,
            "n_beached": 100,
            "n_released": 300,
            "ledger_ok": True,
            "counts": {"B_mid": 60, "B_south": 20, "B_north": 20},
            "observed": {"B_mid": 300.0, "B_south": 50.0, "B_north": 50.0},
            "score": {
                "spearman_rho": 0.9,
                "p_value": 0.05,
                "n_common": 3,
                "common_segments": [],
                "honest_boundary": "x",
            },
            "meta": {
                "release_bbox": (120.5, 121.5, 29.5, 33.5),
                "duration_h": 96.0,
                "n_particles": 300,
                "seed": 42,
            },
        }
        out = tmp_path / "fig.png"
        got = bv.render_beaching_figure(res, out)
        assert got == out
        assert out.exists() and out.stat().st_size > 1000


# ============================================================
# 运行清单 (run_manifest.json) + 任务控制台 API
# ============================================================
class TestRunManifest:
    def _make_report(self, tmp_path):
        """跑一遍迷你管线, 返回 (report, plan, obs)."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        sources = [ReleaseSource(lon=122.0, lat=31.0, label="测试源")]
        report = generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="清单测试海域",
            sources=sources,
            bbox=(121.0, 124.0, 30.0, 33.0),
        )
        return report, plan, obs

    def test_manifest_written_with_schema(self, tmp_path):
        import json

        self._make_report(tmp_path)
        p = tmp_path / "run_manifest.json"
        assert p.exists()
        m = json.loads(p.read_text("utf-8"))
        assert m["schema"] == "flotsam.run-manifest/v1"
        assert m["region"]["name"] == "清单测试海域"
        assert m["region"]["bbox"] == [121.0, 124.0, 30.0, 33.0]

    def test_manifest_summary_consistent(self, tmp_path):
        import json

        _, plan, obs = self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        s = m["summary"]
        assert s["n_sorties"] == plan.n_sorties
        assert s["n_observations"] == len(obs)
        assert s["total_detected"] == sum(o.count for o in obs)
        assert 0 <= s["coverage_percent"] <= 100

    def test_manifest_observations_carry_coordinates(self, tmp_path):
        import json

        _, _, obs = self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert len(m["observations"]) == len(obs)
        for o in m["observations"]:
            assert {"t", "lon", "lat", "count", "confidence", "drone_id"} <= set(o)

    def test_manifest_sources_and_hotspots(self, tmp_path):
        import json

        self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert m["sources"][0]["label"] == "测试源"
        assert len(m["hotspots"]) >= 1
        assert m["hotspots"][0]["rank"] == 1

    def test_manifest_path_in_report_meta(self, tmp_path):
        report, _, _ = self._make_report(tmp_path)
        assert "manifest_path" in report.meta
        assert Path(report.meta["manifest_path"]).exists()

    def test_manifest_flux_block_with_region_key(self, tmp_path):
        """W2: region_key 传入时 manifest 携带文献通量块."""
        import json

        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="长江口—杭州湾海域",
            sources=[],
            bbox=(121.0, 124.0, 30.0, 33.0),
            region_key="yangtze",
        )
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        flux = m["region"]["flux"]
        assert flux is not None
        assert flux["river"] == "Yangtze (Chang Jiang)"
        assert flux["lebreton_2017_t_yr"] == 333_000.0
        assert flux["lebreton_2017_rank"] == 1
        assert "Lebreton" in flux["references"]

    def test_manifest_flux_null_without_region_key(self, tmp_path):
        """W2: 不传 region_key 时 flux 为 null (不编造)."""
        import json

        self._make_report(tmp_path)
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        assert m["region"]["flux"] is None

    def test_manifest_flux_null_for_unlisted_river(self, tmp_path):
        """W2: 无文献数据的河流 (黄河) flux 块存在但数值为 null."""
        import json

        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="黄河口",
            sources=[],
            bbox=(118.0, 121.5, 36.5, 38.5),
            region_key="yellow",
        )
        m = json.loads((tmp_path / "run_manifest.json").read_text("utf-8"))
        flux = m["region"]["flux"]
        assert flux is not None  # 记录存在
        assert flux["lebreton_2017_t_yr"] is None  # 数值如实为 null
        assert flux["meijer_2021_t_yr"] is None

    def test_markdown_flux_section(self, tmp_path):
        """W2: markdown 报告含文献通量上下文与引用."""
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        report = generate_report(
            dist,
            plan,
            obs,
            tmp_path,
            region_name="长江口—杭州湾海域",
            sources=[],
            bbox=(121.0, 124.0, 30.0, 33.0),
            region_key="yangtze",
        )
        assert "河流塑料输入上下文" in report.markdown
        assert "333,000" in report.markdown
        assert "Lebreton" in report.markdown
        assert "Meijer" in report.markdown

    def test_markdown_no_flux_section_without_key(self, tmp_path):
        """W2: 不传 region_key 时 markdown 不出现通量段落."""
        report, _, _ = self._make_report(tmp_path)
        assert "河流塑料输入上下文" not in report.markdown


class TestConsoleAPI:
    """web_console FastAPI 端点 (TestClient, 临时运行目录)."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 造一个运行: 迷你管线 → runs/test-run/
        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        gt = GroundTruthField.from_probability_field(pf, n_particles=1500, seed=7)
        sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
        obs = sim.execute_plan(plan)
        dist = assimilate(pf, obs)
        generate_report(
            dist,
            plan,
            obs,
            run_dir,
            region_name="控制台测试海域",
            sources=[ReleaseSource(lon=122.0, lat=31.0, label="测试源")],
            bbox=(121.0, 124.0, 30.0, 33.0),
        )
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="控制台测试海域")
        # 归档流场 (W18 反向溯源端点的前提)
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        save_current_field_nc(
            make_current_field(),
            run_dir / "currents.nc",
            region_name="控制台测试海域",
        )
        # 归档集合 (W18 不确定性图层端点的前提)
        from flotsam_pipeline.ensemble import (
            EnsembleConfig,
            build_ensemble,
            save_ensemble_nc,
        )

        ens = build_ensemble(
            make_current_field(),
            [ReleaseSource(lon=122.0, lat=31.0, n_particles=200, label="测试源")],
            EnsembleConfig(n_members=3),
            duration_h=12,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.02,
            seed=42,
        )
        save_ensemble_nc(ens, run_dir / "ensemble.nc", region_name="控制台测试海域")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_runs_lists_test_run(self, client):
        r = client.get("/api/runs")
        assert r.status_code == 200
        keys = [x["key"] for x in r.json()["runs"]]
        assert "test-run" in keys

    def test_manifest_endpoint(self, client):
        r = client.get("/api/run/test-run/manifest")
        assert r.status_code == 200
        m = r.json()
        assert m["schema"] == "flotsam.run-manifest/v1"
        assert m["region"]["name"] == "控制台测试海域"

    def test_plan_endpoint(self, client):
        r = client.get("/api/run/test-run/plan")
        assert r.status_code == 200
        p = r.json()
        assert p["schema"] == SCHEMA
        assert p["n_sorties"] >= 1

    def test_field_endpoint_round_trips_netcdf(self, client):
        r = client.get("/api/run/test-run/field")
        assert r.status_code == 200
        f = r.json()
        assert len(f["lon"]) > 1 and len(f["lat"]) > 1
        assert len(f["density"]) == len(f["lat"])
        assert len(f["density"][0]) == len(f["lon"])
        # 归一化密度场守恒
        total = sum(sum(row) for row in f["density"])
        assert abs(total - 1.0) < 1e-3

    def test_report_endpoint_markdown(self, client):
        r = client.get("/api/run/test-run/report")
        assert r.status_code == 200
        assert "控制台测试海域" in r.text

    def test_unknown_run_404(self, client):
        assert client.get("/api/run/nope/manifest").status_code == 404

    def test_regions_endpoint(self, client):
        r = client.get("/api/regions")
        assert r.status_code == 200
        keys = [x["key"] for x in r.json()["regions"]]
        assert "yangtze" in keys and "pearl" in keys

    def test_index_serves_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "MISSION CONSOLE" in r.text

    def test_citizen_page_serves_html(self, client):
        """W12: /citizen 手机友好上报页."""
        r = client.get("/citizen")
        assert r.status_code == 200
        assert "公民科学" in r.text

    def test_citizen_upload_endpoint(self, client):
        """W12: 公民报告上传 → 适配 → 校验 → 归档 citizen_obs.json."""
        payload = {
            "reports": [
                {
                    "t": 1000.0,
                    "lon": 122.0,
                    "lat": 31.0,
                    "abundance": 3,
                    "report_quality": 0.8,
                    "location_radius_m": 100.0,
                    "note": "test",
                },
                {
                    "t": 1100.0,
                    "lon": 122.5,
                    "lat": 31.5,
                    "abundance": 1,
                    "report_quality": 0.6,
                },
            ]
        }
        r = client.post("/api/run/test-run/citizen-upload", json=payload)
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["ok"] is True
        assert j["n_reports"] == 2
        # abundance 3 → 20 件, abundance 1 → 1 件 (保守映射)
        assert j["total_count"] == 21
        assert "citizen_obs.json" in j["saved_to"]
        assert "replay_command" in j

    def test_backtrack_endpoint(self, client):
        """W18: 反向溯源 + 源归因 (东向流 → 回溯向西, 归因到清单源)."""
        payload = {"points": [{"lon": 122.5, "lat": 31.5}], "duration_h": 48}
        r = client.post("/api/run/test-run/backtrack", json=payload)
        assert r.status_code == 200, r.text
        j = r.json()
        assert len(j["back_points"]) == 1
        # 均匀东向流: 反向积分终点在观测点西侧
        assert j["back_points"][0]["lon"] < 122.5
        attr = j["attribution"]
        assert attr["n_points"] == 1
        # 清单源 (122.0, 31.0) 在 50km 归因半径内可达
        assert attr["dominant_source"] == "测试源"
        assert attr["fractions"][0] == pytest.approx(1.0)
        assert attr["unattributed"] == pytest.approx(0.0)
        assert j["meta"]["n_sources"] == 1

    def test_backtrack_validation_errors(self, client):
        """W18: 非法请求 → 422 (空点/越界时长/越界半径/坏坐标)."""
        assert (
            client.post("/api/run/test-run/backtrack", json={"points": []}).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 31.5}], "duration_h": 1.0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 31.5}], "radius_km": 9999.0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": 122.5, "lat": 95.0}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/run/test-run/backtrack",
                json={"points": [{"lon": "abc", "lat": 31.5}]},
            ).status_code
            == 422
        )

    def test_backtrack_missing_currents_404(self, client):
        """W18: 运行无 currents.nc (旧版运行) → 404."""
        import web_console.app as wc

        (wc.RUNS_DIR / "test-run" / "currents.nc").unlink()
        r = client.post(
            "/api/run/test-run/backtrack",
            json={"points": [{"lon": 122.5, "lat": 31.5}]},
        )
        assert r.status_code == 404

    def test_ensemble_endpoint(self, client):
        """W18: 集合均值 + 离散度端点 (均值归一化, 离散度非负)."""
        r = client.get("/api/run/test-run/ensemble")
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["n_members"] == 3
        assert len(j["lon"]) > 1 and len(j["lat"]) > 1
        mean_sum = sum(sum(row) for row in j["mean"])
        assert mean_sum == pytest.approx(1.0, abs=1e-3)
        assert all(v >= 0 for row in j["spread"] for v in row)
        assert max(v for row in j["spread"] for v in row) > 0

    def test_ensemble_missing_404(self, client):
        """W18: 运行无 ensemble.nc (未启用 --ensemble) → 404."""
        import web_console.app as wc

        (wc.RUNS_DIR / "test-run" / "ensemble.nc").unlink()
        assert client.get("/api/run/test-run/ensemble").status_code == 404

    def test_citizen_upload_rejects_bad_report(self, client):
        """W12: 非法报告 (越界 abundance / 缺字段) → 422."""
        bad_abundance = {
            "reports": [
                {
                    "t": 0,
                    "lon": 122.0,
                    "lat": 31.0,
                    "abundance": 9,
                    "report_quality": 0.5,
                }
            ]
        }
        r = client.post("/api/run/test-run/citizen-upload", json=bad_abundance)
        assert r.status_code == 422
        missing = {"reports": [{"t": 0, "lon": 122.0}]}
        r2 = client.post("/api/run/test-run/citizen-upload", json=missing)
        assert r2.status_code == 422
        empty = {"reports": []}
        assert (
            client.post("/api/run/test-run/citizen-upload", json=empty).status_code
            == 422
        )


class TestArchiveRun:
    def test_archive_copies_artifacts(self, tmp_path):
        from flotsam_pipeline.run_pipeline import archive_run

        out_dir = tmp_path / "pipeline_output"
        out_dir.mkdir()
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            (out_dir / name).write_text("x", encoding="utf-8")

        key = archive_run(out_dir, "testregion")
        assert key.startswith("testregion_")
        run_dir = out_dir / "runs" / key
        assert run_dir.is_dir()
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            assert (run_dir / name).exists()
        # 根目录保留 (latest 兼容布局)
        assert (out_dir / "run_manifest.json").exists()

    def test_archive_skips_missing_files(self, tmp_path):
        from flotsam_pipeline.run_pipeline import archive_run

        out_dir = tmp_path / "pipeline_output"
        out_dir.mkdir()
        (out_dir / "mission_plan.json").write_text("{}", encoding="utf-8")
        key = archive_run(out_dir, "r")
        run_dir = out_dir / "runs" / key
        assert (run_dir / "mission_plan.json").exists()
        assert not (run_dir / "distribution_field.nc").exists()


# ============================================================
# ⑦ 被动回收规划 (recovery.py)
# ============================================================
class TestRecovery:
    def _make_dist(self):
        """后验分布场: 两个已确认热点 + 一个未确认区."""
        pf = make_prob_field()
        obs = [
            Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0),
            Observation(t=START_S, lon=123.5, lat=30.5, count=6, confidence=1.0),
        ]
        return assimilate(pf, obs)

    def test_identify_zones_only_confirmed(self):
        from flotsam_pipeline.recovery import identify_recovery_zones

        dist = self._make_dist()
        zones = identify_recovery_zones(dist, conf_threshold=0.7, top_k=5)
        assert len(zones) >= 1
        # 质量份额归一 (相对已确认质量)
        total = sum(z["mass_fraction"] for z in zones)
        assert total <= 1.0 + 1e-9
        # 每区置信度都 ≥ 阈值
        for z in zones:
            assert z["confidence"] >= 0.7

    def test_identify_zones_empty_when_no_confirmed(self):
        from flotsam_pipeline.recovery import identify_recovery_zones

        dist = self._make_dist()
        # 阈值设到 1.0 以上 → 无已确认格
        zones = identify_recovery_zones(dist, conf_threshold=1.5)
        assert zones == []

    def test_plan_recovery_without_current_field(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        plan = plan_recovery(dist, current_field=None, horizon_h=24.0)
        assert plan.n_zones >= 1
        # 无流场 → 拦截点 = 质心, 漂移 0
        for z in plan.zones:
            assert z.drift_km < 1e-6
            assert z.intercept_lon == z.lon
        assert 0 <= plan.confirmed_mass_fraction <= 1

    def test_plan_recovery_advects_downstream(self):
        """均匀东向流场 → 拦截点应在质心东侧."""
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        field = make_current_field(u_const=0.5, v_const=0.0)
        plan = plan_recovery(dist, current_field=field, t_start=START_S, horizon_h=12.0)
        assert plan.n_zones >= 1
        assert plan.meta["advection"] == "forward"
        for z in plan.zones:
            # 0.5 m/s × 12h ≈ 21.6 km 向东 → 拦截点经度更大
            assert z.intercept_lon > z.lon
            assert z.drift_km > 5.0  # 明显位移

    def test_recovery_json_round_trip(self, tmp_path):
        import json

        from flotsam_pipeline.recovery import plan_recovery, recovery_to_json

        dist = self._make_dist()
        plan = plan_recovery(dist, current_field=None)
        p = tmp_path / "recovery_plan.json"
        recovery_to_json(plan, p, region_name="回收测试海域")
        d = json.loads(p.read_text("utf-8"))
        assert d["schema"] == "flotsam.recovery-plan/v1"
        assert d["region"] == "回收测试海域"
        assert d["n_zones"] == plan.n_zones
        for z in d["zones"]:
            assert {
                "zone_id",
                "lon",
                "lat",
                "mass_fraction",
                "intercept_lon",
                "intercept_lat",
                "drift_km",
                "horizon_h",
            } <= set(z)

    def test_empty_field_gives_empty_plan(self):
        from flotsam_pipeline.recovery import plan_recovery

        dist = self._make_dist()
        dist.density[:] = 0.0  # 空场
        plan = plan_recovery(dist)
        assert plan.n_zones == 0
        assert plan.confirmed_mass_fraction == 0.0


class TestConsoleRecoveryEndpoint:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "rec-run"
        run_dir.mkdir(parents=True)
        # 最小 recovery_plan.json
        import json

        (run_dir / "recovery_plan.json").write_text(
            json.dumps(
                {
                    "schema": "flotsam.recovery-plan/v1",
                    "region": "回收端点测试",
                    "n_zones": 1,
                    "confirmed_mass_fraction": 0.8,
                    "zones": [
                        {
                            "zone_id": 0,
                            "lon": 122.0,
                            "lat": 31.0,
                            "mass_fraction": 0.8,
                            "confidence": 0.8,
                            "n_cells": 3,
                            "intercept_lon": 122.5,
                            "intercept_lat": 31.0,
                            "drift_km": 20.0,
                            "horizon_h": 24.0,
                        }
                    ],
                    "meta": {},
                }
            ),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_recovery_endpoint(self, client):
        r = client.get("/api/run/rec-run/recovery")
        assert r.status_code == 200
        d = r.json()
        assert d["schema"] == "flotsam.recovery-plan/v1"
        assert d["n_zones"] == 1

    def test_recovery_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "empty-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/empty-run/recovery").status_code == 404


class TestConsoleCompare:
    """web_console /api/compare — 同区域两次运行的分布场对比."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 造两个同网格运行 (密度场不同)
        import xarray as xr

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        for key, peak in (("run-a", (15, 15)), ("run-b", (16, 16))):
            d = runs_dir / key
            d.mkdir(parents=True)
            dens = np.zeros((31, 31))
            dens[peak] = 0.6
            dens[peak[0] + 1, peak[1]] = 0.4
            ds = xr.Dataset(
                {
                    "plastic_density": (["lat", "lon"], dens),
                    "confidence": (["lat", "lon"], np.full((31, 31), 0.8)),
                },
                coords={"lon": lon, "lat": lat},
            )
            ds.to_netcdf(d / "distribution_field.nc")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_compare_same_grid(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-b"})
        assert r.status_code == 200
        d = r.json()
        assert d["a"] == "run-a" and d["b"] == "run-b"
        assert len(d["diff"]) == 31 and len(d["diff"][0]) == 31
        s = d["stats"]
        # 两个稀疏场平移一格: 重叠极小 → 相关接近 0 (数学上正确, 非 bug).
        # 只断言相关在合法范围 [-1, 1] 内.
        assert -1.0 <= s["correlation"] <= 1.0
        # 再分布质量 ∈ (0, 1]; 完全不重叠的两场恰好 = 1.0 (Σ|Δρ|/2 = 1)
        assert 0 < s["moved_mass_fraction"] <= 1.0
        # 峰值位移 > 0 (峰值格不同)
        assert s["top1_shift_km"] > 0
        # 差值守恒: Σdiff = Σb − Σa = 0 (两场都归一化)
        total_diff = sum(sum(row) for row in d["diff"])
        assert abs(total_diff) < 1e-6

    def test_compare_self_is_zero_diff(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-a"})
        assert r.status_code == 200
        d = r.json()
        assert d["stats"]["moved_mass_fraction"] == 0.0
        assert d["stats"]["correlation"] == 1.0
        assert d["stats"]["top1_shift_km"] == 0.0

    def test_compare_grid_mismatch_400(self, client, tmp_path, monkeypatch):
        import web_console.app as wc
        import xarray as xr

        # 造一个不同网格的运行
        d = wc.RUNS_DIR / "run-c"
        d.mkdir(parents=True)
        lon = np.linspace(110, 113, 20)  # 不同网格
        lat = np.linspace(20, 23, 20)
        ds = xr.Dataset(
            {
                "plastic_density": (["lat", "lon"], np.zeros((20, 20))),
                "confidence": (["lat", "lon"], np.zeros((20, 20))),
            },
            coords={"lon": lon, "lat": lat},
        )
        ds.to_netcdf(d / "distribution_field.nc")
        r = client.get("/api/compare", params={"a": "run-a", "b": "run-c"})
        assert r.status_code == 400

    def test_compare_missing_run_404(self, client):
        r = client.get("/api/compare", params={"a": "run-a", "b": "nope"})
        assert r.status_code == 404


# ============================================================
# ①b 概率场时间演化 (evolution)
# ============================================================
class TestEvolution:
    def _sources(self):
        return [
            ReleaseSource(
                label="河口A", lon=121.5, lat=31.0, strength=1.0, n_particles=300
            ),
            ReleaseSource(
                label="河口B", lon=122.5, lat=30.5, strength=0.5, n_particles=200
            ),
        ]

    def test_build_evolution_shape_and_normalization(self):
        from flotsam_pipeline.evolution import build_evolution

        field = make_current_field()
        evo = build_evolution(
            field,
            self._sources(),
            duration_h=12.0,
            slice_h=6.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
            eddy_diffusivity=0.0,
        )
        # 12h / 6h = 2 个快照
        assert evo.nt == 2
        assert evo.prob.shape == (2, len(evo.lat), len(evo.lon))
        # time_h 升序, 末帧 = duration
        assert list(evo.time_h) == [6.0, 12.0]
        # 每帧各自归一化 (sum == 1)
        for k in range(evo.nt):
            assert abs(float(evo.prob[k].sum()) - 1.0) < 1e-9

    def test_evolution_last_frame_matches_single_field(self):
        """末帧应与 build_probability_field 的单帧场一致 (同种子/同网格/同平流)."""
        from flotsam_pipeline.evolution import build_evolution

        field = make_current_field()
        sources = self._sources()
        kw = dict(
            duration_h=12.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
            eddy_diffusivity=0.0,
            seed=42,
        )
        evo = build_evolution(field, sources, slice_h=6.0, **kw)
        pf = build_probability_field(field, sources, **kw)
        assert evo.prob.shape[1:] == pf.prob.shape
        np.testing.assert_allclose(evo.prob[-1], pf.prob, atol=1e-12)

    def test_evolution_deterministic(self):
        from flotsam_pipeline.evolution import build_evolution

        field = make_current_field()
        a = build_evolution(
            field,
            self._sources(),
            duration_h=12.0,
            slice_h=6.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
        )
        b = build_evolution(
            field,
            self._sources(),
            duration_h=12.0,
            slice_h=6.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
        )
        np.testing.assert_array_equal(a.prob, b.prob)

    def test_evolution_spreads_over_time(self):
        """平流+扩散下, 后期快照的空间展布 (非零格数) 不减."""
        from flotsam_pipeline.evolution import build_evolution

        field = make_current_field()
        evo = build_evolution(
            field,
            self._sources(),
            duration_h=24.0,
            slice_h=6.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
            eddy_diffusivity=20.0,
        )
        support = [int((evo.prob[k] > 0).sum()) for k in range(evo.nt)]
        assert support[-1] >= support[0]

    def test_save_load_roundtrip(self, tmp_path):
        from flotsam_pipeline.evolution import (
            build_evolution,
            load_evolution_nc,
            save_evolution_nc,
        )

        field = make_current_field()
        evo = build_evolution(
            field,
            self._sources(),
            duration_h=12.0,
            slice_h=6.0,
            grid_res_deg=0.2,
            dt_s=1800.0,
        )
        p = tmp_path / "evolution.nc"
        save_evolution_nc(evo, p, region_name="测试区")
        back = load_evolution_nc(p)
        np.testing.assert_allclose(back.lon, evo.lon)
        np.testing.assert_allclose(back.lat, evo.lat)
        np.testing.assert_allclose(back.time_h, evo.time_h)
        np.testing.assert_allclose(back.prob, evo.prob)


class TestConsoleEvolutionEndpoint:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from flotsam_pipeline.evolution import ProbabilityEvolution, save_evolution_nc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "evo-run"
        run_dir.mkdir(parents=True)
        lon = np.linspace(121, 123, 11)
        lat = np.linspace(30, 32, 11)
        prob = np.zeros((2, 11, 11))
        prob[0, 5, 5] = 1.0
        prob[1, 6, 6] = 1.0
        evo = ProbabilityEvolution(
            lon=lon,
            lat=lat,
            time_h=np.array([6.0, 12.0]),
            prob=prob,
            meta={"duration_h": 12.0, "slice_h": 6.0},
        )
        save_evolution_nc(evo, run_dir / "evolution.nc", region_name="演化端点测试")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_evolution_endpoint(self, client):
        r = client.get("/api/run/evo-run/evolution")
        assert r.status_code == 200
        d = r.json()
        assert len(d["lon"]) == 11 and len(d["lat"]) == 11
        assert d["time_h"] == [6.0, 12.0]
        assert len(d["prob"]) == 2
        # 每帧归一化
        for frame in d["prob"]:
            assert abs(sum(sum(row) for row in frame) - 1.0) < 1e-6

    def test_evolution_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/evolution").status_code == 404


# ============================================================
# ⑤b 汇报 PDF (report_pdf.py)
# ============================================================
def _make_pdf_run_dir(
    tmp_path, with_evolution=True, with_field=True, with_recovery_zones=True
):
    """构造一个含全部汇报输入的最小运行目录."""
    import json

    import xarray as xr

    d = tmp_path / "pdf-run"
    d.mkdir(parents=True)
    manifest = {
        "schema": "flotsam.run-manifest/v1",
        "region": {"key": "pdf", "name": "PDF测试海域", "bbox": [121, 123, 31, 33]},
        "forcing": {"current_source": "hycom", "wind_source": "era5"},
        "sources": [{"label": "河口A", "lon": 121.5, "lat": 31.5}],
        "summary": {
            "total_estimated": 100.0,
            "total_detected": 90,
            "n_observations": 20,
            "n_sorties": 2,
            "n_drones": 2,
            "total_distance_km": 250.0,
            "coverage_percent": 95.0,
            "n_rounds": 3,
        },
        "hotspots": [
            {"rank": 1, "lon": 122.0, "lat": 32.0, "density": 0.4, "confidence": 0.8},
            {"rank": 2, "lon": 121.8, "lat": 31.8, "density": 0.2, "confidence": 0.8},
        ],
        "wind_windows": [
            {"t_start": START_S, "t_end": START_S + 86400, "max_wind_ms": 5.0},
        ],
        "sorties": [
            {
                "drone_id": 0,
                "t_start": START_S,
                "t_end": START_S + 3600,
                "duration_h": 1.0,
                "distance_km": 120.0,
                "n_waypoints": 5,
                "n_observations": 12,
            },
        ],
        "observations": [],
    }
    (d / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    lon = np.linspace(121, 123, 21)
    lat = np.linspace(31, 33, 21)
    if with_field:
        density = np.zeros((21, 21))
        density[10, 10] = 0.5
        density[12, 8] = 0.2
        conf = np.full((21, 21), 0.3)
        conf[10, 10] = 0.8
        ds = xr.Dataset(
            {
                "plastic_density": (["lat", "lon"], density),
                "confidence": (["lat", "lon"], conf),
            },
            coords={"lon": lon, "lat": lat},
        )
        ds.to_netcdf(d / "distribution_field.nc")

    (d / "recovery_plan.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.recovery-plan/v1",
                "region": "PDF测试海域",
                "n_zones": 1 if with_recovery_zones else 0,
                "confirmed_mass_fraction": 0.7 if with_recovery_zones else 0.0,
                "zones": (
                    [
                        {
                            "zone_id": 0,
                            "lon": 122.0,
                            "lat": 32.0,
                            "mass_fraction": 0.7,
                            "confidence": 0.8,
                            "n_cells": 3,
                            "intercept_lon": 122.3,
                            "intercept_lat": 32.0,
                            "drift_km": 15.0,
                            "horizon_h": 24.0,
                        }
                    ]
                    if with_recovery_zones
                    else []
                ),
                "meta": {},
            }
        ),
        encoding="utf-8",
    )

    if with_evolution:
        from flotsam_pipeline.evolution import ProbabilityEvolution, save_evolution_nc

        prob = np.zeros((2, 21, 21))
        prob[0, 10, 10] = 1.0
        prob[1, 11, 11] = 1.0
        evo = ProbabilityEvolution(
            lon=lon,
            lat=lat,
            time_h=np.array([6.0, 12.0]),
            prob=prob,
            meta={"duration_h": 12.0, "slice_h": 6.0},
        )
        save_evolution_nc(evo, d / "evolution.nc", region_name="PDF测试海域")
    return d


class TestReportPdf:
    def test_render_full_run_four_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        out = render_run_pdf(d)
        assert out == d / "report.pdf"
        assert out.exists() and out.stat().st_size > 1000
        reader = PdfReader(out)
        # 摘要 + 分布场 + 演化 + 被动回收 = 4 页
        assert len(reader.pages) == 4
        assert "PDF测试海域" in (reader.metadata.title or "")

    def test_render_without_evolution_three_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_evolution=False)
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 被动回收 = 3 页
        assert len(PdfReader(out).pages) == 3

    def test_render_without_field_two_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_evolution=False, with_field=False)
        out = render_run_pdf(d)
        # 摘要 + 被动回收 = 2 页 (回收页不依赖分布场 NetCDF)
        assert len(PdfReader(out).pages) == 2

    def test_render_without_recovery_zones_three_pages(self, tmp_path):
        """无回收区 (置信不足/旧版运行) → 不渲染回收页."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path, with_recovery_zones=False)
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 演化 = 3 页
        assert len(PdfReader(out).pages) == 3

    def test_missing_manifest_raises(self, tmp_path):
        from flotsam_pipeline.report_pdf import render_run_pdf

        d = tmp_path / "empty-run"
        d.mkdir()
        with pytest.raises(FileNotFoundError):
            render_run_pdf(d)


class TestConsolePdfEndpoint:
    def test_pdf_endpoint(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        _make_pdf_run_dir(runs_dir)  # 目录名 pdf-run

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        r = client.get("/api/run/pdf-run/report.pdf")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/pdf")
        assert r.content[:4] == b"%PDF"
        # 缓存: 第二次请求命中已渲染文件
        assert (runs_dir / "pdf-run" / "report.pdf").exists()
        r2 = client.get("/api/run/pdf-run/report.pdf")
        assert r2.status_code == 200 and r2.content[:4] == b"%PDF"

    def test_pdf_missing_manifest_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "bare-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/bare-run/report.pdf").status_code == 404


# ============================================================
# ⑤b-2 打包 CJK 字体 (report_pdf 中文化字体打包)
# ============================================================
class TestBundledCjkFont:
    def test_font_file_valid_and_covers_report_vocab(self):
        """打包字体是合法 OTF, 且覆盖 report_pdf + regions 的全部 CJK 字符."""
        from fontTools.ttLib import TTFont

        from flotsam_pipeline.report_pdf import BUNDLED_CJK_PATH

        assert BUNDLED_CJK_PATH.exists(), "打包字体文件存在"
        assert (BUNDLED_CJK_PATH.parent / "OFL.txt").exists(), "OFL 许可证随附"
        f = TTFont(BUNDLED_CJK_PATH)
        cmap = f.getBestCmap()

        # 报告字汇 = report_pdf.py + regions.py 中的全部 CJK 字符
        repo = Path(__file__).resolve().parent.parent
        vocab = set()
        for rel in ("flotsam_pipeline/report_pdf.py", "flotsam_pipeline/regions.py"):
            src = (repo / rel).read_text("utf-8")
            vocab.update(ch for ch in src if "\u4e00" <= ch <= "\u9fff")
        assert len(vocab) > 100, f"字汇提取有效 ({len(vocab)} 字)"
        missing = [ch for ch in vocab if ord(ch) not in cmap]
        assert not missing, f"打包字体缺字: {missing[:10]}"

    def test_register_bundled_cjk(self):
        from flotsam_pipeline.report_pdf import _register_bundled_cjk

        family = _register_bundled_cjk()
        assert family == "Noto Sans SC"
        # 注册后 matplotlib 能找到该字体
        from matplotlib import font_manager

        match = font_manager.findfont(font_manager.FontProperties(family=[family]))
        assert "NotoSansSC-Subset" in match

    def test_pdf_renders_cjk_with_bundled_font(self, tmp_path):
        """渲染后 PDF 文本层含中文 (打包字体生效的数值证据)."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        out = render_run_pdf(d)
        text = "".join(p.extract_text() or "" for p in PdfReader(out).pages)
        for probe in ("任务摘要", "热点", "被动回收", "PDF测试海域"):
            assert probe in text, f"PDF 文本层缺少中文 {probe!r}"


# ============================================================
# ⑤b-3 字汇扩充脚本化 (font_subset.py)
# ============================================================
class TestFontSubsetTool:
    def test_collect_vocab(self):
        from flotsam_pipeline.font_subset import collect_vocab

        vocab = collect_vocab()
        cjk = [ch for ch in vocab if "\u4e00" <= ch <= "\u9fff"]
        assert len(cjk) > 300, f"字汇含 {len(cjk)} CJK 字符"
        # ASCII 可打印字符全在
        assert "A" in vocab and "0" in vocab and " " in vocab
        # 报告文案中的代表字
        for ch in "任务摘要热点被动回收预测演化":
            assert ch in vocab

    def test_check_coverage_bundled_subset_full(self):
        """打包子集覆盖全部字汇 — CI 不变式 (新增中文文案忘了重建会失败)."""
        from flotsam_pipeline.font_subset import check_coverage

        assert check_coverage() == []

    def test_check_cli_exit_code(self):
        from flotsam_pipeline.font_subset import main

        assert main(["--check"]) == 0

    def test_rebuild_roundtrip_from_subset(self, tmp_path):
        """用打包子集自身做源重建 (同字汇) → 仍全覆盖 + vocab.txt 更新."""
        from flotsam_pipeline.font_subset import (
            SUBSET_PATH,
            check_coverage,
            rebuild_subset,
        )

        out = tmp_path / "re-subset.otf"
        vocab_out = tmp_path / "vocab.txt"
        result = rebuild_subset(SUBSET_PATH, out, vocab_path=vocab_out)
        assert result == out and out.exists()
        assert check_coverage(out) == []
        # vocab.txt 存在: 头部含字数统计, 正文为单字 (排序, 非词组)
        text = vocab_out.read_text("utf-8")
        assert "CJK vocab" in text.splitlines()[0]
        for ch in "任务报告":
            assert ch in text

    def test_rebuild_missing_source_raises(self, tmp_path):
        from flotsam_pipeline.font_subset import rebuild_subset

        with pytest.raises(FileNotFoundError):
            rebuild_subset(tmp_path / "nope.otf")


# ============================================================
# ⑦ 观测上传契约 (observation_io) + 回放执行器 (ReplayExecutor)
#    RFC 0002 模式 3: human-in-the-loop
# ============================================================
def _sample_observations():
    """三条乱序观测 (回放后应按时间升序)."""
    return [
        Observation(
            t=START_S + 3600, lon=122.5, lat=31.2, count=5, confidence=0.9, drone_id=0
        ),
        Observation(
            t=START_S + 1800, lon=122.1, lat=31.0, count=2, confidence=0.7, drone_id=1
        ),
        Observation(
            t=START_S + 5400, lon=122.8, lat=31.5, count=8, confidence=1.0, drone_id=0
        ),
    ]


class TestObservationIO:
    def test_round_trip_preserves_observations(self, tmp_path):
        from flotsam_pipeline.observation_io import (
            observations_from_json,
            observations_to_json,
        )

        obs = _sample_observations()
        path = tmp_path / "obs.json"
        observations_to_json(obs, path, region_name="长江口", mission_plan_ref="run_x")
        back = observations_from_json(path)
        assert len(back) == len(obs)
        # 按时间升序 (executor 保证 1)
        assert [o.t for o in back] == sorted(o.t for o in obs)
        by_t = {o.t: o for o in obs}
        for b in back:
            src = by_t[b.t]
            assert b.lon == src.lon and b.lat == src.lat
            assert b.count == src.count
            assert b.confidence == src.confidence
            assert b.drone_id == src.drone_id

    def test_schema_versioned(self):
        from flotsam_pipeline.observation_io import SCHEMA, observations_to_dict

        d = observations_to_dict(_sample_observations())
        assert d["schema"] == SCHEMA == "flotsam.observations/v1"
        assert d["n_observations"] == 3

    def test_iso_fields_human_readable(self):
        from flotsam_pipeline.observation_io import observations_to_dict

        d = observations_to_dict(_sample_observations())
        for o in d["observations"]:
            assert "t_iso" in o and o["t_iso"].endswith("Z")
            assert isinstance(o["t"], (int, float))

    def test_empty_observations_legal(self):
        """一次'无发现'的飞行 → 空列表合法."""
        from flotsam_pipeline.observation_io import (
            observations_from_dict,
            observations_to_dict,
        )

        d = observations_to_dict([])
        assert d["n_observations"] == 0
        assert observations_from_dict(d) == []

    def test_unknown_schema_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        with pytest.raises(ValueError, match="schema"):
            observations_from_dict({"schema": "flotsam.observations/v9"})
        with pytest.raises(ValueError, match="schema"):
            observations_from_dict({"schema": "bogus/v1"})

    def test_negative_count_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": -1, "confidence": 0.5}
            ],
        }
        with pytest.raises(ValueError, match="count"):
            observations_from_dict(d)

    def test_non_integer_count_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 2.5, "confidence": 0.5}
            ],
        }
        with pytest.raises(ValueError, match="count"):
            observations_from_dict(d)

    def test_confidence_out_of_range_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        for bad in (-0.1, 1.5):
            d = {
                "schema": "flotsam.observations/v1",
                "observations": [
                    {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 1, "confidence": bad}
                ],
            }
            with pytest.raises(ValueError, match="confidence"):
                observations_from_dict(d)

    def test_lat_out_of_range_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {"t": 1.0, "lon": 122.0, "lat": 95.0, "count": 1, "confidence": 0.5}
            ],
        }
        with pytest.raises(ValueError, match="lat"):
            observations_from_dict(d)

    def test_missing_field_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {"t": 1.0, "lon": 122.0, "lat": 31.0, "confidence": 0.5}  # 缺 count
            ],
        }
        with pytest.raises(ValueError, match="count"):
            observations_from_dict(d)

    def test_non_finite_rejected(self):
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {
                    "t": float("inf"),
                    "lon": 122.0,
                    "lat": 31.0,
                    "count": 1,
                    "confidence": 0.5,
                }
            ],
        }
        with pytest.raises(ValueError, match="有限"):
            observations_from_dict(d)

    def test_bool_not_accepted_as_number(self):
        """JSON 的 true/false 不应被当作数字 count/confidence."""
        from flotsam_pipeline.observation_io import observations_from_dict

        d = {
            "schema": "flotsam.observations/v1",
            "observations": [
                {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": True, "confidence": 0.5}
            ],
        }
        with pytest.raises(ValueError, match="count"):
            observations_from_dict(d)

    def test_from_json_accepts_string_and_path(self, tmp_path):
        from flotsam_pipeline.observation_io import (
            observations_from_json,
            observations_to_json,
        )

        text = observations_to_json(_sample_observations())
        assert len(observations_from_json(text)) == 3  # 字符串
        p = tmp_path / "o.json"
        p.write_text(text, encoding="utf-8")
        assert len(observations_from_json(p)) == 3  # 路径


class TestReplayExecutor:
    def _plan(self):
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint

        s = Sortie(
            drone_id=0,
            waypoints=[
                Waypoint(122.0, 31.0, START_S),
                Waypoint(122.5, 31.2, START_S + 600),
            ],
            t_start=START_S,
            t_end=START_S + 1200,
            distance_km=50.0,
        )
        return MissionPlan(sorties=[s], wind_windows=[])

    def test_execute_plan_one_shot(self):
        """首次 execute_plan 返回全部观测, 之后返回 [] (不重复计入证据)."""
        from flotsam_pipeline.drone_simulator import ReplayExecutor

        obs = _sample_observations()
        ex = ReplayExecutor(obs)
        first = ex.execute_plan(self._plan())
        assert len(first) == len(obs)
        assert [o.t for o in first] == sorted(o.t for o in obs)  # 时序
        assert ex.execute_plan(self._plan()) == []  # one-shot

    def test_execute_returns_all(self):
        from flotsam_pipeline.drone_simulator import ReplayExecutor

        ex = ReplayExecutor(_sample_observations())
        spec = DroneSpec()
        s = self._plan().sorties[0]
        assert len(ex.execute(s, spec)) == 3

    def test_empty_observations(self):
        from flotsam_pipeline.drone_simulator import ReplayExecutor

        ex = ReplayExecutor([])
        assert ex.execute_plan(self._plan()) == []
        assert ex.execute(self._plan().sorties[0], DroneSpec()) == []

    def test_protocol_conformance(self):
        """DroneSimulator 与 ReplayExecutor 都满足 SurveyExecutor 协议."""
        from flotsam_pipeline.drone_simulator import (
            DroneSimulator,
            ReplayExecutor,
            SurveyExecutor,
        )

        assert isinstance(ReplayExecutor([]), SurveyExecutor)
        gt = GroundTruthField(np.array([122.0]), np.array([31.0]))
        sim = DroneSimulator(gt, DroneSpec())
        assert isinstance(sim, SurveyExecutor)

    def test_replay_in_adaptive_loop_no_double_count(self):
        """回放进 run_adaptive_loop: 累计观测数 == 上传数 (one-shot 不重复)."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=800, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=48.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        from flotsam_pipeline.drone_simulator import ReplayExecutor

        uploaded = _sample_observations()
        ex = ReplayExecutor(uploaded)
        result = run_adaptive_loop(
            pf,
            spec,
            executor=ex,
            t_start=START_S,
            max_rounds=3,
            mass_target=0.99,
        )
        # 累计观测 == 上传观测 (无重复计入)
        assert len(result.observations) == len(uploaded)
        # 后验已同化: 观测格附近密度被抬升
        assert result.dist.density.sum() > 0

    def test_replay_assimilation_boosts_observed_cells(self):
        """回放观测同化后, 观测位置附近置信度应升高."""
        from flotsam_pipeline.drone_simulator import ReplayExecutor

        pf = make_prob_field()
        spec = DroneSpec(n_drones=1, range_km=150.0, base_lon=121.8, base_lat=31.3)
        # 观测打在主热点 (prob[15,15]) 附近
        obs = [Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0)]
        ex = ReplayExecutor(obs)
        result = run_adaptive_loop(
            pf,
            spec,
            executor=ex,
            t_start=START_S,
            max_rounds=1,
        )
        # 观测格 (lon≈122.5, lat≈31.5) 置信度应为高 (0.8)
        xi = int(np.argmin(np.abs(result.dist.lon - 122.5)))
        yi = int(np.argmin(np.abs(result.dist.lat - 31.5)))
        assert result.dist.confidence[yi, xi] >= 0.7


class TestReplayPipelineCLI:
    def test_observations_flag_replays_not_simulates(self, tmp_path, monkeypatch):
        """--observations 给定 → 用 ReplayExecutor, 跳过仿真 ground truth.

        同时验证 staging 不变式: 产物写入 .staging/<region>_<pid>/, 根目录
        在 promote (step 7b) 前保持干净 — 中断的运行不会污染根 latest 布局.
        """
        import flotsam_pipeline.run_pipeline as rp

        obs_path = tmp_path / "uploaded.json"
        from flotsam_pipeline.observation_io import observations_to_json

        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

        # 把 REPO_ROOT 指到 tmp_path: staging/根产物都落在 tmp, 不碰真实仓库.
        # (ECCO 流场由 hycom_currents 按自身 __file__ 解析, 不受影响.)
        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)

        captured = {}

        def fake_run_adaptive_loop(pf, spec, executor, t_start, **kw):
            from flotsam_pipeline.drone_simulator import ReplayExecutor

            captured["executor_type"] = type(executor).__name__
            captured["is_replay"] = isinstance(executor, ReplayExecutor)
            captured["max_rounds"] = kw.get("max_rounds")
            # 返回一个最小结果以让 main 继续
            from flotsam_pipeline.adaptive_loop import AdaptiveSurveyResult
            from flotsam_pipeline.models import DistributionField

            dist = DistributionField(
                lon=pf.lon,
                lat=pf.lat,
                density=pf.prob.copy(),
                confidence=np.full_like(pf.prob, 0.5),
            )
            return AdaptiveSurveyResult(
                dist=dist, plans=[], observations=executor.observations, rounds=[]
            )

        monkeypatch.setattr(rp, "run_adaptive_loop", fake_run_adaptive_loop)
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
                "--observations",
                str(obs_path),
            ],
        )

        # 只验证执行器选择逻辑, 在 fake 里截断后续 (raise 提前退出)
        class _Stop(Exception):
            pass

        def stop_after_capture(*a, **k):
            fake_run_adaptive_loop(*a, **k)
            raise _Stop()

        monkeypatch.setattr(rp, "run_adaptive_loop", stop_after_capture)
        with pytest.raises(_Stop):
            rp.main()
        assert captured["is_replay"] is True
        assert captured["executor_type"] == "ReplayExecutor"
        assert captured["max_rounds"] == 1  # 回放模式强制单轮

        # staging 不变式: evolution.nc 落在 .staging/<region>_<pid>/, 根目录干净
        po = tmp_path / "pipeline_output"
        staging_dirs = list((po / ".staging").glob("yangtze_*"))
        assert staging_dirs, "应有 staging 目录"
        assert (staging_dirs[0] / "evolution.nc").exists()
        # promote (step 7b) 未执行 (_Stop 提前退出) → 根目录无 evolution.nc
        assert not (po / "evolution.nc").exists(), "中断运行不应写根 latest 布局"

    def test_full_run_stages_then_promotes(self, tmp_path, monkeypatch):
        """完整运行: 产物先入 staging, 成功后归档 + 提升根 latest + 清理 staging.

        REPO_ROOT 指向 tmp_path, 全程不碰真实仓库; ECCO 流场由 hycom_currents
        按自身 __file__ 解析 (只读), 不受影响.
        """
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
        # 根 latest 布局已被提升 (自洽: 全部产物同区域)
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "decision_trace.json",
            "distribution_field.nc",
            "evolution.nc",
            "pollution_report.md",
        ):
            assert (po / name).exists(), f"根 latest 缺 {name}"
        # 归档存在
        runs = list((po / "runs").glob("yangtze_*"))
        assert runs, "应有归档运行"
        assert (runs[0] / "run_manifest.json").exists()
        # staging 已清理
        staging_left = list((po / ".staging").glob("yangtze_*"))
        assert not staging_left, f"staging 应被清理, 残留: {staging_left}"
        # 根与归档同区域 (自洽性)
        import json as _json

        root_region = _json.loads((po / "run_manifest.json").read_text())["region"][
            "name"
        ]
        arch_region = _json.loads((runs[0] / "run_manifest.json").read_text())[
            "region"
        ]["name"]
        assert root_region == arch_region

    def test_river_forcing_does_not_mutate_shared_region_sources(
        self, tmp_path, monkeypatch
    ):
        """回归: 河流动态输入不得就地改写 get_region 共享的 REGIONS 源对象.

        历史缺陷: main() 里 `sources = region.sources` 拿到的是注册表里同一批
        ReleaseSource 引用; 河流动态分支 `src.release_times = ...` 与
        `src.strength *= mult` 直接改写共享对象, 导致同进程后续运行拿到被缩放的
        源强与被污染的释放时刻 — 生产上 (web 控制台同进程多次运行) 源强被反复
        复利缩放, 测试中孪生先验被改变、探索失明 (bc/bd/be/bf E2E 假阴性).
        修复: main() 对 region.sources 做防御性拷贝后再改写. 本测试钉住该不变式.
        """
        import numpy as np

        import flotsam_pipeline.run_pipeline as rp
        import flotsam_pipeline.river_forcing as rf
        from flotsam_pipeline.regions import get_region

        # 记录共享注册表源的原始状态
        region = get_region("yangtze")
        orig_strength = [s.strength for s in region.sources]
        orig_release = [s.release_times for s in region.sources]
        assert all(rt is None for rt in orig_release), "前置: 注册表源应无释放时刻"

        # 确定性触发河流动态分支 (不依赖网络/缓存): mock 降水为恒定 1 mm/h
        def fake_fetch_precip(lat, lon, t0, t1, cache_dir=None):
            t = np.arange(t0, t1, 3600.0)
            return t, np.full_like(t, 1.0)

        monkeypatch.setattr(rf, "fetch_precipitation", fake_fetch_precip)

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

        # 不变式: 共享注册表源强与释放时刻均未被改写
        region_after = get_region("yangtze")
        assert [s.strength for s in region_after.sources] == orig_strength, (
            "河流动态不得缩放共享 REGIONS 源强"
        )
        assert all(
            s.release_times is None for s in region_after.sources
        ), "河流动态不得写入共享 REGIONS 源的释放时刻"
        assert [s.release_times for s in region_after.sources] == orig_release


class TestObservationIOCLI:
    """observation_io CLI: --template / --check (机组侧工具)."""

    def test_template_to_file_and_check_passes(self, tmp_path):
        """生成的模板自身必须能通过 --check (自洽性)."""
        from flotsam_pipeline.observation_io import main

        out = tmp_path / "template.json"
        assert main(["--template", "--out", str(out), "--region", "长江口"]) == 0
        assert out.exists()
        # 模板自洽: 空观测合法
        assert main(["--check", str(out)]) == 0

    def test_template_stdout(self, capsys):
        from flotsam_pipeline.observation_io import main

        assert main(["--template"]) == 0
        text = capsys.readouterr().out
        assert "flotsam.observations/v1" in text
        assert '"observations": []' in text

    def test_check_valid_file(self, tmp_path):
        from flotsam_pipeline.observation_io import (
            main,
            observations_to_json,
        )

        p = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), p)
        assert main(["--check", str(p)]) == 0

    def test_check_invalid_file_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        p = tmp_path / "bad.json"
        p.write_text(
            json.dumps(
                {
                    "schema": "flotsam.observations/v1",
                    "observations": [
                        {
                            "t": 1.0,
                            "lon": 122.0,
                            "lat": 31.0,
                            "count": -1,
                            "confidence": 0.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        assert main(["--check", str(p)]) == 1

    def test_check_missing_file_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        assert main(["--check", str(tmp_path / "nope.json")]) == 1

    def test_check_malformed_json_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        p = tmp_path / "broken.json"
        p.write_text("{not json", encoding="utf-8")
        assert main(["--check", str(p)]) == 1

    def test_template_check_via_module_invocation(self, tmp_path):
        """python -m flotsam_pipeline.observation_io 可执行 (机组入口)."""
        import subprocess

        out = tmp_path / "t.json"
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.observation_io",
                "--template",
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r.returncode == 0, r.stderr
        r2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "flotsam_pipeline.observation_io",
                "--check",
                str(out),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r2.returncode == 0, r2.stderr
        assert "校验通过" in r2.stdout


class TestObservationMerge:
    """observation_io --merge: 多机组/多架次观测文件合并 (模式 3 工具)."""

    def _write_batch(self, tmp_path, name, obs, region="长江口", plan_ref=""):
        from flotsam_pipeline.observation_io import observations_to_json

        p = tmp_path / name
        observations_to_json(obs, p, region_name=region, mission_plan_ref=plan_ref)
        return p

    def test_merge_sorts_across_files_and_keeps_all(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        a = self._write_batch(
            tmp_path,
            "a.json",
            [
                Observation(
                    t=START_S + 3000,
                    lon=122.0,
                    lat=31.0,
                    count=1,
                    confidence=0.8,
                    drone_id=0,
                ),
            ],
        )
        b = self._write_batch(
            tmp_path,
            "b.json",
            [
                Observation(
                    t=START_S + 1000,
                    lon=122.2,
                    lat=31.1,
                    count=2,
                    confidence=0.7,
                    drone_id=1,
                ),
                Observation(
                    t=START_S + 2000,
                    lon=122.3,
                    lat=31.2,
                    count=3,
                    confidence=0.6,
                    drone_id=1,
                ),
            ],
        )
        obs, info = merge_observation_files([a, b])
        assert [o.t for o in obs] == [
            START_S + 1000,
            START_S + 2000,
            START_S + 3000,
        ]  # 跨文件全局时序
        assert info["n_total"] == 3
        assert info["n_duplicates_removed"] == 0
        assert info["region"] == "长江口" and not info["region_conflict"]

    def test_merge_dedupe_removes_exact_duplicates_only(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        dup = Observation(
            t=START_S, lon=122.0, lat=31.0, count=5, confidence=0.9, drone_id=0
        )
        a = self._write_batch(tmp_path, "a.json", [dup])
        b = self._write_batch(
            tmp_path,
            "b.json",
            [
                Observation(
                    t=START_S, lon=122.0, lat=31.0, count=5, confidence=0.9, drone_id=0
                ),  # 完全重复
                Observation(
                    t=START_S, lon=122.0, lat=31.0, count=6, confidence=0.9, drone_id=0
                ),  # count 不同 → 保留
            ],
        )
        obs, info = merge_observation_files([a, b], dedupe=True)
        assert info["n_total"] == 2 and info["n_duplicates_removed"] == 1
        # 默认不去重: 保留全部 3 条 (不静默丢数据)
        obs_all, info_all = merge_observation_files([a, b])
        assert info_all["n_total"] == 3

    def test_merge_region_conflict_left_blank(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        a = self._write_batch(
            tmp_path, "a.json", _sample_observations()[:1], region="长江口"
        )
        b = self._write_batch(
            tmp_path, "b.json", _sample_observations()[1:2], region="珠江口"
        )
        obs, info = merge_observation_files([a, b])
        assert info["region"] == "" and info["region_conflict"] is True

    def test_merge_invalid_input_raises_with_filename(self, tmp_path):
        from flotsam_pipeline.observation_io import merge_observation_files

        good = self._write_batch(tmp_path, "good.json", _sample_observations()[:1])
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "schema": "flotsam.observations/v1",
                    "observations": [
                        {
                            "t": 1.0,
                            "lon": 122.0,
                            "lat": 999.0,
                            "count": 1,
                            "confidence": 0.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="bad.json"):
            merge_observation_files([good, bad])
        with pytest.raises(ValueError, match="不存在"):
            merge_observation_files([tmp_path / "nope.json"])

    def test_cli_merge_to_file_then_check(self, tmp_path):
        """CLI: --merge 写文件 → 产物自洽 (--check 通过) + meta 溯源."""
        from flotsam_pipeline.observation_io import (
            main,
            observations_from_json,
        )

        a = self._write_batch(
            tmp_path, "a.json", _sample_observations()[:2], plan_ref="plan_x"
        )
        b = self._write_batch(
            tmp_path, "b.json", _sample_observations()[2:], plan_ref="plan_x"
        )
        out = tmp_path / "merged.json"
        assert main(["--merge", str(a), str(b), "--out", str(out)]) == 0
        assert out.exists()
        assert main(["--check", str(out)]) == 0  # 产物自洽
        d = json.loads(out.read_text(encoding="utf-8"))
        assert d["n_observations"] == 3
        assert d["meta"]["merged_from"] == [str(a), str(b)]
        assert d["mission_plan_ref"] == "plan_x"  # 一致才保留
        obs = observations_from_json(out)
        assert [o.t for o in obs] == sorted(o.t for o in obs)

    def test_cli_merge_stdout_is_pure_json(self, tmp_path, capsys):
        """stdout 只放纯 JSON (可管道); 摘要走 stderr."""
        from flotsam_pipeline.observation_io import main

        a = self._write_batch(tmp_path, "a.json", _sample_observations())
        assert main(["--merge", str(a)]) == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)  # stdout 整体可解析
        assert payload["schema"] == "flotsam.observations/v1"
        assert "3 条观测" in captured.err  # 摘要在 stderr

    def test_cli_merge_invalid_exit_1(self, tmp_path):
        from flotsam_pipeline.observation_io import main

        assert main(["--merge", str(tmp_path / "nope.json")]) == 1


class TestProbabilityFieldNC:
    """先验概率场持久化 (prior.nc) — 离线回放同化的前提."""

    def test_round_trip_preserves_field(self, tmp_path):
        from flotsam_pipeline.probability_field import (
            load_probability_field_nc,
            save_probability_field_nc,
        )

        pf = make_prob_field()
        pf.meta = {
            "duration_h": 48.0,
            "region": "test",
            "sources": [
                {
                    "label": "src",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, path, region_name="测试海域")
        back = load_probability_field_nc(path)

        np.testing.assert_array_equal(back.lon, pf.lon)
        np.testing.assert_array_equal(back.lat, pf.lat)
        np.testing.assert_allclose(back.prob, pf.prob)
        np.testing.assert_allclose(back.uncertainty, pf.uncertainty)
        assert back.meta["region"] == "test"
        assert back.meta["sources"][0]["label"] == "src"
        assert back.meta["sources"][0]["n_particles"] == 800

    def test_uncertainty_shape_matches_prob(self):
        """回归: _local_spread 曾返回 (H-1, W-1), 与概率场网格错位."""
        field = make_current_field()
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=400, label="src")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24.0,
            grid_res_deg=0.2,
            bbox=(121.0, 124.5, 30.0, 33.5),
        )
        assert (
            pf.uncertainty.shape == pf.prob.shape
        ), f"uncertainty {pf.uncertainty.shape} != prob {pf.prob.shape}"

    def test_local_spread_shape(self):
        from flotsam_pipeline.probability_field import _local_spread

        p = np.random.rand(36, 41)
        assert _local_spread(p).shape == (36, 41)
        assert _local_spread(np.zeros((4, 4))).shape == (4, 4)


class TestOfflineReplay:
    """--prior + --observations 离线回放: 对归档先验同化, 跳过预测."""

    def test_offline_replay_full(self, tmp_path, monkeypatch):
        """离线回放: 加载 prior.nc → 同化上传观测 → 报告/回收/归档, 不跑预测."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import (
            save_probability_field_nc,
        )

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)

        # 造一个归档先验 (模拟先前运行产出的 prior.nc)
        pf = make_prob_field()
        pf.meta = {
            "current_source": "ecco",
            "region": "yangtze",
            "sources": [
                {
                    "label": "长江口",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")

        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(prior_path),
                "--observations",
                str(obs_path),
            ],
        )
        rp.main()

        po = tmp_path / "pipeline_output"
        # 根 latest 布局: 有报告/分布场/回收/空计划/先验, 无演化 (离线模式)
        for name in (
            "run_manifest.json",
            "mission_plan.json",
            "recovery_plan.json",
            "distribution_field.nc",
            "prior.nc",
            "pollution_report.md",
        ):
            assert (po / name).exists(), f"根 latest 缺 {name}"
        assert not (po / "evolution.nc").exists(), "离线模式不应产演化"
        # 归档存在且含 prior.nc
        runs = list((po / "runs").glob("yangtze_*"))
        assert runs and (runs[0] / "prior.nc").exists()
        # staging 已清理
        assert not list((po / ".staging").glob("yangtze_*"))
        # manifest 标注离线回放
        import json as _json

        m = _json.loads((po / "run_manifest.json").read_text())
        assert m["summary"]["n_observations"] == 3  # 上传观测被同化
        assert m["summary"]["n_sorties"] == 0  # 离线模式无仿真架次

    def test_prior_requires_observations(self, tmp_path, monkeypatch):
        """--prior 单独使用应报错 (必须与 --observations 联用)."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            ["run_pipeline", "--region", "yangtze", "--prior", "/tmp/x.nc"],
        )
        with pytest.raises(SystemExit):
            rp.main()

    def test_missing_prior_raises(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        obs_path = tmp_path / "o.json"
        observations_to_json(_sample_observations(), obs_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(tmp_path / "nope.nc"),
                "--observations",
                str(obs_path),
            ],
        )
        with pytest.raises(FileNotFoundError):
            rp.main()


# ============================================================
# ②b 飞行简报 (flight_briefing) — 模式 3 机组侧文档
# ============================================================
class TestFlightBriefing:
    """mission_plan.json → 人工机组可读 Markdown 简报."""

    def _plan(self):
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        return plan_mission(pf, spec, t_start=START_S, top_k=8)

    def test_render_contains_waypoint_table(self):
        from flotsam_pipeline.flight_briefing import render_briefing

        plan = self._plan()
        text = render_briefing(
            plan, region_name="长江口", run_key="yangtze_20260817T000000Z"
        )
        assert "# 飞行简报 — 长江口" in text
        assert "| # | 纬度 | 经度 | 预计到达 (UTC) |" in text
        # 每个架次都有起飞/返回基地标注
        assert "(起飞/基地)" in text
        assert "(返回基地)" in text
        assert f"架次: {plan.n_sorties}" in text

    def test_render_no_wind_constraint(self):
        """无风场 → 规划器给全 horizon 哨兵窗口, 简报还原为"无风约束"."""
        from flotsam_pipeline.flight_briefing import render_briefing

        plan = self._plan()  # wind_uv_fn=None → 单个 max_wind_ms=0 哨兵窗口
        assert len(plan.wind_windows) == 1
        assert plan.wind_windows[0].max_wind_ms == 0.0
        text = render_briefing(plan)
        assert "无风约束" in text

    def test_render_real_wind_windows_listed(self):
        """真实风窗口 (max_wind_ms>0) → 逐条列出, 不当作哨兵."""
        from flotsam_pipeline.flight_briefing import render_briefing
        from flotsam_pipeline.models import MissionPlan, WindWindow

        plan = self._plan()
        plan.wind_windows = [
            WindWindow(t_start=START_S, t_end=START_S + 6 * 3600, max_wind_ms=8.5),
            WindWindow(
                t_start=START_S + 10 * 3600, t_end=START_S + 18 * 3600, max_wind_ms=6.0
            ),
        ]
        text = render_briefing(plan)
        assert "无风约束" not in text
        assert "最大风速 8.5 m/s" in text
        assert "最大风速 6.0 m/s" in text

    def test_render_lat_lon_hemisphere_format(self):
        from flotsam_pipeline.flight_briefing import render_briefing

        text = render_briefing(self._plan())
        # 东经北纬 → N/E 后缀, 4 位小数
        assert "N" in text and "E" in text
        # 航点坐标必须出现 (基地 121.8E/31.3N)
        assert "121.8000E" in text
        assert "31.3000N" in text

    def test_render_offline_replay_command_with_prior(self):
        """prior_relpath 给出 → 回放命令带 --prior (离线回放)."""
        from flotsam_pipeline.flight_briefing import render_briefing

        text = render_briefing(
            self._plan(),
            run_key="yangtze_20260817T000000Z",
            prior_relpath="pipeline_output/runs/yangtze_20260817T000000Z/prior.nc",
        )
        assert "--prior pipeline_output/runs/yangtze_20260817T000000Z/prior.nc" in text
        assert "--region yangtze" in text  # 区域键从 run_key 前缀推导

    def test_render_online_replay_command_without_prior(self):
        from flotsam_pipeline.flight_briefing import render_briefing

        text = render_briefing(self._plan(), run_key="pearl_20260817T000000Z")
        assert "--prior" not in text
        assert "--region pearl" in text
        assert "--observations obs.json" in text

    def test_render_empty_plan_offline_mode(self):
        """无架次 (离线回放运行) → 明示观测来自真实飞行."""
        from flotsam_pipeline.flight_briefing import render_briefing
        from flotsam_pipeline.models import MissionPlan

        text = render_briefing(MissionPlan(sorties=[], wind_windows=[]))
        assert "离线回放模式" in text

    def test_render_honest_boundaries(self):
        from flotsam_pipeline.flight_briefing import render_briefing

        text = render_briefing(self._plan())
        assert "诚实边界" in text
        assert "不是飞控指令" in text

    def test_briefing_from_plan_json_infers_region(self, tmp_path):
        """region_name 缺省 → 从 plan JSON 顶层 region 字段推断."""
        from flotsam_pipeline.flight_briefing import briefing_from_plan_json

        plan = self._plan()
        p = tmp_path / "mission_plan.json"
        plan_to_json(plan, p, region_name="珠江口")
        text = briefing_from_plan_json(p)
        assert "# 飞行简报 — 珠江口" in text

    def test_cli_stdout_and_out_file(self, tmp_path, capsys):
        from flotsam_pipeline.flight_briefing import main

        plan = self._plan()
        p = tmp_path / "mission_plan.json"
        plan_to_json(plan, p, region_name="长江口")

        assert main([str(p)]) == 0
        out = capsys.readouterr().out
        assert "# 飞行简报 — 长江口" in out

        out_path = tmp_path / "briefing.md"
        assert main([str(p), "--out", str(out_path), "--run-key", "yangtze_x"]) == 0
        assert out_path.exists()
        assert "飞行简报" in out_path.read_text(encoding="utf-8")

    def test_cli_missing_plan_exit_1(self, tmp_path):
        from flotsam_pipeline.flight_briefing import main

        assert main([str(tmp_path / "nope.json")]) == 1

    def test_cli_malformed_plan_exit_1(self, tmp_path):
        from flotsam_pipeline.flight_briefing import main

        p = tmp_path / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        assert main([str(p)]) == 1

    def test_cli_via_module_invocation(self, tmp_path):
        """python -m flotsam_pipeline.flight_briefing 可执行 (机组入口)."""
        import subprocess

        plan = self._plan()
        p = tmp_path / "mission_plan.json"
        plan_to_json(plan, p, region_name="长江口")
        r = subprocess.run(
            [sys.executable, "-m", "flotsam_pipeline.flight_briefing", str(p)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert r.returncode == 0, r.stderr
        assert "飞行简报" in r.stdout


class TestConsoleBriefingEndpoint:
    """GET /api/run/{key}/briefing — 控制台按需渲染飞行简报."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="简报测试海域")

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def test_briefing_renders_markdown(self, client):
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "text/markdown" in r.headers["content-type"]
        assert "# 飞行简报 — 简报测试海域" in r.text
        assert "| # | 纬度 | 经度 | 预计到达 (UTC) |" in r.text

    def test_briefing_without_prior_uses_online_replay(self, client):
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "--prior" not in r.text

    def test_briefing_with_prior_uses_offline_replay(self, client, tmp_path):
        """运行归档了 prior.nc → 回放命令自动带 --prior."""
        (tmp_path / "runs" / "test-run" / "prior.nc").write_bytes(b"stub")
        r = client.get("/api/run/test-run/briefing")
        assert r.status_code == 200
        assert "--prior" in r.text
        assert "prior.nc" in r.text

    def test_briefing_missing_plan_404(self, client, tmp_path):
        (tmp_path / "runs" / "no-plan").mkdir()
        r = client.get("/api/run/no-plan/briefing")
        assert r.status_code == 404


class TestConsoleUploadEndpoint:
    """POST /api/run/{key}/upload + GET upload-template — 模式 3 Web 上传."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        run_dir = runs_dir / "test-run"
        run_dir.mkdir(parents=True)
        pf = make_prob_field()
        spec = DroneSpec(n_drones=1, range_km=120.0, base_lon=121.5, base_lat=30.5)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=4)
        plan_to_json(plan, run_dir / "mission_plan.json", region_name="上传测试海域")
        # run_manifest.json (区域名来源)
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"region": {"key": "test", "name": "上传测试海域"}}),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    def _payload(self, observations):
        return {
            "schema": "flotsam.observations/v1",
            "observations": observations,
        }

    def test_template_prefills_region_and_plan_ref(self, client):
        r = client.get("/api/run/test-run/upload-template")
        assert r.status_code == 200
        t = r.json()
        assert t["schema"] == "flotsam.observations/v1"
        assert t["region"] == "上传测试海域"
        assert t["mission_plan_ref"] == "mission_plan.json"
        assert t["observations"] == []

    def test_upload_valid_archives_and_returns_replay_cmd(self, client, tmp_path):
        obs = _sample_observations()
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [
                    {
                        "t": o.t,
                        "lon": o.lon,
                        "lat": o.lat,
                        "count": o.count,
                        "confidence": o.confidence,
                    }
                    for o in obs
                ]
            ),
        )
        assert r.status_code == 201 or r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["n_observations"] == 3
        assert data["total_count"] == sum(o.count for o in obs)
        # 归档文件存在且可回读
        saved = tmp_path / "runs" / "test-run" / "uploaded_obs.json"
        assert saved.exists()
        from flotsam_pipeline.observation_io import observations_from_json

        back = observations_from_json(saved)
        assert len(back) == 3
        # 回放命令含区域键与归档路径 (无 prior → 不带 --prior)
        assert "--region test" in data["replay_command"]
        assert "uploaded_obs.json" in data["replay_command"]
        assert "--prior" not in data["replay_command"]

    def test_upload_with_prior_includes_prior_flag(self, client, tmp_path):
        (tmp_path / "runs" / "test-run" / "prior.nc").write_bytes(b"stub")
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [{"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 1, "confidence": 0.5}]
            ),
        )
        assert r.status_code == 200
        assert "--prior" in r.json()["replay_command"]
        assert "prior.nc" in r.json()["replay_command"]

    def test_upload_invalid_observations_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            json=self._payload(
                [{"t": 1.0, "lon": 122.0, "lat": 95.0, "count": 1, "confidence": 0.5}]
            ),
        )
        assert r.status_code == 422
        assert "校验失败" in r.json()["detail"]

    def test_upload_bad_schema_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            json={"schema": "other/v9", "observations": []},
        )
        assert r.status_code == 422

    def test_upload_malformed_json_422(self, client):
        r = client.post(
            "/api/run/test-run/upload",
            content=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422

    def test_upload_empty_batch_legal(self, client, tmp_path):
        """空观测批次 (无发现飞行) 合法归档."""
        r = client.post("/api/run/test-run/upload", json=self._payload([]))
        assert r.status_code == 200
        assert r.json()["n_observations"] == 0
        assert (tmp_path / "runs" / "test-run" / "uploaded_obs.json").exists()

    def test_upload_latest_rejected_409(self, client, tmp_path):
        """latest 伪运行无法归档 (旧布局无 runs 目录)."""
        (tmp_path / "distribution_field.nc").write_bytes(b"stub")
        r = client.post("/api/run/latest/upload", json=self._payload([]))
        assert r.status_code == 409

    def test_upload_unknown_run_404(self, client):
        r = client.post("/api/run/nope/upload", json=self._payload([]))
        assert r.status_code == 404


class TestConsoleReplayEndpoint:
    """POST /api/run/{key}/replay + GET /api/replay-status — 浏览器回放闭环.

    用假 Popen 替代真实子进程 (测试不跑管线); 任务状态走真实轮询逻辑.
    """

    class FakeProc:
        def __init__(self):
            self.pid = 99999
            self.rc = None  # None = 仍在运行

        def poll(self):
            return self.rc

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        monkeypatch.setattr(wc, "_JOB", None)

        # 假 Popen: 捕获命令, 不真正启动子进程
        fake = self.FakeProc()
        captured = {}

        class FakeSubprocess:
            STDOUT = -1  # app.py 用 subprocess.STDOUT 合并 stderr

            @staticmethod
            def Popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return fake

        monkeypatch.setattr(wc, "subprocess", FakeSubprocess)

        run_dir = runs_dir / "yangtze_20260817T000000Z"
        run_dir.mkdir(parents=True)
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"region": {"key": "yangtze", "name": "长江口"}}),
            encoding="utf-8",
        )

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        client._fake = fake
        client._captured = captured
        client._run_dir = run_dir
        client._wc = wc
        return client

    def test_replay_requires_uploaded_obs(self, client):
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 404
        assert "尚无归档观测" in r.json()["detail"]

    def test_replay_requires_prior(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 409
        assert "prior.nc" in r.json()["detail"]

    def test_replay_starts_job_and_polls_running(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")

        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "running"
        assert data["region"] == "yangtze"
        # 子进程命令: 离线回放 (region + prior + observations)
        cmd = client._captured["cmd"]
        assert "--prior" in cmd and "--observations" in cmd
        assert "yangtze" in cmd

        st = client.get("/api/replay-status").json()
        assert st["status"] == "running"
        assert st["region"] == "yangtze"

    def test_replay_single_task_lock(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )
        # 进行中再次触发 → 409
        r = client.post("/api/run/yangtze_20260817T000000Z/replay")
        assert r.status_code == 409
        assert "进行中" in r.json()["detail"]

    def test_replay_done_reports_new_run_key(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )

        # 模拟回放完成: 子进程退出码 0 + 新运行目录出现
        client._fake.rc = 0
        new_run = client._wc.RUNS_DIR / "yangtze_20260817T060000Z"
        new_run.mkdir(parents=True)

        st = client.get("/api/replay-status").json()
        assert st["status"] == "done"
        assert st["run_key"] == "yangtze_20260817T060000Z"
        assert st["exit_code"] == 0

        # 完成后可再次启动新回放
        client._fake.rc = None
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )

    def test_replay_failed_reports_exit_code(self, client):
        (client._run_dir / "uploaded_obs.json").write_text("{}", encoding="utf-8")
        (client._run_dir / "prior.nc").write_bytes(b"stub")
        assert (
            client.post("/api/run/yangtze_20260817T000000Z/replay").status_code == 200
        )
        client._fake.rc = 2
        st = client.get("/api/replay-status").json()
        assert st["status"] == "failed"
        assert "退出码 2" in st["error"]

    def test_replay_status_idle_without_job(self, client):
        st = client.get("/api/replay-status").json()
        assert st["status"] == "idle"

    def test_replay_latest_rejected(self, client, tmp_path):
        (tmp_path / "distribution_field.nc").write_bytes(b"stub")
        r = client.post("/api/run/latest/replay")
        assert r.status_code == 409


# ============================================================
# ③f 硬件适配翻译层 (hardware_adapter) — RFC 0002 模式 2
# ============================================================
class TestHardwareAdapter:
    """真实飞控接入的两条翻译缝 (出站航点线格式 + 入站检出校验).

    不含任何真实驱动 — 用桩子类实现 fly_mission, 验证翻译层契约.
    """

    def _plan_and_spec(self):
        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        plan = plan_mission(pf, spec, t_start=START_S, top_k=8)
        return plan, spec

    def test_waypoints_to_dict_schema_and_structure(self):
        from flotsam_pipeline.hardware_adapter import (
            WAYPOINTS_SCHEMA,
            waypoints_to_dict,
        )

        plan, spec = self._plan_and_spec()
        d = waypoints_to_dict(plan, spec, region_name="长江口")
        assert d["schema"] == WAYPOINTS_SCHEMA
        assert d["region"] == "长江口"
        assert d["n_sorties"] == plan.n_sorties
        # 机队参数齐全 (飞控需要)
        ds = d["drone_spec"]
        assert ds["cruise_speed_ms"] == spec.cruise_speed_ms
        assert ds["swath_width_m"] == spec.swath_width_m
        assert ds["base_lon"] == spec.base_lon
        # 逐架次航点: 双时间戳 + 经纬度
        for s in d["sorties"]:
            assert "drone_id" in s and s["start_iso"].endswith("Z")
            for w in s["waypoints"]:
                assert {"lon", "lat", "t_arrive", "t_arrive_iso"} <= set(w)
                assert w["t_arrive_iso"].endswith("Z")

    def test_waypoints_round_trip(self):
        from flotsam_pipeline.hardware_adapter import (
            waypoints_from_dict,
            waypoints_to_dict,
        )

        plan, spec = self._plan_and_spec()
        d = waypoints_to_dict(plan, spec)
        back = waypoints_from_dict(d)
        assert back["n_sorties"] == d["n_sorties"]
        assert (
            back["sorties"][0]["waypoints"][0]["lon"]
            == d["sorties"][0]["waypoints"][0]["lon"]
        )

    def test_waypoints_from_dict_rejects_bad_schema(self):
        from flotsam_pipeline.hardware_adapter import waypoints_from_dict

        with pytest.raises(ValueError):
            waypoints_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            waypoints_from_dict({"schema": "flotsam.waypoints/v99"})

    def test_waypoints_from_dict_rejects_missing_fields(self):
        from flotsam_pipeline.hardware_adapter import (
            WAYPOINTS_SCHEMA,
            waypoints_from_dict,
        )

        with pytest.raises(ValueError):
            waypoints_from_dict(
                {"schema": WAYPOINTS_SCHEMA, "sorties": [{"waypoints": []}]}
            )
        with pytest.raises(ValueError):
            waypoints_from_dict(
                {
                    "schema": WAYPOINTS_SCHEMA,
                    "sorties": [{"drone_id": 0, "waypoints": [{"lon": 1.0}]}],
                }
            )

    def test_detections_to_observations_validates(self):
        """入站检出走与 observation_io 相同的校验规则."""
        from flotsam_pipeline.hardware_adapter import detections_to_observations

        raw = [
            {
                "t": 3.0,
                "lon": 122.2,
                "lat": 31.1,
                "count": 5,
                "confidence": 0.9,
                "drone_id": 1,
            },
            {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 2, "confidence": 0.7},
        ]
        obs = detections_to_observations(raw)
        assert len(obs) == 2
        assert obs[0].t == 1.0 and obs[1].t == 3.0  # 时序升序
        assert obs[1].drone_id == 1
        assert obs[0].drone_id == -1  # 缺省

    def test_detections_to_observations_rejects_invalid(self):
        from flotsam_pipeline.hardware_adapter import detections_to_observations

        with pytest.raises(ValueError):
            detections_to_observations(
                [{"t": 1.0, "lon": 122.0, "lat": 95.0, "count": 1, "confidence": 0.5}]
            )
        with pytest.raises(ValueError):
            detections_to_observations(
                [{"t": 1.0, "lon": 122.0, "lat": 31.0, "count": -1, "confidence": 0.5}]
            )
        with pytest.raises(ValueError):
            detections_to_observations(
                [{"lon": 122.0, "lat": 31.0, "count": 1, "confidence": 0.5}]
            )

    def test_hardware_executor_drop_in_protocol(self):
        """桩子类只实现 fly_mission → 满足 SurveyExecutor 协议."""
        from flotsam_pipeline.hardware_adapter import (
            HardwareSurveyExecutor,
            validate_executor,
        )

        class StubAdapter(HardwareSurveyExecutor):
            def __init__(self, spec, detections):
                super().__init__(spec)
                self._detections = detections
                self.received = None

            def fly_mission(self, waypoints):
                self.received = waypoints
                return list(self._detections)

        plan, spec = self._plan_and_spec()
        detections = [
            {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 3, "confidence": 0.8},
        ]
        adapter = StubAdapter(spec, detections)
        assert validate_executor(adapter)  # runtime_checkable 通过

        obs = adapter.execute_plan(plan)
        assert len(obs) == 1 and obs[0].count == 3
        # 出站缝: fly_mission 收到的是航点线格式 (含 schema)
        assert adapter.received["schema"] == "flotsam.waypoints/v1"
        assert adapter.received["n_sorties"] == plan.n_sorties

    def test_hardware_executor_single_sortie(self):
        from flotsam_pipeline.hardware_adapter import HardwareSurveyExecutor

        class StubAdapter(HardwareSurveyExecutor):
            def fly_mission(self, waypoints):
                return [
                    {"t": 1.0, "lon": 122.0, "lat": 31.0, "count": 1, "confidence": 0.5}
                ]

        plan, spec = self._plan_and_spec()
        adapter = StubAdapter(spec)
        obs = adapter.execute(plan.sorties[0], spec)
        assert len(obs) == 1

    def test_hardware_executor_is_abstract(self):
        """fly_mission 抽象 — 不能直接实例化 (不虚构硬件能力)."""
        from flotsam_pipeline.hardware_adapter import HardwareSurveyExecutor

        with pytest.raises(TypeError):
            HardwareSurveyExecutor(DroneSpec())

    def test_hardware_executor_in_adaptive_loop(self):
        """桩适配器接入 run_adaptive_loop — 上下游无感知."""
        from flotsam_pipeline.hardware_adapter import HardwareSurveyExecutor

        class StubAdapter(HardwareSurveyExecutor):
            def fly_mission(self, waypoints):
                # 每次返回一条检出 (模拟机载视觉)
                return [
                    {
                        "t": START_S + 100,
                        "lon": 122.5,
                        "lat": 31.5,
                        "count": 4,
                        "confidence": 0.8,
                    }
                ]

        pf = make_prob_field()
        spec = DroneSpec(n_drones=2, range_km=150.0, base_lon=121.8, base_lat=31.3)
        adapter = StubAdapter(spec)
        result = run_adaptive_loop(
            pf, spec, adapter, t_start=START_S, max_rounds=2, top_k=6
        )
        assert result.n_rounds >= 1
        assert len(result.observations) >= 1  # 硬件检出被同化


# ============================================================
# ⑦b 回收规划双向契约 + RecoveryExecutor 协议 (recovery)
# ============================================================
class TestRecoveryIO:
    """recovery_plan.json 双向契约 (与 plan_io / observation_io 对称)."""

    def _make_plan(self):
        pf = make_prob_field()
        obs = [
            Observation(t=START_S, lon=122.5, lat=31.5, count=10, confidence=1.0),
            Observation(t=START_S, lon=123.5, lat=30.5, count=6, confidence=1.0),
        ]
        dist = assimilate(pf, obs)
        from flotsam_pipeline.recovery import plan_recovery

        return plan_recovery(dist, current_field=None, t_start=None, horizon_h=0.0)

    def test_round_trip_preserves_plan(self, tmp_path):
        from flotsam_pipeline.recovery import recovery_from_json, recovery_to_json

        plan = self._make_plan()
        assert plan.n_zones >= 1
        path = tmp_path / "recovery_plan.json"
        recovery_to_json(plan, path, region_name="测试海域")
        back = recovery_from_json(path)
        assert back.n_zones == plan.n_zones
        assert abs(back.confirmed_mass_fraction - plan.confirmed_mass_fraction) < 1e-9
        for a, b in zip(plan.zones, back.zones):
            assert a.zone_id == b.zone_id
            assert abs(a.lon - b.lon) < 1e-9
            assert abs(a.lat - b.lat) < 1e-9
            assert abs(a.mass_fraction - b.mass_fraction) < 1e-9
            assert abs(a.intercept_lon - b.intercept_lon) < 1e-9
            assert a.n_cells == b.n_cells

    def test_schema_versioned(self):
        from flotsam_pipeline.recovery import (
            RECOVERY_SCHEMA,
            recovery_from_dict,
            recovery_to_dict,
        )

        plan = self._make_plan()
        d = recovery_to_dict(plan)
        assert d["schema"] == RECOVERY_SCHEMA
        assert d["schema"].startswith("flotsam.recovery-plan/")
        with pytest.raises(ValueError):
            recovery_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            recovery_from_dict({"schema": "flotsam.recovery-plan/v99"})

    def test_zone_validation_rejects_invalid(self):
        from flotsam_pipeline.recovery import recovery_from_dict, recovery_to_dict

        plan = self._make_plan()
        base = recovery_to_dict(plan)

        def _mutate(**kw):
            d = json.loads(json.dumps(base))
            d["zones"][0].update(kw)
            return d

        with pytest.raises(ValueError):  # 纬度越界
            recovery_from_dict(_mutate(lat=95.0))
        with pytest.raises(ValueError):  # 质量份额越界
            recovery_from_dict(_mutate(mass_fraction=1.5))
        with pytest.raises(ValueError):  # 置信度越界
            recovery_from_dict(_mutate(confidence=-0.1))
        with pytest.raises(ValueError):  # 负格数
            recovery_from_dict(_mutate(n_cells=-1))
        with pytest.raises(ValueError):  # 布尔冒充数字
            recovery_from_dict(_mutate(lon=True))
        # 缺字段
        d = json.loads(json.dumps(base))
        del d["zones"][0]["intercept_lon"]
        with pytest.raises(ValueError):
            recovery_from_dict(d)

    def test_empty_zones_legal(self):
        """无已确认区 → 空 zones 合法 (不回读报错)."""
        from flotsam_pipeline.recovery import recovery_from_dict

        plan = recovery_from_dict(
            {
                "schema": "flotsam.recovery-plan/v1",
                "zones": [],
                "confirmed_mass_fraction": 0.0,
            }
        )
        assert plan.n_zones == 0

    def test_archived_run_recovery_plan_round_trips(self):
        """真实归档的 recovery_plan.json 可回读 (契约自洽)."""
        from flotsam_pipeline.recovery import recovery_from_json

        path = REPO_ROOT / "pipeline_output" / "recovery_plan.json"
        if not path.exists():
            pytest.skip("无归档 recovery_plan.json")
        plan = recovery_from_json(path)
        assert plan.n_zones >= 0
        assert 0.0 <= plan.confirmed_mass_fraction <= 1.0


class TestRecoveryExecutorProtocol:
    """RecoveryExecutor 协议边界预留 (与 SurveyExecutor 对称)."""

    def test_protocol_runtime_checkable(self):
        from flotsam_pipeline.recovery import (
            RecoveryAccounting,
            RecoveryExecutor,
            RecoveryPlan,
        )

        class StubRecovery:
            def execute(self, plan):
                return RecoveryAccounting(zones=[], recovered_mass=0.0)

        stub = StubRecovery()
        assert isinstance(stub, RecoveryExecutor)  # runtime_checkable

        plan = RecoveryPlan(zones=[], confirmed_mass_fraction=0.0)
        result = stub.execute(plan)
        assert result.n_zones_attempted == 0

    def test_non_conforming_object_fails_check(self):
        from flotsam_pipeline.recovery import RecoveryExecutor

        class NotAnExecutor:
            pass

        assert not isinstance(NotAnExecutor(), RecoveryExecutor)


class TestDryRun:
    """run_pipeline --dry-run: 离线预览配置 (无网络, 不写文件)."""

    def test_dry_run_online_previews_and_writes_nothing(
        self, tmp_path, monkeypatch, capsys
    ):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        # 若 dry-run 误触网络/流场加载, 立即失败
        monkeypatch.setattr(
            rp,
            "load_current_field",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("dry-run 不应拉取流场")
            ),
        )
        monkeypatch.setattr(
            rp.sys, "argv", ["run_pipeline", "--region", "yangtze", "--dry-run"]
        )
        rp.main()
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert "长江口" in out
        assert "仿真闭环" in out
        assert "网格" in out and "预期产物" in out
        # 不写任何文件: pipeline_output 不应被创建
        assert not (tmp_path / "pipeline_output").exists()

    def test_dry_run_offline_previews_inputs(self, tmp_path, monkeypatch, capsys):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), obs_path)

        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(prior_path),
                "--observations",
                str(obs_path),
                "--dry-run",
            ],
        )
        rp.main()
        out = capsys.readouterr().out
        assert "离线回放" in out
        assert "观测 3 条" in out
        assert "先验概率场" in out
        assert not (tmp_path / "pipeline_output").exists()

    def test_dry_run_prior_without_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                "/tmp/x.nc",
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_missing_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--observations",
                str(tmp_path / "nope.json"),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_missing_prior_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        obs_path = tmp_path / "obs.json"
        observations_to_json(_sample_observations(), obs_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(tmp_path / "nope.nc"),
                "--observations",
                str(obs_path),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_invalid_observations_exit_2(self, tmp_path, monkeypatch):
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--observations",
                str(bad),
                "--dry-run",
            ],
        )
        with pytest.raises(SystemExit) as e:
            rp.main()
        assert e.value.code == 2

    def test_dry_run_grid_matches_real_build(self):
        """预览网格维度 = build_probability_field 实际维度 (同 arange 公式)."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.regions import get_region

        region = get_region("yangtze")
        lon_min, lon_max, lat_min, lat_max = region.bbox
        nlon = len(np.arange(lon_min, lon_max + 0.05, 0.1))
        nlat = len(np.arange(lat_min, lat_max + 0.05, 0.1))
        # 与真实构建对照: 用合成流场跑一次 build_probability_field
        field = make_current_field()
        pf = build_probability_field(
            field, region.sources, duration_h=6.0, grid_res_deg=0.1, bbox=region.bbox
        )
        assert pf.nlon == nlon and pf.nlat == nlat
        assert rp._dry_run_preview is not None  # 函数存在 (冒烟)


class TestRunJson:
    """run_pipeline --json: stdout 最后一行机器可读运行摘要 (agentic 编排器)."""

    @staticmethod
    def _last_json(capsys):
        """编排器约定: 取 stdout 最后一行 json.loads."""
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        assert lines, "stdout 不应为空"
        return json.loads(lines[-1])

    def test_json_full_run_last_line_parseable(self, tmp_path, monkeypatch, capsys):
        """完整运行 + --json: 最后一行可解析, 字段齐全, 产物路径真实存在."""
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

        payload = self._last_json(capsys)
        assert payload["schema"] == "flotsam.run-summary/v1"
        assert payload["status"] == "ok"
        assert payload["mode"] == "simulation"
        assert payload["region"] == "yangtze"
        assert payload["run_key"].startswith("yangtze_")
        assert payload["duration_s"] >= 0
        # 产物路径 (相对仓库根) 在 tmp REPO_ROOT 下真实存在
        arts = payload["artifacts"]
        for key in (
            "manifest",
            "report_md",
            "field_nc",
            "evolution_nc",
            "mission_plan",
            "recovery_plan",
            "decision_trace",
            "prior",
        ):
            assert (tmp_path / arts[key]).exists(), f"产物缺失: {arts[key]}"
        # 决策轨迹: 停止原因合法且与轨迹文件一致
        assert payload["summary"]["termination"] in (
            "converged",
            "plateau",
            "max_rounds",
        )
        tr = json.loads((tmp_path / arts["decision_trace"]).read_text())
        assert tr["schema"] == "flotsam.decision-trace/v1"
        assert tr["termination"] == payload["summary"]["termination"]
        # 关键数值与 manifest 一致 (单一事实源交叉验证)
        m = json.loads((tmp_path / arts["manifest"]).read_text())
        s = payload["summary"]
        assert s["n_observations"] == m["summary"]["n_observations"]
        assert s["n_sorties"] == m["summary"]["n_sorties"]
        assert abs(s["total_estimated"] - m["summary"]["total_estimated"]) < 1e-6
        assert abs(s["coverage_percent"] - m["summary"]["coverage_percent"]) < 1e-6
        # 回收摘要与 recovery_plan.json 一致
        rec = json.loads((tmp_path / arts["recovery_plan"]).read_text())
        assert payload["recovery"]["n_zones"] == len(rec["zones"])

    def test_json_offline_replay_mode(self, tmp_path, monkeypatch, capsys):
        """离线回放 + --json: mode=offline-replay, 观测数如实."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {
            "current_source": "ecco",
            "region": "yangtze",
            "sources": [
                {
                    "label": "长江口",
                    "lon": 122.0,
                    "lat": 31.0,
                    "strength": 1.0,
                    "n_particles": 800,
                }
            ],
        }
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path, region_name="长江口")

        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(prior_path),
                "--observations",
                str(obs_path),
                "--json",
            ],
        )
        rp.main()

        payload = self._last_json(capsys)
        assert payload["schema"] == "flotsam.run-summary/v1"
        assert payload["status"] == "ok"
        assert payload["mode"] == "offline-replay"
        assert payload["summary"]["n_observations"] == 3
        assert "evolution_nc" not in payload["artifacts"]  # 离线模式无演化
        assert (tmp_path / payload["artifacts"]["recovery_plan"]).exists()

    def test_without_json_flag_no_summary_line(self, tmp_path, monkeypatch, capsys):
        """不加 --json: stdout 最后一行仍是人类可读横幅, 无 JSON 摘要."""
        import flotsam_pipeline.run_pipeline as rp
        from flotsam_pipeline.observation_io import observations_to_json
        from flotsam_pipeline.probability_field import save_probability_field_nc

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        pf = make_prob_field()
        pf.meta = {"current_source": "ecco", "region": "yangtze", "sources": []}
        prior_path = tmp_path / "prior.nc"
        save_probability_field_nc(pf, prior_path, region_name="长江口")
        obs_path = tmp_path / "uploaded.json"
        observations_to_json(_sample_observations(), obs_path)

        monkeypatch.setattr(
            rp.sys,
            "argv",
            [
                "run_pipeline",
                "--region",
                "yangtze",
                "--prior",
                str(prior_path),
                "--observations",
                str(obs_path),
            ],
        )
        rp.main()
        last = capsys.readouterr().out.splitlines()[-1]
        assert last == "=" * 60  # 横幅收尾, 非 JSON

    def test_json_with_dry_run_prints_no_summary(self, tmp_path, monkeypatch, capsys):
        """--dry-run --json: 干跑不产生运行, 不打印摘要 (预览文本照常)."""
        import flotsam_pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            rp.sys,
            "argv",
            ["run_pipeline", "--region", "yangtze", "--dry-run", "--json"],
        )
        rp.main()
        out = capsys.readouterr().out
        assert '"status": "ok"' not in out and '"run_key"' not in out


class TestBatchRegionsJson:
    """batch_regions --json: 聚合子进程 --json 摘要的批量机器可读汇总."""

    class _FakeProc:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    @staticmethod
    def _child_stdout(run_key="yangtze_20260817T000000Z"):
        """模拟 run_pipeline --json 子进程: 进度行 + 末行 JSON 摘要."""
        summary = {
            "status": "ok",
            "mode": "simulation",
            "region": "yangtze",
            "run_key": run_key,
            "duration_s": 2.0,
            "summary": {
                "n_rounds": 1,
                "n_sorties": 2,
                "n_observations": 3,
                "total_detected": 5,
                "total_distance_km": 100.0,
                "total_estimated": 240.0,
                "coverage_percent": 100.0,
            },
            "recovery": {"n_zones": 2, "confirmed_mass_fraction": 0.8},
        }
        return "[1] 概率场 ...\n" + json.dumps(summary, ensure_ascii=False)

    def test_parse_child_summary_takes_last_line(self):
        from flotsam_pipeline.batch_regions import _parse_child_summary

        payload = _parse_child_summary(self._child_stdout())
        assert payload is not None and payload["run_key"].startswith("yangtze_")
        # 末行非 JSON / 空输出 / 无 status 键 → None
        assert _parse_child_summary("进度行\n====") is None
        assert _parse_child_summary("") is None
        assert _parse_child_summary('{"foo": 1}') is None

    def test_batch_json_aggregates_and_exits_0(self, monkeypatch, capsys):
        """全成功: 末行批量 JSON, status=ok, 每区域 run_key/摘要聚合."""
        import flotsam_pipeline.batch_regions as br

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            region = cmd[cmd.index("--region") + 1]
            return self._FakeProc(
                returncode=0,
                stdout=self._child_stdout(f"{region}_20260817T000000Z"),
            )

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(
            br.sys,
            "argv",
            ["batch_regions", "--regions", "yangtze,pearl", "--json"],
        )
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 0
        # 子进程都带了 --json
        assert all("--json" in c for c in calls)

        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        assert payload["schema"] == "flotsam.batch-summary/v1"
        assert payload["status"] == "ok"
        assert payload["n_ok"] == 2 and payload["n_total"] == 2
        assert [r["region"] for r in payload["runs"]] == ["yangtze", "pearl"]
        assert payload["runs"][0]["run_key"] == "yangtze_20260817T000000Z"
        assert payload["runs"][1]["summary"]["n_sorties"] == 2
        assert payload["runs"][0]["recovery"]["n_zones"] == 2

    def test_batch_json_partial_failure_status_and_exit_1(self, monkeypatch, capsys):
        """单区域失败: status=partial, 失败区域带 error, 退出码 1."""
        import flotsam_pipeline.batch_regions as br

        def fake_run(cmd, **kw):
            region = cmd[cmd.index("--region") + 1]
            if region == "pearl":
                return self._FakeProc(returncode=1, stdout="", stderr="boom: 网络失败")
            return self._FakeProc(returncode=0, stdout=self._child_stdout())

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(
            br.sys,
            "argv",
            ["batch_regions", "--regions", "yangtze,pearl", "--json"],
        )
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 1

        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        assert payload["schema"] == "flotsam.batch-summary/v1"
        assert payload["status"] == "partial"
        assert payload["n_ok"] == 1 and payload["n_total"] == 2
        pearl = next(r for r in payload["runs"] if r["region"] == "pearl")
        assert pearl["ok"] is False and "boom" in pearl["error"]
        assert "run_key" not in pearl

    def test_batch_without_json_no_summary_line(self, monkeypatch, capsys):
        """不加 --json: 子进程不带 --json, 末行是人类汇总而非 JSON."""
        import flotsam_pipeline.batch_regions as br

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return self._FakeProc(returncode=0, stdout="✅ 完成\n====")

        monkeypatch.setattr(br.subprocess, "run", fake_run)
        monkeypatch.setattr(br.sys, "argv", ["batch_regions", "--regions", "yangtze"])
        with pytest.raises(SystemExit) as exc:
            br.main()
        assert exc.value.code == 0
        assert all("--json" not in c for c in calls)
        last = capsys.readouterr().out.splitlines()[-1]
        assert "成功 1/1" in last


class TestConsolePipelineRun:
    """POST /api/pipeline-run + GET /api/job-status — 控制台触发完整管线运行.

    与回放共享单任务槽; 用假 Popen 不真正启动子进程.
    """

    class FakeProc:
        def __init__(self):
            self.pid = 88888
            self.rc = None

        def poll(self):
            return self.rc

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        monkeypatch.setattr(wc, "_JOB", None)

        fake = self.FakeProc()
        captured = {}

        class FakeSubprocess:
            STDOUT = -1

            @staticmethod
            def Popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return fake

        monkeypatch.setattr(wc, "subprocess", FakeSubprocess)

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        client._fake = fake
        client._captured = captured
        client._wc = wc
        return client

    def test_pipeline_run_defaults(self, client):
        r = client.post("/api/pipeline-run", json={})
        assert r.status_code == 200
        data = r.json()
        assert data["kind"] == "pipeline"
        assert data["region"] == "yangtze"
        assert data["params"] == {"duration": 48.0, "drones": 2, "rounds": 5}
        cmd = client._captured["cmd"]
        assert "--region" in cmd and "yangtze" in cmd
        assert "--duration" in cmd and "48.0" in cmd

    def test_pipeline_run_custom_params(self, client):
        r = client.post(
            "/api/pipeline-run",
            json={"region": "pearl", "duration": 24, "drones": 3, "rounds": 2},
        )
        assert r.status_code == 200
        assert r.json()["region"] == "pearl"
        cmd = client._captured["cmd"]
        assert "pearl" in cmd and "24.0" in cmd and "3" in cmd and "2" in cmd

    def test_pipeline_run_unknown_region_422(self, client):
        r = client.post("/api/pipeline-run", json={"region": "atlantis"})
        assert r.status_code == 422
        assert "atlantis" in r.json()["detail"]

    def test_pipeline_run_bad_params_422(self, client):
        assert (
            client.post("/api/pipeline-run", json={"duration": 999}).status_code == 422
        )
        assert client.post("/api/pipeline-run", json={"drones": 0}).status_code == 422
        assert client.post("/api/pipeline-run", json={"rounds": "x"}).status_code == 422
        assert (
            client.post("/api/pipeline-run", json={"duration": True}).status_code == 422
        )

    def test_pipeline_run_single_slot_lock_with_replay(self, client, tmp_path):
        """管线运行与回放共享单任务槽: 进行中再触发 → 409."""
        assert client.post("/api/pipeline-run", json={}).status_code == 200
        r = client.post("/api/pipeline-run", json={})
        assert r.status_code == 409
        assert "进行中" in r.json()["detail"]

    def test_job_status_reports_kind_and_run_key(self, client):
        assert client.post("/api/pipeline-run", json={}).status_code == 200
        st = client.get("/api/job-status").json()
        assert st["status"] == "running" and st["kind"] == "pipeline"

        client._fake.rc = 0
        new_run = client._wc.RUNS_DIR / "yangtze_20260817T070000Z"
        new_run.mkdir(parents=True)
        st = client.get("/api/job-status").json()
        assert st["status"] == "done"
        assert st["run_key"] == "yangtze_20260817T070000Z"
        assert st["kind"] == "pipeline"

    def test_job_status_idle_without_job(self, client):
        assert client.get("/api/job-status").json()["status"] == "idle"

    def test_replay_status_compat_still_works(self, client):
        """旧 /api/replay-status 端点兼容 (共用任务槽)."""
        assert client.get("/api/replay-status").json()["status"] == "idle"


class TestRecoveryAccounting:
    """回收核算契约 flotsam.recovery-accounting/v1 (双向 + 校验)."""

    def _make_accounting(self):
        from flotsam_pipeline.recovery import RecoveryAccounting, ZoneAccounting

        return RecoveryAccounting(
            zones=[
                ZoneAccounting(
                    zone_id=0, deployed=True, recovered_mass=12.5, note="布设成功"
                ),
                ZoneAccounting(
                    zone_id=1, deployed=False, recovered_mass=0.0, note="海况超限"
                ),
            ],
            recovered_mass=12.5,
            meta={"executor": "stub"},
        )

    def test_round_trip_preserves_accounting(self, tmp_path):
        from flotsam_pipeline.recovery import accounting_from_json, accounting_to_json

        acc = self._make_accounting()
        path = tmp_path / "accounting.json"
        accounting_to_json(acc, path, region_name="测试海域")
        back = accounting_from_json(path)
        assert back.n_zones_attempted == 2
        assert back.n_zones_deployed == 1
        assert abs(back.recovered_mass - 12.5) < 1e-9
        assert back.zones[0].deployed is True
        assert back.zones[1].note == "海况超限"
        assert back.meta == {"executor": "stub"}

    def test_schema_versioned(self):
        from flotsam_pipeline.recovery import (
            ACCOUNTING_SCHEMA,
            accounting_from_dict,
            accounting_to_dict,
        )

        d = accounting_to_dict(self._make_accounting())
        assert d["schema"] == ACCOUNTING_SCHEMA
        assert d["n_zones_attempted"] == 2 and d["n_zones_deployed"] == 1
        with pytest.raises(ValueError):
            accounting_from_dict({"schema": "other/v9"})
        with pytest.raises(ValueError):
            accounting_from_dict({"schema": "flotsam.recovery-accounting/v99"})

    def test_zone_validation_rejects_invalid(self):
        from flotsam_pipeline.recovery import accounting_from_dict, accounting_to_dict

        base = accounting_to_dict(self._make_accounting())

        def _mutate(**kw):
            d = json.loads(json.dumps(base))
            d["zones"][0].update(kw)
            return d

        with pytest.raises(ValueError):  # deployed 须为布尔 (拒绝 1)
            accounting_from_dict(_mutate(deployed=1))
        with pytest.raises(ValueError):  # 负回收量
            accounting_from_dict(_mutate(recovered_mass=-1.0))
        with pytest.raises(ValueError):  # 布尔冒充数字
            accounting_from_dict(_mutate(recovered_mass=True))
        with pytest.raises(ValueError):  # note 须为字符串
            accounting_from_dict(_mutate(note=42))
        # 缺字段
        d = json.loads(json.dumps(base))
        del d["zones"][0]["deployed"]
        with pytest.raises(ValueError):
            accounting_from_dict(d)
        d = json.loads(json.dumps(base))
        del d["zones"][1]["zone_id"]
        with pytest.raises(ValueError):
            accounting_from_dict(d)

    def test_total_mass_validation(self):
        from flotsam_pipeline.recovery import accounting_from_dict

        with pytest.raises(ValueError):
            accounting_from_dict(
                {
                    "schema": "flotsam.recovery-accounting/v1",
                    "zones": [],
                    "recovered_mass": -5.0,
                }
            )
        with pytest.raises(ValueError):
            accounting_from_dict(
                {
                    "schema": "flotsam.recovery-accounting/v1",
                    "zones": [],
                    "recovered_mass": "12",
                }
            )

    def test_empty_zones_legal_and_defaults(self):
        """空核算合法; 缺省 recovered_mass=0, note=''."""
        from flotsam_pipeline.recovery import accounting_from_dict

        acc = accounting_from_dict(
            {
                "schema": "flotsam.recovery-accounting/v1",
                "zones": [{"zone_id": 0, "deployed": True}],
            }
        )
        assert acc.zones[0].recovered_mass == 0.0
        assert acc.zones[0].note == ""
        assert acc.n_zones_deployed == 1

    def test_zone_sum_need_not_equal_total(self):
        """逐区归因与总量口径可不同 (不做求和强制) — 契约如实保留两者."""
        from flotsam_pipeline.recovery import accounting_from_dict, accounting_to_dict

        acc = self._make_accounting()
        acc.recovered_mass = 99.0  # 总量 (称重) ≠ 逐区和 (12.5)
        back = accounting_from_dict(accounting_to_dict(acc))
        assert back.recovered_mass == 99.0
        assert sum(z.recovered_mass for z in back.zones) == 12.5


class TestDecisionTrace:
    """自适应闭环决策轨迹契约 flotsam.decision-trace/v1 (双向 + 校验)."""

    def _make_trace(self, termination="converged"):
        from flotsam_pipeline.decision_trace import DecisionTrace, RoundTrace

        return DecisionTrace(
            rounds=[
                RoundTrace(
                    round=0,
                    n_sorties=2,
                    distance_km=120.5,
                    n_observations=12,
                    n_detected=8,
                    mass_covered=0.4,
                    converged=False,
                ),
                RoundTrace(
                    round=1,
                    n_sorties=2,
                    distance_km=90.0,
                    n_observations=10,
                    n_detected=6,
                    mass_covered=0.8,
                    converged=True,
                ),
            ],
            termination=termination,
            mode="simulation",
            meta={"conf_target": 0.7},
        )

    def test_round_trip_preserves_trace(self, tmp_path):
        from flotsam_pipeline.decision_trace import trace_from_json, trace_to_json

        tr = self._make_trace()
        path = tmp_path / "decision_trace.json"
        trace_to_json(tr, path, region_name="测试海域")
        back = trace_from_json(path)
        assert back.n_rounds == 2
        assert back.termination == "converged"
        assert back.mode == "simulation"
        assert back.rounds[1].converged is True
        assert abs(back.rounds[0].distance_km - 120.5) < 1e-9
        assert back.meta == {"conf_target": 0.7}

    def test_schema_versioned_and_termination_validated(self):
        from flotsam_pipeline.decision_trace import (
            DECISION_TRACE_SCHEMA,
            trace_from_dict,
            trace_to_dict,
        )

        d = trace_to_dict(self._make_trace())
        assert d["schema"] == DECISION_TRACE_SCHEMA
        assert d["n_rounds"] == 2
        with pytest.raises(ValueError):
            trace_from_dict({"schema": "other/v9"})
        d2 = trace_to_dict(self._make_trace())
        d2["termination"] = "exploded"
        with pytest.raises(ValueError):
            trace_from_dict(d2)

    def test_round_validation_rejects_invalid(self):
        from flotsam_pipeline.decision_trace import trace_from_dict, trace_to_dict

        base = trace_to_dict(self._make_trace())

        def _mutate(**kw):
            d = json.loads(json.dumps(base))
            d["rounds"][0].update(kw)
            return d

        with pytest.raises(ValueError):  # converged 须为布尔 (拒绝 1)
            trace_from_dict(_mutate(converged=1))
        with pytest.raises(ValueError):  # mass_covered ∈ [0,1]
            trace_from_dict(_mutate(mass_covered=1.5))
        with pytest.raises(ValueError):  # 负航程
            trace_from_dict(_mutate(distance_km=-1.0))
        with pytest.raises(ValueError):  # 布尔冒充数字
            trace_from_dict(_mutate(n_sorties=True))
        d = json.loads(json.dumps(base))
        del d["rounds"][0]["n_observations"]  # 缺字段
        with pytest.raises(ValueError):
            trace_from_dict(d)

    def test_termination_from_rounds_inference(self):
        from flotsam_pipeline.decision_trace import termination_from_rounds

        class R:
            def __init__(self, converged, plateau):
                self.converged = converged
                self.plateau = plateau

        assert termination_from_rounds([]) == "max_rounds"
        assert termination_from_rounds([R(False, False)]) == "max_rounds"
        assert termination_from_rounds([R(True, False)]) == "converged"
        assert termination_from_rounds([R(False, True)]) == "plateau"

    def test_trace_from_result_maps_roundstats(self):
        from flotsam_pipeline.adaptive_loop import RoundStats
        from flotsam_pipeline.decision_trace import trace_from_result

        class FakeResult:
            rounds = [
                RoundStats(
                    round=0,
                    n_sorties=2,
                    distance_km=100.0,
                    n_observations=5,
                    n_detected=3,
                    mass_covered=0.6,
                    converged=False,
                    plateau=True,
                ),
            ]

        tr = trace_from_result(FakeResult(), mode="replay")
        assert tr.n_rounds == 1
        assert tr.termination == "plateau"
        assert tr.mode == "replay"
        assert tr.rounds[0].n_detected == 3

    def test_empty_rounds_legal(self):
        from flotsam_pipeline.decision_trace import trace_from_dict

        tr = trace_from_dict(
            {
                "schema": "flotsam.decision-trace/v1",
                "rounds": [],
                "termination": "max_rounds",
            }
        )
        assert tr.n_rounds == 0 and tr.mode == "simulation"


class TestConsoleDecisionTraceEndpoint:
    """GET /api/run/{key}/decision-trace — 决策轨迹 REST 出口."""

    def test_decision_trace_endpoint(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from flotsam_pipeline.decision_trace import (
            DecisionTrace,
            RoundTrace,
            trace_to_json,
        )

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / "trace-run"
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        tr = DecisionTrace(
            rounds=[
                RoundTrace(
                    round=0,
                    n_sorties=1,
                    distance_km=50.0,
                    n_observations=3,
                    n_detected=2,
                    mass_covered=0.5,
                    converged=True,
                )
            ],
            termination="converged",
        )
        trace_to_json(tr, run_dir / "decision_trace.json", region_name="测试")

        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        r = client.get("/api/run/trace-run/decision-trace")
        assert r.status_code == 200
        body = r.json()
        assert body["schema"] == "flotsam.decision-trace/v1"
        assert body["termination"] == "converged"
        assert body["rounds"][0]["n_sorties"] == 1

    def test_decision_trace_missing_404(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        from fastapi.testclient import TestClient

        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/decision-trace").status_code == 404


# ============================================================
# ③ 集合预报 (W3)
# ============================================================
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


# ============================================================
# ④ 反向平流溯源 (W4)
# ============================================================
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


# ============================================================
# ⑪ 贝叶斯数据同化 (W5)
# ============================================================
class TestBayesAssimilation:
    """W5: log-odds 贝叶斯同化 — 未检出负似然 / 饱和 / 置信导出 / A/B."""

    def _prior(self):
        """手工先验: 主热点 (15,15) + 次热点 (5,25), 其余零."""
        return make_prob_field()

    def _plan_over(self, prior, lon, lat, t=0.0):
        """构造覆盖指定格一个航点的 MissionPlan."""
        from flotsam_pipeline.models import MissionPlan, Sortie, Waypoint

        wp = Waypoint(lon=lon, lat=lat, t_arrive=t)
        sortie = Sortie(drone_id=0, waypoints=[wp], t_start=t, t_end=t + 60)
        return MissionPlan(sorties=[sortie], wind_windows=[])

    def test_param_validation(self):
        """0 < p_fa < p_d < 1 之外应抛 ValueError."""
        prior = self._prior()
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], p_detect=0.5, p_false_alarm=0.5)
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], p_detect=0.05, p_false_alarm=0.5)
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], p_detect=1.0, p_false_alarm=0.05)
        with pytest.raises(ValueError):
            assimilate_bayesian(prior, [], p_detect=0.75, p_false_alarm=0.0)

    def test_density_normalized(self):
        """后验密度归一化 (sum==1), 形状与先验一致."""
        prior = self._prior()
        dist = assimilate_bayesian(prior, [])
        assert dist.density.shape == prior.prob.shape
        np.testing.assert_allclose(dist.density.sum(), 1.0, rtol=1e-9)
        assert dist.meta["method"] == "bayesian_log_odds"

    def test_detection_raises_posterior(self):
        """检出应抬升该格后验存在概率."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        obs = [Observation(t=0.0, lon=lon, lat=lat, count=5, confidence=1.0)]
        dist = assimilate_bayesian(prior, obs)
        p_post = dist.meta["posterior_presence_prob"]
        p_prior = _prior_presence_prob(prior)[15, 15]
        assert p_post[15, 15] > p_prior, "检出应抬升存在概率"

    def test_nondetection_lowers_posterior(self):
        """已巡查未检出应降低该格后验 (启发式完全丢弃此信息)."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        plan = self._plan_over(prior, lon, lat)
        dist = assimilate_bayesian(prior, [], plan=plan)
        p_post = dist.meta["posterior_presence_prob"]
        p_prior = _prior_presence_prob(prior)[15, 15]
        assert p_post[15, 15] < p_prior, "未检出应降低存在概率"
        assert dist.meta["used_nondetection"] is True

    def test_nondetection_vs_heuristic_direction(self):
        """方向性对比: 未检出格贝叶斯后验 < 启发式后验 (启发式不变)."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        plan = self._plan_over(prior, lon, lat)
        bayes = assimilate_bayesian(prior, [], plan=plan)
        heur = assimilate(prior, [])
        # 启发式无观测时后验 == 先验 (归一化), 该格密度不变
        # 贝叶斯未检出后该格密度应低于启发式
        assert bayes.density[15, 15] < heur.density[15, 15]

    def test_repeated_detection_saturates(self):
        """重复检出: log-odds 有界增长, 后验存在概率渐近 1 但不爆."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        obs = [Observation(t=0.0, lon=lon, lat=lat, count=1, confidence=1.0)]
        p_prev = _prior_presence_prob(prior)[15, 15]
        gains = []
        for _ in range(6):
            obs = obs + [Observation(t=0.0, lon=lon, lat=lat, count=1, confidence=1.0)]
            dist = assimilate_bayesian(prior, obs)
            p_now = dist.meta["posterior_presence_prob"][15, 15]
            gains.append(p_now - p_prev)
            p_prev = p_now
        # 后验始终 < 1 (sigmoid 有界)
        assert p_prev < 1.0
        # 增量递减 (饱和): 后期增量 < 早期增量
        assert gains[-1] < gains[0], f"增量应递减 (饱和): {gains}"

    def test_repeated_nondetection_accumulates(self):
        """多轮未检出累积: 后验单调下降."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        plans = [self._plan_over(prior, lon, lat, t=float(i)) for i in range(4)]
        p_prev = _prior_presence_prob(prior)[15, 15]
        for k in range(1, len(plans) + 1):
            dist = assimilate_bayesian(prior, [], plan=plans[:k])
            p_now = dist.meta["posterior_presence_prob"][15, 15]
            assert p_now < p_prev, f"第 {k} 轮未检出后应继续下降"
            p_prev = p_now

    def test_confidence_not_hardcoded(self):
        """confidence 应从后验连续导出, 非三档硬编码 {0.1, 0.3, 0.8}.

        用 sigma_km=15 (大于格距 ~9km) 使高斯核跨多格连续变化,
        update_count 与后验确定性都连续 → confidence 取多个不同值.
        """
        prior = self._prior()
        obs = [
            Observation(
                t=0.0, lon=prior.lon[15], lat=prior.lat[15], count=3, confidence=1.0
            ),
            Observation(
                t=0.0, lon=prior.lon[17], lat=prior.lat[13], count=2, confidence=0.8
            ),
        ]
        dist = assimilate_bayesian(prior, obs, sigma_km=15.0)
        vals = np.unique(np.round(dist.confidence, 4))
        assert len(vals) > 3, f"confidence 应为连续值而非少量档位: {len(vals)} 个"
        # 且不应恰好是启发式的三档
        assert not set(np.round(vals, 1)) <= {0.1, 0.3, 0.8}

    def test_surveyed_mask_covers_waypoint(self):
        """surveyed_mask 应覆盖航点邻域."""
        prior = self._prior()
        lon, lat = prior.lon[15], prior.lat[15]
        plan = self._plan_over(prior, lon, lat)
        mask = surveyed_mask(prior, plan, swath_km=1.0)
        assert mask[15, 15], "航点所在格应被标记为已巡查"
        assert mask.sum() >= 1

    def test_surveyed_mask_accepts_list(self):
        """surveyed_mask 接受计划列表 (多轮累积)."""
        prior = self._prior()
        p1 = self._plan_over(prior, prior.lon[15], prior.lat[15], t=0.0)
        p2 = self._plan_over(prior, prior.lon[5], prior.lat[5], t=1.0)
        mask = surveyed_mask(prior, [p1, p2], swath_km=1.0)
        assert mask[15, 15] and mask[5, 5]

    def test_zero_prior_cell_flippable(self):
        """零先验格 log-odds 有限 (非 −inf), 重复检出可翻转."""
        prior = self._prior()
        # (20, 20) 先验为 0
        assert prior.prob[20, 20] == 0.0
        lon, lat = prior.lon[20], prior.lat[20]
        obs = [
            Observation(t=0.0, lon=lon, lat=lat, count=10, confidence=1.0)
            for _ in range(5)
        ]
        dist = assimilate_bayesian(prior, obs)
        p_post = dist.meta["posterior_presence_prob"][20, 20]
        assert np.isfinite(p_post), "零先验格后验应有限"
        assert p_post > 0.5, f"重复检出应翻转零先验格, 实际 {p_post:.3f}"

    def test_ab_bayes_suppresses_false_alarm(self):
        """A/B: 含虚警观测时, 贝叶斯用显式 p_fa 抑制虚警, 启发式无差别抬升.

        真值在主热点 (15,15); 观测含一个远离真值的低置信虚警 (25,25).
        度量 (对归一化语义稳健):
        1. 虚警格质量: 贝叶斯 < 启发式 (p_fa 抑制)
        2. 判别比 density[真值]/density[虚警]: 贝叶斯 > 启发式
        """
        prior = self._prior()
        obs = [
            Observation(
                t=0.0, lon=prior.lon[15], lat=prior.lat[15], count=5, confidence=1.0
            ),  # 真检出
            Observation(
                t=0.0, lon=prior.lon[25], lat=prior.lat[25], count=1, confidence=0.3
            ),  # 低置信虚警
        ]
        bayes = assimilate_bayesian(prior, obs)
        heur = assimilate(prior, obs)

        # 1) 虚警格质量: 贝叶斯应显著更低
        assert (
            bayes.density[25, 25] < heur.density[25, 25]
        ), f"贝叶斯应抑制虚警: {bayes.density[25,25]:.2e} vs {heur.density[25,25]:.2e}"
        # 2) 判别比: 贝叶斯把质量更集中到真值相对虚警
        ratio_b = bayes.density[15, 15] / max(bayes.density[25, 25], 1e-15)
        ratio_h = heur.density[15, 15] / max(heur.density[25, 25], 1e-15)
        assert ratio_b > ratio_h, f"贝叶斯判别比应更高: {ratio_b:.0f} vs {ratio_h:.0f}"

    def test_adaptive_loop_with_bayes_converges(self):
        """E2E: 贝叶斯同化器注入 run_adaptive_loop, 循环正常运行并检出.

        用 3 架/200km 配置 (2 架/150km 下规划器退化为基地原地航点,
        启发式路径同样退化 — 既有规划器局限, 非 W5 回归).
        """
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
        )
        assert result.n_rounds >= 1
        assert result.dist.meta["method"] == "bayesian_log_odds"
        # 至少一轮有检出 (真值由先验采样, 巡航应能检出)
        assert sum(r.n_detected for r in result.rounds) > 0
        # 未检出信息被使用 (plans 列表传入)
        assert result.dist.meta["used_nondetection"] is True


# ============================================================
# ⑫ EIG 期望信息增益规划器 (W6)
# ============================================================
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


# ============================================================
# ⑬ 概率验证框架 (W7)
# ============================================================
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


# ============================================================
# ⑭ VRP 航线优化 (W8)
# ============================================================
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


# ============================================================
# ⑮ 回收选址升级 (W9)
# ============================================================
class TestRecoverySiting:
    """W9: 全区粒子平流汇聚选址 + FTLE/LCS + 不确定性椭圆."""

    def _strain_field(self, alpha_h=0.1):
        """解析纯应变流 u=αx, v=−αy (大域, 粒子不出界)."""
        lon0, lat0 = 122.0, 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon = np.linspace(116, 128, 61)
        lat = np.linspace(25, 37, 61)
        LON, LAT = np.meshgrid(lon, lat)
        x_km = (LON - lon0) * 111.32 * coslat
        y_km = (LAT - lat0) * 111.32
        U = alpha_h * x_km / 3.6
        V = -alpha_h * y_km / 3.6
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _rotation_field(self, omega_h=0.2):
        """解析刚体旋转流 u=−ωy, v=ωx (等距变换, 无拉伸)."""
        lon0, lat0 = 122.0, 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon = np.linspace(120, 124, 41)
        lat = np.linspace(29, 33, 41)
        LON, LAT = np.meshgrid(lon, lat)
        x_km = (LON - lon0) * 111.32 * coslat
        y_km = (LAT - lat0) * 111.32
        U = -omega_h * y_km / 3.6
        V = omega_h * x_km / 3.6
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_ftle_strain_matches_analytic(self):
        """纯应变流 FTLE 应恒等于应变率 α (解析解)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        alpha_h = 0.1
        field = self._strain_field(alpha_h)
        lon_eval = np.linspace(121.5, 122.5, 11)
        lat_eval = np.linspace(30.5, 31.5, 11)
        r = ftle_field(field, lon_eval, lat_eval, float(field.time[0]), horizon_h=24.0)
        ftle = r["ftle"]
        assert ftle.shape == (11, 11)
        # 均匀应变: FTLE 处处 ≈ α, 方差极小
        assert ftle.mean() == pytest.approx(alpha_h, abs=0.005)
        assert ftle.std() < 0.005

    def test_ftle_rotation_near_zero(self):
        """刚体旋转流 (等距) FTLE 应 ≈ 0 (无拉伸)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        field = self._rotation_field(omega_h=0.2)
        lon = field.lon
        lat = field.lat
        r = ftle_field(field, lon, lat, float(field.time[0]), horizon_h=12.0)
        inner = r["ftle"][5:-5, 5:-5]
        assert (
            np.abs(inner).mean() < 0.01
        ), f"旋转流 FTLE 应≈0, 实际 {np.abs(inner).mean()}"

    def test_ftle_meta_records_params(self):
        """FTLE 返回 meta 记录 δ 与 T (跨参数比较的前提)."""
        from flotsam_pipeline.recovery_siting import ftle_field

        field = self._strain_field()
        lon_eval = np.linspace(121.5, 122.5, 5)
        lat_eval = np.linspace(30.5, 31.5, 5)
        r = ftle_field(field, lon_eval, lat_eval, float(field.time[0]), horizon_h=12.0)
        assert r["delta_deg"] > 0
        assert r["horizon_h"] == 12.0

    def test_convergence_intercept_shear_differs_from_centroid(self):
        """剪切流: 全区粒子汇聚选址 ≠ 质心平流 (质心是一阶矩, 汇聚点是质量集中处)."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        lon0, lat0 = 122.0, 31.0
        c = 0.3  # m/s per deg-lat
        lon = np.linspace(119, 125, 61)
        lat = np.linspace(28, 34, 61)
        LON, LAT = np.meshgrid(lon, lat)
        U = c * (LAT - 31.0)
        V = np.zeros_like(U)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        field = CurrentField2D(
            xr.Dataset(
                {
                    "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                    "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
                },
                coords={"lon": lon, "lat": lat, "time": times},
            )
        )
        cells = [(yi, 30, 1.0) for yi in range(25, 36)]
        r = convergence_intercept(
            field, cells, lon, lat, float(field.time[0]), horizon_h=24.0
        )
        # 拦截点应偏离质心 (剪切把南北端拉开)
        assert (
            abs(r["intercept_lon"] - r["centroid_lon"]) > 0.01
            or abs(r["intercept_lat"] - r["centroid_lat"]) > 0.01
        ), "剪切流下拦截点不应等于质心"
        assert r["n_particles"] == 11
        assert r["drift_km"] > 0

    def test_convergence_intercept_density_normalized(self):
        """汇聚密度场归一化 (sum==1), argmax 拦截点在域内."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        field = self._strain_field()
        lon = field.lon
        lat = field.lat
        cells = [(yi, xi, 1.0) for yi in range(28, 33) for xi in range(28, 33)]
        r = convergence_intercept(
            field, cells, lon, lat, float(field.time[0]), horizon_h=12.0
        )
        np.testing.assert_allclose(r["convergence_density"].sum(), 1.0, rtol=1e-6)
        assert (
            r["convergence_lon"].min()
            <= r["intercept_lon"]
            <= r["convergence_lon"].max()
        )
        assert (
            r["convergence_lat"].min()
            <= r["intercept_lat"]
            <= r["convergence_lat"].max()
        )

    def test_convergence_intercept_empty_raises(self):
        """空 cells / 全零权重 抛错."""
        from flotsam_pipeline.recovery_siting import convergence_intercept

        field = self._strain_field()
        lon, lat = field.lon, field.lat
        with pytest.raises(ValueError):
            convergence_intercept(field, [], lon, lat, float(field.time[0]))
        with pytest.raises(ValueError):
            convergence_intercept(
                field, [(30, 30, 0.0)], lon, lat, float(field.time[0])
            )

    def test_uncertainty_ellipse_shape(self):
        """椭圆: 半长轴 ≥ 半短轴, 中心 = 样本均值, 朝向有定义."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        rng = np.random.default_rng(0)
        n = 30
        lons = 122.0 + rng.normal(0, 0.05, n)
        lats = 31.0 + rng.normal(0, 0.03, n)
        e = intercept_uncertainty_ellipse(lons, lats)
        assert e["semi_major_km"] >= e["semi_minor_km"]
        assert e["semi_major_km"] > 0
        assert e["center_lon"] == pytest.approx(122.0, abs=0.02)
        assert e["center_lat"] == pytest.approx(31.0, abs=0.02)
        assert -180 <= e["orientation_deg"] <= 180
        assert e["n_samples"] == n

    def test_uncertainty_ellipse_anisotropic(self):
        """各向异性样本: 半长轴应显著大于半短轴."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        rng = np.random.default_rng(1)
        n = 50
        # 沿经度方向拉伸 (大 σ), 纬度方向窄 (小 σ)
        lons = 122.0 + rng.normal(0, 0.1, n)
        lats = 31.0 + rng.normal(0, 0.01, n)
        e = intercept_uncertainty_ellipse(lons, lats)
        assert (
            e["semi_major_km"] > 3 * e["semi_minor_km"]
        ), f"经向拉伸样本半长轴应远大于半短轴: {e['semi_major_km']:.1f} vs {e['semi_minor_km']:.1f}"

    def test_uncertainty_ellipse_too_few_raises(self):
        """<2 样本 / 长度不一致 抛错."""
        from flotsam_pipeline.recovery_siting import intercept_uncertainty_ellipse

        with pytest.raises(ValueError):
            intercept_uncertainty_ellipse(np.array([122.0]), np.array([31.0]))
        with pytest.raises(ValueError):
            intercept_uncertainty_ellipse(np.array([122.0, 122.1]), np.array([31.0]))


# ============================================================
# ⑯ 搁浅模型 (W10)
# ============================================================
class TestBeaching:
    """W10: 概率搁浅三态状态机 + 质量守恒账本."""

    def _coast_field(self, u_const=1.5):
        """合成海岸: 东侧 lon>123 为陆地 (NaN), 均匀东向流推向岸."""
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

    def _particles(self, field, n=10):
        t0 = float(field.time[0])
        return (
            xr.Dataset(
                {
                    "lon": ("p_id", np.full(n, 121.0)),
                    "lat": ("p_id", np.linspace(30, 33, n)),
                    "release_date": (
                        "p_id",
                        np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                    ),
                },
                coords={"p_id": np.arange(n, dtype=np.int64)},
            ),
            t0,
        )

    def test_param_validation(self):
        """p_beach / p_resuspend 越界抛错."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field()
        p0, t0 = self._particles(field, n=2)
        with pytest.raises(ValueError):
            advect_with_beaching(
                field, p0, t0, dt=1800.0, num_timesteps=4, save_every=4, p_beach=1.5
            )
        with pytest.raises(ValueError):
            advect_with_beaching(
                field,
                p0,
                t0,
                dt=1800.0,
                num_timesteps=4,
                save_every=4,
                p_resuspend=-0.1,
            )

    def test_certain_beaching_strands_all(self):
        """p_beach=1.0: 撞岸粒子全部搁浅, 停在最后海上位置."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=40)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=96,
            p_beach=1.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r.n_beached_final == 40
        assert r.beached_fraction_final == pytest.approx(1.0)
        # 搁浅位置在海岸线海上侧 (lon <= 123 + 容差)
        beached = r.state[:, -1] == 1
        assert np.all(r.lon[beached, -1] <= 123.05)

    def test_no_beaching_strands_none(self):
        """p_beach=0.0: 纯 no-beaching, 无搁浅 (沿岸滑行)."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=40)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=96,
            p_beach=0.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r.n_beached_final == 0
        assert r.ledger["n_beach_events"] == 0

    def test_mass_conservation_identity(self):
        """质量守恒恒等式: 每步 n_floating + n_beach + n_exited == n_total."""
        from flotsam_pipeline.beaching import (
            advect_with_beaching,
            check_mass_conservation,
        )

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=20)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.5,
            seed=42,
        )
        mc = check_mass_conservation(r)
        assert mc["conserved"], f"质量不守恒, 最大违反 {mc['max_violation']}"
        assert mc["max_violation"] == 0
        assert mc["n_total"] == 20

    def test_resuspension_events_occur(self):
        """p_resuspend>0: 再悬浮事件发生; p_resuspend=0: 无再悬浮."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=10)
        rr = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.5,
            seed=42,
        )
        assert rr.ledger["n_resuspend_events"] > 0, "应有再悬浮事件"
        assert rr.ledger["n_beach_events"] > 0, "应有搁浅事件"

        r_no = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=96,
            save_every=1,
            p_beach=1.0,
            p_resuspend=0.0,
            seed=42,
        )
        assert r_no.ledger["n_resuspend_events"] == 0

    def test_probabilistic_beaching_intermediate(self):
        """0 < p_beach < 1: 单次撞岸的搁浅比例介于 0 与 1 之间 (概率性).

        用 73 步使粒子约在末步撞岸一次 (96 步会反复撞岸, 每次独立掷骰
        最终必然搁浅 — 那是物理正确, 但测不出单次概率的中间值).
        """
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=60)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=73,
            save_every=73,
            p_beach=0.5,
            p_resuspend=0.0,
            seed=42,
        )
        frac = r.beached_fraction_final
        assert 0.0 < frac < 1.0, f"概率搁浅比例应在 (0,1), 实际 {frac}"

    def test_state_trajectory_shape(self):
        """输出形状: lon/lat/state 为 (n, n_save), exit_code 为 (n,)."""
        from flotsam_pipeline.beaching import advect_with_beaching

        field = self._coast_field(u_const=1.5)
        p0, t0 = self._particles(field, n=8)
        r = advect_with_beaching(
            field,
            p0,
            t0,
            dt=1800.0,
            num_timesteps=20,
            save_every=5,
            p_beach=1.0,
            seed=42,
        )
        assert r.lon.shape == (8, 4)
        assert r.lat.shape == (8, 4)
        assert r.state.shape == (8, 4)
        assert r.exit_code.shape == (8,)
        assert r.meta["p_beach"] == 1.0


# ============================================================
# ⑰ 卫星观测契约适配器 (W11)
# ============================================================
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


# ============================================================
# ⑱ 公民科学观测入口 (W12)
# ============================================================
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


# ============================================================
# ⑲ 粒子分类 / 多类别 windage (W13)
# ============================================================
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


# ============================================================
# ⑳ 多尺度嵌套 (W15)
# ============================================================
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


# ============================================================
# ⑯ 季节/季风预报模式 (W16)
# ============================================================
class TestSeasonal:
    """季节风函数 + 月度情景 + 季节聚合 + 浮标自洽性."""

    @staticmethod
    def _monsoon_field():
        """稳态弱东向流场, 覆盖季风带 (20-35N)."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(20, 35, 51)
        U = np.full((len(lat), len(lon)), 0.15)
        V = np.zeros_like(U)
        times = pd.date_range("2025-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_seasonal_factor_phase(self):
        """季节谐波: 1 月中 ≈ +1 (冬), 7 月中 ≈ −1 (夏), 春秋分附近 ≈ 0."""
        from flotsam_pipeline.seasonal import seasonal_factor

        s_jan = seasonal_factor(np.array([pd.Timestamp("2025-01-20").timestamp()]))[0]
        s_jul = seasonal_factor(np.array([pd.Timestamp("2025-07-20").timestamp()]))[0]
        assert s_jan > 0.99
        assert s_jul < -0.99
        # 春秋分附近接近 0
        s_apr = seasonal_factor(np.array([pd.Timestamp("2025-04-25").timestamp()]))[0]
        s_oct = seasonal_factor(np.array([pd.Timestamp("2025-10-25").timestamp()]))[0]
        assert abs(s_apr) < 0.15 and abs(s_oct) < 0.15

    def test_seasonal_wind_reversal(self):
        """季风带内 (25N): 冬季风比稳态更偏西南, 夏季更偏东北."""
        from flotsam_pipeline.seasonal import seasonal_wind_u_v
        from flotsam_pipeline.wind import climate_wind_u_v

        lat = np.array([25.0])
        lon = np.array([122.0])
        tw = pd.Timestamp("2025-01-15").timestamp()
        ts = pd.Timestamp("2025-07-15").timestamp()
        u0, v0 = climate_wind_u_v(lat, lon)
        uw, vw = seasonal_wind_u_v(lat, lon, np.array([tw]))
        us, vs = seasonal_wind_u_v(lat, lon, np.array([ts]))
        assert uw[0] < u0[0] and vw[0] < v0[0]  # 冬季偏西南
        assert us[0] > u0[0] and vs[0] > v0[0]  # 夏季偏东北

    def test_seasonal_wind_none_is_steady(self):
        """t=None 退化为稳态气候风 (与 climate_wind_u_v 一致)."""
        from flotsam_pipeline.seasonal import seasonal_wind_u_v
        from flotsam_pipeline.wind import climate_wind_u_v

        lat = np.array([25.0, 30.0])
        lon = np.array([122.0, 123.0])
        un, vn = seasonal_wind_u_v(lat, lon, None)
        u0, v0 = climate_wind_u_v(lat, lon)
        np.testing.assert_allclose(un, u0)
        np.testing.assert_allclose(vn, v0)

    def test_southern_hemisphere_monsoon_negligible(self):
        """季风带中心 25N → 南半球 (-25S) 季风扰动趋零."""
        from flotsam_pipeline.seasonal import seasonal_wind_u_v
        from flotsam_pipeline.wind import climate_wind_u_v

        lat = np.array([-25.0])
        lon = np.array([122.0])
        tw = pd.Timestamp("2025-01-15").timestamp()
        uws, vws = seasonal_wind_u_v(lat, lon, np.array([tw]))
        u0s, v0s = climate_wind_u_v(lat, lon)
        assert abs(uws[0] - u0s[0]) < 1e-3
        assert abs(vws[0] - v0s[0]) < 1e-3

    def test_monthly_scenarios_normalized(self):
        """12 个月情景各自归一化, 且月份键完整."""
        from flotsam_pipeline.seasonal import monthly_release_scenarios

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=400, label="季风带源")
        scen = monthly_release_scenarios(
            field,
            [src],
            year=2025,
            duration_h=24 * 10,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.03,
            seed=42,
        )
        assert set(scen) == set(range(1, 13))
        for m, pf in scen.items():
            assert abs(pf.prob.sum() - 1.0) < 1e-6, f"month {m} not normalized"

    def test_seasonal_centroid_separation(self):
        """季风反转驱动季节分离: 冬季质心在夏季质心的西南."""
        from flotsam_pipeline.seasonal import (
            aggregate_seasonal,
            monthly_release_scenarios,
        )

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=600, label="源")
        scen = monthly_release_scenarios(
            field,
            [src],
            year=2025,
            duration_h=24 * 15,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.03,
            seed=42,
        )
        sm = aggregate_seasonal(scen)

        def centroid(p):
            LON, LAT = np.meshgrid(sm.lon, sm.lat)
            return (LON * p).sum(), (LAT * p).sum()

        cw = centroid(sm.season_prob["winter"])
        cs = centroid(sm.season_prob["summer"])
        assert cw[0] < cs[0] and cw[1] < cs[1]

    def test_aggregate_normalization_and_shape(self):
        """季节/年度场归一化, 季节性指数与峰值月形状正确."""
        from flotsam_pipeline.seasonal import (
            aggregate_seasonal,
            monthly_release_scenarios,
        )

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=400, label="源")
        scen = monthly_release_scenarios(
            field,
            [src],
            year=2025,
            duration_h=24 * 10,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.03,
            seed=42,
        )
        sm = aggregate_seasonal(scen)
        assert set(sm.season_prob) == {"winter", "spring", "summer", "autumn"}
        for p in sm.season_prob.values():
            assert abs(p.sum() - 1.0) < 1e-6
        assert abs(sm.annual_prob.sum() - 1.0) < 1e-6
        assert sm.seasonality_index.shape == sm.annual_prob.shape
        assert sm.peak_month.shape == sm.annual_prob.shape
        assert sm.seasonality_index.min() >= 0.0

    def test_aggregate_grid_mismatch_raises(self):
        """不同网格的月度场聚合应报错."""
        from flotsam_pipeline.seasonal import aggregate_seasonal

        lon1 = np.linspace(120, 125, 31)
        lon2 = np.linspace(120, 126, 31)  # 不同范围
        lat = np.linspace(20, 35, 31)
        p = np.zeros((31, 31))
        p[15, 15] = 1.0
        f1 = ProbabilityField(lon=lon1, lat=lat, prob=p, uncertainty=np.zeros_like(p))
        f2 = ProbabilityField(lon=lon2, lat=lat, prob=p, uncertainty=np.zeros_like(p))
        with pytest.raises(ValueError):
            aggregate_seasonal({1: f1, 2: f2})

    def test_season_hotspots_sorted(self):
        """季节热点按概率降序."""
        from flotsam_pipeline.seasonal import (
            aggregate_seasonal,
            monthly_release_scenarios,
            season_hotspots,
        )

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=400, label="源")
        scen = monthly_release_scenarios(
            field,
            [src],
            year=2025,
            duration_h=24 * 10,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.03,
            seed=42,
        )
        sm = aggregate_seasonal(scen)
        hs = season_hotspots(sm, "winter", top_k=5)
        assert len(hs) == 5
        probs = [h["prob"] for h in hs]
        assert probs == sorted(probs, reverse=True)
        with pytest.raises(KeyError):
            season_hotspots(sm, "nonexistent", top_k=3)

    def test_drifter_self_consistency(self):
        """同模型独立种子的'浮标'样本与预报季节图空间相关 > 0.9."""
        from flotsam_pipeline.seasonal import (
            aggregate_seasonal,
            monthly_release_scenarios,
            validate_seasonal_with_drifters,
        )

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=800, label="源")
        kw = dict(
            year=2025, duration_h=24 * 15, grid_res_deg=0.25, dt_s=3600.0, windage=0.03
        )
        fc = aggregate_seasonal(monthly_release_scenarios(field, [src], seed=42, **kw))
        ob = aggregate_seasonal(monthly_release_scenarios(field, [src], seed=777, **kw))
        res = validate_seasonal_with_drifters(
            fc, {s: ob.season_prob[s] for s in ob.season_prob}
        )
        assert set(res) == {"winter", "spring", "summer", "autumn"}
        for s, r in res.items():
            assert r["spatial_correlation"] > 0.9, f"{s} self-consistency too low"

    def test_drifter_shape_mismatch_raises(self):
        """浮标密度场形状与概率图不一致应报错."""
        from flotsam_pipeline.seasonal import (
            aggregate_seasonal,
            monthly_release_scenarios,
            validate_seasonal_with_drifters,
        )

        field = self._monsoon_field()
        src = ReleaseSource(lon=122.0, lat=27.0, n_particles=300, label="源")
        sm = aggregate_seasonal(
            monthly_release_scenarios(
                field,
                [src],
                year=2025,
                duration_h=24 * 5,
                grid_res_deg=0.5,
                dt_s=3600.0,
                windage=0.03,
                seed=42,
            )
        )
        bad = np.zeros((5, 5))
        with pytest.raises(ValueError):
            validate_seasonal_with_drifters(sm, {"winter": bad})


# ============================================================
# ⑰ 长期归趋统计 (W17)
# ============================================================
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


# ============================================================
# 流场归档 I/O (W18 反向溯源前提)
# ============================================================
class TestCurrentsIO:
    """currents.nc 归档/重建往返一致性."""

    def test_round_trip_identical(self, tmp_path):
        """save → load: U/V/lon/lat/time 逐位一致, bilinear 插值."""
        from flotsam_pipeline.hycom_currents import (
            load_current_field_nc,
            save_current_field_nc,
        )

        field = make_current_field(u_const=0.3, v_const=0.1)
        p = tmp_path / "currents.nc"
        save_current_field_nc(field, p, region_name="测试海域")
        f2 = load_current_field_nc(p)
        np.testing.assert_allclose(f2.U, field.U)
        np.testing.assert_allclose(f2.V, field.V)
        np.testing.assert_allclose(f2.lon, field.lon)
        np.testing.assert_allclose(f2.lat, field.lat)
        np.testing.assert_allclose(f2.time, field.time)
        assert f2.interpolation == "bilinear"

    def test_round_trip_preserves_nan_land(self, tmp_path):
        """陆地 NaN 掩码往返保持 (in_ocean 判定不变)."""
        from flotsam_pipeline.hycom_currents import (
            load_current_field_nc,
            save_current_field_nc,
        )

        lon = np.linspace(120, 125, 21)
        lat = np.linspace(29, 34, 21)
        U = np.full((len(lat), len(lon)), 0.2)
        U[:, 15:] = np.nan  # 东侧陆地
        times = pd.date_range("2000-01-01", periods=2, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 2, axis=2)),
                "V": (
                    ["lat", "lon", "time"],
                    np.repeat(np.zeros_like(U)[:, :, None], 2, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        p = tmp_path / "currents.nc"
        save_current_field_nc(field, p)
        f2 = load_current_field_nc(p)
        # U 形状 (time, lat, lon): 东侧 lon>=15 为陆地 NaN
        assert np.isnan(f2.U[0, 5, 18]) and not np.isnan(f2.U[0, 5, 5])
        # in_ocean 判定一致
        assert f2.in_ocean_2d(np.array([121.0]), np.array([31.0]))[0]
        assert not f2.in_ocean_2d(np.array([124.5]), np.array([31.0]))[0]

    def test_backtrack_on_archived_field_moves_west(self, tmp_path):
        """归档场驱动反向积分: 东向流 → 回溯终点在西侧 (往返自洽)."""
        from flotsam_pipeline.backtrack import backtrack_2d
        from flotsam_pipeline.hycom_currents import (
            load_current_field_nc,
            save_current_field_nc,
        )

        field = make_current_field(u_const=0.3, v_const=0.0)
        p = tmp_path / "currents.nc"
        save_current_field_nc(field, p)
        f2 = load_current_field_nc(p)
        t_end = float(f2.time[-1])
        blon, blat = backtrack_2d(
            f2, np.array([122.5]), np.array([31.5]), t_end, duration_h=24
        )
        # 0.3 m/s × 24h ≈ 25.9 km ≈ 0.27° (31.5°N)
        assert blon[0] < 122.5
        assert 122.5 - blon[0] == pytest.approx(0.27, abs=0.05)
        assert blat[0] == pytest.approx(31.5, abs=0.01)


# ============================================================
# 集合预报 I/O (W18 不确定性图层前提)
# ============================================================
class TestEnsembleIO:
    """ensemble.nc 归档/重建往返一致性."""

    def _small_ensemble(self):
        from flotsam_pipeline.ensemble import EnsembleConfig, build_ensemble

        field = make_current_field(u_const=0.3, v_const=0.1)
        src = ReleaseSource(lon=122.0, lat=31.0, n_particles=200, label="源")
        return build_ensemble(
            field,
            [src],
            EnsembleConfig(n_members=3),
            duration_h=12,
            grid_res_deg=0.25,
            dt_s=3600.0,
            windage=0.02,
            seed=42,
        )

    def test_round_trip_identical(self, tmp_path):
        """save → load: 成员/均值/离散度/坐标逐位一致."""
        from flotsam_pipeline.ensemble import load_ensemble_nc, save_ensemble_nc

        ens = self._small_ensemble()
        p = tmp_path / "ensemble.nc"
        save_ensemble_nc(ens, p, region_name="测试")
        e2 = load_ensemble_nc(p)
        assert e2.n_members == ens.n_members == 3
        np.testing.assert_allclose(e2.lon, ens.lon)
        np.testing.assert_allclose(e2.lat, ens.lat)
        np.testing.assert_allclose(e2.mean, ens.mean)
        np.testing.assert_allclose(e2.spread, ens.spread)
        for i in range(3):
            np.testing.assert_allclose(e2.members[i], ens.members[i])

    def test_mean_normalized_spread_positive(self, tmp_path):
        """均值归一化 (sum≈1), 扰动成员间离散度 > 0."""
        from flotsam_pipeline.ensemble import load_ensemble_nc, save_ensemble_nc

        ens = self._small_ensemble()
        p = tmp_path / "ensemble.nc"
        save_ensemble_nc(ens, p)
        e2 = load_ensemble_nc(p)
        assert e2.mean.sum() == pytest.approx(1.0, abs=1e-6)
        assert e2.spread.max() > 0
        assert (e2.spread >= 0).all()


# ============================================================
# 合成样例流场 (W19 一键部署)
# ============================================================
class TestSampleData:
    """sample_data 合成场: 结构合法 + 可驱动离线管线."""

    def test_build_sample_field_structure(self):
        """合成场: 维度正确, 陆地 NaN, 海洋流速物理量级."""
        from flotsam_pipeline.sample_data import build_sample_field

        ds = build_sample_field()
        assert set(ds.data_vars) == {"U", "V"}
        assert ds.sizes["time"] == 3
        assert ds.sizes["lat"] > 10 and ds.sizes["lon"] > 10
        U = ds.U.isel(time=0).values
        # 有陆地 (NaN) 也有海洋 (有限值)
        assert np.isnan(U).sum() > 0
        assert np.isfinite(U).sum() > 0
        # 海洋流速物理量级 (< 1 m/s)
        assert np.nanmax(np.abs(U)) < 1.0

    def test_coastline_west_is_land(self):
        """岸线以西为陆: 长江口源 (122.3E) 在海, 内陆 (120.8E) 在陆."""
        from flotsam_pipeline.sample_data import build_sample_field

        ds = build_sample_field()
        U = ds.U.isel(time=0)
        # 长江口源位置应为海洋 (非 NaN)
        ocean_pt = U.sel(lat=31.2, lon=122.3, method="nearest")
        assert np.isfinite(float(ocean_pt.values))
        # 岸线以西应为陆地 (NaN)
        land_pt = U.sel(lat=31.2, lon=120.8, method="nearest")
        assert np.isnan(float(land_pt.values))

    def test_generate_and_load_via_env_override(self, tmp_path, monkeypatch):
        """generate_sample_data 写盘 → FLOTSAM_ECCO_NC 覆盖 → ecco 加载."""
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.sample_data import generate_sample_data

        out = tmp_path / "sample.nc"
        generate_sample_data(out, verbose=False)
        assert out.exists()
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(out))
        field, src = load_current_field(source="ecco", bbox=(121.0, 125.0, 29.5, 33.0))
        assert src == "ecco"
        assert field.U.shape[0] == 3  # 3 天
        assert field.U.shape[1] > 10 and field.U.shape[2] > 10

    def test_sample_field_drives_offline_pipeline(self, tmp_path, monkeypatch):
        """合成场可驱动 build_probability_field (离线闭环核心)."""
        from flotsam_pipeline.hycom_currents import load_current_field
        from flotsam_pipeline.probability_field import build_probability_field
        from flotsam_pipeline.sample_data import generate_sample_data

        out = tmp_path / "sample.nc"
        generate_sample_data(out, verbose=False)
        monkeypatch.setenv("FLOTSAM_ECCO_NC", str(out))
        field, _ = load_current_field(source="ecco", bbox=(121.0, 125.0, 29.5, 33.0))
        src = ReleaseSource(lon=122.3, lat=31.2, n_particles=300, label="长江口")
        pf = build_probability_field(
            field,
            [src],
            duration_h=24,
            grid_res_deg=0.1,
            bbox=(121.0, 125.0, 29.5, 33.0),
            windage=0.02,
            seed=42,
        )
        assert pf.prob.sum() == pytest.approx(1.0, abs=1e-6)
        assert (pf.prob > 0).sum() > 0


# ============================================================
# ⑱ 逐类搁浅/归趋 (N4: W13 × W10 × W17 融合)
# ============================================================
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


# ============================================================
# ⑲ 动力学盆地划分 / 拉格朗日归趋图 (N3: W17 升级)
# ============================================================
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


# ============================================================
# N5 · 打包自洽性 (flotsam_pipeline 可独立安装, 不依赖 web_demo)
# ============================================================
class TestPackaging:
    """N5: flotsam_pipeline 自洽性回归 — 内核/风场已 vendored 进包.

    背景: 打包 (pip install) 的包不能靠 sys.path hack 引用仓库内 web_demo/
    的模块. N5 把 numpy_advector / wind_climate / wind_era5 复制进包并改为
    相对导入. 这组测试固化"包自洽"这一不变量, 防止回退到 sys.path hack.
    """

    PKG_DIR = REPO_ROOT / "flotsam_pipeline"

    def test_vendored_kernel_importable_from_package(self):
        """包内 numpy_advector 可直接相对导入, 暴露内核公共 API."""
        from flotsam_pipeline.numpy_advector import (
            CurrentField2D,
            XorshiftRNG,
            advect_2d,
            constrain_longitude,
            degrees_lat_to_meters,
            degrees_lon_to_meters,
            eddy_diffusion_step_2d,
            meters_to_degrees_lat,
            meters_to_degrees_lon,
            taylor2_displacement_2d,
            update_position_no_beaching_2d,
        )

        assert callable(advect_2d)
        assert CurrentField2D is not None

    def test_vendored_wind_modules_importable(self):
        """包内 wind_climate / wind_era5 可直接相对导入."""
        from flotsam_pipeline.wind_climate import climate_wind_u_v
        from flotsam_pipeline.wind_era5 import make_era5_wind_fn

        assert callable(climate_wind_u_v)
        assert callable(make_era5_wind_fn)

    def test_vendored_kernel_matches_web_demo_source(self):
        """防漂移: 包内内核与 web_demo 原始副本逐字节一致.

        诚实边界: 这是"单一事实源仍在 web_demo"的过渡期守卫. 一旦 web_demo
        内核演进, 需同步更新包内副本 (或反过来以包内为源). 测试失败 =
        两份副本已分叉, 必须人工裁决.
        """
        vendored = (self.PKG_DIR / "numpy_advector.py").read_bytes()
        original = (REPO_ROOT / "web_demo" / "numpy_advector.py").read_bytes()
        assert vendored == original, (
            "flotsam_pipeline/numpy_advector.py 与 web_demo/numpy_advector.py "
            "已分叉 — 请同步两份副本"
        )

    def test_vendored_wind_matches_web_demo_source(self):
        """防漂移: 包内风场模块与 web_demo/web 原始副本逐字节一致."""
        for name in ("wind_climate.py", "wind_era5.py"):
            vendored = (self.PKG_DIR / name).read_bytes()
            original = (REPO_ROOT / "web_demo" / "web" / name).read_bytes()
            assert vendored == original, f"{name} 与 web_demo/web 副本已分叉"

    def test_no_sys_path_hack_into_web_demo(self):
        """包内任何模块不得再向 sys.path 注入 web_demo (打包不兼容)."""
        offenders = []
        for py in self.PKG_DIR.glob("*.py"):
            text = py.read_text(encoding="utf-8")
            if "sys.path.insert" in text and "web_demo" in text:
                offenders.append(py.name)
        assert not offenders, f"发现 sys.path→web_demo hack: {offenders}"

    def test_package_imports_without_repo_on_path(self):
        """子进程从干净 sys.path 导入包 (仅包目录), 不依赖仓库其它部分.

        模拟 pip 安装后的导入环境: sys.path 只含 flotsam_pipeline 的父目录
        (即包本身可被找到的最小路径), 不含 web_demo. 若包仍靠 hack 引用
        web_demo, 此导入会失败.
        """
        import subprocess

        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            # 显式移除任何 web_demo 路径, 模拟安装环境
            "sys.path[:] = [p for p in sys.path if 'web_demo' not in p]\n"
            "import flotsam_pipeline as fp\n"
            "from flotsam_pipeline.numpy_advector import advect_2d\n"
            "from flotsam_pipeline.wind import get_wind_uv_fn\n"
            "print('IMPORT_OK', fp.__version__)\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert "IMPORT_OK" in r.stdout


# ============================================================
# N1 · 季节漂移信号 vs 真实 NOAA 浮标
# ============================================================
class TestSeasonalValidation:
    """seasonal_validation.py — 参数化季风 vs 浮标观测季节循环.

    合成测试用解析速度场构造轨迹 (不联网); 真实数据测试在 ERDDAP
    不可达时自动 skip (保持离线基线全绿).
    """

    @staticmethod
    def _track(lon0, lat0, u_ms, v_ms, t_start, n=20, dt_h=6.0, drifter_id="t"):
        """匀速合成轨迹 (DrifterTrack). u/v 单位 m/s."""
        from flotsam_pipeline.external_validation import DrifterTrack

        dt = dt_h * 3600.0
        time = t_start + np.arange(n) * dt
        lat = lat0 + np.arange(n) * (v_ms * dt / 111320.0)
        lon = lon0 + np.arange(n) * (u_ms * dt / (111320.0 * np.cos(np.deg2rad(lat0))))
        return DrifterTrack(drifter_id=drifter_id, time=time, lon=lon, lat=lat)

    def test_increments_recover_uniform_velocity(self):
        """解析基准: 0.5 m/s 东向轨迹 → 增量 u_ms ≈ 0.5."""
        from flotsam_pipeline.seasonal_validation import drifter_velocity_increments

        t0 = np.datetime64("2015-01-10").astype("datetime64[s]").astype(np.float64)
        tr = self._track(122.0, 30.0, u_ms=0.5, v_ms=0.0, t_start=t0)
        inc = drifter_velocity_increments([tr])
        assert len(inc["t"]) == 19
        np.testing.assert_allclose(inc["u_ms"], 0.5, atol=1e-6)
        np.testing.assert_allclose(inc["v_ms"], 0.0, atol=1e-9)

    def test_increments_gap_and_band_filtering(self):
        """间隙段 (dt>max_dt_h) 丢弃; 纬度带过滤生效."""
        from flotsam_pipeline.seasonal_validation import drifter_velocity_increments

        t0 = np.datetime64("2015-01-10").astype("datetime64[s]").astype(np.float64)
        tr = self._track(122.0, 30.0, u_ms=0.1, v_ms=0.0, t_start=t0, n=10)
        # 人为制造 24h 间隙: 把第 5 点之后整体后移 18h
        tr.time[5:] += 18 * 3600.0
        inc = drifter_velocity_increments([tr], max_dt_h=12.0)
        assert len(inc["t"]) == 8  # 9 段 − 1 间隙段
        # 纬度带: 轨迹在 30N, 带 [20,25] → 全被滤掉
        inc2 = drifter_velocity_increments([tr], lat_min=20.0, lat_max=25.0)
        assert len(inc2["t"]) == 0

    def test_seasonal_mean_velocity(self):
        """冬季西向 / 夏季东向轨迹 → 季节均值符号正确."""
        from flotsam_pipeline.seasonal_validation import seasonal_mean_velocity
        from flotsam_pipeline.seasonal_validation import drifter_velocity_increments

        tw = np.datetime64("2015-01-10").astype("datetime64[s]").astype(np.float64)
        ts = np.datetime64("2015-07-10").astype("datetime64[s]").astype(np.float64)
        winter = self._track(
            122.0, 25.0, u_ms=-0.05, v_ms=0.0, t_start=tw, drifter_id="w"
        )
        summer = self._track(
            122.0, 25.0, u_ms=+0.05, v_ms=0.0, t_start=ts, drifter_id="s"
        )
        inc = drifter_velocity_increments([winter, summer])
        obs = seasonal_mean_velocity(inc)
        assert obs["winter"]["u_ms"] < 0
        assert obs["summer"]["u_ms"] > 0
        np.testing.assert_allclose(obs["winter"]["u_ms"], -0.05, atol=1e-6)
        np.testing.assert_allclose(obs["summer"]["u_ms"], +0.05, atol=1e-6)

    def test_model_anomaly_winter_negative_summer_positive(self):
        """季风带中心: 冬季 u 风异常为负 (偏东→西), 夏季为正."""
        from flotsam_pipeline.seasonal_validation import model_seasonal_u_anomaly

        anom = model_seasonal_u_anomaly(lat=25.0, lon=122.0, year=2015)
        assert anom["winter"] < -0.9  # s≈+1, m=1 → −s·m ≈ −1
        assert anom["summer"] > 0.9
        # 远离季风带 (50N) → 权重 m 近零, 异常近零
        far = model_seasonal_u_anomaly(lat=50.0, lon=122.0, year=2015)
        assert abs(far["winter"]) < 0.1

    def test_reversal_skill_perfect_shape(self):
        """观测异常 = 模型形状 × 常数 + 偏移 → 相关 = 1."""
        from flotsam_pipeline.seasonal_validation import (
            model_seasonal_u_anomaly,
            seasonal_reversal_skill,
        )

        model = model_seasonal_u_anomaly(lat=25.0, lon=122.0, year=2015)
        obs = {
            s: {"u_ms": 0.02 + 0.05 * model[s], "v_ms": 0.0, "n": 100} for s in model
        }
        skill = seasonal_reversal_skill(obs, model)
        assert skill["correlation"] == pytest.approx(1.0, abs=1e-9)
        assert skill["sign_agreement"] == 1.0
        assert skill["n_seasons"] == 4

    def test_reversal_skill_insufficient_seasons_raises(self):
        from flotsam_pipeline.seasonal_validation import seasonal_reversal_skill

        with pytest.raises(ValueError):
            seasonal_reversal_skill(
                {"winter": {"u_ms": -0.05, "v_ms": 0.0, "n": 10}},
                {"winter": -1.0},
            )

    def test_validate_end_to_end_synthetic(self):
        """端到端 (合成): 季节速度跟随季风形状 + 背景流 → 高相关."""
        from flotsam_pipeline.seasonal_validation import (
            model_seasonal_u_anomaly,
            validate_seasonal_against_drifters,
        )

        model = model_seasonal_u_anomaly(lat=25.0, lon=122.0, year=2015)
        starts = {
            "winter": "2015-01-10",
            "spring": "2015-04-10",
            "summer": "2015-07-10",
            "autumn": "2015-10-10",
        }
        tracks = []
        for i, (season, date) in enumerate(starts.items()):
            t0 = np.datetime64(date).astype("datetime64[s]").astype(np.float64)
            u = 0.02 + 0.05 * model[season]  # 背景流 + 季风形状
            tracks.append(
                self._track(
                    122.0, 25.0, u_ms=u, v_ms=0.0, t_start=t0, drifter_id=f"d{i}"
                )
            )
        res = validate_seasonal_against_drifters(
            tracks, lat=25.0, lon=122.0, year=2015, lat_band=(20.0, 30.0)
        )
        assert res["skill"]["correlation"] > 0.95
        assert res["n_increments"] == 4 * 19
        assert "honest_boundary" in res

    def test_real_drifters_monsoon_reversal(self):
        """真实 NOAA 浮标 (东海 2015): 季风模型与观测季节反转正相关.

        需网络 (AOML ERDDAP); 不可达时 skip — 离线基线不受影响.
        断言基于 2026-08-22 实测: 冬季 u≈−0.05 m/s, 春夏 u≈+0.05 m/s,
        与参数化季风的冬负夏正形状一致 (相关 >0.5, 符号一致 ≥50%).
        """
        from flotsam_pipeline.external_validation import fetch_gdp_drifters
        from flotsam_pipeline.seasonal_validation import (
            validate_seasonal_against_drifters,
        )

        t0 = np.datetime64("2015-01-01").astype("datetime64[s]").astype(np.float64)
        t1 = np.datetime64("2016-01-01").astype("datetime64[s]").astype(np.float64)
        try:
            tracks = fetch_gdp_drifters(
                115.0,
                132.0,
                18.0,
                34.0,
                t0,
                t1,
                min_track_points=4,
                timeout_s=90,
            )
        except RuntimeError as e:
            pytest.skip(f"ERDDAP 不可达 (离线): {e}")
        if len(tracks) < 8:
            pytest.skip(f"浮标太少 ({len(tracks)}), 无法做季节统计")
        res = validate_seasonal_against_drifters(
            tracks, lat=25.0, lon=122.0, year=2015, lat_band=(20.0, 30.0)
        )
        skill = res["skill"]
        assert skill["n_seasons"] == 4
        assert skill["correlation"] > 0.5, (
            f"季风形状相关 {skill['correlation']:.2f} 过低; "
            f"观测异常 {skill['observed_anomaly']}"
        )
        assert skill["sign_agreement"] >= 0.5


# ============================================================
# N7 · ML 代理模型 (W14 复活, 合成训练对)
# ============================================================
try:
    import sklearn  # noqa: F401

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - 取决于环境
    _HAS_SKLEARN = False


@pytest.mark.skipif(not _HAS_SKLEARN, reason="scikit-learn 未安装 (可选依赖)")
class TestEmulator:
    """emulator.py — 平流内核的确定性映射代理 (合成训练, A/B vs 平凡基线).

    诚实边界: 代理学的是内核映射本身 (加速 what-if), 不引入新物理,
    不声称真实海洋技巧. 需要 scikit-learn (缺失时 skip).
    """

    @staticmethod
    def _shear_field():
        """空间变化流场 (剪切 + 涡旋): local_v×dt 基线不再精确."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = (
            0.25
            + 0.12 * np.sin(np.deg2rad((LAT - 29) * 72))
            - 0.15 * np.exp(-(((LON - 123.2) ** 2 + (LAT - 31.6) ** 2) / 0.7))
        )
        V = 0.08 + 0.10 * np.cos(np.deg2rad((LON - 120) * 60)) + 0.005 * (LON - 122.5)
        times = pd.date_range("2000-01-01", periods=5, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_local_flow_features_uniform_field(self):
        """均匀流场: 梯度特征 = 0, 速度特征 = 常值."""
        from flotsam_pipeline.emulator import local_flow_features

        field = make_current_field(u_const=0.3, v_const=0.1)
        feat = local_flow_features(field, 122.0, 31.0, float(field.time[0]))
        assert feat.shape == (6,)
        np.testing.assert_allclose(feat[:2], [0.3, 0.1], atol=1e-9)
        np.testing.assert_allclose(feat[2:], 0.0, atol=1e-9)

    def test_local_flow_features_shear_nonzero(self):
        """剪切流场: 梯度特征非零."""
        from flotsam_pipeline.emulator import local_flow_features

        field = self._shear_field()
        feat = local_flow_features(field, 122.0, 31.0, float(field.time[0]))
        assert np.abs(feat[2:]).max() > 1e-4

    def test_generate_training_pairs_shapes_and_consistency(self):
        """训练对: 形状 (n,9)/(n,2); 位移 = 内核终点 − 起点 (抽查)."""
        from flotsam_pipeline.emulator import generate_training_pairs
        from flotsam_pipeline.external_validation import predict_endpoint

        field = self._shear_field()
        X, Y = generate_training_pairs(
            field, bbox=(121.0, 124.0, 30.0, 33.0), n=20, duration_h=24.0, seed=1
        )
        assert X.shape == (20, 9) and Y.shape == (20, 2)
        # 抽查第 0 点: 位移与内核一致
        elon, elat = predict_endpoint(
            field, X[0, 0], X[0, 1], float(field.time[0]), 24.0
        )
        np.testing.assert_allclose(Y[0], [elon - X[0, 0], elat - X[0, 1]], atol=1e-9)
        # duration 列一致
        np.testing.assert_allclose(X[:, -1], 24.0)

    def test_fit_predict_and_beats_baseline(self):
        """A/B 核心断言: 代理误差显著低于 local_v×dt 基线 (剪切场)."""
        from flotsam_pipeline.emulator import (
            EndpointEmulator,
            generate_training_pairs,
            score_emulator,
        )

        field = self._shear_field()
        X, Y = generate_training_pairs(
            field, bbox=(121.0, 124.0, 30.0, 33.0), n=400, duration_h=48.0, seed=0
        )
        rng = np.random.default_rng(7)
        idx = rng.permutation(len(X))
        ntr = int(0.8 * len(X))
        emu = EndpointEmulator().fit(X[idx[:ntr]], Y[idx[:ntr]])
        res = score_emulator(emu, X[idx[ntr:]], Y[idx[ntr:]], lat_ref=31.5)
        assert res["n_test"] == len(X) - ntr
        assert res["baseline_err_km"] > 1.0, "剪切场基线误差应显著"
        assert res["improvement"] > 0.3, (
            f"代理应显著优于基线: emu={res['emulator_err_km']:.2f}km "
            f"base={res['baseline_err_km']:.2f}km"
        )

    def test_predict_endpoint_close_to_kernel(self):
        """单点代理终点 vs 内核终点: 千米级一致 (非千米级偏差)."""
        from flotsam_pipeline.emulator import (
            EndpointEmulator,
            generate_training_pairs,
        )
        from flotsam_pipeline.external_validation import (
            haversine_km,
            predict_endpoint,
        )

        field = self._shear_field()
        X, Y = generate_training_pairs(
            field, bbox=(121.0, 124.0, 30.0, 33.0), n=400, duration_h=48.0, seed=0
        )
        emu = EndpointEmulator().fit(X, Y)
        errs = []
        for lo, la in [(122.0, 31.0), (123.0, 32.0), (121.5, 30.5)]:
            e_lon, e_lat = emu.predict_endpoint(field, lo, la)
            k_lon, k_lat = predict_endpoint(field, lo, la, float(field.time[0]), 48.0)
            errs.append(haversine_km(e_lat, e_lon, k_lat, k_lon))
        assert np.mean(errs) < 3.0, f"代理终点平均偏差 {np.mean(errs):.2f}km 过大"

    def test_unfitted_predict_raises(self):
        from flotsam_pipeline.emulator import EndpointEmulator

        with pytest.raises(RuntimeError):
            EndpointEmulator().predict_displacement(np.zeros((1, 9)))


class TestSeasonalFate:
    """G1: 季节化长期归趋 (W16 季风风 × W17 长期搁浅引擎耦合)."""

    def _coast_field(self, u_const=0.0):
        """合成海岸: 东侧 lon>123 陆地; u_const=0 → 纯风驱场景."""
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

    def _particles(self, field, n=40, lon0=122.5, lat0=31.5):
        t0 = float(field.time[0])
        return (
            xr.Dataset(
                {
                    "lon": ("p_id", np.full(n, lon0)),
                    "lat": ("p_id", np.linspace(lat0 - 0.5, lat0 + 0.5, n)),
                    "release_date": (
                        "p_id",
                        np.full(n, pd.Timestamp(t0, unit="s").to_datetime64()),
                    ),
                },
                coords={"p_id": np.arange(n, dtype=np.int64)},
            ),
            t0,
        )

    def test_degenerate_zero_monsoon_bit_identical(self):
        """退化性质: 季风幅度=0 → 与稳态气候风长期归趋逐位一致."""
        from flotsam_pipeline.fate_stats import run_long_term_fate
        from flotsam_pipeline.seasonal_fate import run_seasonal_long_term_fate
        from flotsam_pipeline.wind import climate_wind_u_v

        field = self._coast_field(u_const=0.05)
        p0, t0 = self._particles(field)
        kw = dict(dt_s=6 * 3600, save_every=4, p_beach=0.6, seed=7)
        fate_seasonal = run_seasonal_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=60,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 0.0, "monsoon_v": 0.0},
            **kw,
        )
        fate_steady = run_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=60,
            windage=0.03,
            wind_uv_fn=climate_wind_u_v,
            **kw,
        )
        assert np.array_equal(fate_seasonal.result.lon, fate_steady.result.lon)
        assert np.array_equal(fate_seasonal.result.lat, fate_steady.result.lat)
        assert np.array_equal(fate_seasonal.result.state, fate_steady.result.state)
        assert np.array_equal(
            fate_seasonal.beached_fraction_curve, fate_steady.beached_fraction_curve
        )

    def test_engine_consumes_time_varying_wind(self):
        """时变消费: 同粒子同参数, 1 月释放向西漂, 7 月释放向东漂."""
        from flotsam_pipeline.seasonal_fate import run_seasonal_long_term_fate

        field = self._coast_field(u_const=0.0)  # 纯风驱
        _, t0 = self._particles(field)
        mk = {"monsoon_u": 8.0, "monsoon_v": 2.5}
        kw = dict(
            dt_s=6 * 3600, save_every=4, p_beach=0.0, seed=3, eddy_diffusivity=0.0
        )
        jan = float(pd.Timestamp("2000-01-15").timestamp())
        jul = float(pd.Timestamp("2000-07-15").timestamp())
        p0_jan, _ = self._particles(field)
        p0_jul, _ = self._particles(field)
        # 手工改 release_date 锚定月份
        p0_jan["release_date"] = (
            "p_id",
            np.full(40, pd.Timestamp(jan, unit="s").to_datetime64()),
        )
        p0_jul["release_date"] = (
            "p_id",
            np.full(40, pd.Timestamp(jul, unit="s").to_datetime64()),
        )
        fj = run_seasonal_long_term_fate(
            field, p0_jan, jan, 5, windage=0.03, monsoon_kwargs=mk, **kw
        )
        ff = run_seasonal_long_term_fate(
            field, p0_jul, jul, 5, windage=0.03, monsoon_kwargs=mk, **kw
        )
        # 冬季风向西 (离岸): 终点经度 < 起点; 夏季风向东 (向岸): > 起点
        assert np.nanmean(fj.result.lon[:, -1]) < 122.5
        assert np.nanmean(ff.result.lon[:, -1]) > 122.5

    def test_directional_seasonal_beaching(self):
        """解析方向性: 东海岸 + 纯风驱, 夏季向岸风搁浅多, 冬季离岸风搁浅少."""
        from flotsam_pipeline.seasonal_fate import run_seasonal_long_term_fate

        field = self._coast_field(u_const=0.0)
        mk = {"monsoon_u": 8.0, "monsoon_v": 2.5}
        kw = dict(
            dt_s=6 * 3600,
            save_every=24,
            p_beach=1.0,
            p_resuspend=0.0,
            seed=11,
            eddy_diffusivity=0.0,
        )

        jan = float(pd.Timestamp("2000-01-15").timestamp())
        jul = float(pd.Timestamp("2000-07-15").timestamp())
        p0, _ = self._particles(field)
        p0["release_date"] = (
            "p_id",
            np.full(40, pd.Timestamp(jan, unit="s").to_datetime64()),
        )
        winter = run_seasonal_long_term_fate(
            field, p0, jan, 60, windage=0.03, monsoon_kwargs=mk, **kw
        )
        p0b, _ = self._particles(field)
        p0b["release_date"] = (
            "p_id",
            np.full(40, pd.Timestamp(jul, unit="s").to_datetime64()),
        )
        summer = run_seasonal_long_term_fate(
            field, p0b, jul, 60, windage=0.03, monsoon_kwargs=mk, **kw
        )
        assert summer.beached_fraction_final > 0.5  # 夏季向岸, 多数搁浅
        assert winter.beached_fraction_final == 0.0  # 冬季离岸, 无搁浅
        assert summer.beached_fraction_final > winter.beached_fraction_final

    def test_conservation_seasonal_long_horizon(self):
        """季节化 120 天积分: 每步 W10 账本恒等式 violation == 0."""
        from flotsam_pipeline.seasonal_fate import run_seasonal_long_term_fate

        field = self._coast_field(u_const=0.03)
        p0, t0 = self._particles(field, n=80)
        fate = run_seasonal_long_term_fate(
            field,
            p0,
            t0,
            horizon_days=120,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.0},
            dt_s=6 * 3600,
            save_every=4,
            p_beach=0.6,
            p_resuspend=0.1,
            seed=42,
        )
        assert fate.conservation["conserved"] is True
        assert fate.conservation["max_violation"] == 0

    def test_monthly_scenarios_and_aggregate(self):
        """12 月情景各自守恒; 聚合: 季节均值/年度均值/峰值月/季节性指数."""
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.seasonal_fate import (
            aggregate_seasonal_fate,
            monthly_release_fate_scenarios,
        )

        field = self._coast_field(u_const=0.03)
        sources = [ReleaseSource(lon=122.0, lat=31.5, n_particles=60, label="test_src")]
        sc = monthly_release_fate_scenarios(
            field,
            sources,
            year=2000,
            horizon_days=30,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.0},
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            seed=5,
        )
        assert sorted(sc) == list(range(1, 13))
        for fs in sc.values():
            assert fs.conservation["conserved"] is True

        agg = aggregate_seasonal_fate(sc)
        assert sorted(agg["monthly_beached"]) == list(range(1, 13))
        # 月度值与情景终态一致
        for m, fs in sc.items():
            assert agg["monthly_beached"][m] == pytest.approx(fs.beached_fraction_final)
        # 季节均值 = 该季各月均值
        assert agg["season_beached"]["winter"] == pytest.approx(
            np.mean([agg["monthly_beached"][m] for m in (12, 1, 2)])
        )
        assert agg["season_beached"]["summer"] == pytest.approx(
            np.mean([agg["monthly_beached"][m] for m in (6, 7, 8)])
        )
        assert set(agg["season_beached"]) == {"winter", "spring", "summer", "autumn"}
        vals = list(agg["monthly_beached"].values())
        assert agg["annual_beached"] == pytest.approx(np.mean(vals))
        assert agg["peak_month"] in range(1, 13)
        assert agg["seasonality_index"] >= 0.0

    def test_beaching_map_counts_conserved(self):
        """搁浅热点图: 图内计数 == 终态搁浅数; 夏季热点在近岸列, 冬季为 0."""
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.seasonal_fate import (
            monthly_release_fate_scenarios,
            seasonal_beaching_map,
        )

        field = self._coast_field(u_const=0.0)  # 纯风驱, 搁浅位置可预测
        sources = [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="map_src")]
        sc = monthly_release_fate_scenarios(
            field,
            sources,
            year=2000,
            horizon_days=60,
            months=[1, 4, 7, 10],
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            dt_s=6 * 3600,
            save_every=24,
            p_beach=1.0,
            seed=11,
        )
        # bbox 覆盖全场海域 → 所有搁浅粒子都计入
        bm = seasonal_beaching_map(
            sc, bbox=(119.5, 123.4, 28.5, 34.5), grid_res_deg=0.25
        )
        total_beached = sum(fs.result.n_beached_final for fs in sc.values())
        assert bm["annual_map"].sum() == pytest.approx(total_beached)
        assert sum(v.sum() for v in bm["season_map"].values()) == pytest.approx(
            bm["annual_map"].sum()
        )
        # 夏季 (7 月) 向岸: 热点在近岸; 冬季 (1 月) 离岸: 无搁浅
        assert bm["season_map"]["summer"].sum() > 0
        assert bm["season_map"]["winter"].sum() == 0
        summer_col_sums = bm["season_map"]["summer"].sum(axis=0)
        assert int(np.argmax(summer_col_sums)) >= len(bm["lon"]) - 4
        assert bm["meta"]["months_used"] == [1, 4, 7, 10]


class TestSeasonalBasinTransport:
    """G2: 季节跨盆地输运矩阵 (G1 情景 × W17 输运统计)."""

    def _wide_ocean_field(self):
        """全域海洋 (无陆地), 零洋流 → 纯风驱, 粒子不搁浅不出界."""
        lon = np.linspace(110, 135, 51)
        lat = np.linspace(25, 38, 27)
        U = np.zeros((len(lat), len(lon)))
        V = np.zeros_like(U)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _scenarios(self, field, months=None):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios

        sources = [ReleaseSource(lon=122.0, lat=31.5, n_particles=30, label="g2_src")]
        return monthly_release_fate_scenarios(
            field,
            sources,
            year=2000,
            horizon_days=30,
            months=months,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 12.0, "monsoon_v": 2.5},
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.0,
            p_resuspend=0.0,
            eddy_diffusivity=0.0,
            seed=9,
        )

    def test_seasonal_dominant_dest_flips(self):
        """解析方向性: 冬季向西漂入 west 盆地, 夏季向东漂入 east 盆地."""
        from flotsam_pipeline.seasonal_fate import seasonal_basin_transport

        field = self._wide_ocean_field()
        sc = self._scenarios(field, months=[1, 7])
        basins = {
            "west": (110.0, 121.5, 25.0, 38.0),
            "east": (122.5, 135.0, 25.0, 38.0),
        }
        out = seasonal_basin_transport(sc, basins)
        # origin 名来自 W17 _assign_basin: 源在 122 → 落在 121.5-122.5 间隙
        # → outside. 用实际 origins 键
        origin = out["origins"][0]
        assert out["dominant_dest"]["winter"][origin] == "west"
        assert out["dominant_dest"]["summer"][origin] == "east"

    def test_row_fractions_sum_to_one(self):
        """守恒: 每季每 origin 的各 dest 份额之和 == 1."""
        from flotsam_pipeline.seasonal_fate import seasonal_basin_transport

        field = self._wide_ocean_field()
        sc = self._scenarios(field)  # 全 12 月
        basins = {
            "west": (110.0, 121.5, 25.0, 38.0),
            "east": (122.5, 135.0, 25.0, 38.0),
        }
        out = seasonal_basin_transport(sc, basins)
        for season, fr in out["season_matrix"].items():
            for o in out["origins"]:
                row_sum = sum(fr.get((o, d), 0.0) for d in out["dests"])
                assert row_sum == pytest.approx(1.0), f"{season}/{o} 行和 {row_sum}"
        # 年度矩阵同样守恒
        for o in out["origins"]:
            row_sum = sum(out["annual_matrix"].get((o, d), 0.0) for d in out["dests"])
            assert row_sum == pytest.approx(1.0)

    def test_seasonal_contrast_positive(self):
        """季节对比: west/east 盆地的四季份额极差 > 0 (冬夏去向不同)."""
        from flotsam_pipeline.seasonal_fate import seasonal_basin_transport

        field = self._wide_ocean_field()
        sc = self._scenarios(field)
        basins = {
            "west": (110.0, 121.5, 25.0, 38.0),
            "east": (122.5, 135.0, 25.0, 38.0),
        }
        out = seasonal_basin_transport(sc, basins)
        origin = out["origins"][0]
        contrast_west = out["seasonal_contrast"][(origin, "west")]
        contrast_east = out["seasonal_contrast"][(origin, "east")]
        assert contrast_west > 0.3  # 冬季几乎全去 west
        assert contrast_east > 0.3  # 夏季几乎全去 east

    def test_counts_match_scenarios(self):
        """季节计数 == 对应月份 W17 矩阵计数之和 (聚合不丢粒子)."""
        from flotsam_pipeline.fate_stats import basin_transport_matrix
        from flotsam_pipeline.seasonal_fate import seasonal_basin_transport

        field = self._wide_ocean_field()
        sc = self._scenarios(field, months=[1, 2, 7])
        basins = {
            "west": (110.0, 121.5, 25.0, 38.0),
            "east": (122.5, 135.0, 25.0, 38.0),
        }
        out = seasonal_basin_transport(sc, basins)
        # winter = 1,2 月计数之和
        winter_total = sum(out["season_counts"]["winter"].values())
        expected = 0
        for m in (1, 2):
            tm = basin_transport_matrix(sc[m], basins)
            expected += sum(tm["matrix"].values())
        assert winter_total == expected
        summer_total = sum(out["season_counts"]["summer"].values())
        tm7 = basin_transport_matrix(sc[7], basins)
        assert summer_total == sum(tm7["matrix"].values())


class TestCoastalBeachingFlux:
    """G3: 逐岸段年度搁浅通量 (岸线污染风险产品) + markdown 报告段."""

    def _coast_field(self, u_const=0.0):
        """东海岸 lon>123 陆地; u_const=0 → 纯风驱."""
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

    def _scenarios(self, field, months):
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios

        sources = [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="g3_src")]
        return monthly_release_fate_scenarios(
            field,
            sources,
            year=2000,
            horizon_days=60,
            months=months,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            dt_s=6 * 3600,
            save_every=24,
            p_beach=1.0,
            p_resuspend=0.0,
            eddy_diffusivity=0.0,
            seed=11,
        )

    def test_flux_conservation(self):
        """守恒: 各岸段计数 + 段外 == 总搁浅粒子数."""
        from flotsam_pipeline.seasonal_fate import coastal_beaching_flux

        field = self._coast_field()
        sc = self._scenarios(field, months=[1, 4, 7, 10])
        segments = {
            "north_shore": (122.0, 123.4, 32.0, 34.5),
            "south_shore": (122.0, 123.4, 28.5, 32.0),
        }
        out = coastal_beaching_flux(sc, segments)
        assert out["conserved"] is True
        inside = sum(cnt for d in out["season_counts"].values() for cnt in d.values())
        assert inside + out["outside_count"] == out["total_beached"]
        expected_total = sum(fs.result.n_beached_final for fs in sc.values())
        assert out["total_beached"] == expected_total

    def test_summer_flux_dominates_onshore(self):
        """方向性: 夏季向岸风 → 夏季岸段计数 > 冬季 (冬季离岸无搁浅)."""
        from flotsam_pipeline.seasonal_fate import coastal_beaching_flux

        field = self._coast_field()
        sc = self._scenarios(field, months=[1, 7])
        segments = {"shore": (122.0, 123.4, 28.5, 34.5)}
        out = coastal_beaching_flux(sc, segments)
        assert out["season_counts"]["summer"]["shore"] > 0
        assert out["season_counts"]["winter"]["shore"] == 0
        assert out["peak_season"]["shore"] == "summer"

    def test_annualization_scaling(self):
        """年化: annual_flux = 计数 × 12 / 覆盖月数 (2 月情景 → ×6)."""
        from flotsam_pipeline.seasonal_fate import coastal_beaching_flux

        field = self._coast_field()
        sc = self._scenarios(field, months=[6, 7])
        segments = {"shore": (122.0, 123.4, 28.5, 34.5)}
        out = coastal_beaching_flux(sc, segments)
        raw = out["season_counts"]["summer"]["shore"]
        assert out["annual_flux"]["shore"] == pytest.approx(raw * 12.0 / 2)

    def test_empty_scenarios_raises(self):
        from flotsam_pipeline.seasonal_fate import coastal_beaching_flux

        with pytest.raises(ValueError):
            coastal_beaching_flux({}, {"s": (0, 1, 0, 1)})

    def test_markdown_format(self):
        """markdown 段: 表头/岸段行/守恒行/诚实边界齐全."""
        from flotsam_pipeline.seasonal_fate import (
            coastal_beaching_flux,
            format_beaching_flux_markdown,
        )

        field = self._coast_field()
        sc = self._scenarios(field, months=[1, 4, 7, 10])
        segments = {
            "north_shore": (122.0, 123.4, 32.0, 34.5),
            "south_shore": (122.0, 123.4, 28.5, 32.0),
        }
        out = coastal_beaching_flux(sc, segments)
        md = format_beaching_flux_markdown(out)
        assert "## 季节岸线搁浅通量" in md
        assert "| 岸段 | 冬 | 春 | 夏 | 秋 |" in md
        assert "north_shore" in md and "south_shore" in md
        assert "守恒: 是" in md
        assert "诚实边界" in md
        # 行数 = 表头 2 + 岸段 2 + 空行/守恒/边界
        assert md.count("\n| ") >= 2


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


class TestConsoleSeasonalFateEndpoint:
    """G5: GET /api/run/{key}/seasonal-fate — 季节归趋控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="sf-run"):
        """fixture: 归档 currents.nc + run_manifest.json 的运行目录."""
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        # 东海岸流场 (lon>123 陆地) → 季节风下有搁浅差异
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_seasonal_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: 四季搁浅份额 + 通量守恒 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/sf-run/seasonal-fate",
            params={"months": "1,7", "horizon_days": 30},
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["monthly_beached"]) == {"1", "7"}
        assert "winter" in body["season_beached"]
        assert "summer" in body["season_beached"]
        assert 0.0 <= body["annual_beached"] <= 1.0
        assert body["seasonality_index"] >= 0.0
        assert body["peak_month"] in (1, 7)
        bf = body["beaching_flux"]
        assert bf["conserved"] is True
        assert set(bf["annual"]) == {"north", "south"}
        assert bf["total_beached"] >= 0
        assert "first-harmonic" in body["meta"]["honest_boundary"]
        assert body["meta"]["months"] == [1, 7]

    def test_seasonal_fate_missing_currents_404(self, tmp_path, monkeypatch):
        """无 currents.nc (旧版运行) → 404."""
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/seasonal-fate").status_code == 404

    def test_seasonal_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 months / horizon_days → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get("/api/run/sf-run/seasonal-fate", params={"months": "abc"})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"months": "0,13"})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"horizon_days": 3})
        assert r.status_code == 422
        r = client.get("/api/run/sf-run/seasonal-fate", params={"horizon_days": 200})
        assert r.status_code == 422

    def test_seasonal_fate_directional(self, tmp_path, monkeypatch):
        """方向性: 东海岸场, 夏季向岸风 → 夏季搁浅份额 > 冬季."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/sf-run/seasonal-fate",
            params={"months": "1,7", "horizon_days": 30},
        )
        body = r.json()
        assert body["season_beached"]["summer"] > body["season_beached"]["winter"]


class TestSeasonalFateMaps:
    """H1: 季节化动力学归趋图 (G1 季节风 × N3 拉格朗日归趋图)."""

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

    def test_start_unix_backward_compatible(self):
        """向后兼容: start_unix=None 与显式 field.time[0] 逐位一致."""
        from flotsam_pipeline.dynamic_basins import build_fate_map

        field = self._coast_field(u_const=0.05)
        fm_default = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=10,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        fm_explicit = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=10,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
            start_unix=float(field.time[0]),
        )
        assert np.array_equal(fm_default.basin_id, fm_explicit.basin_id)
        assert np.array_equal(fm_default.end_lon, fm_explicit.end_lon, equal_nan=True)

    def test_zero_monsoon_all_months_identical(self):
        """退化: 零季风 → 各月归趋图逐位一致 (季节风无差异)."""
        from flotsam_pipeline.seasonal_fate import seasonal_fate_maps

        field = self._coast_field(u_const=0.05)
        maps = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[1, 7],
            horizon_days=10,
            grid_res_deg=0.25,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 0.0, "monsoon_v": 0.0},
            seed=42,
            dt_s=6 * 3600,
            p_beach=0.8,
        )
        assert np.array_equal(maps[1].basin_id, maps[7].basin_id)
        assert np.array_equal(maps[1].end_lon, maps[7].end_lon, equal_nan=True)

    def test_directional_seasonal_flip(self):
        """解析方向性 (先数值核算): 东海岸纯风驱, 冬季离岸风 → 近岸全
        FLOATING (0 搁浅); 夏季向岸风 → 多数 BEACHED; 翻转份额 > 0.5,
        翻转方向全为 FLOATING→BEACHED (0→1)."""
        from flotsam_pipeline.beaching import BEACHED, FLOATING
        from flotsam_pipeline.seasonal_fate import (
            seasonal_fate_map_diff,
            seasonal_fate_maps,
        )

        field = self._coast_field(u_const=0.0)
        maps = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[1, 7],
            horizon_days=10,
            grid_res_deg=0.25,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            seed=42,
            dt_s=6 * 3600,
            p_beach=1.0,
        )
        oc = maps[1].ocean_mask
        # 冬季离岸: 无搁浅
        assert (maps[1].basin_id[oc] == BEACHED).sum() == 0
        assert (maps[1].basin_id[oc] == FLOATING).sum() == oc.sum()
        # 夏季向岸: 多数搁浅
        summer_beach = (maps[7].basin_id[oc] == BEACHED).sum()
        assert summer_beach > 0.5 * oc.sum()

        d = seasonal_fate_map_diff(maps, 1, 7)
        assert d["flip_fraction"] > 0.5
        assert d["n_flipped"] == summer_beach  # 翻转的正是夏季搁浅的格
        assert d["transitions"] == {(0, 1): d["n_flipped"]}  # 全 FLOATING→BEACHED
        assert d["n_ocean"] == int(oc.sum())

    def test_map_diff_validation(self):
        """map_diff 校验: 缺月份/形状不一致 → ValueError."""
        from flotsam_pipeline.seasonal_fate import (
            seasonal_fate_map_diff,
            seasonal_fate_maps,
        )

        field = self._coast_field(u_const=0.05)
        maps = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[1],
            horizon_days=5,
            grid_res_deg=0.25,
            windage=0.0,
            seed=42,
            dt_s=6 * 3600,
        )
        with pytest.raises(ValueError):
            seasonal_fate_map_diff(maps, 1, 7)  # 7 不在 maps
        # 形状不一致: 不同分辨率的第二张图
        maps2 = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[7],
            horizon_days=5,
            grid_res_deg=0.5,
            windage=0.0,
            seed=42,
            dt_s=6 * 3600,
        )
        with pytest.raises(ValueError):
            seasonal_fate_map_diff({**maps, 7: maps2[7]}, 1, 7)


class TestSeasonalDynamicTransport:
    """H2: 季节动力学输运 (G1 情景 × N3 归趋图 dest × G2 聚合结构)."""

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

    def _setup(self):
        """归趋图 (7 月向岸) + G1 情景 (1/7 月). 先数值核算的方向性场景."""
        from flotsam_pipeline.models import ReleaseSource
        from flotsam_pipeline.seasonal_fate import (
            monthly_release_fate_scenarios,
            seasonal_fate_maps,
        )

        field = self._coast_field()
        mk = {"monsoon_u": 8.0, "monsoon_v": 2.5}
        maps = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[7],
            horizon_days=10,
            grid_res_deg=0.25,
            windage=0.03,
            monsoon_kwargs=mk,
            seed=42,
            dt_s=6 * 3600,
            p_beach=1.0,
        )
        src = [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="h2")]
        sc = monthly_release_fate_scenarios(
            field,
            src,
            year=2000,
            horizon_days=30,
            months=[1, 7],
            windage=0.03,
            monsoon_kwargs=mk,
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        return maps[7], sc

    def test_directional_dest_flip(self):
        """方向性 (先数值核算): 冬季离岸 → dest=floating; 夏季向岸搁浅 →
        dest=beached; 主导 dest 严格翻转; 对比度 = 1.0."""
        from flotsam_pipeline.seasonal_fate import seasonal_dynamic_transport

        fm, sc = self._setup()
        out = seasonal_dynamic_transport(sc, fm)
        assert out["dominant_dest"]["winter"] == "floating"
        assert out["dominant_dest"]["summer"] == "beached"
        assert out["season_matrix"]["winter"]["floating"] == pytest.approx(1.0)
        assert out["season_matrix"]["summer"]["beached"] == pytest.approx(1.0)
        assert out["seasonal_contrast"]["beached"] == pytest.approx(1.0)
        assert out["seasonal_contrast"]["floating"] == pytest.approx(1.0)

    def test_row_fractions_sum_to_one(self):
        """守恒: 每季各 dest 份额之和 == 1 (含 unassigned)."""
        from flotsam_pipeline.seasonal_fate import seasonal_dynamic_transport

        fm, sc = self._setup()
        out = seasonal_dynamic_transport(sc, fm)
        for season, fr in out["season_matrix"].items():
            assert sum(fr.values()) == pytest.approx(1.0), f"{season} 行和"

    def test_counts_match_particles(self):
        """计数守恒: 每季各 dest 计数之和 == 该季情景粒子总数."""
        from flotsam_pipeline.seasonal_fate import seasonal_dynamic_transport

        fm, sc = self._setup()
        out = seasonal_dynamic_transport(sc, fm)
        # winter = 1 月 (40 粒子), summer = 7 月 (40 粒子)
        assert sum(out["season_counts"]["winter"].values()) == 40
        assert sum(out["season_counts"]["summer"].values()) == 40

    def test_basin_labels_at_helper(self):
        """basin_labels_at: 最近邻查询与 N3 basin_transport_from_fate_map
        一致 (重构不回归); 陆地 → -1."""
        from flotsam_pipeline.dynamic_basins import (
            basin_labels_at,
            basin_transport_from_fate_map,
        )

        fm, _ = self._setup()
        # 取几个海洋点 + 一个陆地点
        lons = np.array([121.0, 122.0, 122.5, 124.0])
        lats = np.array([31.0, 31.5, 31.5, 31.5])
        labels = basin_labels_at(fm, lons, lats)
        assert labels.shape == (4,)
        assert labels[3] == -1  # 124 > 123 陆地
        # 与 N3 函数一致性: 用同点喂 basin_transport_from_fate_map
        tr = basin_transport_from_fate_map(fm, lons[:3], lats[:3])
        assert tr["n_points"] == 3
        assert tr["n_unassigned"] == 0  # 前 3 点都是海洋


class TestFloatingSubbasins:
    """I1: 归趋图亚盆地聚类 (FLOATING 终点 k-means)."""

    def _zero_flow_field(self):
        """全域海洋零流场: 示踪粒子终点 = 起点 (网格本身)."""
        lon = np.linspace(120, 126, 61)  # 经向更宽 → k=2 沿东西分裂
        lat = np.linspace(29, 32, 31)
        U = np.zeros((len(lat), len(lon)))
        V = np.zeros_like(U)
        times = pd.date_range("2000-01-01", periods=2, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 2, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 2, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _fate_map(self, field):
        from flotsam_pipeline.dynamic_basins import build_fate_map

        return build_fate_map(
            field,
            bbox=(120.5, 125.5, 29.5, 31.5),
            grid_res_deg=0.25,
            horizon_days=5,
            dt_s=6 * 3600,
            p_beach=0.5,
            seed=42,
        )

    def test_single_cluster_degenerate(self):
        """退化: n_clusters=1 → 所有 FLOATING 单元同一亚盆地 (标签 0)."""
        from flotsam_pipeline.beaching import FLOATING
        from flotsam_pipeline.dynamic_basins import cluster_floating_subbasins

        fm = self._fate_map(self._zero_flow_field())
        out = cluster_floating_subbasins(fm, n_clusters=1, seed=0)
        floating = fm.basin_id == FLOATING
        assert np.all(out["subbasin_id"][floating] == 0)
        assert np.all(out["subbasin_id"][~floating] == -1)
        assert out["counts"] == {0: int(floating.sum())}
        assert out["fractions"][0] == pytest.approx(1.0)

    def test_two_cluster_geometric_split(self):
        """解析可分: 零流场终点=网格, k=2 沿更宽的经向分裂 — 西半/东半
        各一簇, 无跨簇混分, 簇中心落在 1/4 与 3/4 经度附近."""
        from flotsam_pipeline.dynamic_basins import cluster_floating_subbasins

        fm = self._fate_map(self._zero_flow_field())
        out = cluster_floating_subbasins(fm, n_clusters=2, seed=0)
        lab = out["subbasin_id"]
        floating = fm.basin_id >= 0  # 零流场全海洋 FLOATING
        assert set(np.unique(lab[floating])) == {0, 1}
        # 无跨簇混分: 每列所有行同标签 (沿经向分裂 → 标签只随列变)
        for j in range(lab.shape[1]):
            col = lab[:, j]
            assert len(set(col.tolist())) == 1, f"列 {j} 跨簇混分"
        # 标签随列单调切换一次 (西半一簇, 东半一簇)
        col_labels = [lab[0, j] for j in range(lab.shape[1])]
        switches = sum(1 for a, b in zip(col_labels, col_labels[1:]) if a != b)
        assert switches == 1
        # 簇中心经度: 一个在西 1/4 区, 一个在东 3/4 区
        clons = sorted(out["centroids_lon"])
        lon_min, lon_max = 120.5, 125.5
        assert clons[0] < (lon_min + lon_max) / 2 < clons[1]
        assert clons[0] == pytest.approx(lon_min + (lon_max - lon_min) * 0.25, abs=0.4)
        assert clons[1] == pytest.approx(lon_min + (lon_max - lon_min) * 0.75, abs=0.4)

    def test_deterministic_same_seed(self):
        """确定性: 同 seed 两次聚类逐位一致."""
        from flotsam_pipeline.dynamic_basins import cluster_floating_subbasins

        fm = self._fate_map(self._zero_flow_field())
        a = cluster_floating_subbasins(fm, n_clusters=3, seed=7)
        b = cluster_floating_subbasins(fm, n_clusters=3, seed=7)
        assert np.array_equal(a["subbasin_id"], b["subbasin_id"])
        np.testing.assert_allclose(a["centroids_lon"], b["centroids_lon"])

    def test_structure_and_fractions(self):
        """结构: 每 FLOATING 单元恰一个标签 ∈[0,k); 非 FLOATING → -1;
        份额和 = 1; counts 总和 = FLOATING 单元数."""
        from flotsam_pipeline.beaching import FLOATING
        from flotsam_pipeline.dynamic_basins import cluster_floating_subbasins

        # 有搁浅的场 → 混合三态, 验证非 FLOATING 排除
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.05)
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
        field = CurrentField2D(ds)
        from flotsam_pipeline.dynamic_basins import build_fate_map

        fm = build_fate_map(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            grid_res_deg=0.25,
            horizon_days=15,
            dt_s=6 * 3600,
            p_beach=0.8,
            seed=42,
        )
        out = cluster_floating_subbasins(fm, n_clusters=2, seed=0)
        floating = fm.basin_id == FLOATING
        lab = out["subbasin_id"]
        assert lab.shape == fm.basin_id.shape
        assert np.all(lab[~floating] == -1)
        assert set(np.unique(lab[floating])).issubset({0, 1})
        assert sum(out["counts"].values()) == int(floating.sum())
        assert sum(out["fractions"].values()) == pytest.approx(1.0)
        assert out["n_floating"] == int(floating.sum())

    def test_invalid_n_clusters(self):
        from flotsam_pipeline.dynamic_basins import cluster_floating_subbasins

        fm = self._fate_map(self._zero_flow_field())
        with pytest.raises(ValueError):
            cluster_floating_subbasins(fm, n_clusters=0)


class TestSeasonalSubbasinComparison:
    """I2: 亚盆地季节对比 (I1 聚类 × H1 季节归趋图)."""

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

    def _maps(self, field, months=(1, 7), horizon_days=5, p_beach=0.0):
        from flotsam_pipeline.seasonal_fate import seasonal_fate_maps

        return seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=list(months),
            horizon_days=horizon_days,
            grid_res_deg=0.25,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            seed=42,
            dt_s=6 * 3600,
            p_beach=p_beach,
        )

    def test_directional_eastward_shift(self):
        """方向性 (先数值核算): 纯风驱场, 夏季向岸东风 → FLOATING 终点
        均值经度 7 月 > 1 月 (东移); 配对质心位移 > 0."""
        from flotsam_pipeline.seasonal_fate import seasonal_subbasin_comparison

        field = self._coast_field()
        maps = self._maps(field)
        out = seasonal_subbasin_comparison(maps, n_clusters=2, seed=0)
        assert out["mean_endpoint_lon"][7] > out["mean_endpoint_lon"][1]
        shift = out["centroid_shift_km"][(1, 7)]
        assert shift > 0.0
        # 数值核算: 终点均值 1 月 ~121.1 / 7 月 ~122.6 → 东移 ~1.5° ≈ 140km
        assert shift > 50.0  # 显著位移 (km)

    def test_zero_monsoon_no_shift(self):
        """退化: 零季风 → 各月终点一致, 质心位移 ≈ 0."""
        from flotsam_pipeline.seasonal_fate import (
            seasonal_fate_maps,
            seasonal_subbasin_comparison,
        )

        field = self._coast_field(u_const=0.05)
        maps = seasonal_fate_maps(
            field,
            bbox=(120.5, 124.5, 29.5, 33.5),
            year=2000,
            months=[1, 7],
            horizon_days=5,
            grid_res_deg=0.25,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 0.0, "monsoon_v": 0.0},
            seed=42,
            dt_s=6 * 3600,
            p_beach=0.0,
        )
        out = seasonal_subbasin_comparison(maps, n_clusters=2, seed=0)
        assert out["mean_endpoint_lon"][1] == pytest.approx(
            out["mean_endpoint_lon"][7], abs=1e-9
        )
        assert out["centroid_shift_km"][(1, 7)] == pytest.approx(0.0, abs=1e-6)

    def test_structure_and_determinism(self):
        """结构: per_month 各月聚类齐全; 同 seed 两次逐位一致."""
        from flotsam_pipeline.seasonal_fate import seasonal_subbasin_comparison

        field = self._coast_field()
        maps = self._maps(field)
        a = seasonal_subbasin_comparison(maps, n_clusters=2, seed=3)
        b = seasonal_subbasin_comparison(maps, n_clusters=2, seed=3)
        assert set(a["per_month"]) == {1, 7}
        for m in (1, 7):
            assert a["per_month"][m]["n_floating"] > 0
            assert np.array_equal(
                a["per_month"][m]["subbasin_id"], b["per_month"][m]["subbasin_id"]
            )
        assert a["centroid_shift_km"][(1, 7)] == pytest.approx(
            b["centroid_shift_km"][(1, 7)]
        )
        assert "greedy nearest-neighbor" in a["meta"]["honest_boundary"]

    def test_all_beached_nan_shift(self):
        """边界: 某月全搁浅 (无 FLOATING) → 该月终点均值 NaN, 位移 NaN."""
        from flotsam_pipeline.seasonal_fate import seasonal_subbasin_comparison

        field = self._coast_field()
        # p_beach=1 + 长 horizon + 夏季向岸 → 夏季全搁浅
        maps = self._maps(field, horizon_days=30, p_beach=1.0)
        out = seasonal_subbasin_comparison(maps, n_clusters=2, seed=0)
        assert out["per_month"][7]["n_floating"] == 0
        assert np.isnan(out["mean_endpoint_lon"][7])
        assert np.isnan(out["centroid_shift_km"][(1, 7)])


class TestInterannualSeasonalFate:
    """J1: 年际调制风 + 多年季节归趋 (G1 × 年际变率)."""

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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="j1_src")]

    def test_interannual_amplitude_properties(self):
        """年际指数: 值域 [-1,1], 确定性 (同 seed 同序列), 不同 seed 不同."""
        from flotsam_pipeline.seasonal_fate import interannual_amplitude

        a = [interannual_amplitude(y, seed=7) for y in range(20)]
        assert all(-1.0 <= x <= 1.0 for x in a)
        b = [interannual_amplitude(y, seed=7) for y in range(20)]
        assert a == b  # 确定性
        c = [interannual_amplitude(y, seed=8) for y in range(20)]
        assert a != c  # 不同 seed 不同序列
        # 序列非全同 (有年际起伏)
        assert len(set(a)) > 1

    def test_zero_eps_degenerate_to_g1(self):
        """退化: eps=0 → 与 G1 monthly_release_fate_scenarios 逐位一致.

        只用 1 月 (闰日 2/29 之前): seasonal_factor 按 dayofyear 计算,
        闰年 2000 与平年 2001 在 1-2 月的 dayofyear 相同 → 季节相位逐位
        一致; 3 月后闰年相位差 1 天 (诚实边界, 见 seasonal_fate 注释).
        """
        from flotsam_pipeline.seasonal_fate import (
            monthly_release_fate_scenarios,
            multiyear_seasonal_fate,
        )

        field = self._coast_field(u_const=0.03)
        kw = dict(
            months=[1],
            horizon_days=30,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.0},
            seed=5,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        det = monthly_release_fate_scenarios(field, self._sources(), year=2000, **kw)
        my = multiyear_seasonal_fate(
            field, self._sources(), start_year=2000, n_years=2, eps=0.0, **kw
        )
        for y in (2000, 2001):
            assert my["scenarios"][y][1].beached_fraction_final == pytest.approx(
                det[1].beached_fraction_final, abs=1e-12
            )

    def test_interannual_variability(self):
        """年际变率: eps>0 多年 → 逐年年度搁浅份额不同 (std > 0).

        情景设计 (数值预验证): 1 月释放, 纯风驱 (洋流=0). 冬季风西向
        对抗气候风东向本底 (~2.2 m/s): 强年 (a>0) 净离岸 → 不搁浅;
        弱年 (a<0) 净向岸 → 大量搁浅. 故年际指数与搁浅份额应**负相关**
        (方向性断言, 非仅 std>0).
        """
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        field = self._coast_field()
        my = multiyear_seasonal_fate(
            field,
            self._sources(),
            start_year=2000,
            n_years=4,
            months=[1],
            horizon_days=30,
            windage=0.03,
            eps=0.6,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        annual = my["annual_beached_by_year"]
        assert len(annual) == 4
        vals = list(annual.values())
        assert np.std(vals) > 0.0  # 逐年不同
        assert my["interannual_cv"] > 0.0
        # 方向性: 年际指数越大 (冬季风越强) → 离岸越多 → 搁浅越少
        amps = np.array([my["amplitudes"][y] for y in annual])
        corr = np.corrcoef(amps, np.array(vals))[0, 1]
        assert corr < -0.8, f"期望强负相关, 得到 {corr}"

    def test_deterministic_same_seed(self):
        """确定性: 同 seed 两次逐年结果逐位一致."""
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        field = self._coast_field()
        kw = dict(
            start_year=2000,
            n_years=2,
            months=[7],
            horizon_days=15,
            windage=0.03,
            eps=0.5,
            monsoon_kwargs={"monsoon_u": 8.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        a = multiyear_seasonal_fate(field, self._sources(), **kw)
        b = multiyear_seasonal_fate(field, self._sources(), **kw)
        for y in (2000, 2001):
            fa = a["scenarios"][y][7].beached_fraction_final
            fb = b["scenarios"][y][7].beached_fraction_final
            assert fa == pytest.approx(fb, abs=1e-12)

    def test_conservation_each_year_month(self):
        """守恒: 逐年逐月账本 violation == 0."""
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        field = self._coast_field(u_const=0.03)
        my = multiyear_seasonal_fate(
            field,
            self._sources(),
            start_year=2000,
            n_years=2,
            months=[1, 7],
            horizon_days=20,
            windage=0.03,
            eps=0.4,
            monsoon_kwargs={"monsoon_u": 4.0},
            seed=5,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            p_resuspend=0.1,
        )
        for y, months in my["scenarios"].items():
            for m, fs in months.items():
                assert fs.conservation["conserved"] is True, f"{y}/{m}"
                assert fs.conservation["max_violation"] == 0

    def test_invalid_eps(self):
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        field = self._coast_field(u_const=0.03)
        with pytest.raises(ValueError):
            multiyear_seasonal_fate(
                field,
                self._sources(),
                start_year=2000,
                n_years=1,
                months=[1],
                horizon_days=10,
                eps=1.5,
                seed=1,
                dt_s=6 * 3600,
                save_every=10,
            )


class TestMultiyearFateClimatology:
    """J2: 多年归趋气候态 (多年均值/分位区间 + 逐月气候态 + markdown)."""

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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="j2_src")]

    def _my(self, n_years=6, **kw):
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        defaults = dict(
            start_year=2000,
            n_years=n_years,
            months=[1, 7],
            horizon_days=20,
            windage=0.03,
            eps=0.5,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return multiyear_seasonal_fate(self._coast_field(), self._sources(), **defaults)

    def test_structure_and_mean_consistency(self):
        """结构 + 均值一致性: climatology_mean == 逐年值的算术平均."""
        from flotsam_pipeline.seasonal_fate import multiyear_fate_climatology

        my = self._my(n_years=6)
        clim = multiyear_fate_climatology(my)
        assert clim["n_years"] == 6
        vals = np.array(list(my["annual_beached_by_year"].values()))
        assert clim["climatology_mean"] == pytest.approx(
            float(np.mean(vals)), abs=1e-12
        )
        assert clim["annual_values"] == my["annual_beached_by_year"]
        # 均值标准误公式一致 (std/sqrt(n), ddof=0)
        assert clim["sem"] == pytest.approx(float(np.std(vals) / np.sqrt(6)), abs=1e-12)

    def test_quantile_consistency(self):
        """分位数与 np.quantile 逐位一致; (0,1) 区间包含全部年值."""
        from flotsam_pipeline.seasonal_fate import multiyear_fate_climatology

        my = self._my(n_years=6)
        qs = (0.0, 0.25, 0.5, 0.75, 1.0)
        clim = multiyear_fate_climatology(my, quantiles=qs)
        vals = np.array(list(my["annual_beached_by_year"].values()))
        for q in qs:
            assert clim["quantiles"][q] == pytest.approx(
                float(np.quantile(vals, q)), abs=1e-12
            )
        lo, hi = clim["interval"]
        assert lo <= vals.min() and vals.max() <= hi

    def test_monthly_climatology(self):
        """逐月气候态: 每月多年均值与逐年情景逐位一致."""
        from flotsam_pipeline.seasonal_fate import multiyear_fate_climatology

        my = self._my(n_years=5)
        clim = multiyear_fate_climatology(my)
        for m in (1, 7):
            per_year = [
                my["scenarios"][y][m].beached_fraction_final for y in my["scenarios"]
            ]
            mc = clim["monthly_climatology"][m]
            assert mc["mean"] == pytest.approx(float(np.mean(per_year)), abs=1e-12)
            assert mc["min"] <= mc["mean"] <= mc["max"]

    def test_prefix_consistency(self):
        """前缀一致 (收敛性基础): 6 年运行的前 3 年 == 3 年运行;
        且均值更新幅度随年数递减 (|mean6−mean3| ≤ 后 3 年值域)."""
        from flotsam_pipeline.seasonal_fate import multiyear_fate_climatology

        my6 = self._my(n_years=6)
        my3 = self._my(n_years=3)
        for y in (2000, 2001, 2002):
            assert my6["annual_beached_by_year"][y] == pytest.approx(
                my3["annual_beached_by_year"][y], abs=1e-12
            )
        c6 = multiyear_fate_climatology(my6)
        c3 = multiyear_fate_climatology(my3)
        tail = list(my6["annual_beached_by_year"].values())[3:]
        assert (
            abs(c6["climatology_mean"] - c3["climatology_mean"])
            <= (max(tail) - min(tail)) + 1e-12
        )

    def test_markdown_report(self):
        """markdown 报表: 含年数/均值/逐年行/诚实边界."""
        from flotsam_pipeline.seasonal_fate import (
            format_multiyear_climatology_markdown,
            multiyear_fate_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_fate_climatology(my)
        md = format_multiyear_climatology_markdown(clim)
        assert "多年归趋气候态" in md
        assert "4" in md  # 年数
        for y in my["annual_beached_by_year"]:
            assert str(y) in md  # 逐年行
        assert "诚实边界" in md

    def test_invalid_quantiles(self):
        from flotsam_pipeline.seasonal_fate import multiyear_fate_climatology

        my = self._my(n_years=2)
        with pytest.raises(ValueError):
            multiyear_fate_climatology(my, quantiles=(0.2, 1.5))
        with pytest.raises(ValueError):
            multiyear_fate_climatology(my, quantiles=())


class TestMultiyearBeachingClimatologyMap:
    """K1: 多年搁浅热点气候态图 (J1 × 空间网格化)."""

    def _coast_field(self):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="k1_src")]

    def _my(self, n_years=4, **kw):
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        defaults = dict(
            start_year=2000,
            n_years=n_years,
            months=[1],
            horizon_days=30,
            windage=0.03,
            eps=0.6,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return multiyear_seasonal_fate(self._coast_field(), self._sources(), **defaults)

    BBOX = (120.0, 125.0, 29.0, 34.0)

    def _expected_annual_counts(self, my):
        """独立核算: 逐年 bbox 内搁浅粒子数 (不经网格化)."""
        from flotsam_pipeline.beaching import BEACHED

        lon_min, lon_max, lat_min, lat_max = self.BBOX
        out = {}
        for y, ms in my["scenarios"].items():
            res = ms[1].result
            mask = res.state[:, -1] == BEACHED
            blon, blat = res.lon[:, -1][mask], res.lat[:, -1][mask]
            inb = (
                (blon >= lon_min)
                & (blon <= lon_max)
                & (blat >= lat_min)
                & (blat <= lat_max)
            )
            out[y] = int(inb.sum())
        return out

    def test_conservation(self):
        """守恒: 逐格 mean_map 总和 × n_years == 各年 bbox 内搁浅数之和."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=4)
        m = multiyear_beaching_climatology_map(my, self.BBOX, grid_res_deg=0.5)
        expected = self._expected_annual_counts(my)
        assert m["conserved"] is True
        assert m["total_beached_in_bbox"] == sum(expected.values())
        assert float(m["mean_map"].sum()) * 4 == pytest.approx(
            float(sum(expected.values())), abs=1e-9
        )
        for y in my["scenarios"]:
            assert float(m["annual_maps"][y].sum()) == expected[y]

    def test_single_year_degenerate(self):
        """退化: n_years=1 → mean_map == 该年 annual_map, q_low == q_high."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=1)
        m = multiyear_beaching_climatology_map(my, self.BBOX, grid_res_deg=0.5)
        single = m["annual_maps"][2000]
        np.testing.assert_allclose(m["mean_map"], single, atol=1e-12)
        np.testing.assert_allclose(m["q_low"], single, atol=1e-12)
        np.testing.assert_allclose(m["q_high"], single, atol=1e-12)
        np.testing.assert_allclose(m["cv_map"], 0.0, atol=1e-12)

    def test_cellwise_stats_match_numpy(self):
        """逐格统计与 numpy 公式逐位一致 (mean/quantile/peak/cv)."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=4)
        m = multiyear_beaching_climatology_map(
            my, self.BBOX, grid_res_deg=0.5, quantiles=(0.25, 0.75)
        )
        years = sorted(my["scenarios"])
        stack = np.stack([m["annual_maps"][y] for y in years])  # (ny,nlat,nlon)
        np.testing.assert_allclose(m["mean_map"], stack.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(
            m["q_low"], np.quantile(stack, 0.25, axis=0), atol=1e-12
        )
        np.testing.assert_allclose(
            m["q_high"], np.quantile(stack, 0.75, axis=0), atol=1e-12
        )
        mean = stack.mean(axis=0)
        # CE1: 安全分母 (与生产 seasonal_fate 同款修法, 逐位等价)
        _safe = np.where(mean > 0, mean, 1.0)
        cv_exp = np.where(mean > 0, stack.std(axis=0) / _safe, 0.0)
        np.testing.assert_allclose(m["cv_map"], cv_exp, atol=1e-12)
        # peak_year: 逐年 argmax (平手取最早年); 全零格为 None
        for i in range(stack.shape[1]):
            for j in range(stack.shape[2]):
                col = stack[:, i, j]
                if col.max() == 0:
                    assert m["peak_year_map"][i, j] is None
                else:
                    assert m["peak_year_map"][i, j] == years[int(np.argmax(col))]

    def test_directional_nearshore(self):
        """方向性 (数值预验证): 1 月释放, 强冬季风年 (amp>0) 离岸不搁浅,
        弱年 (amp<0) 近岸大量搁浅 → 近岸格 mean>0/cv>0, 峰值年为弱年;
        远海格 (lon<121) 全零."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=4)
        m = multiyear_beaching_climatology_map(my, self.BBOX, grid_res_deg=0.5)
        glon, glat = m["lon"], m["lat"]
        near = (glon >= 122.5) & (glon <= 123.4)
        assert m["mean_map"][:, near].sum() > 0
        assert m["cv_map"][:, near].max() > 0
        # 峰值年只可能是弱季风年 (2002/2003, amp<0; 数值核算 2000/2001 搁浅=0)
        peaks = {p for p in m["peak_year_map"][:, near].ravel() if p is not None}
        assert peaks <= {2002, 2003}, f"峰值年应为弱季风年, 得到 {peaks}"
        far = glon < 121.0
        assert m["mean_map"][:, far].sum() == 0

    def test_invalid_grid_res(self):
        from flotsam_pipeline.seasonal_fate import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=1)
        with pytest.raises(ValueError):
            multiyear_beaching_climatology_map(my, self.BBOX, grid_res_deg=0.0)


class TestConsoleMultiyearFateEndpoint:
    """K2: GET /api/run/{key}/multiyear-fate — 多年归趋气候态控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="my-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_multiyear_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: 气候态均值/SEM/分位/逐年值/诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/my-run/multiyear-fate",
            params={"n_years": 3, "eps": 0.5, "months": "1,7", "horizon_days": 30},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 3
        assert 0.0 <= body["climatology_mean"] <= 1.0
        assert body["sem"] >= 0.0
        assert body["interannual_cv"] >= 0.0
        assert len(body["annual_values"]) == 3
        assert set(body["quantiles"]) == {"0.05", "0.50", "0.95"}
        lo, hi = body["interval"]
        assert lo <= hi
        assert "pseudo-random" in body["meta"]["honest_boundary"]
        assert body["meta"]["eps"] == 0.5

    def test_multiyear_fate_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/multiyear-fate").status_code == 404

    def test_multiyear_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / months / horizon_days → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"n_years": 200}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"eps": -0.1}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/my-run/multiyear-fate", params={"horizon_days": 3}
            ).status_code
            == 422
        )

    def test_multiyear_fate_zero_eps_matches_seasonal(self, tmp_path, monkeypatch):
        """退化: eps=0 多年 → 逐年搁浅份额彼此一致 (同年循环重复)."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/my-run/multiyear-fate",
            params={"n_years": 2, "eps": 0.0, "months": "1", "horizon_days": 30},
        )
        body = r.json()
        vals = list(body["annual_values"].values())
        assert body["interannual_cv"] == pytest.approx(0.0, abs=1e-9)
        assert vals[0] == pytest.approx(vals[1], abs=1e-9)


class TestMultiyearCoastalFluxClimatology:
    """L1: 多年岸段搁浅通量气候态 (G3 × J1 年际)."""

    def _coast_field(self):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="l1_src")]

    SEGMENTS = {
        "north": (122.5, 125.0, 31.5, 34.0),
        "south": (122.5, 125.0, 29.0, 31.5),
    }

    def _my(self, n_years=4, **kw):
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        defaults = dict(
            start_year=2000,
            n_years=n_years,
            months=[1],
            horizon_days=30,
            windage=0.03,
            eps=0.6,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return multiyear_seasonal_fate(self._coast_field(), self._sources(), **defaults)

    def test_conservation_and_structure(self):
        """守恒 + 结构: 逐年 conserved True; 均值与逐年通量自洽."""
        from flotsam_pipeline.seasonal_fate import (
            coastal_beaching_flux,
            multiyear_coastal_flux_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_coastal_flux_climatology(my, self.SEGMENTS)
        assert set(clim["mean_flux"]) == {"north", "south"}
        assert clim["n_years"] == 4
        # 独立核算: 逐年 coastal_beaching_flux
        per_year = {}
        for y, ms in my["scenarios"].items():
            f = coastal_beaching_flux(ms, self.SEGMENTS)
            assert f["conserved"] is True
            per_year[y] = f["annual_flux"]
        for seg in self.SEGMENTS:
            vals = [per_year[y][seg] for y in sorted(per_year)]
            assert clim["mean_flux"][seg] == pytest.approx(
                float(np.mean(vals)), abs=1e-9
            )
            assert clim["annual_flux_by_year"][seg] == {
                y: per_year[y][seg] for y in per_year
            }

    def test_single_year_degenerate(self):
        """退化: n_years=1 → mean == 该年通量, q_low == q_high, cv == 0."""
        from flotsam_pipeline.seasonal_fate import (
            coastal_beaching_flux,
            multiyear_coastal_flux_climatology,
        )

        my = self._my(n_years=1)
        clim = multiyear_coastal_flux_climatology(my, self.SEGMENTS)
        single = coastal_beaching_flux(my["scenarios"][2000], self.SEGMENTS)
        for seg in self.SEGMENTS:
            assert clim["mean_flux"][seg] == pytest.approx(
                single["annual_flux"][seg], abs=1e-9
            )
            assert clim["q_low"][seg] == pytest.approx(
                single["annual_flux"][seg], abs=1e-9
            )
            assert clim["q_high"][seg] == pytest.approx(
                single["annual_flux"][seg], abs=1e-9
            )
            assert clim["cv"][seg] == pytest.approx(0.0, abs=1e-12)

    def test_cellwise_stats_match_numpy(self):
        """逐段统计与 numpy 公式逐位一致 (quantile/peak/cv)."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_coastal_flux_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_coastal_flux_climatology(
            my, self.SEGMENTS, quantiles=(0.25, 0.75)
        )
        years = sorted(my["scenarios"])
        for seg in self.SEGMENTS:
            vals = np.array([clim["annual_flux_by_year"][seg][y] for y in years])
            assert clim["q_low"][seg] == pytest.approx(
                float(np.quantile(vals, 0.25)), abs=1e-9
            )
            assert clim["q_high"][seg] == pytest.approx(
                float(np.quantile(vals, 0.75)), abs=1e-9
            )
            mean = vals.mean()
            cv_exp = vals.std() / mean if mean > 0 else 0.0
            assert clim["cv"][seg] == pytest.approx(cv_exp, abs=1e-9)
            if vals.max() > 0:
                assert clim["peak_year"][seg] == years[int(np.argmax(vals))]
            else:
                assert clim["peak_year"][seg] is None

    def test_directional_weak_monsoon_years_dominate(self):
        """方向性 (数值预验证): 1 月释放, 强冬季风年 (amp>0) 离岸 →
        岸段通量 0; 弱年 (amp<0) 向岸 → 通量高. 峰值年 ∈ 弱年集, cv>0."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_coastal_flux_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_coastal_flux_climatology(my, self.SEGMENTS)
        for seg in self.SEGMENTS:
            assert clim["mean_flux"][seg] > 0
            assert clim["cv"][seg] > 0
            assert clim["peak_year"][seg] in (2002, 2003), f"{seg} 峰值年应为弱季风年"

    def test_markdown_report(self):
        """markdown 报表: 含岸段行/均值/峰值年/诚实边界."""
        from flotsam_pipeline.seasonal_fate import (
            format_multiyear_flux_climatology_markdown,
            multiyear_coastal_flux_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_coastal_flux_climatology(my, self.SEGMENTS)
        md = format_multiyear_flux_climatology_markdown(clim)
        assert "多年岸段搁浅通量气候态" in md
        assert "north" in md and "south" in md
        assert "2002" in md or "2003" in md  # 峰值年
        assert "诚实边界" in md


class TestMultiyearBasinTransportClimatology:
    """M1: 跨盆地输运年际气候态 (G2 × J1 年际)."""

    def _coast_field(self):
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="m1_src")]

    BASINS = {
        "nearshore": (122.6, 125.0, 29.0, 34.0),
        "offshore": (120.0, 122.6, 29.0, 34.0),
    }

    def _my(self, n_years=4, **kw):
        from flotsam_pipeline.seasonal_fate import multiyear_seasonal_fate

        defaults = dict(
            start_year=2000,
            n_years=n_years,
            months=[1],
            horizon_days=30,
            windage=0.03,
            eps=0.6,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return multiyear_seasonal_fate(self._coast_field(), self._sources(), **defaults)

    def test_structure_and_bounds(self):
        """结构 + 份额 ∈ [0,1]; 逐年矩阵与独立核算一致."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_basin_transport_climatology,
            seasonal_basin_transport,
        )

        my = self._my(n_years=4)
        clim = multiyear_basin_transport_climatology(my, self.BASINS)
        assert clim["n_years"] == 4
        # 独立核算逐年 annual_matrix
        for y, ms in my["scenarios"].items():
            tr = seasonal_basin_transport(ms, self.BASINS)
            for key, v in tr["annual_matrix"].items():
                assert clim["annual_matrix_by_year"][key][y] == pytest.approx(
                    v, abs=1e-12
                )
        for key, mean in clim["mean_matrix"].items():
            assert 0.0 <= mean <= 1.0, f"{key} 均值越界 {mean}"

    def test_single_year_degenerate(self):
        """退化: n_years=1 → mean == 该年 annual_matrix, q_low == q_high."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_basin_transport_climatology,
            seasonal_basin_transport,
        )

        my = self._my(n_years=1)
        clim = multiyear_basin_transport_climatology(my, self.BASINS)
        single = seasonal_basin_transport(my["scenarios"][2000], self.BASINS)
        for key, v in single["annual_matrix"].items():
            assert clim["mean_matrix"][key] == pytest.approx(v, abs=1e-12)
            assert clim["q_low"][key] == pytest.approx(v, abs=1e-12)
            assert clim["q_high"][key] == pytest.approx(v, abs=1e-12)
            assert clim["cv"][key] == pytest.approx(0.0, abs=1e-12)

    def test_stats_match_numpy(self):
        """逐对统计与 numpy 公式逐位一致 (mean/quantile/peak/cv)."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_basin_transport_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_basin_transport_climatology(
            my, self.BASINS, quantiles=(0.25, 0.75)
        )
        years = sorted(my["scenarios"])
        for key in clim["mean_matrix"]:
            vals = np.array([clim["annual_matrix_by_year"][key][y] for y in years])
            assert clim["mean_matrix"][key] == pytest.approx(
                float(vals.mean()), abs=1e-12
            )
            assert clim["q_low"][key] == pytest.approx(
                float(np.quantile(vals, 0.25)), abs=1e-12
            )
            assert clim["q_high"][key] == pytest.approx(
                float(np.quantile(vals, 0.75)), abs=1e-12
            )
            mean = vals.mean()
            cv_exp = vals.std() / mean if mean > 0 else 0.0
            assert clim["cv"][key] == pytest.approx(cv_exp, abs=1e-12)
            if vals.max() > 0:
                assert clim["peak_year"][key] == years[int(np.argmax(vals))]
            else:
                assert clim["peak_year"][key] is None

    def test_directional_interannual_shift(self):
        """方向性 (数值预验证): 1 月释放, 强冬季风年 (amp>0) 粒子留在
        offshore; 弱年 (amp<0) 输运到 nearshore. 故 offshore→nearshore
        份额在 0 与 1 之间摆动, cv>0, 峰值年为弱年."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_basin_transport_climatology,
        )

        my = self._my(n_years=4)
        clim = multiyear_basin_transport_climatology(my, self.BASINS)
        key = ("offshore", "nearshore")
        assert key in clim["mean_matrix"]
        assert clim["cv"][key] > 0
        assert clim["peak_year"][key] in (2002, 2003)
        # 主导去向稳定性: 4 年中 2 年 offshore→offshore, 2 年 offshore→nearshore
        dom = clim["dominant_dest_stability"]["offshore"]
        assert dom["consistency"] == pytest.approx(0.5, abs=1e-9)
        assert dom["mode"] in ("offshore", "nearshore")

    def test_dominant_stability_all_same(self):
        """主导去向一致率: eps=0 (无年际) → 各年主导去向相同, 一致率 1.0."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_basin_transport_climatology,
        )

        my = self._my(n_years=3, eps=0.0)
        clim = multiyear_basin_transport_climatology(my, self.BASINS)
        for o in clim["dominant_dest_stability"]:
            assert clim["dominant_dest_stability"][o]["consistency"] == pytest.approx(
                1.0, abs=1e-9
            )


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


class TestConsoleMultiyearEnsembleEndpoint:
    """O1: GET /api/run/{key}/multiyear-ensemble — 多年集合方差分解数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="me-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_multiyear_ensemble_endpoint_200(self, tmp_path, monkeypatch):
        """200: 方差分解 + 逐年成员中位/区间 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/me-run/multiyear-ensemble",
            params={
                "n_years": 2,
                "eps": 0.4,
                "n_members": 2,
                "months": "1",
                "horizon_days": 20,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 2
        assert body["n_members"] == 2
        assert 0.0 <= body["variance_ratio"] <= 1.0
        assert body["interannual_var"] >= 0.0
        assert body["param_var"] >= 0.0
        assert len(body["annual_median"]) == 2
        for y, q in body["annual_q"].items():
            assert q["0.25"] <= q["0.75"]
        assert body["dominant_source"] in ("interannual", "parameter", "none")
        assert "parameter uncertainty" in body["meta"]["honest_boundary"]

    def test_multiyear_ensemble_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/multiyear-ensemble").status_code == 404

    def test_multiyear_ensemble_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / n_members / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_members": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"n_members": 100}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/me-run/multiyear-ensemble", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestTrendMultiyearFate:
    """P1: 年代际趋势归趋 (J1 × 线性趋势)."""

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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="p1_src")]

    def test_zero_trend_degenerate_to_j1(self):
        """退化: trend=0 → 与 multiyear_seasonal_fate 逐年逐位一致."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_seasonal_fate,
            trend_multiyear_fate,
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
        j1 = multiyear_seasonal_fate(field, self._sources(), **kw)
        tr = trend_multiyear_fate(field, self._sources(), trend=0.0, **kw)
        for y in (2000, 2001):
            assert tr["annual_beached_by_year"][y] == pytest.approx(
                j1["annual_beached_by_year"][y], abs=1e-12
            )
        assert tr["trend_slope"] == pytest.approx(0.0, abs=1e-12)

    def test_directional_positive_trend(self):
        """方向性 (数值预验证): 夏季向岸敏感场景 (7 月 + 东向流 + 短时长
        + windage 跨阈值), trend>0 (季风逐年增强) → 搁浅份额随年上升,
        trend_slope > 0; trend=0 → slope ≈ 0."""
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        field = self._coast_field(u_const=0.03)
        kw = dict(
            start_year=2001,
            n_years=6,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        tr = trend_multiyear_fate(field, self._sources(), trend=0.12, **kw)
        assert tr["trend_slope"] > 0.0
        # 末年搁浅份额 > 首年 (单调漂移)
        vals = list(tr["annual_beached_by_year"].values())
        assert vals[-1] > vals[0]
        # 对照: trend=0 → 无漂移
        tr0 = trend_multiyear_fate(field, self._sources(), trend=0.0, **kw)
        assert tr0["trend_slope"] == pytest.approx(0.0, abs=1e-12)

    def test_deterministic_same_seed(self):
        """确定性: 同 seed 两次逐年结果逐位一致."""
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        field = self._coast_field()
        kw = dict(
            start_year=2000,
            n_years=2,
            months=[1],
            horizon_days=15,
            eps=0.4,
            trend=0.05,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0},
            seed=11,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        a = trend_multiyear_fate(field, self._sources(), **kw)
        b = trend_multiyear_fate(field, self._sources(), **kw)
        for y in (2000, 2001):
            assert a["annual_beached_by_year"][y] == pytest.approx(
                b["annual_beached_by_year"][y], abs=1e-12
            )
        assert a["trend_slope"] == pytest.approx(b["trend_slope"], abs=1e-12)

    def test_conservation_each_year_month(self):
        """守恒: 逐年逐月账本 violation == 0."""
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        field = self._coast_field(u_const=0.03)
        tr = trend_multiyear_fate(
            field,
            self._sources(),
            start_year=2000,
            n_years=2,
            months=[1, 7],
            horizon_days=20,
            eps=0.4,
            trend=0.08,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0},
            seed=5,
            dt_s=6 * 3600,
            save_every=10,
            p_beach=0.6,
            p_resuspend=0.1,
        )
        for y, months in tr["scenarios"].items():
            for m, fs in months.items():
                assert fs.conservation["conserved"] is True, f"{y}/{m}"
                assert fs.conservation["max_violation"] == 0

    def test_invalid_trend(self):
        """trend 越界 (缩放因子可能变负) → ValueError."""
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        field = self._coast_field(u_const=0.03)
        with pytest.raises(ValueError):
            trend_multiyear_fate(
                field,
                self._sources(),
                start_year=2000,
                n_years=1,
                months=[1],
                horizon_days=10,
                trend=1.5,
                seed=1,
                dt_s=6 * 3600,
                save_every=10,
            )


class TestConsoleTrendFateEndpoint:
    """Q1: GET /api/run/{key}/trend-fate — 年代际趋势情景控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tf-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_fate_endpoint_200(self, tmp_path, monkeypatch):
        """200: trend_slope + 逐年份额 + 趋势方向 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tf-run/trend-fate",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_years"] == 3
        assert isinstance(body["trend_slope"], float)
        assert body["trend_direction"] in ("worsening", "improving", "flat")
        assert len(body["annual_beached_by_year"]) == 3
        assert 0.0 <= body["interannual_cv"]
        assert "linear" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_fate_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-fate").status_code == 404

    def test_trend_fate_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / trend / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"n_years": 0}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"eps": 1.5}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"trend": 1.5}).status_code
            == 422
        )
        assert (
            client.get("/api/run/tf-run/trend-fate", params={"trend": -1.5}).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tf-run/trend-fate", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tf-run/trend-fate", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestTrendBeachingSlopeMap:
    """R1: 逐格搁浅热点趋势斜率图 (P1 × K1)."""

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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="r1_src")]

    BBOX = (120.0, 125.0, 29.0, 34.0)

    def _tr(self, trend=0.12, **kw):
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        defaults = dict(
            start_year=2001,
            n_years=6,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return trend_multiyear_fate(
            self._coast_field(u_const=0.03), self._sources(), trend=trend, **defaults
        )

    def _expected_annual_counts(self, tr):
        from flotsam_pipeline.beaching import BEACHED

        lon_min, lon_max, lat_min, lat_max = self.BBOX
        out = {}
        for y, ms in tr["scenarios"].items():
            n = 0
            for fs in ms.values():
                res = fs.result
                mask = res.state[:, -1] == BEACHED
                blon, blat = res.lon[:, -1][mask], res.lat[:, -1][mask]
                n += int(
                    (
                        (blon >= lon_min)
                        & (blon <= lon_max)
                        & (blat >= lat_min)
                        & (blat <= lat_max)
                    ).sum()
                )
            out[y] = n
        return out

    def test_conservation(self):
        """守恒: 逐格 annual_maps 总和 == 各年 bbox 内搁浅数."""
        from flotsam_pipeline.seasonal_fate import trend_beaching_slope_map

        tr = self._tr()
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        expected = self._expected_annual_counts(tr)
        assert m["conserved"] is True
        for y in tr["scenarios"]:
            assert float(m["annual_maps"][y].sum()) == expected[y]

    def test_zero_trend_flat(self):
        """退化: trend=0 → slope_map 全零 (无趋势无漂移)."""
        from flotsam_pipeline.seasonal_fate import trend_beaching_slope_map

        tr = self._tr(trend=0.0)
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        np.testing.assert_allclose(m["slope_map"], 0.0, atol=1e-12)
        assert m["n_worsening"] == 0
        assert m["n_improving"] == 0

    def test_slope_matches_numpy(self):
        """逐格斜率与 numpy polyfit 逐位一致."""
        from flotsam_pipeline.seasonal_fate import trend_beaching_slope_map

        tr = self._tr()
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        years = sorted(tr["scenarios"])
        stack = np.stack([m["annual_maps"][y] for y in years])
        for i in range(stack.shape[1]):
            for j in range(stack.shape[2]):
                col = stack[:, i, j]
                exp = float(np.polyfit(years, col, 1)[0]) if col.max() > 0 else 0.0
                assert m["slope_map"][i, j] == pytest.approx(exp, abs=1e-9)

    def test_directional_worsening_nearshore(self):
        """方向性 (数值预验证): 夏季向岸 + trend>0 → 近岸格 slope>0,
        n_worsening>0, 最恶化格在近岸 (lon>=122.5)."""
        from flotsam_pipeline.seasonal_fate import trend_beaching_slope_map

        tr = self._tr()
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        assert m["n_worsening"] > 0
        assert m["slope_map"].max() > 0
        # 最恶化格在近岸
        peak = m["worst_cell"]
        assert peak is not None
        assert peak["lon"] >= 122.5, f"最恶化格应在近岸, 得到 lon={peak['lon']}"
        assert m["n_improving"] == 0  # 单调增强趋势下无缓解格

    def test_invalid_grid_res(self):
        from flotsam_pipeline.seasonal_fate import trend_beaching_slope_map

        tr = self._tr(n_years=2)
        with pytest.raises(ValueError):
            trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.0)


class TestConsoleTrendSlopeMapEndpoint:
    """S1: GET /api/run/{key}/trend-slope-map — 趋势斜率图控制台数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="ts-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_slope_map_endpoint_200(self, tmp_path, monkeypatch):
        """200: 斜率图摘要 + 最恶化格 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/ts-run/trend-slope-map",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
                "grid_res_deg": 0.5,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["n_worsening"] >= 0
        assert body["n_improving"] >= 0
        assert body["conserved"] is True
        assert "lon" in body and "lat" in body
        # worst_cell 可为 None (无恶化格) 或含 lon/lat/slope
        if body["worst_cell"] is not None:
            assert set(body["worst_cell"]) == {"lon", "lat", "slope"}
            assert body["worst_cell"]["slope"] > 0
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_slope_map_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-slope-map").status_code == 404

    def test_trend_slope_map_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / trend / grid_res_deg / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"grid_res_deg": 0.0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"grid_res_deg": 5.0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/ts-run/trend-slope-map", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestTrendCoastalFluxSlope:
    """T1: 岸段搁浅通量趋势斜率 (P1 × L1)."""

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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="t1_src")]

    SEGMENTS = {
        "north": (122.5, 125.0, 31.5, 34.0),
        "south": (122.5, 125.0, 29.0, 31.5),
    }

    def _tr(self, trend=0.12, **kw):
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        defaults = dict(
            start_year=2001,
            n_years=6,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return trend_multiyear_fate(
            self._coast_field(u_const=0.03), self._sources(), trend=trend, **defaults
        )

    def test_conservation_and_structure(self):
        """守恒 + 结构: 逐年 conserved True; 逐年通量与独立核算一致."""
        from flotsam_pipeline.seasonal_fate import (
            coastal_beaching_flux,
            trend_coastal_flux_slope,
        )

        tr = self._tr()
        out = trend_coastal_flux_slope(tr, self.SEGMENTS)
        assert set(out["slope"]) == {"north", "south"}
        assert out["conserved"] is True
        # 独立核算逐年通量
        for y, ms in tr["scenarios"].items():
            f = coastal_beaching_flux(ms, self.SEGMENTS)
            assert f["conserved"] is True
            for seg in self.SEGMENTS:
                assert out["annual_flux_by_year"][seg][y] == pytest.approx(
                    f["annual_flux"][seg], abs=1e-9
                )

    def test_zero_trend_flat(self):
        """退化: trend=0 → slope 全零 (无趋势无漂移)."""
        from flotsam_pipeline.seasonal_fate import trend_coastal_flux_slope

        tr = self._tr(trend=0.0)
        out = trend_coastal_flux_slope(tr, self.SEGMENTS)
        for seg in self.SEGMENTS:
            assert out["slope"][seg] == pytest.approx(0.0, abs=1e-12)
        assert out["worst_segment"] is None

    def test_slope_matches_numpy(self):
        """逐段斜率与 numpy polyfit 逐位一致."""
        from flotsam_pipeline.seasonal_fate import trend_coastal_flux_slope

        tr = self._tr()
        out = trend_coastal_flux_slope(tr, self.SEGMENTS)
        years = sorted(tr["scenarios"])
        for seg in self.SEGMENTS:
            vals = np.array([out["annual_flux_by_year"][seg][y] for y in years])
            exp = float(np.polyfit(years, vals, 1)[0]) if vals.max() > 0 else 0.0
            assert out["slope"][seg] == pytest.approx(exp, abs=1e-9)

    def test_directional_worsening_segment(self):
        """方向性 (数值预验证): 夏季向岸 + trend>0 → north 段 slope>0
        (核算 28.46 粒/年²), south 段 slope==0, worst_segment=north."""
        from flotsam_pipeline.seasonal_fate import trend_coastal_flux_slope

        tr = self._tr()
        out = trend_coastal_flux_slope(tr, self.SEGMENTS)
        assert out["slope"]["north"] > 0
        assert out["slope"]["south"] == pytest.approx(0.0, abs=1e-12)
        assert out["worst_segment"] == "north"


class TestConsoleTrendFluxSlopeEndpoint:
    """U1: GET /api/run/{key}/trend-flux-slope — 趋势岸段通量斜率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tfs-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_flux_slope_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐段斜率 + worst_segment + 逐年通量 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tfs-run/trend-flux-slope",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["slope"]) == {"north", "south"}
        assert body["conserved"] is True
        assert "annual_flux_by_year" in body
        for seg in ("north", "south"):
            assert len(body["annual_flux_by_year"][seg]) == 3
        # worst_segment 可为 None (无正斜率) 或 ∈ 岸段
        if body["worst_segment"] is not None:
            assert body["worst_segment"] in ("north", "south")
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_trend_flux_slope_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-flux-slope").status_code == 404

    def test_trend_flux_slope_bad_params_422(self, tmp_path, monkeypatch):
        """非法 n_years / eps / trend / months / horizon → 422."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tfs-run/trend-flux-slope", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestTrendBasinTransportSlope:
    """V1: 跨盆地输运份额趋势斜率 (P1 × M1)."""

    def _coast_field(self, u_const=0.03):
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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="v1_src")]

    BASINS = {
        "north_sea": (120.0, 123.0, 31.0, 34.0),
        "south_sea": (120.0, 123.0, 29.0, 31.0),
    }

    def _tr(self, trend=0.12, **kw):
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        defaults = dict(
            start_year=2001,
            n_years=6,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return trend_multiyear_fate(
            self._coast_field(), self._sources(), trend=trend, **defaults
        )

    def test_conservation_and_structure(self):
        """守恒 + 结构: 逐年份额与独立 seasonal_basin_transport 一致."""
        from flotsam_pipeline.seasonal_fate import (
            seasonal_basin_transport,
            trend_basin_transport_slope,
        )

        tr = self._tr()
        out = trend_basin_transport_slope(tr, self.BASINS)
        assert out["conserved"] is True
        assert set(out) >= {
            "slope",
            "annual_fraction_by_year",
            "strengthening_pairs",
            "weakening_pairs",
            "worst_pair",
            "dominant_dest_shift",
            "conserved",
            "meta",
        }
        # 独立核算逐年份额 (A/B)
        for y, ms in tr["scenarios"].items():
            bt = seasonal_basin_transport(ms, self.BASINS)
            for key, frac in bt["annual_matrix"].items():
                assert out["annual_fraction_by_year"][key][y] == pytest.approx(
                    frac, abs=1e-9
                )

    def test_zero_trend_flat(self):
        """退化: trend=0 → 所有 (o,d) 斜率 == 0, 无增强/减弱对."""
        from flotsam_pipeline.seasonal_fate import trend_basin_transport_slope

        tr = self._tr(trend=0.0)
        out = trend_basin_transport_slope(tr, self.BASINS)
        for key, s in out["slope"].items():
            assert s == pytest.approx(0.0, abs=1e-12), key
        assert out["worst_pair"] is None
        assert out["strengthening_pairs"] == []
        assert out["weakening_pairs"] == []

    def test_slope_matches_numpy(self):
        """逐对斜率与 numpy polyfit 逐位一致 (全零对记 0)."""
        from flotsam_pipeline.seasonal_fate import trend_basin_transport_slope

        tr = self._tr()
        out = trend_basin_transport_slope(tr, self.BASINS)
        years = sorted(tr["scenarios"])
        for key, by_year in out["annual_fraction_by_year"].items():
            vals = np.array([by_year[y] for y in years])
            exp = float(np.polyfit(years, vals, 1)[0]) if vals.max() > 0 else 0.0
            assert out["slope"][key] == pytest.approx(exp, abs=1e-9)

    def test_directional_strengthening_path(self):
        """方向性 (数值预验证): trend=0.12 → north_sea→outside 份额增强
        (slope ≈ +0.128571), north_sea→north_sea 减弱 (≈ −0.128571),
        worst_pair = ('north_sea', 'outside')."""
        from flotsam_pipeline.seasonal_fate import trend_basin_transport_slope

        tr = self._tr()
        out = trend_basin_transport_slope(tr, self.BASINS)
        key_out = ("north_sea", "outside")
        key_self = ("north_sea", "north_sea")
        assert out["slope"][key_out] == pytest.approx(0.128571, abs=1e-4)
        assert out["slope"][key_self] == pytest.approx(-0.128571, abs=1e-4)
        assert out["worst_pair"] == key_out
        assert out["strengthening_pairs"][0] == key_out
        assert key_self in out["weakening_pairs"]
        # 增强/减弱排序: 增强降序, 减弱升序 (最负在前)
        s_pos = [out["slope"][k] for k in out["strengthening_pairs"]]
        s_neg = [out["slope"][k] for k in out["weakening_pairs"]]
        assert s_pos == sorted(s_pos, reverse=True)
        assert s_neg == sorted(s_neg)

    def test_dominant_dest_shift(self):
        """主导去向翻转: trend=0.12 首年 north_sea 末年 outside → shifted;
        trend=0 不翻转."""
        from flotsam_pipeline.seasonal_fate import trend_basin_transport_slope

        out = trend_basin_transport_slope(self._tr(), self.BASINS)
        shift = out["dominant_dest_shift"]["north_sea"]
        assert shift["first_year_dest"] == "north_sea"
        assert shift["last_year_dest"] == "outside"
        assert shift["shifted"] is True

        out0 = trend_basin_transport_slope(self._tr(trend=0.0), self.BASINS)
        shift0 = out0["dominant_dest_shift"]["north_sea"]
        assert shift0["first_year_dest"] == "north_sea"
        assert shift0["last_year_dest"] == "north_sea"
        assert shift0["shifted"] is False

    def test_empty_scenarios_raises(self):
        """空 scenarios → ValueError."""
        from flotsam_pipeline.seasonal_fate import trend_basin_transport_slope

        with pytest.raises(ValueError, match="scenarios"):
            trend_basin_transport_slope({"scenarios": {}}, self.BASINS)


class TestConsoleTrendBasinSlopeEndpoint:
    """V2: GET /api/run/{key}/trend-basin-slope — 趋势跨盆地输运斜率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="tbs-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_trend_basin_slope_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐对斜率 + 增强/减弱对 + worst_pair + 主导去向翻转 + 诚实边界."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/tbs-run/trend-basin-slope",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 30,
            },
        )
        assert r.status_code == 200
        body = r.json()
        # 斜率键为 "origin→dest" 字符串 (JSON 安全)
        assert len(body["slope"]) > 0
        assert all("→" in k for k in body["slope"])
        assert body["conserved"] is True
        assert isinstance(body["strengthening_pairs"], list)
        assert isinstance(body["weakening_pairs"], list)
        if body["worst_pair"] is not None:
            assert body["worst_pair"] in body["slope"]
        # 主导去向翻转: 每 origin 有 first/last/shifted
        assert len(body["dominant_dest_shift"]) > 0
        for o, shift in body["dominant_dest_shift"].items():
            assert set(shift) == {"first_year_dest", "last_year_dest", "shifted"}
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05
        assert body["meta"]["basins_quadrants"] == ["nw", "ne", "sw", "se"]

    def test_trend_basin_slope_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/trend-basin-slope").status_code == 404

    def test_trend_basin_slope_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/tbs-run/trend-basin-slope", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestReturnPeriodRisk:
    """X1: 重现期风险水平 (J1 年际样本的经验分位风险语言)."""

    def _my(self, values, start=2001):
        """合成 J1 同构输出 (只需 annual_beached_by_year + scenarios)."""
        years = list(range(start, start + len(values)))
        return {
            "scenarios": {y: {} for y in years},
            "annual_beached_by_year": dict(zip(years, values)),
        }

    def test_analytic_matches_quantile(self):
        """解析: 重现期水平 == np.quantile(vals, 1 - 1/T) 逐位一致."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        vals = [0.10, 0.35, 0.22, 0.58, 0.44, 0.71, 0.16, 0.63]
        my = self._my(vals)
        out = return_period_risk(my, return_periods=(2, 4, 8))
        arr = np.array(vals)
        for T in (2, 4, 8):
            exp = float(np.quantile(arr, 1.0 - 1.0 / T))
            assert out["return_levels"][T] == pytest.approx(exp, abs=1e-12)

    def test_constant_series_degenerate(self):
        """退化: 常数序列 → 所有重现期水平 == 该常数."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        my = self._my([0.5] * 6)
        out = return_period_risk(my, return_periods=(2, 5, 10, 20))
        for T, lvl in out["return_levels"].items():
            assert lvl == pytest.approx(0.5, abs=1e-12), T

    def test_monotone_in_return_period(self):
        """单调性: 重现期水平随 T 非降."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        rng = np.random.default_rng(7)
        my = self._my(list(rng.uniform(0, 1, 12)))
        out = return_period_risk(my, return_periods=(2, 3, 5, 8, 13, 21))
        levels = [out["return_levels"][T] for T in (2, 3, 5, 8, 13, 21)]
        assert all(b >= a - 1e-12 for a, b in zip(levels, levels[1:]))

    def test_extrapolation_flag(self):
        """外推标记: T > N → extrapolated True; T <= N → False."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        my = self._my([0.1, 0.3, 0.2, 0.5, 0.4])  # N = 5
        out = return_period_risk(my, return_periods=(2, 5, 10))
        assert out["extrapolated"][2] is False
        assert out["extrapolated"][5] is False
        assert out["extrapolated"][10] is True
        assert out["n_years"] == 5

    def test_exceedance_weibull_plotting_position(self):
        """逐年超越概率 = Weibull 绘图位置 (N+1-rank)/(N+1)."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        # 严格递增序列: rank_i = i (升序 1 起)
        vals = [0.1, 0.2, 0.3, 0.4]
        my = self._my(vals, start=2010)
        out = return_period_risk(my)
        n = len(vals)
        for i, v in enumerate(vals):
            exp = (n + 1 - (i + 1)) / (n + 1)
            assert out["exceedance_prob_by_year"][2010 + i] == pytest.approx(
                exp, abs=1e-12
            )

    def test_worst_year_and_observed_max(self):
        """observed_max 与 worst_year 命中最大年."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        my = self._my([0.2, 0.9, 0.4], start=2005)
        out = return_period_risk(my)
        assert out["observed_max"] == pytest.approx(0.9)
        assert out["worst_year"] == 2006

    def test_validation_errors(self):
        """空样本 / T < 1 / 空 return_periods → ValueError."""
        from flotsam_pipeline.seasonal_fate import return_period_risk

        with pytest.raises(ValueError, match="annual_beached_by_year"):
            return_period_risk({"annual_beached_by_year": {}})
        with pytest.raises(ValueError, match="return_periods"):
            return_period_risk(self._my([0.5, 0.6]), return_periods=(0.5,))
        with pytest.raises(ValueError, match="return_periods"):
            return_period_risk(self._my([0.5, 0.6]), return_periods=())

    def test_end_to_end_with_multiyear_fate(self):
        """端到端: 接真实 multiyear_seasonal_fate 输出, 结构齐全."""
        from flotsam_pipeline.seasonal_fate import (
            multiyear_seasonal_fate,
            return_period_risk,
        )

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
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
        field = CurrentField2D(ds)
        from flotsam_pipeline.models import ReleaseSource

        src = [ReleaseSource(lon=122.5, lat=31.5, n_particles=40, label="x1_src")]
        my = multiyear_seasonal_fate(
            field,
            src,
            start_year=2001,
            n_years=6,
            months=[1],
            horizon_days=4,
            eps=0.6,
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.6,
            eddy_diffusivity=0.0,
        )
        out = return_period_risk(my, return_periods=(2, 5, 10))
        assert set(out["return_levels"]) == {2, 5, 10}
        assert out["n_years"] == 6
        assert out["extrapolated"][10] is True
        assert len(out["exceedance_prob_by_year"]) == 6
        assert "quantile" in out["meta"]["honest_boundary"]


class TestConsoleReturnPeriodRiskEndpoint:
    """X2: GET /api/run/{key}/return-period-risk — 重现期风险数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="rpr-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.zeros((len(lat), len(lon)))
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_return_period_risk_endpoint_200(self, tmp_path, monkeypatch):
        """200: 重现期水平 + 外推标记 + 超越概率 + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/rpr-run/return-period-risk",
            params={
                "n_years": 5,
                "eps": 0.5,
                "months": "1",
                "horizon_days": 10,
                "return_periods": "2,5,10",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert set(body["return_levels"]) == {"2", "5", "10"}
        assert set(body["extrapolated"]) == {"2", "5", "10"}
        assert body["extrapolated"]["10"] is True  # T=10 > N=5
        assert body["extrapolated"]["2"] is False
        assert len(body["exceedance_prob_by_year"]) == 5
        assert body["n_years"] == 5
        assert body["worst_year"] is not None
        assert "quantile" in body["meta"]["honest_boundary"]
        # 单调性: 水平随 T 非降
        lv = body["return_levels"]
        assert lv["5"] >= lv["2"]
        assert lv["10"] >= lv["5"]

    def test_return_period_risk_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/return-period-risk").status_code == 404

    def test_return_period_risk_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"eps": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"return_periods": "0.5"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"return_periods": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/rpr-run/return-period-risk", params={"horizon_days": 3}
            ).status_code
            == 422
        )


class TestTransportPathEntropy:
    """Y1: 输运路径 Shannon 熵·可预测性 (G2/M1 份额矩阵信息论度量)."""

    def _bt(self, fractions, origins=None, dests=None):
        """合成 seasonal_basin_transport 同构输出."""
        return {
            "annual_matrix": dict(fractions),
            "origins": origins or sorted({o for o, _ in fractions}),
            "dests": dests or ["a", "b", "c", "outside", "exited"],
        }

    def test_analytic_single_dest_zero_entropy(self):
        """解析: 单去向 → H = 0."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        bt = self._bt({("src", "a"): 1.0})
        out = transport_path_entropy(bt)
        assert out["entropy_by_origin"]["src"] == pytest.approx(0.0, abs=1e-12)
        assert out["normalized_by_origin"]["src"] == pytest.approx(0.0)
        assert out["n_active_dests_by_origin"]["src"] == 1

    def test_analytic_uniform_k_dests(self):
        """解析: 均匀 k 去向 → H = log2(k) 逐位一致, 归一化 = 1."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        for k in (2, 3, 4):
            fracs = {("src", f"d{i}"): 1.0 / k for i in range(k)}
            bt = self._bt(fracs, origins=["src"], dests=[f"d{i}" for i in range(k)])
            out = transport_path_entropy(bt)
            assert out["entropy_by_origin"]["src"] == pytest.approx(
                np.log2(k), abs=1e-12
            ), k
            assert out["normalized_by_origin"]["src"] == pytest.approx(1.0, abs=1e-12)
            assert out["n_active_dests_by_origin"]["src"] == k

    def test_monotone_concentration(self):
        """单调性: 更集中的分布熵更低."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        bt = self._bt(
            {
                ("concentrated", "a"): 0.9,
                ("concentrated", "b"): 0.1,
                ("spread", "a"): 0.5,
                ("spread", "b"): 0.5,
            },
            origins=["concentrated", "spread"],
            dests=["a", "b"],
        )
        out = transport_path_entropy(bt)
        assert (
            out["entropy_by_origin"]["concentrated"]
            < out["entropy_by_origin"]["spread"]
        )
        assert out["most_predictable_origin"] == "concentrated"
        assert out["least_predictable_origin"] == "spread"

    def test_base_change_consistency(self):
        """换底一致: H_e = H_2 · ln2."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        bt = self._bt({("src", "a"): 0.7, ("src", "b"): 0.2, ("src", "c"): 0.1})
        h2 = transport_path_entropy(bt, base=2)["entropy_by_origin"]["src"]
        he = transport_path_entropy(bt, base=np.e)["entropy_by_origin"]["src"]
        assert he == pytest.approx(h2 * np.log(2), abs=1e-12)

    def test_zero_fraction_ignored(self):
        """零份额 dest 不计入活跃数, 不贡献熵 (0·log0 = 0)."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        bt = self._bt({("src", "a"): 0.5, ("src", "b"): 0.5, ("src", "c"): 0.0})
        out = transport_path_entropy(bt)
        assert out["entropy_by_origin"]["src"] == pytest.approx(1.0, abs=1e-12)
        assert out["n_active_dests_by_origin"]["src"] == 2

    def test_empty_matrix_raises(self):
        """空 annual_matrix → ValueError."""
        from flotsam_pipeline.seasonal_fate import transport_path_entropy

        with pytest.raises(ValueError, match="annual_matrix"):
            transport_path_entropy({"annual_matrix": {}, "origins": [], "dests": []})

    def test_end_to_end_with_basin_transport(self):
        """端到端: 接真实 seasonal_basin_transport 输出, 结构齐全."""
        from flotsam_pipeline.seasonal_fate import (
            monthly_release_fate_scenarios,
            seasonal_basin_transport,
            transport_path_entropy,
        )

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        field = CurrentField2D(ds)
        from flotsam_pipeline.models import ReleaseSource

        src = [ReleaseSource(lon=122.5, lat=31.5, n_particles=60, label="y1_src")]
        sc = monthly_release_fate_scenarios(
            field,
            src,
            year=2001,
            months=[7],
            horizon_days=4,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        basins = {
            "north_sea": (120.0, 123.0, 31.0, 34.0),
            "south_sea": (120.0, 123.0, 29.0, 31.0),
        }
        bt = seasonal_basin_transport(sc, basins)
        out = transport_path_entropy(bt)
        assert set(out["entropy_by_origin"]) == set(bt["origins"])
        for o in bt["origins"]:
            assert out["entropy_by_origin"][o] >= 0
            assert 0.0 <= out["normalized_by_origin"][o] <= 1.0 + 1e-12
        assert "Shannon" in out["meta"]["honest_boundary"]


class TestConsoleTransportEntropyEndpoint:
    """Y2: GET /api/run/{key}/transport-entropy — 输运路径熵数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="te-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_transport_entropy_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐 origin 熵 + 归一化 + 最可预测/最不可预测 + 诚实边界."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/te-run/transport-entropy",
            params={"months": "1,7", "horizon_days": 10},
        )
        assert r.status_code == 200
        body = r.json()
        assert len(body["entropy_by_origin"]) > 0
        assert set(body["entropy_by_origin"]) == set(body["normalized_by_origin"])
        for o, h in body["entropy_by_origin"].items():
            assert h >= 0
            assert 0.0 <= body["normalized_by_origin"][o] <= 1.0
        assert body["most_predictable_origin"] in body["entropy_by_origin"]
        assert body["least_predictable_origin"] in body["entropy_by_origin"]
        assert body["meta"]["base"] == 2
        assert "Shannon" in body["meta"]["honest_boundary"]

    def test_transport_entropy_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/transport-entropy").status_code == 404

    def test_transport_entropy_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"months": "13"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"horizon_days": 3}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/te-run/transport-entropy", params={"horizon_days": 200}
            ).status_code
            == 422
        )


class TestBasinTransportRowSumInvariant:
    """G2 回归: annual_matrix 每行份额和 == 1 (多 origin 行和不等时).

    历史 bug (Y2 暴露): _aggregate 的 fractions 字典推导误用上一个循环
    泄漏的裸变量 o 作行和分母, 多 origin 且行和不等时份额行和 ≠ 1.
    本测试用双 origin (74/76 粒) 情景锁定修复.
    """

    def test_row_sums_unity_multi_origin(self):
        from flotsam_pipeline.seasonal_fate import (
            monthly_release_fate_scenarios,
            seasonal_basin_transport,
        )

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        field = CurrentField2D(ds)
        from flotsam_pipeline.models import ReleaseSource

        # 释放点落在盆地边界附近 → 粒子分散到两个 origin 盆地 (74/76)
        src = [ReleaseSource(lon=122.0, lat=31.5, n_particles=150, label="rowsum_src")]
        sc = monthly_release_fate_scenarios(
            field,
            src,
            year=2000,
            horizon_days=10,
            months=[1, 7],
            windage=0.03,
            monsoon_kwargs={"monsoon_u": 6.0, "monsoon_v": 2.5},
            dt_s=6 * 3600,
            save_every=20,
            p_beach=0.8,
            seed=42,
        )
        basins = {
            "nw": (120.0, 122.5, 31.5, 34.0),
            "ne": (122.5, 125.0, 31.5, 34.0),
            "sw": (120.0, 122.5, 29.0, 31.5),
            "se": (122.5, 125.0, 29.0, 31.5),
        }
        bt = seasonal_basin_transport(sc, basins)
        # 前置: 确实多 origin 且行和不等 (bug 触发条件)
        assert len(bt["origins"]) >= 2
        # 不变量: 每 origin 份额行和 == 1
        for o in bt["origins"]:
            row_sum = sum(v for (oo, _d), v in bt["annual_matrix"].items() if oo == o)
            assert row_sum == pytest.approx(1.0, abs=1e-12), o
            # 季节矩阵同行和 == 1
            for season, mat in bt["season_matrix"].items():
                s = sum(v for (oo, _d), v in mat.items() if oo == o)
                if s > 0:
                    assert s == pytest.approx(1.0, abs=1e-12), (o, season)


class TestInterannualEntropyTrend:
    """Z1: 年际熵变率·可预测性漂移 (Y1 × J1/P1)."""

    def _coast_field(self, u_const=0.03):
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

        return [ReleaseSource(lon=122.5, lat=31.5, n_particles=n, label="v1_src")]

    BASINS = {
        "north_sea": (120.0, 123.0, 31.0, 34.0),
        "south_sea": (120.0, 123.0, 29.0, 31.0),
    }

    def _tr(self, trend=0.12, **kw):
        from flotsam_pipeline.seasonal_fate import trend_multiyear_fate

        defaults = dict(
            start_year=2001,
            n_years=6,
            months=[7],
            horizon_days=4,
            eps=0.0,
            windage=0.015,
            monsoon_kwargs={"monsoon_u": 4.0, "monsoon_v": 2.5},
            seed=11,
            dt_s=6 * 3600,
            save_every=20,
            p_beach=1.0,
            eddy_diffusivity=0.0,
        )
        defaults.update(kw)
        return trend_multiyear_fate(
            self._coast_field(), self._sources(), trend=trend, **defaults
        )

    def test_conservation_and_structure(self):
        """结构 + A/B: 逐年熵与独立 transport_path_entropy 逐位一致."""
        from flotsam_pipeline.seasonal_fate import (
            interannual_entropy_trend,
            seasonal_basin_transport,
            transport_path_entropy,
        )

        tr = self._tr()
        out = interannual_entropy_trend(tr, self.BASINS)
        assert out["conserved"] is True
        assert set(out) >= {
            "entropy_by_year",
            "entropy_slope",
            "most_dispersing_origin",
            "conserved",
            "meta",
        }
        for y, ms in tr["scenarios"].items():
            bt = seasonal_basin_transport(ms, self.BASINS)
            e = transport_path_entropy(bt)
            for o, h in e["entropy_by_origin"].items():
                assert out["entropy_by_year"][y][o] == pytest.approx(h, abs=1e-12)

    def test_zero_trend_flat(self):
        """退化: trend=0 + eps=0 → 逐年熵恒定 → 斜率全 0."""
        from flotsam_pipeline.seasonal_fate import interannual_entropy_trend

        tr = self._tr(trend=0.0)
        out = interannual_entropy_trend(tr, self.BASINS)
        for o, s in out["entropy_slope"].items():
            assert s == pytest.approx(0.0, abs=1e-12), o
        assert out["most_dispersing_origin"] is None

    def test_slope_matches_numpy(self):
        """逐 origin 熵斜率与 numpy polyfit 逐位一致."""
        from flotsam_pipeline.seasonal_fate import interannual_entropy_trend

        tr = self._tr()
        out = interannual_entropy_trend(tr, self.BASINS)
        years = sorted(tr["scenarios"])
        for o in out["entropy_slope"]:
            vals = np.array([out["entropy_by_year"][y].get(o, 0.0) for y in years])
            exp = float(np.polyfit(years, vals, 1)[0]) if vals.max() > 0 else 0.0
            assert out["entropy_slope"][o] == pytest.approx(exp, abs=1e-9)

    def test_directional_dispersing(self):
        """方向性 (数值预验证): trend=0.12 → north_sea 去向逐年弥散,
        熵斜率 ≈ +0.231348 bit/年, most_dispersing = north_sea."""
        from flotsam_pipeline.seasonal_fate import interannual_entropy_trend

        tr = self._tr()
        out = interannual_entropy_trend(tr, self.BASINS)
        assert out["entropy_slope"]["north_sea"] == pytest.approx(0.231348, abs=1e-4)
        assert out["entropy_slope"]["north_sea"] > 0
        assert out["most_dispersing_origin"] == "north_sea"

    def test_empty_scenarios_raises(self):
        """空 scenarios → ValueError."""
        from flotsam_pipeline.seasonal_fate import interannual_entropy_trend

        with pytest.raises(ValueError, match="scenarios"):
            interannual_entropy_trend({"scenarios": {}}, self.BASINS)


class TestConsoleEntropyTrendEndpoint:
    """Z2: GET /api/run/{key}/entropy-trend — 年际熵变率数据源."""

    def _make_run(self, tmp_path, monkeypatch, key="et-run"):
        import web_console.app as wc
        from flotsam_pipeline.hycom_currents import save_current_field_nc

        runs_dir = tmp_path / "runs"
        run_dir = runs_dir / key
        run_dir.mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        U = np.full((len(lat), len(lon)), 0.03)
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
        save_current_field_nc(
            CurrentField2D(ds), run_dir / "currents.nc", region_name="测试海域"
        )
        manifest = {
            "schema": "flotsam.run-manifest/v1",
            "region": {
                "key": "test",
                "name": "测试海域",
                "bbox": [120.0, 125.0, 29.0, 34.0],
            },
            "sources": [
                {
                    "label": "测试源",
                    "lon": 122.0,
                    "lat": 31.5,
                    "strength": 1.0,
                    "n_particles": 1200,
                }
            ],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8"
        )
        return wc

    def test_entropy_trend_endpoint_200(self, tmp_path, monkeypatch):
        """200: 逐年熵 + 熵斜率 + most_dispersing + 诚实边界齐全."""
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        r = client.get(
            "/api/run/et-run/entropy-trend",
            params={
                "n_years": 3,
                "eps": 0.3,
                "trend": 0.05,
                "months": "1,7",
                "horizon_days": 10,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert len(body["entropy_by_year"]) == 3
        assert len(body["entropy_slope"]) > 0
        for o, s in body["entropy_slope"].items():
            assert isinstance(s, float)
        if body["most_dispersing_origin"] is not None:
            assert body["most_dispersing_origin"] in body["entropy_slope"]
        assert body["conserved"] is True
        assert body["meta"]["base"] == 2
        assert "least squares" in body["meta"]["honest_boundary"]
        assert body["meta"]["trend"] == 0.05

    def test_entropy_trend_missing_currents_404(self, tmp_path, monkeypatch):
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        (runs_dir / "old-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        client = TestClient(wc.app)
        assert client.get("/api/run/old-run/entropy-trend").status_code == 404

    def test_entropy_trend_bad_params_422(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        wc = self._make_run(tmp_path, monkeypatch)
        client = TestClient(wc.app)
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"n_years": 0}
            ).status_code
            == 422
        )
        assert (
            client.get("/api/run/et-run/entropy-trend", params={"eps": 1.5}).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"trend": 1.5}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"months": "abc"}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/run/et-run/entropy-trend", params={"horizon_days": 3}
            ).status_code
            == 422
        )


# ============================================================
# Wave AE — 真实投放实验分析工具链 (提案 §7 衔接点, 合成验证)
# ============================================================


class TestWindageFieldExperiment:
    """AE1: windage 差分拟合 (参照浮标扣流场项, 不依赖流场绝对精度)."""

    # 与 windage_field_experiment._track_velocities_ms 相同的换算常数
    _M = np.pi / 180.0 * 6371e3
    _T0 = 1_700_000_000.0

    def _tracks(self, windage, u_cur=0.5, wind=(5.0, 0.0), n=20, dt=900.0, axis="east"):
        """构造恒定流+恒定风下的物体/参照浮标轨迹 (解析可判)."""
        t = self._T0 + np.arange(n) * dt
        lat0 = 31.0
        coslat = np.cos(np.deg2rad(lat0))
        v_obj = u_cur + windage * wind[0] if axis == "east" else u_cur
        if axis == "east":
            lon_dr = 122.0 + u_cur * (t - self._T0) / (self._M * coslat)
            lon_obj = 122.0 + (u_cur + windage * wind[0]) * (t - self._T0) / (
                self._M * coslat
            )
            lat = np.full(n, lat0)
            return t, lon_obj, lat, t, lon_dr, lat
        # north: 位移直接按纬度换算
        lat_dr = lat0 + u_cur * (t - self._T0) / self._M
        lat_obj = lat0 + (u_cur + windage * wind[1]) * (t - self._T0) / self._M
        lon = np.full(n, 122.0)
        return t, lon, lat_obj, t, lon, lat_dr

    def test_east_roundtrip_recovers_known_windage(self):
        """孪生往返: 东向流 0.5 + 东向风 5, windage=2% → 拟合恢复 2%."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.02)
        wind = np.tile([5.0, 0.0], (len(t) - 1, 1))
        res = fit_windage_differential(t, lo, la, td, ld, lad, wind_uv_segments=wind)
        assert res["windage_fit"] == pytest.approx(0.02, abs=1e-9)
        assert res["n_segments_used"] == len(t) - 1
        assert "honest_boundary" in res

    def test_north_roundtrip_recovers_known_windage(self):
        """北向风 8 m/s, windage=3% → 拟合恢复 3% (方向无关性)."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(
            0.03, u_cur=0.3, wind=(0.0, 8.0), axis="north"
        )
        wind = np.tile([0.0, 8.0], (len(t) - 1, 1))
        res = fit_windage_differential(t, lo, la, td, ld, lad, wind_uv_segments=wind)
        assert res["windage_fit"] == pytest.approx(0.03, abs=1e-9)

    def test_weak_wind_segments_excluded(self):
        """弱风段 (|v|<0.5) 剔除: 19 段中后 9 段弱风 → 只用前 10 段."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.02)
        wind = np.tile([5.0, 0.0], (len(t) - 1, 1))
        wind[10:, 0] = 0.2  # 后 9 段弱风
        res = fit_windage_differential(t, lo, la, td, ld, lad, wind_uv_segments=wind)
        assert res["n_segments_used"] == 10
        assert res["n_segments_total"] == 19
        assert res["windage_fit"] == pytest.approx(0.02, abs=1e-9)

    def test_no_wind_returns_none(self):
        """全弱风 → 无有效段 → fit=None (不虚构统计量)."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.0)
        wind = np.zeros((len(t) - 1, 2))
        res = fit_windage_differential(t, lo, la, td, ld, lad, wind_uv_segments=wind)
        assert res["windage_fit"] is None
        assert res["n_segments_used"] == 0

    def test_window_mismatch_raises(self):
        """物体轨迹超出参照窗口 → ValueError."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.02)
        with pytest.raises(ValueError, match="窗口"):
            fit_windage_differential(
                t,
                lo,
                la,
                td[:-3],
                ld[:-3],
                lad[:-3],
                wind_uv_segments=np.tile([5.0, 0.0], (len(t) - 1, 1)),
            )

    def test_wind_input_exclusive(self):
        """wind_uv_fn 与 wind_uv_segments 二选一 (都给/都不给 → 错)."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.02)
        wind = np.tile([5.0, 0.0], (len(t) - 1, 1))
        fn = lambda la_, lo_, tt: (5.0, 0.0)  # noqa: E731
        with pytest.raises(ValueError, match="只能提供一个"):
            fit_windage_differential(
                t, lo, la, td, ld, lad, wind_uv_fn=fn, wind_uv_segments=wind
            )
        with pytest.raises(ValueError, match="只能提供一个"):
            fit_windage_differential(t, lo, la, td, ld, lad)

    def test_fn_contract_matches_segments(self):
        """wind_uv_fn 与等价逐段常风给出相同拟合."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_differential,
        )

        t, lo, la, td, ld, lad = self._tracks(0.02)
        wind = np.tile([5.0, 0.0], (len(t) - 1, 1))
        r_seg = fit_windage_differential(t, lo, la, td, ld, lad, wind_uv_segments=wind)
        r_fn = fit_windage_differential(
            t, lo, la, td, ld, lad, wind_uv_fn=lambda la_, lo_, tt: (5.0, 0.0)
        )
        assert r_fn["windage_fit"] == pytest.approx(r_seg["windage_fit"], abs=1e-12)

    def test_campaign_aggregation_by_class(self):
        """campaign: 2 类 × 6 件 → 逐类中位/四分位/件数 + 全局中位."""
        from flotsam_pipeline.windage_field_experiment import (
            fit_windage_campaign,
        )

        tracks = []
        for i in range(6):
            t, lo, la, td, ld, lad = self._tracks(0.02 + 0.001 * i)
            tracks.append(
                {
                    "object_id": f"film{i}",
                    "class": "film",
                    "group": i % 3,
                    "t": t,
                    "lon": lo,
                    "lat": la,
                    "drifter_t": td,
                    "drifter_lon": ld,
                    "drifter_lat": lad,
                    "wind_uv_segments": np.tile([5.0, 0.0], (len(t) - 1, 1)),
                }
            )
        for i in range(6):
            t, lo, la, td, ld, lad = self._tracks(0.03 + 0.002 * i)
            tracks.append(
                {
                    "object_id": f"macro{i}",
                    "class": "macro",
                    "group": i % 3,
                    "t": t,
                    "lon": lo,
                    "lat": la,
                    "drifter_t": td,
                    "drifter_lon": ld,
                    "drifter_lat": lad,
                    "wind_uv_segments": np.tile([5.0, 0.0], (len(t) - 1, 1)),
                }
            )
        camp = fit_windage_campaign(tracks)
        film = camp["by_class"]["film"]
        macro = camp["by_class"]["macro"]
        assert film["n_objects"] == 6
        assert film["median"] == pytest.approx(0.0225, abs=1e-9)
        assert film["q25"] < film["median"] < film["q75"]
        assert macro["median"] == pytest.approx(0.035, abs=1e-9)
        assert camp["global_median"] == pytest.approx(0.0275, abs=1e-9)
        assert len(camp["per_object"]) == 12
        assert "honest_boundary" in camp


class TestRecoveryRecords:
    """AE2: 回收记录口径 + 预测命中率 + 二项显著性 (提案 §3.4)."""

    _T0 = 1_700_000_000.0

    @staticmethod
    def _grid_prob():
        """高斯热点概率场, 热点在 (123, 31)."""
        lon_g = np.linspace(121, 125, 41)
        lat_g = np.linspace(29.5, 33, 36)
        LON, LAT = np.meshgrid(lon_g, lat_g)
        prob = np.exp(-((LON - 123.0) ** 2 + (LAT - 31.0) ** 2) / 0.5)
        return prob, lon_g, lat_g

    def _rec(self, oid, rtype, lon=None, lat=None, cls="film", mass=5.0):
        from flotsam_pipeline.recovery_records import RecoveryRecord

        recovered = rtype in ("intercepted", "beached_collected")
        return RecoveryRecord(
            oid,
            cls,
            self._T0,
            122.0,
            31.0,
            rtype,
            recovery_t=self._T0 + 3600 if recovered else None,
            recovery_lon=lon if recovered else None,
            recovery_lat=lat if recovered else None,
            mass_g=mass if recovered else None,
        )

    def test_validation_rejects_bad_records(self):
        from flotsam_pipeline.recovery_records import RecoveryRecord

        with pytest.raises(ValueError, match="recovery_type"):
            RecoveryRecord("x", "film", 0, 122, 31, "teleported")
        with pytest.raises(ValueError, match="condition"):
            RecoveryRecord("x", "film", 0, 122, 31, "lost", condition="melted")
        with pytest.raises(ValueError, match="mass_g"):
            RecoveryRecord("x", "film", 0, 122, 31, "lost", mass_g=-1.0)
        # 已回收但缺回收位置
        with pytest.raises(ValueError, match="回收位置"):
            RecoveryRecord("x", "film", 0, 122, 31, "intercepted")

    def test_json_roundtrip(self):
        from flotsam_pipeline.recovery_records import (
            records_from_json,
            records_to_json,
        )

        recs = [
            self._rec("o0", "intercepted", 122.5, 31.0),
            self._rec("o1", "lost"),
            self._rec("m0", "beached_collected", 122.8, 31.2, cls="macro", mass=50.0),
        ]
        back = records_from_json(records_to_json(recs))
        assert len(back) == 3
        assert back[0].object_id == "o0"
        assert back[2].recovery_type == "beached_collected"
        assert back[1].mass_g is None

    def test_schema_mismatch_raises(self):
        from flotsam_pipeline.recovery_records import records_from_json

        with pytest.raises(ValueError, match="schema"):
            records_from_json('{"schema": "bogus/v9", "records": []}')

    def test_recovery_rate_by_class(self):
        from flotsam_pipeline.recovery_records import recovery_rate_by_class

        recs = [
            self._rec(f"o{i}", "intercepted" if i < 3 else "lost", 122.5, 31.0)
            for i in range(4)
        ]
        recs.append(self._rec("m0", "beached_collected", 122.8, 31.2, cls="macro"))
        rates = recovery_rate_by_class(recs)
        assert rates["film"]["rate"] == pytest.approx(0.75)
        assert rates["film"]["n_lost"] == 1
        assert rates["macro"]["rate"] == pytest.approx(1.0)
        assert rates["_overall"]["rate"] == pytest.approx(0.8)
        assert rates["_overall"]["n_deployed"] == 5

    def test_zone_mask_fraction_matches_top_pct(self):
        from flotsam_pipeline.recovery_records import predicted_zone_mask

        prob, _, _ = self._grid_prob()
        mask = predicted_zone_mask(prob, 20.0)
        # top-20% 掩码占比 ≈ 20% (探针预验证 0.2012)
        assert mask.mean() == pytest.approx(0.20, abs=0.01)
        with pytest.raises(ValueError, match="top_pct"):
            predicted_zone_mask(prob, 0.0)
        with pytest.raises(ValueError, match="top_pct"):
            predicted_zone_mask(prob, 150.0)

    def test_hit_rate_clustered_significant(self):
        """6/8 回收件落在热点区 → 命中率 0.75 ≫ 基线 0.2, p<0.01."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        recs = [
            self._rec(f"h{i}", "intercepted", 123.0 + 0.05 * i - 0.1, 31.0)
            for i in range(6)
        ]
        recs += [self._rec(f"m{i}", "intercepted", 121.3, 32.7) for i in range(2)]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_hits"] == 6
        assert hr["n_recovered"] == 8
        assert hr["hit_rate"] == pytest.approx(0.75)
        assert hr["random_baseline"] == pytest.approx(0.2)
        assert hr["binom_p_value"] < 0.01  # 探针预验证 0.00246

    def test_hit_rate_scattered_not_significant(self):
        """回收件全在热点外 → 命中率 0, p 不显著 (诚实负结果形态)."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        scattered = [
            (121.2, 29.7),
            (124.8, 32.8),
            (121.5, 32.5),
            (124.5, 29.8),
            (122.0, 30.0),
        ]
        recs = [
            self._rec(f"s{i}", "intercepted", lo, la)
            for i, (lo, la) in enumerate(scattered)
        ]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_hits"] == 0
        assert hr["hit_rate"] == pytest.approx(0.0)
        assert hr["binom_p_value"] > 0.5  # 探针预验证 0.65536

    def test_lost_records_excluded_from_hit_rate(self):
        """丢失件不进命中率分母 (幸存者偏差已在 honest_boundary 标注)."""
        from flotsam_pipeline.recovery_records import prediction_hit_rate

        prob, lon_g, lat_g = self._grid_prob()
        recs = [
            self._rec("h0", "intercepted", 123.0, 31.0),
            self._rec("l0", "lost"),
            self._rec("l1", "lost"),
        ]
        hr = prediction_hit_rate(recs, prob, lon_g, lat_g, top_pct=20.0)
        assert hr["n_recovered"] == 1
        assert hr["n_hits"] == 1
        assert "幸存者偏差" in hr["honest_boundary"]

    def test_binom_p_exact_values(self):
        """二项精确双尾 p: k=5,n=5,p=0.2 → 2×0.2^5; 期望命中 → ~1."""
        from flotsam_pipeline.recovery_records import (
            _binom_sf_two_tailed_min,
        )

        assert _binom_sf_two_tailed_min(5, 5, 0.2) == pytest.approx(
            2 * 0.2**5, abs=1e-9
        )
        assert _binom_sf_two_tailed_min(1, 5, 0.2) == pytest.approx(1.0)
        assert _binom_sf_two_tailed_min(0, 0, 0.2) == 1.0

    def test_windage_prior_comparison(self):
        """实测 vs 文献先验对照: deviation = measured − prior."""
        from flotsam_pipeline.recovery_records import windage_prior_comparison

        by_class = {
            "film": {"median": 0.0225, "q25": 0.021, "q75": 0.024, "n_objects": 6},
            "macro": {"median": 0.035, "q25": 0.032, "q75": 0.038, "n_objects": 6},
        }
        comp = windage_prior_comparison(
            by_class, {"film": 0.005, "macro": 0.03, "pellet": 0.001}
        )
        assert comp["film"]["deviation"] == pytest.approx(0.0175)
        assert comp["macro"]["deviation"] == pytest.approx(0.005)
        # 无实测的类别: deviation=None (不虚构)
        assert comp["pellet"]["measured_median"] is None
        assert comp["pellet"]["deviation"] is None


# ============================================================
# Wave AF — 搁浅轨迹对照 + 回收记录控制台/PDF 集成 (提案 §7 收尾)
# ============================================================


class TestBeachingTrajectoryValidation:
    """AF1: 单物体搁浅落点 vs 模型搁浅足迹评分."""

    @staticmethod
    def _uniform_east_field():
        """均匀东向流 + 东海岸 (无收敛) → 足迹沿释放纬度带展开."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.5)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    @staticmethod
    def _offshore_field():
        """均匀西向流 (离岸) → 无搁浅."""
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, -0.8)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def _t0(self):
        return float(pd.Timestamp("2000-01-01").timestamp())

    def test_footprint_spreads_along_coast(self):
        """大抖动释放带 → 足迹沿海岸展开, 概率归一."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        assert fp["n_beached"] > 100  # 探针预验证 212/600
        # 足迹沿纬度展开 (非 delta)
        assert fp["beached_lat"].max() - fp["beached_lat"].min() > 1.0
        assert fp["prob"].sum() == pytest.approx(1.0)
        assert (fp["prob"] > 0).sum() >= 5  # 多个非零格

    def test_hit_observation_in_footprint(self):
        """孪生方向性: 观测在释放带中心海岸 → 命中足迹, 高分位."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        s = score_observed_beaching(fp, 122.95, 31.5)
        assert s["in_footprint"] is True
        assert s["prob_at_obs"] > 0.0
        assert s["percentile"] > 50.0  # 探针预验证 62.5
        assert s["separation_km"] < 50.0  # 探针预验证 8.6
        assert "honest_boundary" in s

    def test_miss_observation_outside_footprint(self):
        """观测在释放带外远南 → 未命中, 分离距离大."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._uniform_east_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=96.0,
            n_particles=600,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=42,
        )
        s = score_observed_beaching(fp, 122.95, 29.3)
        assert s["in_footprint"] is False
        assert s["prob_at_obs"] == 0.0
        assert s["separation_km"] > 100.0  # 探针预验证 156.7

    def test_no_beaching_returns_none_stats(self):
        """离岸流无搁浅 → percentile/separation=None (不虚构)."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )

        fp = beaching_footprint(
            self._offshore_field(),
            121.0,
            31.5,
            self._t0(),
            duration_h=48.0,
            n_particles=100,
            p_beach=1.0,
            seed=42,
        )
        assert fp["n_beached"] == 0
        s = score_observed_beaching(fp, 122.9, 31.5)
        assert s["percentile"] is None
        assert s["separation_km"] is None
        assert s["in_footprint"] is False

    def test_invalid_n_particles_raises(self):
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        with pytest.raises(ValueError, match="n_particles"):
            beaching_footprint(
                self._uniform_east_field(), 121.0, 31.5, self._t0(), n_particles=0
            )

    def test_determinism_same_seed(self):
        """同种子 → 足迹逐格一致 (逐源种子纪律的延续)."""
        from flotsam_pipeline.beaching_trajectory_validation import (
            beaching_footprint,
        )

        kw = dict(
            duration_h=96.0,
            n_particles=300,
            p_beach=1.0,
            jitter_deg=0.8,
            grid_res_deg=0.2,
            seed=7,
        )
        fp1 = beaching_footprint(
            self._uniform_east_field(), 121.0, 31.5, self._t0(), **kw
        )
        fp2 = beaching_footprint(
            self._uniform_east_field(), 121.0, 31.5, self._t0(), **kw
        )
        np.testing.assert_array_equal(fp1["prob"], fp2["prob"])
        assert fp1["n_beached"] == fp2["n_beached"]


class TestConsoleRecoveryUpload:
    """AF2: 投放实验回收记录上传端点."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        import web_console.app as wc

        runs_dir = tmp_path / "runs"
        (runs_dir / "rec-run").mkdir(parents=True)
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)

        from fastapi.testclient import TestClient

        return TestClient(wc.app)

    @staticmethod
    def _payload():
        from flotsam_pipeline.recovery_records import SCHEMA

        return {
            "schema": SCHEMA,
            "records": [
                {
                    "object_id": "f0",
                    "particle_class": "film",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "intercepted",
                    "recovery_t": 5000.0,
                    "recovery_lon": 122.5,
                    "recovery_lat": 31.1,
                    "condition": "intact",
                    "mass_g": 12.0,
                },
                {
                    "object_id": "f1",
                    "particle_class": "film",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "lost",
                },
                {
                    "object_id": "m0",
                    "particle_class": "macro",
                    "release_t": 1000.0,
                    "release_lon": 122.0,
                    "release_lat": 31.0,
                    "recovery_type": "beached_collected",
                    "recovery_t": 9000.0,
                    "recovery_lon": 122.9,
                    "recovery_lat": 31.4,
                    "condition": "fouled",
                    "mass_g": 80.0,
                },
            ],
        }

    def test_recovery_template(self, client):
        r = client.get("/api/run/rec-run/recovery-template")
        assert r.status_code == 200
        j = r.json()
        assert j["schema"] == "flotsam.recovery-records/v1"
        assert "recovery_type" in j["meta"]["fields"]

    def test_recovery_upload_archives_and_summarizes(self, client):
        r = client.post("/api/run/rec-run/recovery-upload", json=self._payload())
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["ok"] is True
        assert j["n_records"] == 3
        assert j["n_recovered"] == 2
        assert j["n_lost"] == 1
        assert j["recovery_rate"] == pytest.approx(2 / 3)
        assert j["by_class"]["film"]["rate"] == pytest.approx(0.5)
        assert j["by_class"]["macro"]["rate"] == pytest.approx(1.0)
        # 归档文件存在且可往返 (str=JSON 文本, Path=文件 — AE2 契约)
        from pathlib import Path as _Path

        from flotsam_pipeline.recovery_records import records_from_json

        saved = records_from_json(_Path(j["saved_to"]))
        assert len(saved) == 3

    def test_recovery_upload_bad_schema_422(self, client):
        bad = self._payload()
        bad["schema"] = "bogus/v9"
        assert (
            client.post("/api/run/rec-run/recovery-upload", json=bad).status_code == 422
        )

    def test_recovery_upload_bad_record_422(self, client):
        bad = self._payload()
        bad["records"][0]["recovery_type"] = "teleported"
        r = client.post("/api/run/rec-run/recovery-upload", json=bad)
        assert r.status_code == 422
        assert "回收记录 #0" in r.json()["detail"]

    def test_recovery_upload_latest_409(self, client):
        assert (
            client.post(
                "/api/run/latest/recovery-upload", json=self._payload()
            ).status_code
            == 409
        )

    def test_recovery_upload_unknown_run_404(self, client):
        assert (
            client.post(
                "/api/run/nope/recovery-upload", json=self._payload()
            ).status_code
            == 404
        )


class TestReportPdfFieldRecovery:
    """AF3: PDF 报告回收记录页 (recovery_records.json 存在时)."""

    def test_pdf_with_recovery_records_five_pages(self, tmp_path):
        from pypdf import PdfReader

        from flotsam_pipeline.recovery_records import records_to_json
        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        from flotsam_pipeline.recovery_records import RecoveryRecord

        recs = [
            RecoveryRecord(
                "f0",
                "film",
                1000.0,
                121.5,
                31.5,
                "intercepted",
                recovery_t=5000.0,
                recovery_lon=122.0,
                recovery_lat=31.6,
                mass_g=12.0,
            ),
            RecoveryRecord(
                "m0",
                "macro",
                1000.0,
                121.5,
                31.5,
                "beached_collected",
                recovery_t=9000.0,
                recovery_lon=122.5,
                recovery_lat=32.0,
                condition="fouled",
                mass_g=80.0,
            ),
        ]
        records_to_json(recs, d / "recovery_records.json")
        out = render_run_pdf(d)
        # 摘要 + 分布场 + 演化 + 被动回收 + 投放回收 = 5 页
        assert len(PdfReader(out).pages) == 5

    def test_pdf_corrupt_recovery_records_skipped(self, tmp_path):
        """损坏的 recovery_records.json → 跳过回收页, 不阻塞报告."""
        from pypdf import PdfReader

        from flotsam_pipeline.report_pdf import render_run_pdf

        d = _make_pdf_run_dir(tmp_path)
        (d / "recovery_records.json").write_text("{not json", encoding="utf-8")
        out = render_run_pdf(d)
        assert len(PdfReader(out).pages) == 4  # 退回标准 4 页


# ============================================================
# Wave AG — 真实投放实验一键分析编排器 (AE/AF 工具串联)
# ============================================================


class TestExperimentAnalysis:
    """AG: 实验包 → windage/回收/命中率/搁浅对照 一键分析 + 报告."""

    _M = np.pi / 180.0 * 6371e3
    _T0 = 1_700_000_000.0

    def _synthetic_package(self):
        """合成实验包: 4 轨迹 (2 film + 2 macro) + 4 回收记录 + 概率场."""
        from flotsam_pipeline.experiment_analysis import make_package_template

        dt, n = 900.0, 20
        t = self._T0 + np.arange(n) * dt
        lat0 = 31.0
        coslat = np.cos(np.deg2rad(lat0))
        lon_dr = 122.0 + 0.5 * (t - self._T0) / (self._M * coslat)
        lat = np.full(n, lat0)
        wind = np.tile([5.0, 0.0], (n - 1, 1)).tolist()

        pkg = make_package_template("exp-test")
        pkg["meta"]["region"] = "合成测试海域"
        for cls, ws in (("film", [0.02, 0.022]), ("macro", [0.03, 0.034])):
            for i, w in enumerate(ws):
                pkg["tracks"].append(
                    {
                        "object_id": f"{cls}{i}",
                        "class": cls,
                        "group": 0,
                        "t": t.tolist(),
                        "lon": (
                            122.0
                            + (0.5 + w * 5.0) * (t - self._T0) / (self._M * coslat)
                        ).tolist(),
                        "lat": lat.tolist(),
                        "drifter_t": t.tolist(),
                        "drifter_lon": lon_dr.tolist(),
                        "drifter_lat": lat.tolist(),
                        "wind_uv_segments": wind,
                    }
                )
        pkg["recovery_records"]["records"] = [
            {
                "object_id": "film0",
                "particle_class": "film",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "intercepted",
                "recovery_t": self._T0 + 3600,
                "recovery_lon": 123.0,
                "recovery_lat": 31.0,
                "mass_g": 10.0,
            },
            {
                "object_id": "film1",
                "particle_class": "film",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "intercepted",
                "recovery_t": self._T0 + 3600,
                "recovery_lon": 121.3,
                "recovery_lat": 32.7,
                "mass_g": 8.0,
            },
            {
                "object_id": "macro0",
                "particle_class": "macro",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "beached_collected",
                "recovery_t": self._T0 + 7200,
                "recovery_lon": 123.05,
                "recovery_lat": 31.05,
                "mass_g": 50.0,
            },
            {
                "object_id": "macro1",
                "particle_class": "macro",
                "release_t": self._T0,
                "release_lon": 122.0,
                "release_lat": 31.0,
                "recovery_type": "lost",
            },
        ]
        lon_g = np.linspace(121, 125, 41)
        lat_g = np.linspace(29.5, 33, 36)
        LON, LAT = np.meshgrid(lon_g, lat_g)
        prob = np.exp(-((LON - 123.0) ** 2 + (LAT - 31.0) ** 2) / 0.5)
        pkg["probability_field"] = {
            "lon": lon_g.tolist(),
            "lat": lat_g.tolist(),
            "prob": prob.tolist(),
        }
        return pkg

    def test_template_schema_and_keys(self):
        from flotsam_pipeline.experiment_analysis import (
            SCHEMA,
            make_package_template,
        )

        t = make_package_template("exp-x")
        assert t["schema"] == SCHEMA
        assert "tracks" in t and "recovery_records" in t
        assert t["recovery_records"]["schema"] == "flotsam.recovery-records/v1"

    def test_load_package_bad_schema_raises(self, tmp_path):
        from flotsam_pipeline.experiment_analysis import load_experiment_package

        p = tmp_path / "bad.json"
        p.write_text('{"schema": "bogus/v1"}', encoding="utf-8")
        with pytest.raises(ValueError, match="schema"):
            load_experiment_package(p)

    def test_end_to_end_synthetic_package(self, tmp_path):
        """合成包端到端: windage/回收率/命中率数值全锁定 (探针预验证)."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            load_experiment_package,
        )

        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(self._synthetic_package()), encoding="utf-8")
        res = analyze_experiment(load_experiment_package(p))

        film = res["windage"]["campaign"]["by_class"]["film"]
        macro = res["windage"]["campaign"]["by_class"]["macro"]
        assert film["median"] == pytest.approx(0.021, abs=1e-9)
        assert macro["median"] == pytest.approx(0.032, abs=1e-9)
        # 实测 vs DEFAULT_CLASSES 先验 (film 0.5% / macro 3%)
        assert res["windage"]["comparison"]["film"]["deviation"] == pytest.approx(
            0.016, abs=1e-9
        )
        assert res["windage"]["comparison"]["macro"]["deviation"] == pytest.approx(
            0.002, abs=1e-9
        )

        ov = res["recovery"]["rates"]["_overall"]
        assert (ov["n_deployed"], ov["n_recovered"], ov["n_lost"]) == (4, 3, 1)
        assert ov["rate"] == pytest.approx(0.75)

        hr = res["hit_rate"]
        assert (hr["n_hits"], hr["n_recovered"]) == (2, 3)
        assert hr["binom_p_value"] == pytest.approx(0.208, abs=1e-3)

        assert res["beaching"] is None
        assert any("beaching" in s for s in res["skipped"])

    def test_missing_prob_field_skips_hit_rate(self, tmp_path):
        """无概率场 → 命中率诚实跳过 (不用其他场冒充)."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            load_experiment_package,
        )

        pkg = self._synthetic_package()
        pkg["probability_field"] = None
        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(pkg), encoding="utf-8")
        res = analyze_experiment(load_experiment_package(p))
        assert res["hit_rate"] is None
        assert any("概率场" in s for s in res["skipped"])
        # windage/回收仍正常
        assert res["windage"] is not None
        assert res["recovery"]["rates"] is not None

    def test_render_report_sections(self):
        from flotsam_pipeline.experiment_analysis import (
            analyze_experiment,
            render_experiment_report,
        )

        res = analyze_experiment(self._synthetic_package())
        report = render_experiment_report(res)
        assert "# 真实投放实验分析报告" in report
        assert "windage 实测 vs 文献先验" in report
        assert "回收率（分类别）" in report
        assert "预测命中率" in report
        assert "跳过的分析" in report  # beaching 跳过诚实标注
        assert "诚实边界" in report

    def test_cli_template_and_package_run(self, tmp_path, capsys):
        """CLI: --template 打印模板; --package --out 写报告文件."""
        import json as _json

        from flotsam_pipeline.experiment_analysis import main

        assert main(["--template"]) == 0
        out = capsys.readouterr().out
        assert _json.loads(out)["schema"] == "flotsam.experiment-package/v1"

        p = tmp_path / "pkg.json"
        p.write_text(_json.dumps(self._synthetic_package()), encoding="utf-8")
        report_path = tmp_path / "report.md"
        assert main(["--package", str(p), "--out", str(report_path)]) == 0
        assert report_path.exists()
        assert "真实投放实验分析报告" in report_path.read_text("utf-8")

    def test_cli_bad_package_exit_1(self, tmp_path, capsys):
        from flotsam_pipeline.experiment_analysis import main

        p = tmp_path / "bad.json"
        p.write_text('{"schema": "bogus"}', encoding="utf-8")
        assert main(["--package", str(p)]) == 1
        assert "实验包读取失败" in capsys.readouterr().err

    def test_beaching_branch_with_field_nc(self, tmp_path):
        """beaching_observations + --field-nc → 搁浅对照分支真实执行."""
        import pandas as pd
        import xarray as xr

        from flotsam_pipeline.experiment_analysis import analyze_experiment
        from flotsam_pipeline.hycom_currents import save_current_field_nc
        from flotsam_pipeline.numpy_advector import CurrentField2D

        # 东海岸 + 东向流 (与 AF1 同), 释放点近岸使 96h 可达海岸
        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        LON, LAT = np.meshgrid(lon, lat)
        U = np.full_like(LON, 0.5)
        V = np.zeros_like(LON)
        land = lon > 123.0
        U[:, land] = np.nan
        V[:, land] = np.nan
        times = pd.date_range("2000-01-01", periods=6, freq="D").values
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 6, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 6, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        field_nc = tmp_path / "currents.nc"
        save_current_field_nc(field, field_nc, region_name="test")

        t0 = float(pd.Timestamp("2000-01-01").timestamp())
        pkg = self._synthetic_package()
        pkg["beaching_observations"] = [
            {
                "object_id": "b0",
                "release_lon": 122.5,
                "release_lat": 31.5,
                "release_t": t0,
                "duration_h": 96.0,
                "n_particles": 400,
                "p_beach": 1.0,
                "seed": 42,
                "obs_lon": 122.95,
                "obs_lat": 31.5,
            },
        ]
        res = analyze_experiment(pkg, field_nc=field_nc)
        assert res["beaching"] is not None
        b = res["beaching"][0]
        assert b["object_id"] == "b0"
        assert b["n_beached"] > 0  # 探针预验证 400
        assert b["separation_km"] == pytest.approx(8.6, abs=0.5)
        # 报告渲染含搁浅对照表
        from flotsam_pipeline.experiment_analysis import render_experiment_report

        report = render_experiment_report(res)
        assert "搁浅对照" in report
        assert "b0" in report
