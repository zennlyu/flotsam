"""五层管线本体 + 其数据契约 + 区域/桥接工具.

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

try:
    import sklearn  # noqa: F401

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - 取决于环境
    _HAS_SKLEARN = False

from tests.pipeline_helpers import (
    START,
    START_S,  # noqa: E402
    _sample_observations,
    make_current_field,
    make_prob_field,
)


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


@pytest.mark.skipif(not _HAS_SKLEARN, reason="需要 scikit-learn (可选依赖)")
@pytest.mark.slow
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
            errs.append(haversine_km(e_lon, e_lat, k_lon, k_lat))
        assert np.mean(errs) < 3.0, f"代理终点平均偏差 {np.mean(errs):.2f}km 过大"

    def test_unfitted_predict_raises(self):
        from flotsam_pipeline.emulator import EndpointEmulator

        with pytest.raises(RuntimeError):
            EndpointEmulator().predict_displacement(np.zeros((1, 9)))
