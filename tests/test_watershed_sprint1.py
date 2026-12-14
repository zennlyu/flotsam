"""
flotsam_watershed Sprint 1 全量测试套件
========================================

按模块与物理/工程不变量清晰组织:
1. 架构与依赖边界守卫 (单向依赖、零 GIS/OR 重依赖、pyproject 注册)
2. 4 套双向版本化契约校验与严格拒绝 (watershed-graph / site-observations /
   cleanup-plan / cleanup-verification) + flotsam.observations/v1 向下兼容
3. L1-A 农村露天垃圾空间风险先验场 + 复用 flotsam_pipeline.eig_planner.cell_eig
4. L1-B 风/SCS-CN 地表径流启动物理单调性 (Mellink 2024 趋势) + D8 100% 闭合 + 质量守恒
5. L2 一维有向河网滞留—释放质量守恒 + 洪水超临界脉冲释放 + 河口转 ReleaseSource
6. 高保真拟真器 + 联合贝叶斯同化 (防大棚/地膜误报、3D 估方量方差收缩、复飞抓造假、反弹曲线)
7. L3 源—汇联合 MILP + 路网 Multi-Trip CVRP (预算/载重/截止时间/源-汇分工智慧)
8. 端到端暴雨 48h 四策略公平对抗沙盘 (确定性可复现、多种子稳健、CLI --json 无警告)
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from flotsam_pipeline.models import Observation, ProbabilityField, ReleaseSource
from flotsam_watershed import (
    CLEANUP_PLAN_SCHEMA,
    CLEANUP_VERIFICATION_SCHEMA,
    SITE_OBSERVATIONS_SCHEMA,
    WATERSHED_GRAPH_SCHEMA,
    CleanupOptimizerConfig,
    DumpSite,
    Reach,
    RiverTransportParams,
    SiteObservation,
    StormScenario,
    WatershedBeliefField,
    WatershedDroneSimulator,
    WatershedDroneSpec,
    WatershedSurveyExecutor,
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_land_risk_prior,
    build_storm_scenario,
    cleanup_plan_from_json,
    cleanup_plan_to_json,
    compute_d8_routing,
    estimate_reach_transmission,
    outlet_flux_to_release_source,
    rank_survey_cells_eig,
    simulate_land_mobilization,
    simulate_river_network,
    site_observations_from_json,
    site_observations_to_flotsam_v1,
    site_observations_to_json,
    solve_baseline_strategies,
    solve_joint_cleanup_milp,
    verifications_from_json,
    verifications_to_json,
    watershed_graph_from_json,
    watershed_graph_to_json,
)
from flotsam_watershed.contracts import (
    site_observations_from_dict,
    verifications_from_dict,
    watershed_graph_from_dict,
)
from flotsam_watershed.land_mobilization import (
    compute_scs_runoff_hourly,
    runoff_mobilization_prob,
    wind_mobilization_prob,
)
from flotsam_watershed.land_prior import compute_rebound_risk
from flotsam_watershed.models import (
    LANDUSE_BARE,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
)
from flotsam_watershed.river_network import topological_order
from flotsam_watershed.run_sandbox import run_watershed_sandbox
from flotsam_watershed.watershed_simulator import simulate_rebound_events

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# 1. 架构与依赖边界守卫
# ============================================================
class TestArchitectureBoundaries:
    def test_one_way_dependency_pipeline_never_imports_watershed(self):
        """严格单向依赖: flotsam_pipeline 中不允许出现 flotsam_watershed 导入."""
        pipeline_dir = REPO_ROOT / "flotsam_pipeline"
        modules = sorted(pipeline_dir.glob("*.py"))
        assert len(modules) > 50, f"只扫到 {len(modules)} 个模块 — 扫描根不对?"
        # 按 **import** 判断, 不是按文本: 注释/文档里提到对方包名不算依赖
        # (这条守卫曾把一句 docstring 判成违规).
        offenders = []
        for py in modules:
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                if any("flotsam_watershed" in n for n in names):
                    offenders.append(py.name)
                    break
        assert offenders == []

    def test_zero_heavy_geo_or_solver_imports(self):
        """双轨制守卫: flotsam_watershed 核心零 GDAL/rasterio/geopandas/ortools 导入."""
        ws_dir = REPO_ROOT / "flotsam_watershed"
        forbidden = (
            "import rasterio",
            "import geopandas",
            "import osmnx",
            "import ortools",
            "from osgeo",
        )
        modules = sorted(ws_dir.glob("*.py"))
        assert len(modules) > 10, f"只扫到 {len(modules)} 个模块 — 扫描根不对?"
        for py in modules:
            text = py.read_text(encoding="utf-8")
            for bad in forbidden:
                assert bad not in text, f"{py.name} unexpectedly contains {bad!r}"

    def test_pyproject_lists_watershed_package(self):
        import tomllib

        d = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        pkgs = d["tool"]["setuptools"]["packages"]
        assert "flotsam_watershed" in pkgs
        assert "flotsam_pipeline" in pkgs

    def test_executor_protocol_runtime_checkable(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        sim = WatershedDroneSimulator(wg, sites)
        assert isinstance(sim, WatershedSurveyExecutor)


# ============================================================
# 2. 4 套双向版本化契约校验与严格拒绝
# ============================================================
class TestVersionedContracts:
    def test_watershed_graph_roundtrip_and_schema_reject(self, tmp_path):
        wg = build_benchmark_watershed()
        p = tmp_path / "wg.json"
        raw = watershed_graph_to_json(wg, p)
        assert WATERSHED_GRAPH_SCHEMA in raw

        wg2 = watershed_graph_from_json(p)
        assert wg2.watershed_id == wg.watershed_id
        assert np.allclose(wg2.dem_m, wg.dem_m)
        assert np.array_equal(wg2.landuse, wg.landuse)
        assert np.array_equal(wg2.reach_mask, wg.reach_mask)
        assert len(wg2.reaches) == len(wg.reaches)
        assert len(wg2.road_edges) == len(wg.road_edges)

        bad = json.loads(raw)
        bad["schema"] = "flotsam.watershed-graph/v99"
        with pytest.raises(ValueError, match="schema mismatch"):
            watershed_graph_from_dict(bad)

    def test_site_observations_roundtrip_validation_and_flotsam_projection(
        self, tmp_path
    ):
        obs = [
            SiteObservation(
                t=1_760_000_000.0,
                lon=120.13,
                lat=31.12,
                count=2,
                confidence=0.88,
                drone_id=0,
                domain="land",
                area_m2=18.5,
                volume_m3=7.4,
                volume_sigma_m3=1.2,
                waste_class="film_bag",
                change_type="new",
                site_ref="S_A1",
            )
        ]
        p = tmp_path / "obs.json"
        raw = site_observations_to_json(obs, watershed_id="demo", path=p)
        assert SITE_OBSERVATIONS_SCHEMA in raw

        loaded = site_observations_from_json(p)
        assert len(loaded) == 1
        assert loaded[0].volume_m3 == pytest.approx(7.4)
        assert loaded[0].waste_class == "film_bag"

        # 向下投影兼容 flotsam_pipeline.models.Observation
        proj = site_observations_to_flotsam_v1(loaded)
        assert len(proj) == 1
        assert isinstance(proj[0], Observation)
        assert proj[0].lon == pytest.approx(120.13)

        # 拒绝布尔值伪装数字、非法 domain、越界 confidence
        bad_bool = json.loads(raw)
        bad_bool["observations"][0]["count"] = True
        with pytest.raises(ValueError, match="expected int"):
            site_observations_from_dict(bad_bool)

        bad_dom = json.loads(raw)
        bad_dom["observations"][0]["domain"] = "mars"
        with pytest.raises(ValueError, match="domain invalid"):
            site_observations_from_dict(bad_dom)

    def test_cleanup_plan_and_verification_roundtrip(self, tmp_path):
        res = run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=tmp_path)
        plan_path = tmp_path / "cleanup_plan.json"
        verif_path = tmp_path / "cleanup_verification.json"

        assert CLEANUP_PLAN_SCHEMA in plan_path.read_text(encoding="utf-8")
        assert CLEANUP_VERIFICATION_SCHEMA in verif_path.read_text(encoding="utf-8")

        plan2 = cleanup_plan_from_json(plan_path)
        orig = res.strategies["joint_milp_cvrp"]
        assert plan2.strategy_name == orig.strategy_name
        assert plan2.total_cost == pytest.approx(orig.total_cost)
        assert len(plan2.land_orders) == len(orig.land_orders)
        assert len(plan2.interceptions) == len(orig.interceptions)

        verifs2 = verifications_from_json(verif_path)
        assert len(verifs2) == len(res.verifications)
        assert sum(not v.verified for v in verifs2) == 1

        # 拒绝非 bool 的 verified 字段
        bad_v = json.loads(verif_path.read_text(encoding="utf-8"))
        bad_v["verifications"][0]["verified"] = "yes"
        with pytest.raises(ValueError, match="must be bool"):
            verifications_from_dict(bad_v)


# ============================================================
# 3. L1-A 陆域风险先验与 EIG 复用
# ============================================================
class TestLandRiskPrior:
    def test_prior_is_valid_probability_field_and_never_exceeds_dispatch_cap(self):
        wg = build_benchmark_watershed()
        rebound = {(14, 21): (25.0, 14.0)}
        pf = build_land_risk_prior(wg, rebound_history=rebound)

        assert isinstance(pf, ProbabilityField)
        assert pf.prob.shape == (wg.nlat, wg.nlon)
        assert float(pf.prob.sum()) == pytest.approx(1.0, abs=1e-9)
        # 河道像元先验严格置零
        assert float(pf.prob[wg.reach_mask >= 0].max()) == 0.0
        # 工程红线: 纯先验存在概率封顶 <= 0.55 (绝不越过 0.70 派单确认线)
        p0 = pf.meta["prior_presence_prob"]
        assert float(p0.max()) <= 0.55 + 1e-12

    def test_rebound_history_boosts_prior_and_feeds_eig_planner(self):
        wg = build_benchmark_watershed()
        pf_cold = build_land_risk_prior(wg)
        pf_hot = build_land_risk_prior(wg, rebound_history={(14, 21): (35.0, 14.0)})

        p0_cold = pf_cold.meta["prior_presence_prob"][14, 21]
        p0_hot = pf_hot.meta["prior_presence_prob"][14, 21]
        assert p0_hot > p0_cold

        ranked = rank_survey_cells_eig(pf_hot, top_k=20)
        assert len(ranked) == 20
        # EIG 严格降序且非负
        scores = [s for _, _, s in ranked]
        assert all(scores[i] >= scores[i + 1] >= 0.0 for i in range(len(scores) - 1))

    def test_rebound_weibull_monotonic(self):
        assert compute_rebound_risk(0.0, 20.0) == 0.0
        r7 = compute_rebound_risk(7.0, 20.0)
        r20 = compute_rebound_risk(20.0, 20.0)
        r60 = compute_rebound_risk(60.0, 20.0)
        assert 0.0 < r7 < r20 < r60 < 1.0


# ============================================================
# 4. L1-B 暴雨脉冲启动、物理单调性与质量守恒
# ============================================================
class TestLandMobilizationPhysics:
    def test_d8_drains_100_percent_of_land_cells_into_reaches(self):
        wg = build_benchmark_watershed()
        d8 = compute_d8_routing(wg)
        land_mask = wg.reach_mask < 0
        # 标杆流域无内流坑: 100% 陆地格汇入有效河段
        assert np.all(d8.target_reach_idx[land_mask] >= 0)
        assert np.all(d8.flow_length_m[land_mask] > 0.0)

    def test_mellink_2024_physical_monotonicity(self):
        """检验 Mellink (2024) 坡面实验核心物理规律."""
        # 1. 3 级风 (~5.0 m/s) 下硬化面塑料袋高启动, 远高于硬质瓶罐与草地
        p_bag_paved = float(wind_mobilization_prob(5.0, "film_bag", LANDUSE_PAVED))
        p_bottle_paved = float(wind_mobilization_prob(5.0, "bottle_cup", LANDUSE_PAVED))
        p_bag_grass = float(wind_mobilization_prob(5.0, "film_bag", LANDUSE_GRASS))
        assert p_bag_paved > 0.85
        assert p_bag_paved > p_bottle_paved
        assert p_bag_paved > p_bag_grass

        # 2. 纯微雨未产生地表径流 (P_cum <= 0.2*S) → SCS-CN 产流严格为 0 → 径流启动为 0
        drizzle = np.full(10, 0.3)  # 总计 3mm < 0.2*S (裸土 CN=84, Ia≈9.7mm)
        q_drizzle = compute_scs_runoff_hourly(drizzle, cn=84.0)
        assert float(q_drizzle.sum()) == 0.0
        assert (
            float(runoff_mobilization_prob(q_drizzle, "film_bag", LANDUSE_BARE).max())
            == 0.0
        )

        # 3. 暴雨产流后, 陡坡启动概率 > 平地启动概率
        p_flat = float(
            runoff_mobilization_prob(12.0, "bottle_cup", LANDUSE_BARE, slope_tan=0.0)
        )
        p_steep = float(
            runoff_mobilization_prob(12.0, "bottle_cup", LANDUSE_BARE, slope_tan=0.08)
        )
        assert p_steep > p_flat

    def test_land_mobilization_exact_mass_conservation_and_group_separation(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        storm = build_storm_scenario()
        mob = simulate_land_mobilization(wg, sites, storm)

        assert mob.mass_balance_max_err_t < 1e-12
        # 临河轻质堆 (Group A) 逃逸率显著高于远河平地大件堆 (Group C)
        esc_a = np.mean(
            [
                mob.site_escape_risk[s.site_id]
                for s in sites
                if s.site_id.startswith("S_A")
            ]
        )
        esc_c = np.mean(
            [
                mob.site_escape_risk[s.site_id]
                for s in sites
                if s.site_id.startswith("S_C")
            ]
        )
        assert esc_a > 0.75
        assert esc_c < 0.30
        assert esc_a > esc_c + 0.45


# ============================================================
# 5. L2 一维河网滞留—释放与河口交接
# ============================================================
class TestRiverNetworkL2:
    def test_topological_order_detects_cycles(self):
        r1 = Reach("A", "B", 1000, 0.002, 5, 0.2, 0.2, 0.0, 0.1, 1.0, 3.0, 120.0, 31.0)
        r2 = Reach("B", "A", 1000, 0.002, 5, 0.2, 0.2, 0.0, 0.1, 1.0, 3.0, 120.0, 31.0)
        with pytest.raises(ValueError, match="cycle"):
            topological_order([r1, r2])

    def test_river_network_exact_mass_conservation_and_flood_flush(self):
        wg = build_benchmark_watershed()
        n_r = len(wg.reaches)
        nt = 48
        # 初始在所有河段蓄水池里预置 1.0 t 滞留垃圾, 零新增陆域入流
        init_trap = np.ones(n_r, dtype=np.float64)
        zero_lat = np.zeros((n_r, nt), dtype=np.float64)

        dry_storm = StormScenario(
            name="dry",
            times_h=np.arange(nt, dtype=np.float64),
            precip_mm_h=np.zeros(nt, dtype=np.float64),
            wind_speed_ms=np.full(nt, 2.0),
            wind_dir_deg=np.zeros(nt),
        )
        flood_storm = build_storm_scenario(peak_precip_mm_h=38.0)

        res_dry = simulate_river_network(
            wg,
            dry_storm,
            zero_lat,
            initial_trapped_t=init_trap,
            include_background=False,
        )
        res_flood = simulate_river_network(
            wg,
            flood_storm,
            zero_lat,
            initial_trapped_t=init_trap,
            interceptions={"R_WEST_MID": 0.72},
            include_background=False,
        )

        # 严格质量守恒 (误差 < 1e-10)
        assert res_dry.mass_balance_err_t < 1e-10
        assert res_flood.mass_balance_err_t < 1e-10
        # 蓄水池效应: 干季几乎全滞留, 暴雨超临界流量触发剧烈清空导出
        assert res_dry.final_trapped_t > 0.80 * float(init_trap.sum())
        assert res_flood.total_exported_t > 4.0 * res_dry.total_exported_t
        assert res_flood.total_intercepted_t > 0.0

    def test_outlet_flux_converts_to_flotsam_release_source(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        storm = build_storm_scenario()
        mob = simulate_land_mobilization(wg, sites, storm)
        res = simulate_river_network(wg, storm, mob.lateral_inflow_t)

        t0 = 1_760_000_000.0
        src = outlet_flux_to_release_source(
            res, wg, start_unix=t0, n_particles=500, seed=7
        )
        assert isinstance(src, ReleaseSource)
        assert src.n_particles == 500
        assert src.release_times is not None
        assert len(src.release_times) == 500
        assert float(src.release_times.min()) >= t0
        assert float(src.release_times.max()) <= t0 + 48 * 3600.0
        # 暴雨洪峰集中在 18-48h, 粒子中位释放时刻应在暴雨开始后
        assert float(np.median(src.release_times) - t0) / 3600.0 > 18.0


# ============================================================
# 6. 高保真拟真器 + 联合贝叶斯防误报同化
# ============================================================
class TestSimulatorAndJointAssimilation:
    def test_wind_abort_and_battery_reserve(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        sim = WatershedDroneSimulator(
            wg, sites, spec=WatershedDroneSpec(max_wind_ms=10.0, battery_wh=80.0)
        )

        # 超抗风上限立即停飞
        s_wind = sim.survey_cells([(14, 21), (20, 26)], wind_ms=14.0)
        assert s_wind.aborted_for_wind is True
        assert s_wind.cells_surveyed == 0

        # 小电池触发强制返航保护
        many_cells = [
            (r, c)
            for r in range(10, 35, 2)
            for c in range(10, 35, 2)
            if wg.reach_mask[r, c] < 0
        ]
        s_batt = sim.survey_cells(many_cells, wind_ms=3.0)
        assert s_batt.aborted_for_battery is True
        assert 0 < s_batt.cells_surveyed < len(many_cells)

    def test_context_bayesian_rejects_single_greenhouse_false_alarm_and_shrinks_mass_ci(
        self,
    ):
        wg = build_benchmark_watershed()
        pf = build_land_risk_prior(wg)

        # 找一个位于塑料大棚区 (LANDUSE_GREENHOUSE) 的无垃圾格
        gh_cells = np.argwhere((wg.landuse == LANDUSE_GREENHOUSE) & (wg.reach_mask < 0))
        r_gh, c_gh = int(gh_cells[0, 0]), int(gh_cells[0, 1])

        fake_obs = [
            SiteObservation(
                t=1_760_000_000.0,
                lon=float(wg.lon[c_gh]),
                lat=float(wg.lat[r_gh]),
                count=1,
                confidence=0.65,
                volume_m3=5.0,
                volume_sigma_m3=2.2,
                waste_class="agri_mulch",
            )
        ]

        # 上下文贝叶斯 vs 朴素全局常数 p_fa=0.03
        b_ctx = WatershedBeliefField.from_prior(wg, pf)
        b_ctx.update(
            [(r_gh, c_gh)], fake_obs, altitude_mode="high_scan", use_context_p_fa=True
        )

        b_naive = WatershedBeliefField.from_prior(wg, pf)
        b_naive.update(
            [(r_gh, c_gh)],
            fake_obs,
            altitude_mode="high_scan",
            use_context_p_fa=False,
            global_p_fa=0.03,
        )
        # 单次大棚高空虚警: 上下文版绝不越过 0.70 派单线, 朴素版显著更高
        assert b_ctx.presence_prob[r_gh, c_gh] < 0.70
        assert b_ctx.presence_prob[r_gh, c_gh] < b_naive.presence_prob[r_gh, c_gh]

        # Stage-2 低空 3D 复核未检出 → 立刻压回低概率
        b_ctx.update(
            [(r_gh, c_gh)], [], altitude_mode="low_3d_verify", use_context_p_fa=True
        )
        assert b_ctx.presence_prob[r_gh, c_gh] < 0.10

        # 真堆点低空 3D 复核 → 质量方差 σ 显著收缩
        sigma_before = float(b_ctx.log_mass_sigma[14, 21])
        true_obs = [
            SiteObservation(
                t=1_760_001_000.0,
                lon=float(wg.lon[21]),
                lat=float(wg.lat[14]),
                count=1,
                confidence=0.92,
                volume_m3=16.0,
                volume_sigma_m3=2.5,
                waste_class="bottle_cup",
            )
        ]
        b_ctx.update(
            [(14, 21)], true_obs, altitude_mode="low_3d_verify", use_context_p_fa=True
        )
        assert float(b_ctx.log_mass_sigma[14, 21]) < 0.5 * sigma_before

    def test_rebound_events_increase_over_time(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        n_early = sum(
            len(simulate_rebound_events(sites, 3.0, seed=s)) for s in range(20)
        )
        n_late = sum(
            len(simulate_rebound_events(sites, 45.0, seed=s)) for s in range(20)
        )
        assert n_late > 3 * n_early


# ============================================================
# 7. L3 源—汇联合 MILP + 路网 Multi-Trip CVRP
# ============================================================
class TestJointCleanupOptimizerL3:
    def test_joint_milp_skips_expensive_gorge_manual_and_intercepts_downstream(self):
        """验证核心源—汇耦合智慧:
        - 西支陡坡昂贵人工群 (S_B1..S_B5) 不派人工爬山, 改在 R_WEST_MID 拦污栅截胡;
        - 临河便宜高逃逸堆点 (S_A*) 抢在暴雨前由环卫车岸上清空;
        - 严格满足总预算与暴雨截止时间窗约束.
        """
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        storm = build_storm_scenario()
        mob = simulate_land_mobilization(wg, sites, storm)

        cfg = CleanupOptimizerConfig(budget_limit=6500.0)
        plan = solve_joint_cleanup_milp(wg, sites, storm, mob, config=cfg)

        assert plan.total_cost <= cfg.budget_limit + 1e-6
        cleaned_ids = {o.site_id for o in plan.land_orders}
        intercepted_reaches = {it.reach_id for it in plan.interceptions}

        # 至少清理 2 处临河高危 Group A 堆点, 零人工爬山 Group B
        assert sum(sid.startswith("S_A") for sid in cleaned_ids) >= 2
        assert sum(sid.startswith("S_B") for sid in cleaned_ids) == 0
        # 自动在西支卡口 R_WEST_MID 布放拦污栅截胡 Group B 逃逸垃圾
        assert "R_WEST_MID" in intercepted_reaches

        # CVRP 约束核验: 所有工单必须在暴雨截止前抵达, 且单趟载重不超容量
        site_map = {s.site_id: s for s in sites}
        for o in plan.land_orders:
            assert o.arrival_h <= o.deadline_h + 1e-6
        for vr in plan.vehicle_routes:
            assert vr.total_time_h <= cfg.max_shift_h + 1e-6
            for trip in vr.trips:
                trip_mass = sum(site_map[sid].mass_t for sid in trip)
                assert trip_mass <= vr.capacity_t + 1e-6

    def test_baseline_comparison_joint_dominates_all_baselines(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        storm = build_storm_scenario()
        mob = simulate_land_mobilization(wg, sites, storm)
        tau = estimate_reach_transmission(wg, storm)
        assert np.all((tau > 0.0) & (tau <= 1.0))

        plans = solve_baseline_strategies(
            wg, sites, storm, mob, config=CleanupOptimizerConfig(budget_limit=6500.0)
        )
        joint = plans["joint_milp_cvrp"]
        eop = plans["end_of_pipe_only"]
        naive = plans["naive_land_greedy"]

        # 在同一 L2 时域物理核算口径下, 源—汇联合策略入河削减率与综合效用均严格胜出
        assert joint.river_reduction_pct > eop.river_reduction_pct + 15.0
        assert joint.river_reduction_pct > naive.river_reduction_pct + 20.0
        assert joint.utility_score > eop.utility_score + 30.0
        assert joint.utility_score > naive.utility_score + 30.0

        # 全部策略的车辆趟次均严守载重上限
        site_map = {s.site_id: s for s in sites}
        for plan in plans.values():
            for vr in plan.vehicle_routes:
                for trip in vr.trips:
                    assert (
                        sum(site_map[sid].mass_t for sid in trip)
                        <= vr.capacity_t + 1e-6
                    )

    def test_empty_sites_and_zero_budget_edge_case(self):
        wg = build_benchmark_watershed()
        storm = build_storm_scenario()
        mob0 = simulate_land_mobilization(wg, [], storm)
        plan0 = solve_joint_cleanup_milp(
            wg, [], storm, mob0, config=CleanupOptimizerConfig(budget_limit=0.0)
        )
        assert plan0.total_cost == 0.0
        assert plan0.land_orders == []
        assert plan0.interceptions == []
        assert plan0.baseline_river_export_t == pytest.approx(
            plan0.post_plan_river_export_t
        )


# ============================================================
# 8. 端到端暴雨 48h 沙盘集成与 CLI --json 测试
# ============================================================
class TestEndToEndWatershedSandbox:
    def test_deterministic_reproducibility_and_multiseed_robustness(self):
        r1 = run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=None)
        r2 = run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=None)
        assert r1.to_summary_dict() == r2.to_summary_dict()

        # 多种子稳健性: 排除单一随机种子运气
        for seed in (11, 17, 29):
            res = run_watershed_sandbox(budget_limit=6500.0, seed=seed, out_dir=None)
            assert res.n_false_confirmed_context <= res.n_false_confirmed_naive_global
            assert res.n_false_confirmed_context <= 1
            j = res.strategies["joint_milp_cvrp"]
            n = res.strategies["naive_land_greedy"]
            e = res.strategies["end_of_pipe_only"]
            assert j.river_reduction_pct > n.river_reduction_pct
            assert j.river_reduction_pct > e.river_reduction_pct
            assert j.utility_score > max(n.utility_score, e.utility_score)

    @pytest.mark.slow
    def test_cli_json_mode_zero_warnings(self, tmp_path):
        out_dir = tmp_path / "cli_run"
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-m",
                "flotsam_watershed.run_sandbox",
                "--budget",
                "6500",
                "--seed",
                "17",
                "--out",
                str(out_dir),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["perception"]["n_false_confirmed_context"] <= 1
        assert (
            payload["perception"]["n_false_confirmed_context"]
            < payload["perception"]["n_false_confirmed_naive_global"]
        )
        assert payload["verification"]["n_flagged_fraud"] == 1
        assert (out_dir / "watershed_graph.json").is_file()
        assert (out_dir / "site_observations.json").is_file()
        assert (out_dir / "cleanup_plan.json").is_file()
        assert (out_dir / "cleanup_verification.json").is_file()
        assert (out_dir / "sandbox_report.md").is_file()
