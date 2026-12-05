"""
flotsam_watershed Sprint 2 全量测试套件
========================================

覆盖 Sprint 2 新增三大支柱:
1. L2.5 湖泊/水库风生流与库湾富集 (质量守恒、风向物理转向、陆→河→湖四态耦合)
2. L2 步-歇等价性核验 (B级)、示踪观测最小二乘反演与静态流域数据包导入
3. Mission Console `/watershed` 与 `/api/watershed/*` 端到端 API + 离线/安全守卫
"""

from __future__ import annotations

import numpy as np
import pytest

from flotsam_pipeline.models import ReleaseSource
from flotsam_pipeline.numpy_advector import CurrentField2D
from flotsam_watershed import (
    WATERSHED_CATALOG,
    StormScenario,
    TracerObservation,
    WatershedGraph,
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_downstream_reservoir,
    build_lake_current_field,
    build_meander_tracer_reach_graph,
    build_storm_scenario,
    couple_river_to_lake,
    fit_river_params_from_tracer_observations,
    load_watershed_bundle,
    simulate_lake_fate,
    simulate_land_mobilization,
    simulate_river_network,
    verify_step_rest_equivalence,
    watershed_graph_to_json,
)
from flotsam_watershed.river_network import RiverTransportParams


# ============================================================
# 1. L2.5 湖泊/水库风生流与四态耦合
# ============================================================
class TestLakeCirculationL25:
    def test_reservoir_mask_and_current_field_nans(self):
        wg = build_benchmark_watershed()
        lake = build_downstream_reservoir(wg)
        storm = build_storm_scenario()

        # 四周封闭留陆边界, 入湖口与出湖口严格落在水域内
        assert not np.any(lake.water_mask[0, :])
        assert not np.any(lake.water_mask[-1, :])
        assert not np.any(lake.water_mask[:, 0])
        assert not np.any(lake.water_mask[:, -1])
        ir, ic = lake.inlet_rc
        orr, occ = lake.outlet_rc
        assert lake.water_mask[ir, ic]
        assert lake.water_mask[orr, occ]

        field = build_lake_current_field(lake, storm, start_unix=1_760_000_000.0)
        assert isinstance(field, CurrentField2D)
        # 陆地格严格为 NaN, 水域格严格有限
        assert np.all(np.isnan(field.U[:, ~lake.water_mask]))
        assert np.all(np.isfinite(field.U[:, lake.water_mask]))

    def test_river_to_lake_coupling_and_wind_direction_causality(self):
        wg = build_benchmark_watershed()
        sites = build_benchmark_dump_sites(wg)
        storm_sw = build_storm_scenario()  # 默认 245° 向西南偏西吹
        mob = simulate_land_mobilization(wg, sites, storm_sw)
        rres = simulate_river_network(wg, storm_sw, mob.lateral_inflow_t)

        coupled = couple_river_to_lake(wg, storm_sw, rres, n_particles=400, seed=42)
        total_frac = (
            coupled.final_floating_fraction
            + coupled.final_beached_fraction
            + coupled.final_exited_fraction
        )
        assert total_frac == pytest.approx(1.0, abs=1e-3)
        assert coupled.final_exited_fraction == 0.0
        assert len(coupled.hotspots) >= 1
        assert coupled.hotspots[0].mass_fraction > 0.15

        # 风向物理因果检验: 向西南吹 (245°) vs 向东南吹 (115°)
        # 粒子终点平均经度应在向西风下更偏西, 向东风下更偏东
        lake = coupled.lake
        storm_se = StormScenario(
            name="eastward_storm",
            times_h=storm_sw.times_h.copy(),
            precip_mm_h=storm_sw.precip_mm_h.copy(),
            wind_speed_ms=storm_sw.wind_speed_ms.copy(),
            wind_dir_deg=np.full_like(storm_sw.wind_dir_deg, 115.0),
        )
        t0 = 1_760_000_000.0
        rel = ReleaseSource(
            lon=float(lake.lon[lake.inlet_rc[1]]),
            lat=float(lake.lat[lake.inlet_rc[0]]),
            strength=1.0,
            n_particles=300,
        )
        res_west = simulate_lake_fate(lake, storm_sw, rel, start_unix=t0, seed=9)
        res_east = simulate_lake_fate(lake, storm_se, rel, start_unix=t0, seed=9)
        mean_lon_w = float(np.nanmean(res_west.particle_lon_end))
        mean_lon_e = float(np.nanmean(res_east.particle_lon_end))
        assert mean_lon_e > mean_lon_w + 0.005


# ============================================================
# 2. L2 步-歇等价性、示踪反演与流域包导入
# ============================================================
class TestRiverCalibrationAndBundles:
    def test_step_rest_equivalence_matches_monte_carlo(self):
        chk = verify_step_rest_equivalence(n_mc_particles=12000, seed=101)
        assert chk.abs_diff < 0.025
        assert 0.50 < chk.eulerian_retained_frac < 0.85

    def test_tracer_observation_parameter_recovery(self):
        wg = build_meander_tracer_reach_graph()
        sc = StormScenario(
            name="steady",
            times_h=np.arange(12, dtype=np.float64),
            precip_mm_h=np.zeros(12, dtype=np.float64),
            wind_speed_ms=np.zeros(12, dtype=np.float64),
            wind_dir_deg=np.zeros(12, dtype=np.float64),
        )
        lat = np.zeros((4, 12), dtype=np.float64)
        lat[0, 0] = 1.0
        true_params = RiverTransportParams(lambda_base_per_km=0.62, mu_base_per_h=0.035)
        sim = simulate_river_network(
            wg, sc, lat, include_background=False, params=true_params, substeps=12
        )
        obs = [
            TracerObservation(
                reach_idx=1,
                t_hours=1.0,
                retained_fraction=float(
                    sim.trapped_t[:2, 1].sum() + sim.mobile_t[:2, 1].sum()
                ),
            ),
            TracerObservation(
                reach_idx=3,
                t_hours=3.0,
                retained_fraction=float(
                    sim.trapped_t[:4, 3].sum() + sim.mobile_t[:4, 3].sum()
                ),
            ),
            TracerObservation(
                reach_idx=3,
                t_hours=8.0,
                retained_fraction=float(
                    sim.trapped_t[:4, 8].sum() + sim.mobile_t[:4, 8].sum()
                ),
            ),
        ]
        cal = fit_river_params_from_tracer_observations(wg, obs, storm=sc)
        assert cal.rmse_retained < 0.01
        assert cal.params.lambda_base_per_km == pytest.approx(0.62, abs=0.05)
        assert cal.params.mu_base_per_h == pytest.approx(0.035, abs=0.01)

    def test_watershed_catalog_and_external_json_import(self, tmp_path):
        assert "taihu_synthetic_36km2" in WATERSHED_CATALOG
        assert "meander_tracer_1km" in WATERSHED_CATALOG

        wg, sites, storm = load_watershed_bundle("taihu_synthetic_36km2")
        assert isinstance(wg, WatershedGraph)
        assert len(sites) == 14
        assert storm.duration_h == 48.0

        # 导出后作为外部静态包回读
        ext_path = tmp_path / "custom_watershed.json"
        watershed_graph_to_json(wg, ext_path)
        wg2, _, _ = load_watershed_bundle(ext_path)
        assert wg2.watershed_id == wg.watershed_id
        assert len(wg2.reaches) == len(wg.reaches)


# ============================================================
# 3. Mission Console /watershed 与 API 端到端测试
# ============================================================
class TestWatershedWebConsole:
    def test_watershed_console_routes_end_to_end_and_offline_guard(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        import web_console.app as wc
        import web_console.watershed_routes as wr

        monkeypatch.setattr(wr, "WATERSHED_OUTPUT", tmp_path)
        client = TestClient(wc.app)

        # 1. 原海洋控制台零回归 + 顶栏含 /watershed 导航
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "MISSION CONSOLE" in r_home.text
        assert "/watershed" in r_home.text

        # 2. /watershed 页面离线守卫 (无外部 CDN / 在线瓦片 / Google Fonts)
        r_ws = client.get("/watershed")
        assert r_ws.status_code == 200
        assert "WATERSHED CONSOLE" in r_ws.text
        assert "fonts.googleapis" not in r_ws.text
        assert "arcgisonline" not in r_ws.text

        # 3. 参数越界严格拒绝 (422)
        r_bad = client.post(
            "/api/watershed/run",
            json={"budget_limit": 10.0, "peak_precip_mm_h": 34.0, "peak_wind_ms": 14.5},
        )
        assert r_bad.status_code == 422

        # 4. 触发一次真实闭环沙盘运行并校验归档 + sandbox_latest
        r_run = client.post(
            "/api/watershed/run",
            json={
                "budget_limit": 6500.0,
                "peak_precip_mm_h": 34.0,
                "peak_wind_ms": 14.5,
                "seed": 17,
            },
        )
        assert r_run.status_code == 200
        run_payload = r_run.json()
        assert run_payload["ok"] is True
        run_key = run_payload["run_key"]
        assert run_payload["summary"]["lake"]["hotspots"]

        # 5. 运行列表与详情接口
        r_list = client.get("/api/watershed/runs")
        assert r_list.status_code == 200
        keys = [item["key"] for item in r_list.json()["runs"]]
        assert run_key in keys
        assert "sandbox_latest" in keys

        r_detail = client.get(f"/api/watershed/run/{run_key}")
        assert r_detail.status_code == 200
        bundle = r_detail.json()
        assert bundle["schema"] == "flotsam.watershed-console-bundle/v1"
        assert len(bundle["route_polylines"]) >= 1
        assert len(bundle["lake"]["hotspots"]) >= 1

        # 6. 路径穿越拦截
        r_trav = client.get("/api/watershed/run/..%2Fetc%2Fpasswd")
        assert r_trav.status_code in (400, 404)

        # 7. B 级示踪核对接口
        r_cal = client.get("/api/watershed/calibration-check")
        assert r_cal.status_code == 200
        assert r_cal.json()["abs_diff"] < 0.04
