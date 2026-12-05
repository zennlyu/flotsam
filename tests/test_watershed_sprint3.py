"""
flotsam_watershed Sprint 3 全量测试套件
========================================

覆盖 Sprint 3 两大核心模块与控制台扩展:
1. 真实地理导入器 (geo_importer): ESRI ASCII DEM + Priority-Flood 填洼 +
   D8 单出口河网切分 + GeoJSON 栅格化 + Open-Meteo 离线优雅降级
2. 外部 3D/飞控契约桥接与多周全自动反弹飞轮 (autonomy_bridge):
   MissionPlan v1 导出往返 + 外部观测回放决策 + SQLite 证据账本 +
   外包造假强制返工 + 惯犯反弹周期 τ 在线收敛
3. Mission Console Sprint 3 新增 API (导入流域切换 + 4 周飞轮接口)
"""

from __future__ import annotations

import numpy as np
import pytest

from flotsam_pipeline.models import MissionPlan
from flotsam_pipeline.plan_io import plan_from_json, plan_to_json
from flotsam_watershed import (
    WatershedEvidenceLedger,
    build_benchmark_watershed,
    build_southern_township_geojson_fixture,
    build_storm_scenario,
    build_watershed_from_geojson,
    compute_d8_routing,
    export_watershed_mission_plan,
    fetch_watershed_storm_openmeteo,
    fill_dem_depressions,
    ingest_external_detections,
    parse_esri_ascii_dem,
    run_external_replay_step,
    run_multiweek_autonomy_cycle,
)
from flotsam_watershed.models import LANDUSE_GREENHOUSE, LANDUSE_PAVED, LANDUSE_SHRUB
from flotsam_watershed.river_network import topological_order
from flotsam_watershed.run_sandbox import run_watershed_sandbox


# ============================================================
# 1. 真实地理数据 (DEM / GeoJSON / Open-Meteo) 导入器
# ============================================================
class TestGeoImporter:
    def test_parse_esri_ascii_dem_flips_north_south_and_fills_nodata(self, tmp_path):
        asc = "\n".join(
            [
                "ncols 3",
                "nrows 3",
                "xllcenter 120.0",
                "yllcenter 30.0",
                "cellsize 0.01",
                "NODATA_value -9999",
                "30.0 31.0 32.0",
                "20.0 -9999 22.0",
                "10.0 11.0 12.0",
            ]
        )
        p = tmp_path / "dem.asc"
        p.write_text(asc, encoding="utf-8")

        lon, lat, dem = parse_esri_ascii_dem(p)
        assert lon.shape == (3,)
        assert lat.shape == (3,)
        assert lat[0] < lat[-1]
        # ASCII 末行 (最南 10, 11, 12) 应落在 row 0, 首行 (最北 30, 31, 32) 在 row 2
        assert dem[0, 0] == pytest.approx(10.0)
        assert dem[2, 2] == pytest.approx(32.0)
        # NODATA 已用邻域合法高程平滑填补, 全有限
        assert np.all(np.isfinite(dem))
        assert dem[1, 1] != -9999.0

    def test_priority_flood_eliminates_artificial_pits(self):
        yy, xx = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        dem = 10.0 + 1.0 * yy + 0.5 * np.abs(xx - 6)
        # 挖两个人工深洼地
        dem[5, 5] = 1.0
        dem[8, 7] = 2.0
        filled = fill_dem_depressions(dem)

        # 每个内部格均至少存在一个严格低于自身的 8 邻域格 (无局部极小洼地)
        for r in range(1, 11):
            for c in range(1, 11):
                nbrs = [
                    filled[r + dr, c + dc]
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if not (dr == 0 and dc == 0)
                ]
                assert min(nbrs) < filled[r, c]

    def test_build_watershed_from_geojson_and_run_full_sandbox(self):
        asc_text, gj = build_southern_township_geojson_fixture()
        wg = build_watershed_from_geojson(
            watershed_id="linan_township_test",
            name="南方乡镇导入测试",
            dem_asc=asc_text,
            geojson=gj,
            stream_threshold_cells=22,
        )
        # 1. 提取出有效单出口有向河网 (无环)
        order = topological_order(wg.reaches)
        assert len(order) == len(wg.reaches) >= 5
        outlets = [r for r in wg.reaches if r.downstream_id is None]
        assert len(outlets) == 1

        # 2. GeoJSON 多边形与道路成功栅格化
        assert np.any(wg.landuse == LANDUSE_GREENHOUSE)
        assert np.any(wg.landuse == LANDUSE_SHRUB)
        assert np.any(wg.landuse == LANDUSE_PAVED)

        # 3. 经 Priority-Flood 后 100% 陆域格经 D8 闭合排入提取河网
        d8 = compute_d8_routing(wg)
        assert np.all(d8.target_reach_idx[wg.reach_mask < 0] >= 0)

        # 4. 直接跑通完整 L1->L2->L2.5->L3 闭环沙盘
        res = run_watershed_sandbox(
            watershed_source="linan_township_imported",
            budget_limit=6500.0,
            seed=17,
            out_dir=None,
        )
        assert res.l1_mass_balance_err_t < 1e-12
        assert res.l2_mass_balance_err_t < 1e-12
        joint = res.strategies["joint_milp_cvrp"]
        naive = res.strategies["naive_land_greedy"]
        assert joint.river_reduction_pct >= naive.river_reduction_pct

    def test_openmeteo_storm_graceful_offline_fallback(self, monkeypatch):
        import urllib.request

        def _fail(*args, **kwargs):
            raise OSError("network disabled in test")

        monkeypatch.setattr(urllib.request, "urlopen", _fail)
        storm = fetch_watershed_storm_openmeteo(30.2, 119.8, hours=48)
        assert storm.duration_h == 48.0
        assert storm.meta.get("source") == "offline_fallback"


# ============================================================
# 2. 外部契约桥接与多周全自动反弹学习飞轮
# ============================================================
class TestAutonomyBridgeAndFlywheel:
    def test_mission_plan_export_roundtrips_flotsam_v1(self):
        wg = build_benchmark_watershed()
        cells = [(14, 21), (20, 26), (23, 27), (27, 29), (11, 19)]
        mp = export_watershed_mission_plan(
            wg,
            cells,
            altitude_mode="low_3d_verify",
            max_cells_per_sortie=3,
        )
        assert isinstance(mp, MissionPlan)
        assert mp.n_sorties == 2
        assert mp.meta["recommended_agl_m"] == 25.0

        # 通过 flotsam_pipeline.plan_io 无损序列化与回读
        raw = plan_to_json(mp, region_name=wg.watershed_id)
        assert "flotsam.mission-plan/v1" in raw
        mp2 = plan_from_json(raw)
        assert mp2.n_sorties == 2
        assert mp2.total_distance_km == pytest.approx(mp.total_distance_km)

    def test_external_detection_ingest_and_replay_bypasses_simulator(self):
        wg = build_benchmark_watershed()
        storm = build_storm_scenario()
        raw_external = [
            {
                "lon": float(wg.lon[21]),
                "lat": float(wg.lat[14]),
                "volume_m3": 19.5,
                "class_label": "bottle_cup",
                "confidence": 0.93,
                "drone_id": 7,
            },
            {
                "lon": float(wg.lon[27]),
                "lat": float(wg.lat[23]),
                "volume_m3": 15.0,
                "class_label": "film_bag",
                "confidence": 0.89,
                "drone_id": 7,
            },
        ]
        obs = ingest_external_detections(raw_external, watershed_id=wg.watershed_id)
        assert len(obs) == 2
        assert obs[0].waste_class == "bottle_cup"

        belief, confirmed, plan = run_external_replay_step(wg, storm, obs)
        assert len(confirmed) == 2
        assert len(plan.land_orders) >= 1
        assert plan.river_reduction_pct > 70.0
        assert float(belief.presence_prob[14, 21]) >= 0.70

    def test_multiweek_autonomy_learns_rebound_tau_and_recovers_fraud(self, tmp_path):
        db = tmp_path / "ledger.sqlite"
        rep = run_multiweek_autonomy_cycle(
            n_weeks=4,
            weekly_budget=4800.0,
            seed=17,
            db_path=db,
        )
        assert db.is_file()
        assert len(rep.weekly_metrics) == 4
        # 1. 第 1 周注入的外包虚报造假必被抓获并完成强制返工重清
        assert rep.total_fraud_caught >= 1
        assert rep.total_rework_recovered >= 1

        # 2. 在线学习反弹周期使全流域 τ 误差显著低于冷启动初始误差
        assert rep.tau_mae_final_days < rep.tau_mae_initial_days
        habitual = [
            r
            for r in rep.site_tau_comparison
            if r["true_tau_days"] == pytest.approx(7.0)
        ]
        assert any(r["learned_tau_days"] < 20.0 for r in habitual)

        # 3. 持续主动运营比被动在暴雨周才治理进一步削减暴雨周河口导出
        assert (
            rep.storm_week_river_export_autonomy_t
            < rep.storm_week_river_export_passive_t
        )
        assert rep.storm_week_river_reduction_vs_passive_pct > 5.0

        # 4. 校验 SQLite 证据账本可独立重连审计
        audit = WatershedEvidenceLedger(db)
        tau_rows = audit.site_tau_estimates()
        assert len(tau_rows) == 14
        assert sum(r["fraud_strikes"] for r in tau_rows.values()) >= 1
        audit.close()


# ============================================================
# 3. Mission Console Sprint 3 新端点测试
# ============================================================
class TestWatershedConsoleSprint3:
    def test_imported_watershed_and_multiweek_endpoints(self, tmp_path, monkeypatch):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        import web_console.app as wc
        import web_console.watershed_routes as wr

        monkeypatch.setattr(wr, "WATERSHED_OUTPUT", tmp_path)
        client = TestClient(wc.app)

        # 1. 在控制台触发导入型南方乡镇流域运行
        r_imp = client.post(
            "/api/watershed/run",
            json={
                "budget_limit": 6500.0,
                "peak_precip_mm_h": 32.0,
                "peak_wind_ms": 13.0,
                "seed": 17,
                "watershed_source": "linan_township_imported",
            },
        )
        assert r_imp.status_code == 200
        body = r_imp.json()
        assert body["ok"] is True
        assert body["summary"]["watershed_id"] == "linan_township_imported"

        r_get = client.get(f"/api/watershed/run/{body['run_key']}")
        assert r_get.status_code == 200
        assert len(r_get.json()["watershed"]["reaches"]) >= 5

        # 2. 触发 4 周全自动反弹飞轮接口
        r_mw = client.post(
            "/api/watershed/multiweek",
            json={"n_weeks": 4, "weekly_budget": 4800.0, "seed": 17},
        )
        assert r_mw.status_code == 200
        mw = r_mw.json()
        assert mw["ok"] is True
        assert len(mw["weekly_metrics"]) == 4
        assert mw["tau_mae_final_days"] < mw["tau_mae_initial_days"]
        assert (tmp_path / "autonomy_ledger.sqlite").is_file()
