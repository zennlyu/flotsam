"""
Sprint 5 验收测试:
- L2.5 水库 USV 避障航行图 (8 邻域防穿陆地与防对角切角)、Multi-Trip 水上拦截、动画帧与河口交接
- 自定义地理格式导入 (build_custom_sites_from_prior / Open-Meteo 气象接线 / 错误边界校验)
- Mission Console Sprint 5 新接口: /api/watershed/import-custom, custom-graphs, demo-import-fixture, custom:<id> 运行
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pytest

from flotsam_watershed import (
    LakeCouplingResult,
    LakeDomain,
    LakeHotspot,
    UsvFleetConfig,
    build_custom_sites_from_prior,
    build_southern_township_geojson_fixture,
    build_watershed_from_geojson,
    build_water_nav_graph,
    couple_river_to_lake,
    extract_lake_animation_frames,
    plan_usv_interception,
)
from flotsam_watershed.run_sandbox import run_watershed_sandbox
from flotsam_watershed.synthetic_watershed import (
    build_benchmark_watershed,
    build_storm_scenario,
)


def _point_to_cell(lake: LakeDomain, lon: float, lat: float) -> tuple[int, int]:
    r = int(np.argmin(np.abs(lake.lat - lat)))
    c = int(np.argmin(np.abs(lake.lon - lon)))
    return r, c


class TestUsvWaterPlanner:
    def test_water_nav_graph_avoids_land_island_and_diagonal_shortcuts(self):
        # 构造带长半岛阻隔的 10×10 湖盆: (2, 1) 与 (2, 8) 之间有竖向陆堤 (col 4, rows 0..6)
        nlat, nlon = 10, 10
        lon = 120.0 + np.arange(nlon) * 0.002
        lat = 31.0 + np.arange(nlat) * 0.002
        water = np.ones((nlat, nlon), dtype=bool)
        water[0, :] = False
        water[-1, :] = False
        water[:, 0] = False
        water[:, -1] = False
        water[0:7, 4] = False  # 半岛隔断南侧直连, 必须绕行 row 7 或 8 穿过!

        lake = LakeDomain(
            lake_id="peninsula_test",
            name="Peninsula Obstacle Reservoir",
            lon=lon,
            lat=lat,
            water_mask=water,
            inlet_rc=(2, 1),
            outlet_rc=(2, 8),
            depth_m=np.where(water, 5.0, 0.0),
        )
        # 构造最小 LakeCouplingResult 仅含 1 个半岛对侧热点
        from flotsam_watershed.river_network import simulate_river_network

        wg_tmp = build_benchmark_watershed()
        storm_tmp = build_storm_scenario()
        dummy = couple_river_to_lake(
            wg_tmp,
            storm_tmp,
            simulate_river_network(
                wg_tmp,
                storm_tmp,
                np.zeros((len(wg_tmp.reaches), len(storm_tmp.times_h))),
            ),
            n_particles=40,
            seed=5,
        )
        fake_res = LakeCouplingResult(
            lake=lake,
            field=dummy.field,
            beaching=dummy.beaching,
            hotspots=[
                LakeHotspot(
                    hotspot_id=0,
                    lon=float(lon[7]),
                    lat=float(lat[2]),
                    mass_fraction=0.80,
                    beached_fraction=0.25,
                    n_particles=32,
                )
            ],
            final_floating_fraction=0.75,
            final_beached_fraction=0.25,
            final_exited_fraction=0.0,
            particle_lon_end=dummy.particle_lon_end,
            particle_lat_end=dummy.particle_lat_end,
            particle_state_end=dummy.particle_state_end,
        )

        plan = plan_usv_interception(
            fake_res,
            total_inlet_mass_t=2.0,
            config=UsvFleetConfig(n_usvs=1, max_shift_h=24.0),
        )
        assert len(plan.routes) == 1
        route = plan.routes[0]
        assert route.total_mass_intercepted_t > 0.5

        # 校验每一个航点严格落水, 且必有航点绕过半岛北侧 (row >= 7)
        rows_visited = []
        for lo, la in route.waypoint_coords:
            r, c = _point_to_cell(lake, lo, la)
            assert water[r, c], f"USV waypoint ({r},{c}) crossed land!"
            rows_visited.append(r)
        assert max(rows_visited) >= 7, "USV must detour around peninsula"

        # 验证航程严格大于两岸直线穿陆往返距离 (~2 * 6 * 0.22km)
        straight_roundtrip_km = (
            2.0 * abs(lon[7] - lon[1]) * 111.32 * np.cos(np.deg2rad(31.0))
        )
        assert route.total_distance_km > straight_roundtrip_km * 1.15

    def test_usv_handles_empty_or_zero_mass_gracefully(self):
        nav_wg = build_benchmark_watershed()
        storm = build_storm_scenario()
        from flotsam_watershed.river_network import simulate_river_network

        river = simulate_river_network(
            nav_wg, storm, np.zeros((len(nav_wg.reaches), len(storm.times_h)))
        )
        lr = couple_river_to_lake(nav_wg, storm, river, n_particles=50, seed=1)
        plan = plan_usv_interception(lr, total_inlet_mass_t=0.0)
        assert plan.routes == []
        assert plan.total_intercepted_t == 0.0
        assert plan.total_cost == 0.0

    def test_sandbox_produces_usv_frames_timeline_and_handover(self):
        res = run_watershed_sandbox(budget_limit=6500.0, seed=17, out_dir=None)
        assert res.usv_plan is not None
        assert len(res.usv_plan.routes) >= 1
        assert res.usv_plan.total_intercepted_t > 0.0
        assert res.usv_plan.estuary_residual_t < res.usv_plan.inlet_mass_t

        b = res.console_bundle
        assert b is not None
        assert b["storm_source"] == "synthetic"
        assert b["timeline"]["t_min_h"] == -24.0
        assert len(b["timeline"]["phases"]) == 5
        assert len(b["timeline"]["drone_tracks"]) == 2
        assert len(b["storm"]["reach_post_flux_t"]) == len(b["watershed"]["reaches"])
        assert len(b["lake"]["animation"]["frames"]) >= 6
        assert (
            b["lake"]["estuary_handover"]["schema"]
            == "flotsam.release-source-handover/v1"
        )


class TestCustomImportAndOpenMeteo:
    def test_custom_watershed_sites_and_live_openmeteo_fallback(self, monkeypatch):
        def _fail(*args, **kwargs):
            raise OSError("network disabled")

        monkeypatch.setattr(urllib.request, "urlopen", _fail)
        asc_text, gj = build_southern_township_geojson_fixture()
        wg = build_watershed_from_geojson(
            watershed_id="unit_custom_basin",
            name="Unit Custom Basin",
            dem_asc=asc_text,
            geojson=gj,
            stream_threshold_cells=22,
        )
        sites = build_custom_sites_from_prior(wg, n_sites=6, seed=11)
        assert len(sites) == 6
        for s in sites:
            assert wg.reach_mask[s.row, s.col] < 0

        res = run_watershed_sandbox(
            budget_limit=6500.0,
            seed=11,
            out_dir=None,
            use_live_openmeteo=True,
            custom_watershed=wg,
            custom_sites=sites,
        )
        assert res.watershed_id == "unit_custom_basin"
        assert res.storm_source == "offline_fallback"
        assert res.l1_mass_balance_err_t < 1e-10
        assert res.l2_mass_balance_err_t < 1e-10
        assert res.usv_plan is not None


class TestWatershedConsoleSprint5:
    def test_custom_import_run_timeline_and_pdf_with_usv(self, tmp_path, monkeypatch):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        import web_console.app as wc
        import web_console.watershed_routes as wr

        monkeypatch.setattr(wr, "WATERSHED_OUTPUT", tmp_path)
        client = TestClient(wc.app)

        # 1. 页面含 Sprint 5 4D 播放器与 DEM 导入控件
        r_html = client.get("/watershed")
        assert r_html.status_code == 200
        for eid in (
            "ws-anim-bar",
            "ws-anim-play",
            "ws-anim-slider",
            "ws-open-import",
            "ws-import-modal",
            "in-openmeteo",
        ):
            assert eid in r_html.text

        # 2. 获取示例导入负载并提交自定义导入
        r_fx = client.get("/api/watershed/demo-import-fixture")
        assert r_fx.status_code == 200
        fx = r_fx.json()
        fx["watershed_id"] = "my_custom_river"

        r_imp = client.post("/api/watershed/import-custom", json=fx)
        assert r_imp.status_code == 200
        imp = r_imp.json()
        assert imp["ok"] is True
        assert imp["watershed_source"] == "custom:my_custom_river"
        assert imp["n_reaches"] >= 5

        r_list = client.get("/api/watershed/custom-graphs")
        assert r_list.status_code == 200
        assert any(
            g["watershed_source"] == "custom:my_custom_river"
            for g in r_list.json()["custom_graphs"]
        )

        # 3. 拒绝非法 DEM 负载 (HTTP 422)
        r_bad = client.post(
            "/api/watershed/import-custom",
            json={
                "watershed_id": "bad_dem",
                "name": "Bad",
                "dem_asc": "ncols 2\nnrows 2\ncellsize 0\n0 0\n0 0",
                "geojson": {"type": "FeatureCollection", "features": []},
            },
        )
        assert r_bad.status_code == 422

        # 4. 在刚导入的自定义流域上直接启动沙盘推演 + 检查 4D 帧 + 渲染含 USV 航线的 PDF
        r_run = client.post(
            "/api/watershed/run",
            json={
                "budget_limit": 6500.0,
                "watershed_source": "custom:my_custom_river",
                "seed": 17,
            },
        )
        assert r_run.status_code == 200
        run_key = r_run.json()["run_key"]

        bundle = client.get(f"/api/watershed/run/{run_key}").json()
        assert bundle["watershed"]["watershed_id"] == "my_custom_river"
        assert len(bundle["timeline"]["phases"]) == 5
        assert len(bundle["lake"]["usv_plan"]["routes"]) >= 1
        assert len(bundle["lake"]["animation"]["frames"]) >= 6

        r_pdf = client.get(f"/api/watershed/run/{run_key}/report.pdf")
        assert r_pdf.status_code == 200
        assert r_pdf.content.startswith(b"%PDF-")
