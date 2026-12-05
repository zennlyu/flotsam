"""Wave CA6 测试 — 溯源锥 × AIS 相交接入 console (调查工作台第二出口).

CA6 把 CA2 的 ais_intersect 能力接进 web_console: POST
/api/run/{key}/ais-intersect — 用户在地图点选观测点 (BACKTRACK 面板同款),
服务端从归档 currents.nc 反向平流出**时序锥** (backtrack_2d_trajectory),
与请求携带的 AIS 船迹做时空相交 (intersect_ais_with_cone), 返回
flotsam.ais-intersection/v1 载荷; 前端 describeAisIntersection 纯函数
渲染嫌疑过路船清单 (node 断言, 另见 web_console/test_console_logic.mjs).

AIS 数据源无关 (诚实边界): 船迹由调用方提供 (GFW / MarineCadastre /
商业 API 导出), console 只做相交与展示, 不拉真实 AIS.

钉住 (TestClient, 临时 run 目录 — 仓库既有 console 测试模式):
- 合成场 + 锥心航船 → contact, 船进清单 (mmsi/触点/奉献度 > 0);
- 远离锥的船 → 不进清单;
- 无接触 → no_contact 如实;
- 观测点/时长/AIS 校验: 空点 422, 越界时长 422, 非法 AIS 422;
- 旧版运行无 currents.nc → 404;
- 锥时间窗 = 归档流场最后时刻 − duration (与 backtrack 端点同基准).
"""

import pytest


class TestAisIntersectEndpoint:
    @pytest.fixture()
    def client_run(self, tmp_path, monkeypatch):
        """临时 run (带归档流场) + TestClient — 复用 test_pipeline 造法."""
        import web_console.app as wc
        from fastapi.testclient import TestClient

        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(wc, "PIPELINE_OUTPUT", tmp_path)
        monkeypatch.setattr(wc, "RUNS_DIR", runs_dir)
        run_dir = runs_dir / "ca6-run"
        run_dir.mkdir(parents=True)

        # 归档一个合成流场 (均匀 u/v — 锥有解析方向: 反推往西南)
        import numpy as np
        import pandas as pd
        import xarray as xr
        from flotsam_pipeline.hycom_currents import (
            load_current_field_nc,
            save_current_field_nc,
        )
        from flotsam_pipeline.numpy_advector import CurrentField2D

        lon = np.linspace(120, 125, 51)
        lat = np.linspace(29, 34, 51)
        times = pd.date_range("2000-01-01", periods=3, freq="D").values
        U = np.full((51, 51), 0.3)
        V = np.full((51, 51), 0.1)
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 3, axis=2)),
                "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 3, axis=2)),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        save_current_field_nc(field, run_dir / "currents.nc", region_name="CA6")
        t_last = float(field.time[-1])

        # 用同样口径算一次锥, 生成"锥心航船"测试夹具数据
        from flotsam_pipeline.backtrack import backtrack_2d_trajectory

        obs_lon, obs_lat = 122.0, 31.0
        traj = backtrack_2d_trajectory(
            field,
            np.array([obs_lon]),
            np.array([obs_lat]),
            t_last,
            duration_h=12.0,
            dt_s=3600.0,
        )
        suspect = {
            "mmsi": 412556688,
            "track": [
                {
                    "t": float(traj.times[k]),
                    "lon": float(traj.lons[0, k]) + 0.003,
                    "lat": float(traj.lats[0, k]) + 0.003,
                }
                for k in range(0, 13, 2)
            ],
        }
        clean = {
            "mmsi": 999888777,
            "track": [
                {"t": float(traj.times[k]), "lon": 124.5, "lat": 33.5}
                for k in range(0, 13, 4)
            ],
        }
        return TestClient(wc.app), t_last, obs_lon, obs_lat, suspect, clean

    def test_contact_and_clean_ship_excluded(self, client_run):
        client, t_last, olon, olat, suspect, clean = client_run
        r = client.post(
            "/api/run/ca6-run/ais-intersect",
            json={
                "points": [{"lon": olon, "lat": olat}],
                "duration_h": 12,
                "ais": [suspect, clean],
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["schema"] == "flotsam.ais-intersection/v1"
        assert d["verdict"] == "contact"
        assert d["n_ships"] == 1  # 清洁船不进清单
        ship = d["ships"][0]
        assert ship["mmsi"] == 412556688
        assert ship["n_contacts"] >= 1
        assert ship["proximity_score"] > 0
        # 锥时间窗 = 流场最后时刻 − duration (端到端口径一致)
        assert d["t_window"][1] == pytest.approx(t_last)
        assert d["t_window"][0] == pytest.approx(t_last - 12 * 3600)

    def test_no_contact_honest(self, client_run):
        client, t_last, olon, olat, suspect, clean = client_run
        r = client.post(
            "/api/run/ca6-run/ais-intersect",
            json={
                "points": [{"lon": olon, "lat": olat}],
                "duration_h": 12,
                "ais": [clean],
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["verdict"] == "no_contact"
        assert d["ships"] == []

    def test_invalid_points_422(self, client_run):
        client, _, _, _, _, _ = client_run
        r = client.post(
            "/api/run/ca6-run/ais-intersect",
            json={"points": [], "duration_h": 12, "ais": []},
        )
        assert r.status_code == 422

    def test_invalid_duration_422(self, client_run):
        client, _t, olon, olat, _s, _c = client_run
        r = client.post(
            "/api/run/ca6-run/ais-intersect",
            json={"points": [{"lon": olon, "lat": olat}], "duration_h": 300, "ais": []},
        )
        assert r.status_code == 422

    def test_invalid_ais_422(self, client_run):
        client, _t, olon, olat, _s, _c = client_run
        r = client.post(
            "/api/run/ca6-run/ais-intersect",
            json={
                "points": [{"lon": olon, "lat": olat}],
                "duration_h": 12,
                "ais": [{"mmsi": 1}],
            },  # 缺 track
        )
        assert r.status_code == 422

    def test_unknown_run_404(self, client_run):
        client = client_run[0]
        r = client.post(
            "/api/run/no-such-run/ais-intersect",
            json={"points": [{"lon": 122.0, "lat": 31.0}], "duration_h": 12, "ais": []},
        )
        assert r.status_code == 404
