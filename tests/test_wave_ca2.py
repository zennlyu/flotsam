"""Wave CA2 测试 — 溯源锥轨迹 + AIS 船迹相交 (污染调查执法级用例).

CA2 交付两块:
1. `backtrack.backtrack_2d_trajectory` — 反向平流的**时序轨迹**版 (与
   backtrack_2d 同物理同边界, 额外逐步存位置): 已确认污染 → 反向逆推得到
   "过去 duration_h 内这片污染可能经过的路径族" = 溯源锥 (cone of
   uncertainty 的平流骨架, 无扩散 — 诚实边界同 backtrack).
2. `ais_intersect.intersect_ais_with_cone` — AIS 船迹 (mmsi, t, lon, lat
   时序) × 溯源锥相交 → 逐船"接触奉献度" (proximity × 航速因子) 排序的
   候选船清单 + 新契约 flotsam.ais-intersection/v1.

用途 (用户方向"环保界 Palantir"): 已定位污染羽流反推的路径上, **哪艘船
在什么时间从附近经过** — 排查违法倾废/排污嫌疑船只的候选清单. 与 BQ 的
河流源归因互补: 那里归因"哪个排放口", 这里给"哪个移动平台经过".

验证方案 (预注册):
- 均匀流场解析解: 反向轨迹位置 = 起点 − u·Δt (逐时刻精确).
- 轨迹终点与 backtrack_2d 逐位一致 (同物理不同存法, 零回归风险).
- 时变场: 与 backtrack_2d 在中间时刻的位置一致性由逐位一致终点间接钉住;
  风漂路径: windage>0 时轨迹含风漂位移 (与无风轨迹不同).
- AIS 相交三对照:
  (a) 锥心航线上的船 → 排第一, 奉献度最高;
  (b) 远离锥的船 → 不进清单 (或 verdict=no_contact 全案);
  (c) 上游静船 (漂物从他处经过它) vs 锥内动船 → 动船排前
      (奉献度含航速因子: 静止船不算"过路行为").
- 时间窗: AIS 记录在轨迹时间窗之外 → 不计接触 (窗口内才有交集).
- 契约: intersect → dict 落盘可读回; 空清单 verdict="no_contact" 如实.

诚实边界: 溯源锥无扩散项 (窄锥), AIS 时序稀疏处时间线性插值不跨大缺口;
相交 = "接触可能性排序", **不是执法证据** — 输出供人工排查, 不自动定责.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent


def _uniform_field(u=0.3, v=0.1, n_days=3):
    """合成均匀流场 (u 东 + v 北), 稳态 — 反向轨迹有解析解."""
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), u)
    V = np.full_like(U, v)
    times = pd.date_range("2000-01-01", periods=n_days, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], n_days, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], n_days, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


class TestBacktrackTrajectory:
    def test_uniform_field_analytic(self):
        """均匀场: 反向轨迹位置 = 起点 − u·Δt, 逐时刻精确."""
        from flotsam_pipeline.backtrack import backtrack_2d_trajectory

        field = _uniform_field(u=0.3, v=0.1)
        t_end = float(field.time[0]) + 24 * 3600
        lon0, lat0 = np.array([122.0]), np.array([31.0])
        traj = backtrack_2d_trajectory(
            field, lon0, lat0, t_end, duration_h=12.0, dt_s=3600.0
        )
        # 形状: (n_points, n_steps+1)
        assert traj.lons.shape == (1, 13)
        assert traj.lats.shape == (1, 13)
        # 时刻: t_end 起每步 −dt
        assert traj.times[0] == pytest.approx(t_end)
        assert traj.times[-1] == pytest.approx(t_end - 12 * 3600)
        # 解析解: 均匀场无风, 纯洋流反向位移. 期望值逐步累计 (内核逐步用
        # 当前 lat 做 m→deg 换算, lat 随 v·dt 漂移 — one-shot 期望差 ~2.5e-5 度,
        # 逐步期望才是真解析对照)
        u, v = 0.3, 0.1
        from flotsam_pipeline.numpy_advector import (
            meters_to_degrees_lon,
            meters_to_degrees_lat,
        )

        exp_lon, exp_lat = 122.0, 31.0
        for k in range(13):
            assert float(traj.lons[0, k]) == pytest.approx(exp_lon, abs=1e-9)
            assert float(traj.lats[0, k]) == pytest.approx(exp_lat, abs=1e-9)
            exp_lon -= float(meters_to_degrees_lon(u * 3600.0, exp_lat))
            exp_lat -= float(meters_to_degrees_lat(v * 3600.0, exp_lat))

    def test_endpoint_bitwise_same_as_backtrack_2d(self):
        """轨迹版终点必须与 backtrack_2d 逐位一致 (同物理, 零回归)."""
        from flotsam_pipeline.backtrack import backtrack_2d, backtrack_2d_trajectory

        field = _uniform_field(u=0.2, v=-0.15)
        t_end = float(field.time[0]) + 30 * 3600
        lons = np.array([121.5, 122.5, 123.2])
        lats = np.array([30.5, 31.5, 32.0])
        blon, blat = backtrack_2d(
            field, lons, lats, t_end, duration_h=20.0, dt_s=1800.0
        )
        traj = backtrack_2d_trajectory(
            field, lons, lats, t_end, duration_h=20.0, dt_s=1800.0
        )
        np.testing.assert_array_equal(traj.lons[:, -1], blon)
        np.testing.assert_array_equal(traj.lats[:, -1], blat)

    def test_windage_changes_trajectory(self):
        """风漂参与反向轨迹: windage>0 的轨迹 ≠ 零风轨迹 (路径受风影响)."""
        from flotsam_pipeline.backtrack import backtrack_2d_trajectory

        field = _uniform_field(u=0.0, v=0.0)
        t_end = float(field.time[0]) + 24 * 3600

        def wind_fn(lat, lon, t):
            return np.full_like(np.asarray(lon, dtype=float), 5.0), np.zeros_like(
                np.asarray(lon, dtype=float)
            )

        t0 = backtrack_2d_trajectory(
            field, np.array([122.0]), np.array([31.0]), t_end, 10.0, dt_s=3600.0
        )
        t1 = backtrack_2d_trajectory(
            field,
            np.array([122.0]),
            np.array([31.0]),
            t_end,
            10.0,
            dt_s=3600.0,
            windage=0.02,
            wind_uv_fn=wind_fn,
        )
        # 零流场 + 东风: 反向轨迹应向西移动 (风漂取负位移)
        assert abs(float(t1.lons[0, -1]) - 122.0) > 1e-4
        assert float(t1.lons[0, -1]) < 122.0
        assert float(t0.lons[0, -1]) == pytest.approx(122.0)  # 零流零风不动


def _cone(lon0=122.0, lat0=31.0, u=0.3, v=0.1, duration_h=12.0, dt_s=3600.0):
    """均匀场溯源锥: 从 (lon0, lat0) 反推 12h (标准夹具)."""
    from flotsam_pipeline.backtrack import backtrack_2d_trajectory

    field = _uniform_field(u=u, v=v)
    t_end = float(field.time[0]) + 24 * 3600
    return backtrack_2d_trajectory(
        field,
        np.array([lon0]),
        np.array([lat0]),
        t_end,
        duration_h=duration_h,
        dt_s=dt_s,
    )


class TestAisIntersect:
    def _ais_record(self, mmsi, times, lons, lats):
        return {
            "mmsi": mmsi,
            "track": [
                {"t": float(t), "lon": float(lo), "lat": float(la)}
                for t, lo, la in zip(times, lons, lats)
            ],
        }

    def test_ship_on_cone_path_ranks_first(self):
        """对照 (a): 沿锥心航线 (往下游漂的方向) 的船 → 第一名, 奉献度最高."""
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone()  # 反向锥: 从 (122,31) 往上游延伸
        t_end = traj.times[0]
        # 锥的"过去路径" = 反向轨迹 → 船沿该线在窗口内航行
        ship_lons = [traj.lons[0, k] + 0.01 for k in (0, 4, 8, 12)]
        ship_lats = [traj.lats[0, k] + 0.01 for k in (0, 4, 8, 12)]
        ship_ts = [float(traj.times[k]) for k in (0, 4, 8, 12)]
        near = self._ais_record(111111111, ship_ts, ship_lons, ship_lats)
        far = self._ais_record(
            999999999,
            ship_ts,
            [124.0] * 4,
            [33.0] * 4,  # 远离锥 (≥1 度)
        )
        result = intersect_ais_with_cone([near, far], traj)
        assert result.verdict == "contact"
        assert len(result.ships) == 1  # 远船不进清单
        assert result.ships[0].mmsi == 111111111
        assert result.ships[0].n_contacts >= 1
        assert result.ships[0].proximity_score > 0

    def test_no_contact_honest_verdict(self):
        """对照 (b): 无船在锥内 → verdict=no_contact, 空清单 (不虚构)."""
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone()
        t_end = traj.times[0]
        far = self._ais_record(
            888888888, [t_end, t_end - 3600], [124.5, 124.6], [33.0, 33.1]
        )
        result = intersect_ais_with_cone([far], traj)
        assert result.verdict == "no_contact"
        assert result.ships == []

    def test_moving_ship_outranks_stationary_upstream(self):
        """对照 (c): 锥内动船 > 锥附近静船 (奉献度含航速因子 —
        静止平台没有'过路'行为, 即便漂物从他旁边经过)."""
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone()
        # 静船: 停在锥内一点 (全程同位置)
        still = self._ais_record(
            222222222,
            [float(traj.times[k]) for k in (0, 6, 12)],
            [float(traj.lons[0, 6])] * 3,
            [float(traj.lats[0, 6])] * 3,
        )
        # 动船: 沿锥路径航行 (约 0.2 m/s 以上的对地速度)
        mover = self._ais_record(
            333333333,
            [float(traj.times[k]) for k in (0, 4, 8, 12)],
            [float(traj.lons[0, k]) + 0.002 * k for k in (0, 4, 8, 12)],
            [float(traj.lats[0, k]) + 0.002 * k for k in (0, 4, 8, 12)],
        )
        result = intersect_ais_with_cone([still, mover], traj)
        assert result.verdict == "contact"
        assert len(result.ships) == 2
        assert result.ships[0].mmsi == 333333333

    def test_time_window_excludes_outside_records(self):
        """时间窗: 窗口外的 AIS 记录不算接触 (船 3 天后经过不算)."""
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone(duration_h=12.0)
        t_end = traj.times[0]
        late = self._ais_record(
            444444444,
            [t_end + 5 * 86400, t_end + 5 * 86400 + 3600],
            [122.0, 122.01],
            [31.0, 31.01],
        )
        result = intersect_ais_with_cone([late], traj)
        assert result.verdict == "no_contact"
        assert result.ships == []

    def test_gap_not_interpolated_across(self):
        """AIS 大缺口不跨点插值: 两记录间隔 > max_gap_h → 中间不算接触面
        (只在记录时刻附近评估, 不虚构船的连续存在)."""
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone()
        t_mid = float(traj.times[6])
        gap_ship = self._ais_record(
            555555555,
            [t_mid - 6 * 3600, t_mid + 6 * 3600],  # 12h 缺口, 端点在锥外远处
            [123.5, 123.6],
            [32.5, 32.6],
        )
        result = intersect_ais_with_cone([gap_ship], traj)
        # 两端点都远离锥 → 无接触; 即使中点插值会穿过锥, 也不算
        assert result.verdict == "no_contact"

    def test_contract_serialization(self):
        """契约 flotsam.ais-intersection/v1: 落盘可读回, 字段齐全."""
        from flotsam_pipeline.ais_intersect import (
            intersection_to_dict,
            intersect_ais_with_cone,
        )

        traj = _cone()
        ship = self._ais_record(
            666666666,
            [float(traj.times[k]) for k in (0, 4, 8)],
            [float(traj.lons[0, k]) + 0.005 for k in (0, 4, 8)],
            [float(traj.lats[0, k]) + 0.005 for k in (0, 4, 8)],
        )
        result = intersect_ais_with_cone([ship], traj)
        d = intersection_to_dict(result)
        assert d["schema"] == "flotsam.ais-intersection/v1"
        assert d["verdict"] == "contact"
        assert d["ships"][0]["mmsi"] == 666666666
        # 落盘往返
        path = Path("/tmp") / "ca2_ais_test.json"
        path.write_text(json.dumps(d, ensure_ascii=False))
        reread = json.loads(path.read_text())
        assert reread["schema"] == "flotsam.ais-intersection/v1"
        assert reread["n_ships"] == 1

    def test_empty_ais_no_contact(self):
        from flotsam_pipeline.ais_intersect import intersect_ais_with_cone

        traj = _cone()
        result = intersect_ais_with_cone([], traj)
        assert result.verdict == "no_contact"
        assert result.ships == []


class TestAisCliRoundtrip:
    """CLI 链路: 锥 JSON + AIS JSON → intersection JSON (形状自恢复)."""

    def test_cli_main_roundtrip(self, tmp_path):
        traj = _cone()
        cone = {
            "points": 1,
            "times": traj.times.tolist(),
            "lons": traj.lons.tolist(),
            "lats": traj.lats.tolist(),
        }
        cone_path = tmp_path / "cone.json"
        cone_path.write_text(json.dumps(cone))
        ship = {
            "mmsi": 777777777,
            "track": [
                {
                    "t": float(traj.times[k]),
                    "lon": float(traj.lons[0, k]) + 0.003,
                    "lat": float(traj.lats[0, k]) + 0.003,
                }
                for k in range(0, 13, 3)
            ],
        }
        ais_path = tmp_path / "ais.json"
        ais_path.write_text(json.dumps([ship]))

        from flotsam_pipeline.ais_intersect import main

        code = main([str(ais_path), str(cone_path)])
        assert code == 0  # contact → exit 0

    def test_traj_json_shape_recovery(self, tmp_path):
        """_traj_from_json 从展平列表恢复 (n_points, n_steps+1) 形状."""
        from flotsam_pipeline.ais_intersect import _traj_from_json

        traj = _cone()
        cone = {
            "points": 1,
            "times": traj.times.tolist(),
            "lons": traj.lons.tolist(),
            "lats": traj.lats.tolist(),
        }
        p = tmp_path / "cone.json"
        p.write_text(json.dumps(cone))
        back = _traj_from_json(p)
        np.testing.assert_array_equal(back.lons, traj.lons)
        np.testing.assert_array_equal(back.lats, traj.lats)
        np.testing.assert_array_equal(back.times, traj.times)


class TestConeDataclass:
    def test_cone_fields(self):
        from flotsam_pipeline.backtrack import backtrack_2d_trajectory

        traj = backtrack_2d_trajectory(
            _uniform_field(),
            np.array([122.0]),
            np.array([31.0]),
            t_end=float(_uniform_field().time[0]) + 24 * 3600,
            duration_h=6.0,
            dt_s=1800.0,
        )
        assert traj.lons.shape == (1, 13)
        assert traj.lats.shape == (1, 13)
        assert len(traj.times) == 13
        # times 严格递减 (反向)
        assert bool(np.all(np.diff(traj.times) < 0))
