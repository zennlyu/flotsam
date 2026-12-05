"""外强迫与 NetCDF 往返 (风/流/波浪/河流).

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
)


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
