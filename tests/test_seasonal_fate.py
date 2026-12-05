"""季节/年际/趋势归趋产品线 (G..Z 波次).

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

from tests.pipeline_helpers import START, START_S  # noqa: E402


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
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios
        from flotsam_pipeline.seasonal_fate_maps import seasonal_beaching_map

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_basin_transport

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_basin_transport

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_basin_transport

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_basin_transport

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
        from flotsam_pipeline.seasonal_fate_maps import seasonal_fate_maps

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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios
        from flotsam_pipeline.seasonal_fate_maps import seasonal_fate_maps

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_dynamic_transport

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
        from flotsam_pipeline.seasonal_fate_transport import seasonal_dynamic_transport

        fm, sc = self._setup()
        out = seasonal_dynamic_transport(sc, fm)
        for season, fr in out["season_matrix"].items():
            assert sum(fr.values()) == pytest.approx(1.0), f"{season} 行和"

    def test_counts_match_particles(self):
        """计数守恒: 每季各 dest 计数之和 == 该季情景粒子总数."""
        from flotsam_pipeline.seasonal_fate_transport import seasonal_dynamic_transport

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
        from flotsam_pipeline.seasonal_fate_maps import seasonal_fate_maps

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
        from flotsam_pipeline.seasonal_fate_transport import (
            seasonal_subbasin_comparison,
        )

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
        from flotsam_pipeline.seasonal_fate_maps import seasonal_fate_maps
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import (
            seasonal_subbasin_comparison,
        )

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
        from flotsam_pipeline.seasonal_fate_transport import (
            seasonal_subbasin_comparison,
        )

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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate_maps import (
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
        from flotsam_pipeline.seasonal_fate_maps import (
            multiyear_beaching_climatology_map,
        )

        my = self._my(n_years=1)
        with pytest.raises(ValueError):
            multiyear_beaching_climatology_map(my, self.BBOX, grid_res_deg=0.0)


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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import (
            multiyear_basin_transport_climatology,
        )

        my = self._my(n_years=3, eps=0.0)
        clim = multiyear_basin_transport_climatology(my, self.BASINS)
        for o in clim["dominant_dest_stability"]:
            assert clim["dominant_dest_stability"][o]["consistency"] == pytest.approx(
                1.0, abs=1e-9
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
        from flotsam_pipeline.seasonal_fate_maps import trend_beaching_slope_map

        tr = self._tr()
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        expected = self._expected_annual_counts(tr)
        assert m["conserved"] is True
        for y in tr["scenarios"]:
            assert float(m["annual_maps"][y].sum()) == expected[y]

    def test_zero_trend_flat(self):
        """退化: trend=0 → slope_map 全零 (无趋势无漂移)."""
        from flotsam_pipeline.seasonal_fate_maps import trend_beaching_slope_map

        tr = self._tr(trend=0.0)
        m = trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.5)
        np.testing.assert_allclose(m["slope_map"], 0.0, atol=1e-12)
        assert m["n_worsening"] == 0
        assert m["n_improving"] == 0

    def test_slope_matches_numpy(self):
        """逐格斜率与 numpy polyfit 逐位一致."""
        from flotsam_pipeline.seasonal_fate_maps import trend_beaching_slope_map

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
        from flotsam_pipeline.seasonal_fate_maps import trend_beaching_slope_map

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
        from flotsam_pipeline.seasonal_fate_maps import trend_beaching_slope_map

        tr = self._tr(n_years=2)
        with pytest.raises(ValueError):
            trend_beaching_slope_map(tr, self.BBOX, grid_res_deg=0.0)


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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import trend_basin_transport_slope

        tr = self._tr(trend=0.0)
        out = trend_basin_transport_slope(tr, self.BASINS)
        for key, s in out["slope"].items():
            assert s == pytest.approx(0.0, abs=1e-12), key
        assert out["worst_pair"] is None
        assert out["strengthening_pairs"] == []
        assert out["weakening_pairs"] == []

    def test_slope_matches_numpy(self):
        """逐对斜率与 numpy polyfit 逐位一致 (全零对记 0)."""
        from flotsam_pipeline.seasonal_fate_transport import trend_basin_transport_slope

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
        from flotsam_pipeline.seasonal_fate_transport import trend_basin_transport_slope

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
        from flotsam_pipeline.seasonal_fate_transport import trend_basin_transport_slope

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
        from flotsam_pipeline.seasonal_fate_transport import trend_basin_transport_slope

        with pytest.raises(ValueError, match="scenarios"):
            trend_basin_transport_slope({"scenarios": {}}, self.BASINS)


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
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

        bt = self._bt({("src", "a"): 1.0})
        out = transport_path_entropy(bt)
        assert out["entropy_by_origin"]["src"] == pytest.approx(0.0, abs=1e-12)
        assert out["normalized_by_origin"]["src"] == pytest.approx(0.0)
        assert out["n_active_dests_by_origin"]["src"] == 1

    def test_analytic_uniform_k_dests(self):
        """解析: 均匀 k 去向 → H = log2(k) 逐位一致, 归一化 = 1."""
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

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
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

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
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

        bt = self._bt({("src", "a"): 0.7, ("src", "b"): 0.2, ("src", "c"): 0.1})
        h2 = transport_path_entropy(bt, base=2)["entropy_by_origin"]["src"]
        he = transport_path_entropy(bt, base=np.e)["entropy_by_origin"]["src"]
        assert he == pytest.approx(h2 * np.log(2), abs=1e-12)

    def test_zero_fraction_ignored(self):
        """零份额 dest 不计入活跃数, 不贡献熵 (0·log0 = 0)."""
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

        bt = self._bt({("src", "a"): 0.5, ("src", "b"): 0.5, ("src", "c"): 0.0})
        out = transport_path_entropy(bt)
        assert out["entropy_by_origin"]["src"] == pytest.approx(1.0, abs=1e-12)
        assert out["n_active_dests_by_origin"]["src"] == 2

    def test_empty_matrix_raises(self):
        """空 annual_matrix → ValueError."""
        from flotsam_pipeline.seasonal_fate_transport import transport_path_entropy

        with pytest.raises(ValueError, match="annual_matrix"):
            transport_path_entropy({"annual_matrix": {}, "origins": [], "dests": []})

    def test_end_to_end_with_basin_transport(self):
        """端到端: 接真实 seasonal_basin_transport 输出, 结构齐全."""
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios
        from flotsam_pipeline.seasonal_fate_transport import (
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


class TestBasinTransportRowSumInvariant:
    """G2 回归: annual_matrix 每行份额和 == 1 (多 origin 行和不等时).

    历史 bug (Y2 暴露): _aggregate 的 fractions 字典推导误用上一个循环
    泄漏的裸变量 o 作行和分母, 多 origin 且行和不等时份额行和 ≠ 1.
    本测试用双 origin (74/76 粒) 情景锁定修复.
    """

    def test_row_sums_unity_multi_origin(self):
        from flotsam_pipeline.seasonal_fate import monthly_release_fate_scenarios
        from flotsam_pipeline.seasonal_fate_transport import seasonal_basin_transport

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
        from flotsam_pipeline.seasonal_fate_transport import (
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
        from flotsam_pipeline.seasonal_fate_transport import interannual_entropy_trend

        tr = self._tr(trend=0.0)
        out = interannual_entropy_trend(tr, self.BASINS)
        for o, s in out["entropy_slope"].items():
            assert s == pytest.approx(0.0, abs=1e-12), o
        assert out["most_dispersing_origin"] is None

    def test_slope_matches_numpy(self):
        """逐 origin 熵斜率与 numpy polyfit 逐位一致."""
        from flotsam_pipeline.seasonal_fate_transport import interannual_entropy_trend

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
        from flotsam_pipeline.seasonal_fate_transport import interannual_entropy_trend

        tr = self._tr()
        out = interannual_entropy_trend(tr, self.BASINS)
        assert out["entropy_slope"]["north_sea"] == pytest.approx(0.231348, abs=1e-4)
        assert out["entropy_slope"]["north_sea"] > 0
        assert out["most_dispersing_origin"] == "north_sea"

    def test_empty_scenarios_raises(self):
        """空 scenarios → ValueError."""
        from flotsam_pipeline.seasonal_fate_transport import interannual_entropy_trend

        with pytest.raises(ValueError, match="scenarios"):
            interannual_entropy_trend({"scenarios": {}}, self.BASINS)
