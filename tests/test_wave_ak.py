"""Wave AK 测试 — CMEMS 波浪 Stokes 接入 (AK1) + 双源流场交叉对照 (AJ2 延伸).

AK1: Stokes 三级降级链 Open-Meteo Marine → CMEMS 波浪 (VSDX/VSDY,
需免费登录) → 风查表 (AH2)。CMEMS 是正式业务路径的顺路来源
(ecosystem_evaluation §2), 补齐后波浪数据不再单点依赖。
网格复用 stokes_drift.StokesDriftGrid (双线性+时间插值已验证)。

AK2: source_crossval — HYCOM vs GLORYS12 同域同窗对照:
场级 (bias/RMSE/相关) + 轨迹级 (同源释放终点分离)。
双源交叉验证是业务化预报的基本要求 (AI 波结论)。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

T0 = float(pd.Timestamp("2024-06-01").timestamp())


def _uniform_field(u=0.10, v=0.0):
    from flotsam_pipeline.numpy_advector import CurrentField2D

    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=25, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "U": (
                ("lat", "lon", "time"),
                np.full_like(np.repeat(LON[:, :, None], 25, axis=2), u),
            ),
            "V": (
                ("lat", "lon", "time"),
                np.full_like(np.repeat(LON[:, :, None], 25, axis=2), v),
            ),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# AK1 — CMEMS 波浪 Stokes
# ============================================================


class TestCmemsWaveStokesGrid:
    @staticmethod
    def _cmems_like_ds():
        """VSDX/VSDY 合成数据: [0,360) 经度约定 + datetime64 时间."""
        lon = np.arange(198.0, 206.0, 1.0)  # [0,360) 约定 (= -162..-154)
        lat = np.array([28.0, 29.0, 30.0])  # 升序
        times = pd.date_range("2024-06-01", periods=5, freq="3h").values
        VSDX = np.full((5, len(lat), len(lon)), 0.10)
        VSDY = np.full((5, len(lat), len(lon)), -0.05)
        return xr.Dataset(
            {
                "VSDX": (("time", "lat", "lon"), VSDX),
                "VSDY": (("time", "lat", "lon"), VSDY),
            },
            coords={"time": times, "lat": lat, "lon": lon},
        )

    def test_grid_from_cmems_normalizes_and_samples(self):
        """[0,360)→[-180,180) 升序; 采样值保真 (u=0.10, v=−0.05)."""
        from flotsam_pipeline.stokes_cmems import grid_from_cmems_ds

        g = grid_from_cmems_ds(self._cmems_like_ds())
        assert np.all(np.diff(g.lon) > 0)  # 升序
        assert g.lon.min() >= -180.0 and g.lon.max() < 180.0
        assert ((g.lon > -163.0) & (g.lon < -155.0)).sum() > 0
        u, v = g.sample(np.array([29.0]), np.array([-158.0]), float(g.time[0]))
        assert u[0] == pytest.approx(0.10, abs=1e-9)
        assert v[0] == pytest.approx(-0.05, abs=1e-9)

    def test_grid_time_is_unix_seconds(self):
        from flotsam_pipeline.stokes_cmems import grid_from_cmems_ds

        g = grid_from_cmems_ds(self._cmems_like_ds())
        assert g.time.dtype == np.float64
        assert g.time[0] == pytest.approx(
            pd.Timestamp("2024-06-01").timestamp(), abs=1.0
        )

    def test_make_fn_matches_grid_semantics(self):
        """make_stokes_uv_fn_cmems 输出与底层网格采样一致 (闭包正确性)."""
        import flotsam_pipeline.stokes_cmems as sc

        sentinels = {}

        def fake_fetch(lat, lon, s, e, **kw):
            from flotsam_pipeline.stokes_drift import StokesDriftGrid

            g = sc.grid_from_cmems_ds(self._cmems_like_ds())
            sentinels["grid"] = g
            return g

        monkey = pytest.MonkeyPatch()
        monkey.setattr(sc, "fetch_wave_stokes_cmems", fake_fetch)
        fn = sc.make_stokes_uv_fn_cmems(29.0, -158.0, T0, T0 + 86400)
        su, sv = fn(
            np.array([29.0]), np.array([-158.0]), float(sentinels["grid"].time[0])
        )
        assert su[0] == pytest.approx(0.10, abs=1e-9)
        assert sv[0] == pytest.approx(-0.05, abs=1e-9)
        monkey.undo()

    def test_fetch_wraps_errors_as_runtimeerror_with_guidance(self):
        """工具箱缺失/未登录/服务异常 → RuntimeError 带注册指引 (诚实降级)."""
        import flotsam_pipeline.stokes_cmems as sc

        calls = {}

        def fake_open(**kw):
            calls["opened"] = True
            raise RuntimeError("Please login")

        orig_open = getattr(sc, "_open_cmems", None)
        monkey = pytest.MonkeyPatch()
        monkey.setattr(sc, "_open_cmems", fake_open)
        with pytest.raises(RuntimeError, match="copernicusmarine"):
            sc.fetch_wave_stokes_cmems(29.0, -158.0, T0, T0 + 86400)
        monkey.undo()
        assert calls["opened"]


class TestResolveStokesChain:
    """三级链: marine → cmems-waves → wind-table → off."""

    @staticmethod
    def _wind_fn(lat, lon, t):
        return (
            np.full_like(np.atleast_1d(lat).astype(float), 5.0),
            np.full_like(np.atleast_1d(lon).astype(float), 0.0),
        )

    def _patch_marine_fail(self, monkeypatch):
        import flotsam_pipeline.stokes_drift as sd

        monkeypatch.setattr(
            sd,
            "make_stokes_uv_fn",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("marine down")),
        )

    def test_second_tier_cmems(self, monkeypatch):
        from flotsam_pipeline.run_pipeline import resolve_stokes
        import flotsam_pipeline.stokes_cmems as sc

        self._patch_marine_fail(monkeypatch)
        sentinel = lambda lat, lon, t: (np.zeros(1), np.zeros(1))  # noqa: E731
        monkeypatch.setattr(sc, "make_stokes_uv_fn_cmems", lambda *a, **k: sentinel)
        fn, src = resolve_stokes(
            enabled=True,
            fallback_enabled=True,
            region_lat=29.0,
            region_lon=-158.0,
            start_unix=T0,
            stokes_end=T0 + 86400,
            wind_uv_fn=self._wind_fn,
        )
        assert src == "cmems-waves"
        assert fn is sentinel

    def test_third_tier_wind_table_when_cmems_also_fails(self, monkeypatch):
        from flotsam_pipeline.run_pipeline import resolve_stokes
        import flotsam_pipeline.stokes_cmems as sc

        self._patch_marine_fail(monkeypatch)
        monkeypatch.setattr(
            sc,
            "make_stokes_uv_fn_cmems",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no login")),
        )
        fn, src = resolve_stokes(
            enabled=True,
            fallback_enabled=True,
            region_lat=31.0,
            region_lon=122.5,
            start_unix=T0,
            stokes_end=T0 + 86400,
            wind_uv_fn=self._wind_fn,
        )
        assert src == "wind-table"
        su, sv = fn(np.array([31.0]), np.array([122.5]), 0.0)
        mag = np.hypot(su, sv)
        # |风|=5 m/s → K·5 ≈ 0.0686 (AH2 探针值)
        assert mag[0] == pytest.approx(0.06862, abs=0.001)


# ============================================================
# AK2 — 双源流场交叉对照
# ============================================================


class TestSourceCrossvalOffline:
    def test_identical_fields_zero_separation(self):
        from flotsam_pipeline.source_crossval import compare_trajectories

        fa, fb = _uniform_field(), _uniform_field()
        res = compare_trajectories(
            fa,
            fb,
            release=(122.0, 31.0),
            t0=T0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=20,
            seed=42,
        )
        assert res["separation_km_median"] == pytest.approx(0.0, abs=1e-9)
        assert res["n_compared"] == 20

    def test_shifted_field_positive_separation_and_stats(self):
        from flotsam_pipeline.source_crossval import (
            compare_fields_stats,
            compare_trajectories,
        )

        fa, fb = _uniform_field(u=0.10), _uniform_field(u=0.14)
        fs = compare_fields_stats(fa, fb, n_samples=50, seed=1)
        # 3 个时间片各采 50 点 → 合计 150 (口径: 时间片 × 每片样本)
        assert fs["n_samples"] == 150
        assert fs["u_bias_ms"] == pytest.approx(0.04, abs=1e-6)
        assert fs["u_rmse_ms"] == pytest.approx(0.04, abs=1e-6)
        tr = compare_trajectories(
            fa,
            fb,
            release=(122.0, 31.0),
            t0=T0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=20,
            seed=42,
        )
        assert tr["separation_km_median"] > 0.5  # Δu=0.04 × 12h ≈ 1.7 km

    def test_report_renders_honest_boundary(self):
        from flotsam_pipeline.source_crossval import (
            compare_fields_stats,
            compare_trajectories,
            render_source_crossval_report,
        )

        fa, fb = _uniform_field(u=0.10), _uniform_field(u=0.14)
        res = {
            "hycom_error": None,
            "glorys_error": None,
            "fields": compare_fields_stats(fa, fb, n_samples=30, seed=1),
            "trajectories": compare_trajectories(
                fa,
                fb,
                release=(122.0, 31.0),
                t0=T0,
                duration_h=6.0,
                dt_s=900.0,
                n_particles=10,
                seed=42,
            ),
            "meta": {"duration_h": 6.0},
        }
        report = render_source_crossval_report(res)
        assert "HYCOM" in report and "GLORYS" in report
        assert "独立对照源" in report or "cross-validation" in report.lower()
        assert "honest" in report.lower() or "诚实" in report

    def test_cli_writes_report(self, tmp_path, monkeypatch):
        from flotsam_pipeline import source_crossval as sx

        monkeypatch.setattr(
            sx,
            "load_pair",
            lambda bbox, start_unix, duration_h: (
                _uniform_field(),
                _uniform_field(u=0.11),
                None,
                None,
            ),
        )
        out = tmp_path / "sx.md"
        rc = sx.main(
            [
                "--bbox",
                "121,123,30,32",
                "--start",
                str(T0),
                "--duration-h",
                "6",
                "--particles",
                "6",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        assert "GLORYS" in out.read_text(encoding="utf-8")

    def test_live_pair_load_skips_offline(self):
        """真实双源拉取 — 网络不可达/未登录自动 skip (N1 模式)."""
        from flotsam_pipeline.source_crossval import load_pair

        try:
            fa, fb, err_a, err_b = load_pair(
                (122.0, 123.0, 30.5, 31.5),
                T0,
                24.0,
            )
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"load_pair 异常: {e}")
        if fa is None or fb is None:
            pytest.skip(f"HYCOM/GLORYS 不可用: {err_a or ''} {err_b or ''}")
