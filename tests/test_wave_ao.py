"""Wave AO 测试 — OpenDrift 掩码场交叉验证 (opendrift_crossval masked).

AN 的诚实边界标注"含陆掩码真实场对照是后续工作"。AO 闭合该边界:
含陆地 NaN 的海岸场上 numpy (冻结语义) vs OpenDrift (NaN→fill 后爬行)
对照, 与 AI1 的 Parcels masked oracle 对称。

探针实测 (OpenDrift 1.14.10): 原始 NaN 场下 reader 外推, 粒子穿岸
(不物理); NaN→0 填充后粒子爬行到海岸边缘停住 — 故掩码对照必须用
fill_nan 导出。numpy 冻结在 ~122.972, OpenDrift 爬到 ~122.996,
分离 ~2.2 km = O(1 格) (网格 0.05°)。

本测试离线为主 (mock OpenDrift 终点), 真实端到端自动 skip。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D  # noqa: E402

import flotsam_pipeline.opendrift_crossval as odc  # noqa: E402

T0 = float(pd.Timestamp("2024-06-01").timestamp())


def _coast_field():
    """东向 u=0.10, lon>=123.0 陆地 (NaN), 0.05° 网格 (与模块 _coast_field 同构)."""
    lon = np.linspace(121.5, 124.0, 51)
    lat = np.linspace(30.0, 32.0, 41)
    times = pd.date_range("2024-06-01", periods=60, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    U = np.full_like(LON, 0.10)
    V = np.zeros_like(LON)
    U[LON >= 123.0] = np.nan
    V[LON >= 123.0] = np.nan
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 60, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 60, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# 导出层: fill_nan
# ============================================================
class TestExportFillNan:
    def test_fill_nan_replaces_land(self, tmp_path):
        f = _coast_field()
        out = odc.export_field_for_opendrift(f, tmp_path / "f.nc", fill_nan=0.0)
        ds = xr.open_dataset(out)
        assert np.isfinite(ds.u.values).all()  # 陆地 NaN 已填充
        # 海洋格数值不变
        ocean = np.asarray(f.U)[np.isfinite(np.asarray(f.U))]
        exported_ocean = ds.u.values[np.isfinite(np.asarray(f.U))]
        np.testing.assert_allclose(exported_ocean, ocean)

    def test_default_none_preserves_nan(self, tmp_path):
        f = _coast_field()
        out = odc.export_field_for_opendrift(f, tmp_path / "f.nc")
        ds = xr.open_dataset(out)
        assert np.isnan(ds.u.values).any()  # 默认不填充


# ============================================================
# 掩码对照 (mock OpenDrift 终点)
# ============================================================
class TestMaskedCrossval:
    def test_unavailable_returns_flag(self, monkeypatch):
        monkeypatch.setattr(odc, "find_opendrift_python", lambda: None)
        res = odc.run_opendrift_crossval_masked(
            _coast_field(),
            release=(122.92, 31.0),
            t0=T0,
            duration_h=40.0,
            dt_s=3600.0,
            n_particles=5,
        )
        assert res["available"] is False
        assert res["mode"] == "opendrift-unavailable-masked"
        assert "honest_boundary" in res["meta"]

    def test_paired_stats_structure(self, monkeypatch):
        """mock OpenDrift 终点 = 爬行到海岸边缘 → 配对统计完整."""
        from flotsam_pipeline.oracle_crossval import integrate_endpoints

        field = _coast_field()

        def fake_od(
            field_,
            release,
            t0,
            duration_h,
            dt_s,
            n_particles=50,
            seed=42,
            jitter_km=0.1,
            python=None,
            workdir=None,
            fill_nan=None,
        ):
            assert fill_nan == 0.0  # 掩码对照必须填充
            lon, lat = integrate_endpoints(
                field_,
                release,
                t0,
                duration_h,
                dt_s,
                n_particles=n_particles,
                seed=seed,
                jitter_km=jitter_km,
            )
            # mock: OpenDrift 比 numpy 多爬 0.02° (穿到冻结线以东)
            return {"lon": lon + 0.02, "lat": lat, "opendrift_version": "mock"}

        monkeypatch.setattr(odc, "opendrift_endpoints", fake_od)
        res = odc.run_opendrift_crossval_masked(
            field,
            release=(122.92, 31.0),
            t0=T0,
            duration_h=40.0,
            dt_s=3600.0,
            n_particles=10,
        )
        assert res["available"] is True
        assert res["mode"] == "opendrift-crossmodel-masked"
        assert res["n_total"] == 10
        assert res["n_compared"] == 10
        assert res["n_excluded_numpy"] == 0
        assert res["n_excluded_opendrift"] == 0
        assert res["nan_fill"] == 0.0
        # 0.02° 经度 @31°N ≈ 1.9 km
        assert res["separation_km_median"] == pytest.approx(1.9, abs=0.2)
        assert "FREEZES" in res["meta"]["honest_boundary"]
        assert "CRAWLS" in res["meta"]["honest_boundary"]

    def test_nan_endpoints_excluded_honestly(self, monkeypatch):
        """OpenDrift 侧 NaN 终点 → 配对排除, 不崩溃不伪造."""
        from flotsam_pipeline.oracle_crossval import integrate_endpoints

        field = _coast_field()

        def fake_od(
            field_,
            release,
            t0,
            duration_h,
            dt_s,
            n_particles=50,
            seed=42,
            jitter_km=0.1,
            python=None,
            workdir=None,
            fill_nan=None,
        ):
            lon, lat = integrate_endpoints(
                field_,
                release,
                t0,
                duration_h,
                dt_s,
                n_particles=n_particles,
                seed=seed,
                jitter_km=jitter_km,
            )
            lon = lon.copy()
            lon[:3] = np.nan  # 3 个粒子终点无效
            return {"lon": lon, "lat": lat, "opendrift_version": "mock"}

        monkeypatch.setattr(odc, "opendrift_endpoints", fake_od)
        res = odc.run_opendrift_crossval_masked(
            field,
            release=(122.92, 31.0),
            t0=T0,
            duration_h=40.0,
            dt_s=3600.0,
            n_particles=10,
        )
        assert res["available"] is True
        assert res["n_compared"] == 7  # 10 - 3 NaN
        assert res["n_excluded_opendrift"] == 3


# ============================================================
# 自检基准含掩码案例 + 报告
# ============================================================
class TestBenchmarkMasked:
    def test_benchmark_includes_masked_case(self, monkeypatch):
        def fake_plain(
            field,
            release,
            t0=None,
            duration_h=12.0,
            dt_s=1800.0,
            n_particles=50,
            seed=42,
            python=None,
        ):
            return {
                "available": True,
                "mode": "opendrift-crossmodel",
                "opendrift_version": "mock",
                "n_particles": n_particles,
                "duration_h": duration_h,
                "dt_s": dt_s,
                "n_compared": n_particles,
                "separation_km_median": 0.0003,
                "separation_km_max": 0.0005,
                "meta": {"backend_note": "x", "honest_boundary": odc._HONEST_BOUNDARY},
            }

        def fake_masked(
            field,
            release,
            t0=None,
            duration_h=40.0,
            dt_s=3600.0,
            n_particles=50,
            seed=42,
            nan_fill=0.0,
            python=None,
        ):
            return {
                "available": True,
                "mode": "opendrift-crossmodel-masked",
                "opendrift_version": "mock",
                "n_particles": n_particles,
                "duration_h": duration_h,
                "dt_s": dt_s,
                "nan_fill": 0.0,
                "n_total": n_particles,
                "n_compared": n_particles,
                "n_excluded_numpy": 0,
                "n_excluded_opendrift": 0,
                "separation_km_median": 2.2,
                "separation_km_max": 2.3,
                "meta": {
                    "backend_note": "x",
                    "honest_boundary": odc._MASKED_HONEST_BOUNDARY,
                },
            }

        monkeypatch.setattr(odc, "run_opendrift_crossval", fake_plain)
        monkeypatch.setattr(odc, "run_opendrift_crossval_masked", fake_masked)
        res = odc.run_opendrift_selfcheck_benchmark(n_particles=10)
        names = {c["case"] for c in res["cases"]}
        assert names == {"linear-shear", "nonlinear-sinusoidal", "coastal-masked"}

    def test_benchmark_without_masked(self, monkeypatch):
        def fake_plain(
            field,
            release,
            t0=None,
            duration_h=12.0,
            dt_s=1800.0,
            n_particles=50,
            seed=42,
            python=None,
        ):
            return {
                "available": True,
                "mode": "opendrift-crossmodel",
                "opendrift_version": "mock",
                "n_particles": n_particles,
                "duration_h": duration_h,
                "dt_s": dt_s,
                "n_compared": n_particles,
                "separation_km_median": 0.0003,
                "separation_km_max": 0.0005,
                "meta": {"backend_note": "x", "honest_boundary": odc._HONEST_BOUNDARY},
            }

        monkeypatch.setattr(odc, "run_opendrift_crossval", fake_plain)
        res = odc.run_opendrift_selfcheck_benchmark(n_particles=10, with_masked=False)
        assert len(res["cases"]) == 2

    def test_report_shows_masked_pairing(self):
        results = {
            "cases": [
                {
                    "available": True,
                    "mode": "opendrift-crossmodel-masked",
                    "case": "coastal-masked",
                    "opendrift_version": "mock",
                    "n_particles": 50,
                    "duration_h": 40.0,
                    "dt_s": 3600.0,
                    "nan_fill": 0.0,
                    "n_total": 50,
                    "n_compared": 48,
                    "n_excluded_numpy": 1,
                    "n_excluded_opendrift": 1,
                    "separation_km_median": 2.2,
                    "separation_km_max": 2.3,
                    "meta": {
                        "backend_note": "x",
                        "honest_boundary": odc._MASKED_HONEST_BOUNDARY,
                    },
                },
            ],
            "duration_h": 12.0,
            "n_particles": 50,
            "seed": 42,
            "opendrift_version": "mock",
        }
        md = odc.render_opendrift_report(results)
        assert "coastal-masked" in md
        assert "掩码场配对统计" in md
        assert "48/50" in md
        assert "O(1 格)" in md


# ============================================================
# 真实端到端 (OpenDrift 不可用时 skip)
# ============================================================
@pytest.mark.skipif(
    not odc.opendrift_available(),
    reason="OpenDrift 独立 venv 不可用 (装法见模块 docstring)",
)
class TestRealMaskedEndToEnd:
    def test_real_masked_separation_is_one_grid_cell(self):
        """numpy 冻结 vs OpenDrift 爬行: 分离 O(1 格), 探针实测 ~2.2 km."""
        res = odc.run_opendrift_crossval_masked(
            odc._coast_field(),
            release=(122.92, 31.0),
            duration_h=40.0,
            dt_s=3600.0,
            n_particles=20,
            seed=42,
        )
        assert res["available"] is True
        assert res["mode"] == "opendrift-crossmodel-masked"
        assert res["n_compared"] == 20
        # 网格 0.05° ≈ 4.7 km (经向 @31°N); 分离应在亚格到一格量级
        assert 0.5 < res["separation_km_median"] < 5.0
