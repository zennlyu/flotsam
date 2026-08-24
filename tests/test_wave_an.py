"""Wave AN 测试 — OpenDrift 独立进程交叉验证 (opendrift_crossval).

OpenDrift 是 GPL-2.0, 项目红线是"绝不 import 进 Flotsam 进程, 只走
subprocess 独立进程 + 文件交换"。本测试全部离线 (不真正拉起 OpenDrift):
    1. CF NetCDF 导出结构 (u/v standard_name, time/lat/lon 维);
    2. runner 模板是合法 Python 语法;
    3. 解释器定位 / 可用性探测 (mock 候选);
    4. OpenDrift 不可用时优雅降级 (available=False, 不抛错不伪造);
    5. 对照数学: 同源终点 → 分离 ~0, 结构完整;
    6. 自检基准编排 + 报告渲染 (available / unavailable 两态);
    7. CLI 写报告。
另附一条真实端到端测试: OpenDrift 不可用时自动 skip (不阻塞 CI)。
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


def _uniform_field(u=0.10):
    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=48, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "U": (
                ("lat", "lon", "time"),
                np.full_like(np.repeat(LON[:, :, None], 48, axis=2), u),
            ),
            "V": (
                ("lat", "lon", "time"),
                np.zeros_like(np.repeat(LON[:, :, None], 48, axis=2)),
            ),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


# ============================================================
# CF NetCDF 导出
# ============================================================
class TestExportField:
    def test_cf_structure(self, tmp_path):
        f = _uniform_field()
        out = odc.export_field_for_opendrift(f, tmp_path / "field.nc")
        assert out.exists()
        ds = xr.open_dataset(out)
        assert "u" in ds and "v" in ds
        assert ds.u.attrs["standard_name"] == "x_sea_water_velocity"
        assert ds.v.attrs["standard_name"] == "y_sea_water_velocity"
        assert set(ds.u.dims) == {"time", "lat", "lon"}
        assert ds.u.shape == (len(f.time), len(f.lat), len(f.lon))

    def test_values_preserved(self, tmp_path):
        f = _uniform_field(u=0.13)
        out = odc.export_field_for_opendrift(f, tmp_path / "field.nc")
        ds = xr.open_dataset(out)
        # 导出场数值与 CurrentField2D 存储数组一致 (不改动数值)
        np.testing.assert_allclose(ds.u.values, np.asarray(f.U))


# ============================================================
# runner 模板合法性
# ============================================================
class TestRunnerTemplate:
    def test_template_is_valid_python(self):
        # 模板是独立进程内执行的脚本, 必须是合法 Python 语法
        compile(odc._RUNNER_TEMPLATE, "<runner>", "exec")

    def test_template_enforces_gpl_isolation_markers(self):
        # 纯洋流对照: 风滑/扩散置 0; 无陆合成场: 关自动陆掩码
        assert "wind_drift_factor" in odc._RUNNER_TEMPLATE
        assert "land_binary_mask" in odc._RUNNER_TEMPLATE
        assert "use_auto_landmask" in odc._RUNNER_TEMPLATE


# ============================================================
# 解释器定位 / 可用性
# ============================================================
class TestInterpreterDiscovery:
    def test_no_candidates_returns_none(self, monkeypatch):
        monkeypatch.setattr(odc, "_candidate_pythons", lambda: [])
        assert odc.find_opendrift_python() is None
        assert odc.opendrift_available() is False

    def test_nonexistent_path_skipped(self, monkeypatch):
        monkeypatch.setattr(
            odc,
            "_candidate_pythons",
            lambda: ["/nonexistent/python_xyz"],
        )
        assert odc.find_opendrift_python() is None

    def test_env_var_takes_priority_in_candidates(self, monkeypatch):
        monkeypatch.setenv("FLOTSAM_OPENDRIFT_PYTHON", "/custom/od_python")
        cands = odc._candidate_pythons()
        assert cands[0] == "/custom/od_python"


# ============================================================
# 优雅降级 (OpenDrift 不可用)
# ============================================================
class TestGracefulDegradation:
    def test_unavailable_returns_flag_not_raise(self, monkeypatch):
        monkeypatch.setattr(odc, "find_opendrift_python", lambda: None)
        res = odc.run_opendrift_crossval(
            _uniform_field(),
            release=(122.0, 31.0),
            t0=T0,
            duration_h=6.0,
            dt_s=1800.0,
            n_particles=5,
        )
        assert res["available"] is False
        assert res["mode"] == "opendrift-unavailable"
        assert "reason" in res
        assert "honest_boundary" in res["meta"]

    def test_endpoints_raises_when_no_interpreter(self, monkeypatch):
        monkeypatch.setattr(odc, "find_opendrift_python", lambda: None)
        with pytest.raises(RuntimeError, match="不可用"):
            odc.opendrift_endpoints(
                _uniform_field(),
                (122.0, 31.0),
                T0,
                6.0,
                1800.0,
            )


# ============================================================
# 对照数学 (mock OpenDrift 终点 = 同内核终点 → 分离 ~0)
# ============================================================
class TestCrossvalMath:
    def test_identical_endpoints_zero_separation(self, monkeypatch):
        from flotsam_pipeline.oracle_crossval import integrate_endpoints

        field = _uniform_field()

        def fake_od_endpoints(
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
            return {"lon": lon, "lat": lat, "opendrift_version": "mock"}

        monkeypatch.setattr(odc, "opendrift_endpoints", fake_od_endpoints)
        res = odc.run_opendrift_crossval(
            field,
            release=(122.0, 31.0),
            t0=T0,
            duration_h=6.0,
            dt_s=1800.0,
            n_particles=10,
        )
        assert res["available"] is True
        assert res["mode"] == "opendrift-crossmodel"
        assert res["opendrift_version"] == "mock"
        assert res["n_compared"] == 10
        assert res["separation_km_median"] == pytest.approx(0.0, abs=1e-9)
        assert res["separation_km_max"] == pytest.approx(0.0, abs=1e-9)

    def test_offset_endpoints_positive_separation(self, monkeypatch):
        from flotsam_pipeline.oracle_crossval import integrate_endpoints

        field = _uniform_field()

        def fake_od_endpoints(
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
            # 人为偏移 ~0.01° 纬度 ≈ 1.1 km
            return {"lon": lon, "lat": lat + 0.01, "opendrift_version": "mock"}

        monkeypatch.setattr(odc, "opendrift_endpoints", fake_od_endpoints)
        res = odc.run_opendrift_crossval(
            field,
            release=(122.0, 31.0),
            t0=T0,
            duration_h=6.0,
            dt_s=1800.0,
            n_particles=10,
        )
        assert res["available"] is True
        assert res["separation_km_median"] == pytest.approx(1.11, abs=0.05)


# ============================================================
# 自检基准编排 + 报告渲染
# ============================================================
class TestBenchmarkAndReport:
    def _mock_res(self, available=True, case="linear-shear"):
        if available:
            return {
                "available": True,
                "mode": "opendrift-crossmodel",
                "opendrift_version": "1.14.10",
                "case": case,
                "n_particles": 50,
                "duration_h": 12.0,
                "dt_s": 1800.0,
                "n_compared": 50,
                "separation_km_median": 0.0003,
                "separation_km_max": 0.0005,
                "meta": {"backend_note": "x", "honest_boundary": odc._HONEST_BOUNDARY},
            }
        return {
            "available": False,
            "mode": "opendrift-unavailable",
            "case": case,
            "reason": "no interpreter",
            "n_particles": 50,
            "duration_h": 12.0,
            "dt_s": 1800.0,
            "meta": {"honest_boundary": odc._HONEST_BOUNDARY},
        }

    def test_benchmark_structure(self, monkeypatch):
        calls = []

        def fake_run(
            field,
            release,
            t0=None,
            duration_h=12.0,
            dt_s=1800.0,
            n_particles=50,
            seed=42,
            python=None,
        ):
            calls.append(1)
            return self._mock_res(available=True)

        monkeypatch.setattr(odc, "run_opendrift_crossval", fake_run)
        # with_masked=False: 本测试只验两个光滑场案例的基准结构;
        # 掩码案例由 test_wave_ao.py 覆盖 (避免此处真跑 OpenDrift)。
        res = odc.run_opendrift_selfcheck_benchmark(n_particles=50, with_masked=False)
        assert len(res["cases"]) == 2  # linear + nonlinear
        assert {c["case"] for c in res["cases"]} == {
            "linear-shear",
            "nonlinear-sinusoidal",
        }
        assert res["opendrift_version"] == "1.14.10"
        assert len(calls) == 2

    def test_report_available(self):
        results = {
            "cases": [
                self._mock_res(True, "linear-shear"),
                self._mock_res(True, "nonlinear-sinusoidal"),
            ],
            "duration_h": 12.0,
            "n_particles": 50,
            "seed": 42,
            "opendrift_version": "1.14.10",
        }
        md = odc.render_opendrift_report(results)
        assert "opendrift-crossmodel" in md
        assert "linear-shear" in md and "nonlinear-sinusoidal" in md
        assert "0.0003" in md
        assert "诚实边界" in md
        assert "独立进程" in md or "separate process" in md

    def test_report_unavailable_honest(self):
        results = {
            "cases": [self._mock_res(False, "linear-shear")],
            "duration_h": 12.0,
            "n_particles": 50,
            "seed": 42,
            "opendrift_version": None,
        }
        md = odc.render_opendrift_report(results)
        assert "opendrift-unavailable" in md
        assert "不伪造" in md
        assert "no interpreter" in md

    def test_cli_writes_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            odc,
            "run_opendrift_selfcheck_benchmark",
            lambda **k: {
                "cases": [self._mock_res(True, "linear-shear")],
                "duration_h": 12.0,
                "n_particles": 50,
                "seed": 42,
                "opendrift_version": "1.14.10",
            },
        )
        out = tmp_path / "od.md"
        rc = odc.main(["--out", str(out)])
        assert rc == 0
        assert out.exists()
        assert "OpenDrift" in out.read_text(encoding="utf-8")


# ============================================================
# 真实端到端 (OpenDrift 不可用时 skip, 不阻塞 CI)
# ============================================================
@pytest.mark.skipif(
    not odc.opendrift_available(),
    reason="OpenDrift 独立 venv 不可用 (装法见模块 docstring)",
)
class TestRealEndToEnd:
    def test_real_crossval_small_separation(self):
        from flotsam_pipeline.oracle_crossval import _selfcheck_field

        field = _selfcheck_field(nonlinear=False)
        res = odc.run_opendrift_crossval(
            field,
            release=(122.0, 30.0),
            duration_h=12.0,
            dt_s=1800.0,
            n_particles=20,
            seed=42,
        )
        assert res["available"] is True
        assert res["mode"] == "opendrift-crossmodel"
        assert res["n_compared"] == 20
        # 光滑线性剪切场: 两独立实现终点分离应在亚公里量级
        assert res["separation_km_median"] < 1.0
