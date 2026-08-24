"""Wave AH 测试 — 生态整合基础.

AH2: stokes_fallback (OpenDrift tabularised stokes 思想, GPL 只借方法)
AH3: particle_classes 先验溯源 (OpenLeeway 分类学思想 + 文献区间)
AH4: oracle_crossval 独立后端交叉验证骨架 (Parcels oracle 思想, MIT)

所有断言数值均经探针脚本预验证 (G4 纪律):
- AH2: K=0.013724; 单调; 比值带 1–3%; 方向对齐
- AH4: numpy Taylor-2 vs Parcels RK4 分离 0.02–0.12 km (12h 合成场);
  dt 1800→600 收敛约 3.7×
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

# ============================================================
# AH2 — Stokes 风查表降级
# ============================================================


class TestStokesWindFallback:
    def test_speed_formula_pm_fully_developed(self):
        """u_s = K·U10, K = 4π³a²/(g·b³) ≈ 0.013724 (探针实测)."""
        from flotsam_pipeline.stokes_fallback import stokes_speed_from_wind_ms

        assert abs(stokes_speed_from_wind_ms(10.0) - 0.13724) < 0.001
        assert abs(stokes_speed_from_wind_ms(25.0) - 0.3431) < 0.001

    def test_zero_and_invalid_wind(self):
        from flotsam_pipeline.stokes_fallback import stokes_speed_from_wind_ms

        assert float(stokes_speed_from_wind_ms(0.0)) == 0.0
        assert float(stokes_speed_from_wind_ms(-5.0)) == 0.0

    def test_monotonic_in_wind(self):
        """u_s 随 |U10| 单调不减 (探针 1–30 m/s 全程通过)."""
        from flotsam_pipeline.stokes_fallback import stokes_speed_from_wind_ms

        U = np.linspace(0.5, 30.0, 200)
        us = stokes_speed_from_wind_ms(U)
        assert np.all(np.diff(us) >= -1e-15)

    def test_ratio_constant_within_literature_band(self):
        """比值恒定 ≈1.37%, 落在 Rascle & Ardhuin 2013 的 1–3% 带."""
        from flotsam_pipeline.stokes_fallback import (
            STOKES_WIND_RATIO_K,
            stokes_speed_from_wind_ms,
        )

        assert abs(STOKES_WIND_RATIO_K - 0.013724) < 1e-6
        for U in (2.0, 10.0, 25.0):
            ratio = float(stokes_speed_from_wind_ms(U)) / U
            assert 0.01 <= ratio <= 0.03

    def test_uv_fn_aligns_with_wind_direction(self):
        """fallback fn 输出与风向对齐, 幅值 = K·U10 (探针验证)."""
        from flotsam_pipeline.stokes_fallback import make_stokes_wind_fallback

        lat_q = np.array([31.0])
        lon_q = np.array([122.5])

        def wind_fn(lat, lon, t):
            return np.full_like(np.atleast_1d(lat), 3.0), np.full_like(
                np.atleast_1d(lon), 4.0
            )

        sfn = make_stokes_wind_fallback(wind_fn)
        su, sv = sfn(lat_q, lon_q, 1234567890.0)
        mag = np.hypot(su, sv)
        # |风| = hypot(3,4) = 5 m/s → u_s = K·5 ≈ 0.06862
        assert mag[0] == pytest.approx(0.06862, abs=0.001)
        # 方向与风矢 (3,4)/5 一致
        assert su[0] / sv[0] == pytest.approx(3.0 / 4.0)

    def test_calm_wind_gives_zero_stokes(self):
        from flotsam_pipeline.stokes_fallback import make_stokes_wind_fallback

        def calm(lat, lon, t):
            z = lambda a: np.zeros_like(np.atleast_1d(a).astype(float))  # noqa: E731
            return z(lat), z(lon)

        su, sv = make_stokes_wind_fallback(calm)(
            np.array([31.0]), np.array([122.5]), 0.0
        )
        assert np.allclose(su, 0.0)
        assert np.allclose(sv, 0.0)

    def test_meta_honest_boundary_present(self):
        from flotsam_pipeline.stokes_fallback import FALLBACK_META

        assert "Pierson-Moskowitz" in FALLBACK_META["method"]
        assert "fully" in FALLBACK_META["assumption"].lower()
        assert "fetch" in FALLBACK_META["honest_boundary"].lower()
        # 许可证红线: 方法借鉴声明必须出现 GPL 项目名且注明无代码复用
        assert "OpenDrift" in FALLBACK_META["honest_boundary"]
        assert "no code reused" in FALLBACK_META["honest_boundary"]


class TestResolveStokesWiring:
    """run_pipeline.resolve_stokes 接线分支: marine → wind-table → off."""

    WIND = (np.array([3.0]), np.array([4.0]))

    @staticmethod
    def _wind_fn(lat, lon, t):
        return (
            np.full_like(np.atleast_1d(lat).astype(float), 3.0),
            np.full_like(np.atleast_1d(lon).astype(float), 4.0),
        )

    def test_disabled_returns_off(self, capsys):
        from flotsam_pipeline.run_pipeline import resolve_stokes

        fn, src = resolve_stokes(
            enabled=False,
            fallback_enabled=True,
            region_lat=31.0,
            region_lon=122.5,
            start_unix=0.0,
            stokes_end=3600.0,
            wind_uv_fn=self._wind_fn,
        )
        assert fn is None and src == "off"

    def test_marine_failure_falls_back_to_wind_table(self, capsys, monkeypatch):
        import flotsam_pipeline.stokes_drift as sd
        from flotsam_pipeline.run_pipeline import resolve_stokes

        def boom(*a, **k):
            raise RuntimeError("network down")

        monkeypatch.setattr(sd, "make_stokes_uv_fn", boom)
        fn, src = resolve_stokes(
            enabled=True,
            fallback_enabled=True,
            region_lat=31.0,
            region_lon=122.5,
            start_unix=0.0,
            stokes_end=3600.0,
            wind_uv_fn=self._wind_fn,
        )
        assert src == "wind-table"
        su, sv = fn(np.array([31.0]), np.array([122.5]), 0.0)
        mag = np.hypot(su, sv)
        # |风| = 5 m/s → K·5 ≈ 0.0686
        assert mag[0] == pytest.approx(0.06862, abs=0.001)

    def test_marine_failure_without_fallback_is_off(self, capsys, monkeypatch):
        import flotsam_pipeline.stokes_drift as sd
        from flotsam_pipeline.run_pipeline import resolve_stokes

        monkeypatch.setattr(
            sd,
            "make_stokes_uv_fn",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")),
        )
        fn, src = resolve_stokes(
            enabled=True,
            fallback_enabled=False,
            region_lat=31.0,
            region_lon=122.5,
            start_unix=0.0,
            stokes_end=3600.0,
            wind_uv_fn=self._wind_fn,
        )
        assert fn is None and src == "off"
        out = capsys.readouterr().out
        assert "不含 Stokes" in out

    def test_marine_failure_no_wind_fn_is_off(self, monkeypatch):
        import flotsam_pipeline.stokes_drift as sd
        from flotsam_pipeline.run_pipeline import resolve_stokes

        monkeypatch.setattr(
            sd,
            "make_stokes_uv_fn",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")),
        )
        fn, src = resolve_stokes(
            enabled=True,
            fallback_enabled=True,
            region_lat=31.0,
            region_lon=122.5,
            start_unix=0.0,
            stokes_end=3600.0,
            wind_uv_fn=None,
        )
        assert fn is None and src == "off"


# ============================================================
# AH3 — 先验溯源
# ============================================================


class TestParticleClassProvenance:
    def test_every_default_class_has_provenance_and_range(self):
        from flotsam_pipeline.particle_classes import DEFAULT_CLASSES

        for key, c in DEFAULT_CLASSES.items():
            assert c.windage_range is not None and len(c.windage_range) == 2, key
            lo, hi = c.windage_range
            assert lo <= c.windage <= hi, f"{key}: {c.windage} 不在 [{lo},{hi}]"
            assert c.provenance, f"{key} 缺少溯源说明"
            assert any(k in c.provenance for k in ("Allen", "Breivik", "Novelli"))

    def test_ranges_within_documented_global_bounds(self):
        """全表区间应落在已声明文献总范围 0.05%–5% 内."""
        from flotsam_pipeline.particle_classes import DEFAULT_CLASSES

        for key, c in DEFAULT_CLASSES.items():
            lo, hi = c.windage_range
            assert lo >= 0.0005, f"{key} 区间下界低于声明下限"
            assert hi <= 0.05 + 1e-9, f"{key} 区间上界超出声明上限"

    def test_validate_classes_rejects_outside_declared_range(self):
        """windage 超出类别自身声明区间时 validate_classes 报错."""
        from flotsam_pipeline.particle_classes import (
            ParticleClass,
            validate_classes,
        )

        bad = {
            "x": ParticleClass(
                "x",
                "X",
                windage=0.049,
                eddy_diffusivity=10.0,
                fraction=1.0,
                windage_range=(0.005, 0.02),
                provenance="test",
            ),
        }
        with pytest.raises(ValueError, match="声明区间"):
            validate_classes(bad)

    def test_prior_table_roundtrip_fields(self):
        """prior_table() 输出可 JSON 序列化且含全部溯源字段."""
        import json as _json

        from flotsam_pipeline.particle_classes import DEFAULT_CLASSES, prior_table

        rows = prior_table(DEFAULT_CLASSES)
        assert len(rows) == len(DEFAULT_CLASSES)
        for row in rows:
            blob = _json.dumps(row, ensure_ascii=False)
            assert row["key"] in blob
            assert row["windage_range"] == list(row["windage_range"])  # list 类型
            assert "provenance" in row and row["provenance"]

    def test_representative_values_unchanged(self):
        """回归保护: 代表值不变 (W13 类别分离等既有断言依赖这些数值)."""
        from flotsam_pipeline.particle_classes import DEFAULT_CLASSES

        expect = {"film": 0.005, "fragment": 0.01, "pellet": 0.001, "macro": 0.03}
        for key, w in expect.items():
            assert DEFAULT_CLASSES[key].windage == pytest.approx(w)

    def test_legacy_positional_construction_still_works(self):
        """回归保护: 旧调用 ParticleClass(k,l,w,d,f[,note]) 不受新字段影响."""
        from flotsam_pipeline.particle_classes import ParticleClass

        c = ParticleClass("a", "A", 0.01, 10.0, 1.0, "note")
        assert c.windage_range == ()
        assert c.provenance == ""


# ============================================================
# AH4 — 独立后端交叉验证
# ============================================================


def _make_field(nonlinear: bool) -> CurrentField2D:
    """合成场: 线性剪切 (+ 可选 sin 调制); 时间窗 25h 覆盖 12h 积分."""
    lon = np.linspace(120.0, 124.0, 81)
    lat = np.linspace(29.0, 33.0, 81)
    times = pd.date_range("2024-06-01", periods=25, freq="h").values
    LON, LAT = np.meshgrid(lon, lat)
    U = 0.05 + 0.01 * (LAT - 31.0)
    V = 0.03 + 0.01 * (LON - 122.0)
    if nonlinear:
        U = U + 0.02 * np.sin(3.0 * np.deg2rad(LON - 120.0)) * np.cos(
            np.deg2rad(LAT - 29.0)
        )
        V = V + 0.02 * np.cos(2.5 * np.deg2rad(LAT - 29.0))
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.repeat(U[:, :, None], 25, axis=2)),
            "V": (("lat", "lon", "time"), np.repeat(V[:, :, None], 25, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


class TestOracleCrossvalOffline:
    """离线可测部分: dt-convergence 模式 + 大圆分离."""

    RELEASE = (122.0, 30.0)
    T0 = float(pd.Timestamp("2024-06-01").timestamp())

    def test_separation_km_symmetric_and_selfzero(self):
        from flotsam_pipeline.oracle_crossval import separation_km

        d_self = separation_km(
            np.array([122.0]), np.array([30.0]), np.array([122.0]), np.array([30.0])
        )
        assert d_self[0] == pytest.approx(0.0, abs=1e-9)
        d = separation_km(
            np.array([122.0]), np.array([30.0]), np.array([122.01]), np.array([30.0])
        )
        # 0.01° 经度 @30°N ≈ 0.963 km (cos30 ≈ 0.866 × 111.2)
        assert d[0] == pytest.approx(0.963, abs=0.02)

    def test_dt_convergence_mode_offline(self):
        from flotsam_pipeline.oracle_crossval import run_oracle_check

        field = _make_field(nonlinear=True)
        res = run_oracle_check(
            field,
            release=self.RELEASE,
            t0=self.T0,
            duration_h=12.0,
            dt_s=3600.0,
            refinement=3,
            n_particles=20,
            backend="dt-convergence",
        )
        assert res["mode"] == "dt-convergence"
        assert res["n_refinement"] == 3
        assert res["n_particles"] == 20
        assert res["separation_km_median"] >= 0.0
        assert res["separation_km_max"] >= res["separation_km_median"]
        assert "parcels" in res["meta"]["backend_note"]
        assert "not physics skill" in res["meta"]["honest_boundary"]

    def test_dt_refinement_reduces_separation(self):
        """加密时间步 -> 分离显著缩小 (二阶收敛方向; 探针 ~3.7x/3x 加密).

        探针预验证 (sin 调制场): dt1800 中位 0.120 km -> dt600 中位
        0.040 km. 这里用更细的对照断言避免脆弱.
        """
        from flotsam_pipeline.oracle_crossval import (
            integrate_endpoints,
            separation_km,
        )

        field = _make_field(nonlinear=True)
        lon_c, lat_c = integrate_endpoints(
            field, self.RELEASE, self.T0, 12.0, 1800.0, n_particles=20
        )
        lon_m, lat_m = integrate_endpoints(
            field, self.RELEASE, self.T0, 12.0, 600.0, n_particles=20
        )
        lon_r, lat_r = integrate_endpoints(
            field, self.RELEASE, self.T0, 12.0, 200.0, n_particles=20
        )
        sep_coarse = separation_km(lon_c, lat_c, lon_r, lat_r)
        sep_mid = separation_km(lon_m, lat_m, lon_r, lat_r)
        assert np.median(sep_mid) < max(np.median(sep_coarse) / 2.0, 1e-6)

    def test_shared_jitter_starts_identical(self):
        """同 seed 下起点序列确定论 — 跨积分器比较的前提.

        线性稳态场上 Taylor-2 逐步精确, 不同 dt 的极短积分终点一致.
        """
        from flotsam_pipeline.oracle_crossval import integrate_endpoints

        field = _make_field(nonlinear=False)
        l1, _ = integrate_endpoints(
            field, self.RELEASE, self.T0, 0.05, 1800.0, n_particles=8, seed=7
        )
        l2, _ = integrate_endpoints(
            field, self.RELEASE, self.T0, 0.05, 900.0, n_particles=8, seed=7
        )
        assert np.all(np.abs(l1 - l2) < 1e-3)

    def test_forced_parcels_backend_raises_when_missing(self):
        """backend='parcels' 且未安装 → ImportError (诚实失败, 不静默降级).

        已安装 parcels 的环境跳过此测试.
        """
        from flotsam_pipeline.oracle_crossval import parcels_available, run_oracle_check

        if parcels_available():
            pytest.skip("parcels 已安装, 无法测试缺失路径")
        with pytest.raises(ImportError):
            run_oracle_check(
                _make_field(False),
                self.RELEASE,
                self.T0,
                backend="parcels",
                duration_h=0.1,
                dt_s=1800.0,
                n_particles=2,
            )


class TestOracleCrossvalParcels:
    """真实跨模型对照 — 需要 parcels (setup.cfg [verify] extra).

    断言数值来自探针预验证: 线性剪切场 dt=600 中位 0.025 km;
    非线性场 dt=600 中位 0.040 km; dt 加密收敛 ~3.7x.
    """

    RELEASE = (122.0, 30.0)
    T0 = float(pd.Timestamp("2024-06-01").timestamp())

    def setup_method(self):
        from flotsam_pipeline.oracle_crossval import parcels_available

        if not parcels_available():
            pytest.skip("parcels 未安装 — pip install parcels 后运行")

    def test_crossmodel_agreement_linear_field(self):
        from flotsam_pipeline.oracle_crossval import run_oracle_check

        res = run_oracle_check(
            _make_field(nonlinear=False),
            self.RELEASE,
            t0=self.T0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=50,
        )
        assert res["mode"] == "parcels-crossmodel"
        # 探针: linear-shear dt=600 median 0.0246 km
        assert res["separation_km_median"] < 0.10
        assert res["separation_km_max"] < 0.20

    def test_crossmodel_agreement_nonlinear_field(self):
        from flotsam_pipeline.oracle_crossval import run_oracle_check

        res = run_oracle_check(
            _make_field(nonlinear=True),
            self.RELEASE,
            t0=self.T0,
            duration_h=12.0,
            dt_s=600.0,
            n_particles=50,
        )
        # 探针: nonlinear dt=600 median 0.0398 km
        assert res["separation_km_median"] < 0.15
        assert res["separation_km_max"] < 0.25


class TestOracleSelfcheckCLI:
    """AH 补强: 自检基准 + markdown 报告 + CLI (README 宣称的复现路径)."""

    def test_report_renders_and_cites_honest_boundaries(self):
        from flotsam_pipeline.oracle_crossval import (
            run_selfcheck_benchmark,
            render_oracle_report,
        )

        results = run_selfcheck_benchmark(
            duration_h=1.0,
            n_particles=4,
            seed=7,
        )
        assert len(results["cases"]) == 4
        report = render_oracle_report(results)
        # 报告必备章节与诚实边界
        assert "交叉验证报告" in report
        assert "中位分离" in report
        assert "不外推" in report
        assert "不是预报精度" in report
        assert "python -m flotsam_pipeline.oracle_crossval" in report
        # 模式标注与实际执行一致
        modes = {c["mode"] for c in results["cases"]}
        if results["parcels_version"]:
            assert "parcels-crossmodel" in report and modes == {"parcels-crossmodel"}
        else:
            assert "dt-convergence" in report

    def test_cli_writes_report_file(self, tmp_path):
        from flotsam_pipeline.oracle_crossval import main

        out = tmp_path / "oracle.md"
        rc = main(["--out", str(out), "--particles", "2"])
        assert rc == 0
        blob = out.read_text(encoding="utf-8")
        assert "交叉验证报告" in blob
        assert "|" in blob  # 表格存在
