"""Wave AY 测试 — 真实数据 forcing 可复现性 + 来源自证.

AX 战役暴露: 先验依赖三类每次实时拉取的 Open-Meteo 数据 (ERA5 风 / Stokes
波浪 / 降水), 未归档 → 先验跨时刻漂移 (两次补跑相关仅 0.61), 真实数据 A/B
无法同先验; 且 manifest 的 forcing.river_source / stokes_source 恒为空。

AY 修复:
1. forcing_cache.py 给三类拉取加"按拉取窗归档"的 NetCDF 缓存, 同窗口命中
   逐位复现 (不触网)。
2. run_pipeline 把 river_source 写入 pf.meta, stokes/river 写入聚合 plan.meta,
   manifest forcing 块回退 plan_meta → 归档运行自证 forcing 来源。

全离线 (缓存命中路径用预写缓存 + monkeypatch urlopen 抛错验证不触网)。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline import forcing_cache as fc  # noqa: E402


# ============================================================
# ① 缓存读写往返
# ============================================================
class TestCacheRoundTrip:
    def test_grid_roundtrip(self, tmp_path):
        lat = np.array([30.0, 31.0, 32.0])
        lon = np.array([121.0, 122.0])
        time = np.array([1.0e9, 1.0e9 + 3600])
        u = np.arange(3 * 2 * 2, dtype=float).reshape(3, 2, 2)
        v = u * 2
        p = tmp_path / "g.nc"
        fc.save_grid_nc(p, lat, lon, time, u, v)
        hit = fc.load_grid_nc(p)
        assert hit is not None
        np.testing.assert_allclose(hit["lat"], lat)
        np.testing.assert_allclose(hit["lon"], lon)
        np.testing.assert_allclose(hit["time"], time)
        np.testing.assert_allclose(hit["u"], u)
        np.testing.assert_allclose(hit["v"], v)

    def test_series_roundtrip(self, tmp_path):
        time = np.array([1.0e9, 1.0e9 + 3600, 1.0e9 + 7200])
        vals = np.array([0.0, 1.5, 3.25])
        p = tmp_path / "s.nc"
        fc.save_series_nc(p, time, vals)
        hit = fc.load_series_nc(p)
        assert hit is not None
        t, v = hit
        np.testing.assert_allclose(t, time)
        np.testing.assert_allclose(v, vals)

    def test_load_missing_returns_none(self, tmp_path):
        assert fc.load_grid_nc(tmp_path / "nope.nc") is None
        assert fc.load_series_nc(tmp_path / "nope.nc") is None

    def test_load_corrupt_returns_none(self, tmp_path):
        bad = tmp_path / "bad.nc"
        bad.write_text("not a netcdf file")
        assert fc.load_grid_nc(bad) is None
        assert fc.load_series_nc(bad) is None

    def test_key_deterministic_and_window_sensitive(self):
        k1 = fc.grid_key("era5wind", 31.0, 122.0, 100, 200, 2.0, 1.0)
        k2 = fc.grid_key("era5wind", 31.0, 122.0, 100, 200, 2.0, 1.0)
        k3 = fc.grid_key("era5wind", 31.0, 122.0, 100, 201, 2.0, 1.0)
        assert k1 == k2, "同窗口键必须稳定"
        assert k1 != k3, "窗口不同键必须不同"


# ============================================================
# ② 缓存命中不触网 (预写缓存 + urlopen 抛错)
# ============================================================
class TestCacheHitAvoidsNetwork:
    def test_era5_wind_cache_hit(self, tmp_path, monkeypatch):
        """风缓存上移到包内 wind.py (vendored wind_era5.py 须与 web_demo 逐字节
        一致) — 故经 get_wind_uv_fn 验证缓存命中不触网."""
        import urllib.request

        from flotsam_pipeline.wind import get_wind_uv_fn

        lat, lon, t0, t1 = 31.0, 122.0, 1.7e9, 1.7e9 + 86400
        # 预写缓存 (与 _era5_fn_cached 内部同一键: radius=2.0, step=1.0)
        path = Path(tmp_path) / fc.grid_key("era5wind", lat, lon, t0, t1, 2.0, 1.0)
        lat_g = np.array([30.0, 31.0, 32.0])
        lon_g = np.array([121.0, 122.0, 123.0])
        time_g = np.array([t0, t0 + 3600])
        u = np.full((3, 3, 2), 2.5)
        v = np.full((3, 3, 2), -1.5)
        fc.save_grid_nc(path, lat_g, lon_g, time_g, u, v)

        def _boom(*a, **k):
            raise AssertionError("缓存命中不应触网")

        monkeypatch.setattr(urllib.request, "urlopen", _boom)
        fn, src = get_wind_uv_fn(
            lat, lon, t0, t1, source="era5", cache_dir=tmp_path, use_cache=True
        )
        assert src == "era5"
        uq, vq = fn(np.array([31.0]), np.array([122.0]), np.array([t0]))
        assert abs(float(uq[0]) - 2.5) < 1e-6
        assert abs(float(vq[0]) + 1.5) < 1e-6

    def test_precip_cache_hit(self, tmp_path, monkeypatch):
        import urllib.request

        from flotsam_pipeline.river_forcing import fetch_precipitation

        lat, lon, t0, t1 = 31.0, 122.0, 1.7e9, 1.7e9 + 86400
        path = Path(tmp_path) / fc.series_key("precip", lat, lon, t0, t1)
        time_s = np.array([t0, t0 + 3600])
        vals = np.array([0.5, 2.0])
        fc.save_series_nc(path, time_s, vals)

        def _boom(*a, **k):
            raise AssertionError("缓存命中不应触网")

        monkeypatch.setattr(urllib.request, "urlopen", _boom)
        t, p = fetch_precipitation(
            lat, lon, t0, t1, cache_dir=tmp_path, use_cache=True
        )
        np.testing.assert_allclose(t, time_s)
        np.testing.assert_allclose(p, vals)

    def test_use_cache_false_bypasses(self, tmp_path, monkeypatch):
        """use_cache=False 时即便有缓存也触网 (刷新语义)."""
        import urllib.request

        from flotsam_pipeline.river_forcing import fetch_precipitation

        lat, lon, t0, t1 = 31.0, 122.0, 1.7e9, 1.7e9 + 86400
        path = Path(tmp_path) / fc.series_key("precip", lat, lon, t0, t1)
        fc.save_series_nc(path, np.array([t0]), np.array([9.9]))

        def _boom(*a, **k):
            raise RuntimeError("forced network failure")

        monkeypatch.setattr(urllib.request, "urlopen", _boom)
        with pytest.raises(RuntimeError):
            fetch_precipitation(
                lat, lon, t0, t1, cache_dir=tmp_path, use_cache=False
            )


# ============================================================
# ③ manifest forcing 来源自证
# ============================================================
class TestManifestForcingProvenance:
    def test_forcing_sources_from_plan_meta(self, tmp_path):
        """plan.meta 的 stokes/river 来源应进入 manifest forcing 块."""
        from flotsam_pipeline.models import DistributionField, MissionPlan
        from flotsam_pipeline.report import generate_report

        lon = np.linspace(121, 124, 31)
        lat = np.linspace(30, 33, 31)
        prob = np.zeros((31, 31))
        prob[15, 15] = 1.0
        dist = DistributionField(
            lon=lon,
            lat=lat,
            density=prob,
            confidence=np.full_like(prob, 0.5),
        )
        plan = MissionPlan(
            sorties=[],
            wind_windows=[],
            meta={
                "wind_source": "era5",
                "current_source": "hycom",
                "stokes_source": "marine",
                "river_source": "dynamic",
                "region": "yangtze",
            },
        )
        generate_report(dist, plan, [], tmp_path, region_name="长江口")
        manifest = json.loads((tmp_path / "run_manifest.json").read_text())
        f = manifest["forcing"]
        assert f["current_source"] == "hycom"
        assert f["wind_source"] == "era5"
        assert f["stokes_source"] == "marine"
        assert f["river_source"] == "dynamic"

    def test_forcing_empty_when_absent(self, tmp_path):
        """无来源信息时如实置空 (不臆造)."""
        from flotsam_pipeline.models import DistributionField, MissionPlan
        from flotsam_pipeline.report import generate_report

        lon = np.linspace(121, 124, 5)
        lat = np.linspace(30, 33, 5)
        prob = np.ones((5, 5)) / 25
        dist = DistributionField(
            lon=lon, lat=lat, density=prob, confidence=np.full((5, 5), 0.5)
        )
        plan = MissionPlan(sorties=[], wind_windows=[], meta={})
        generate_report(dist, plan, [], tmp_path, region_name="x")
        manifest = json.loads((tmp_path / "run_manifest.json").read_text())
        assert manifest["forcing"]["stokes_source"] == ""
        assert manifest["forcing"]["river_source"] == ""
