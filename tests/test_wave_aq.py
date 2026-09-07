"""Wave AQ 测试 — 真实 NOAA CO-OPS FVCOM 非结构网格端到端接入 (fvcom_coops).

Wave AP 建好 SCHISM/FVCOM 非结构 → 规则网格适配器, 但诚实边界写着
"未经真实模型输出文件端到端验证"。Wave AQ 用**真实 NOAA CO-OPS 业务化
河口预报 (NGOFS2 等, FVCOM, OpenDAP 免注册)** 闭合该边界, 同时落地
ROADMAP Phase 4 "Coastal high-resolution hydrodynamics"。

验证重点:
    离线 (合成 FVCOM 文件 + mock THREDDS 目录, 无网络):
      1. 纯函数: 经度归一 / masked→NaN / FVCOM 时间解码 / 目录 URL 构造;
      2. THREDDS 目录解析: kind/cycle 过滤 + 预报时次升序;
      3. UnstructuredVelocity 对 netCDF4 masked array 的归一 (AP 鲁棒性修复);
      4. unstructured_to_regular_grid 对 NaN 坐标散点的剔除 (qhull 守卫);
      5. fetch_fvcom_coops: bbox 内存裁剪 + 多文件时间堆叠 + 排序 + 缓存;
      6. 一站式 fetch_fvcom_coops_field → CurrentField2D。
    在线 (真实 NGOFS2, 网络不可达自动 skip, 仿 AI1b 模式):
      7. 目录 → bbox 子集 → CurrentField2D → advect_2d 全链路。

断言数值经真实 NGOFS2 探针预验证 ( Mississippi 三角洲小域, 0.02° 网格,
覆盖率 ~83%, 表层流速 ~0.18 m/s 均值)。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

import flotsam_pipeline.fvcom_coops as fcoops  # noqa: E402
import flotsam_pipeline.unstructured_io as uio  # noqa: E402


# ============================================================
# 合成 FVCOM 网格工厂 (单元中心, [0,360) 经度约定)
# ============================================================
def _fvcom_grid():
    """5x5 单元中心网格, lon ∈ [269,270] (= -91..-90), lat ∈ [28.5,29.5]."""
    lon360 = 269.0 + np.arange(5) * 0.25
    lat = 28.5 + np.arange(5) * 0.25
    LON, LAT = np.meshgrid(lon360, lat)
    return LON.ravel(), LAT.ravel()  # (25,)


def _linear_u(latc):
    return 0.05 + 0.01 * (latc - 29.0)


# ============================================================
# 1. 纯函数
# ============================================================
class TestPureFunctions:
    def test_norm_lon(self):
        np.testing.assert_allclose(
            fcoops._norm_lon(np.array([0.0, 180.0, 269.5, 359.0])),
            [0.0, -180.0, -90.5, -1.0],
        )

    def test_filled_masked_to_nan(self):
        data = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
        out = fcoops._filled(data)
        assert out.dtype == np.float64
        assert np.isnan(out[1])
        assert out[0] == 1.0 and out[2] == 3.0

    def test_filled_plain_passthrough(self):
        out = fcoops._filled(np.array([1, 2, 3]))
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out, [1.0, 2.0, 3.0])

    def test_decode_fvcom_time(self):
        class _T:
            units = "seconds since 2026-08-03 00:00:00"

            def __getitem__(self, i):
                return np.array([10800.0])  # +3h

        base = pd.Timestamp("2026-08-03").timestamp()
        assert fcoops._decode_fvcom_time(_T()) == pytest.approx([base + 10800.0])

    def test_decode_fvcom_time_bad_units(self):
        class _T:
            units = "nonsense"

            def __getitem__(self, i):
                return np.array([0.0])

        with pytest.raises(ValueError):
            fcoops._decode_fvcom_time(_T())

    def test_day_catalog_url(self):
        url = fcoops.coops_day_catalog_url("NGOFS2", "20260803")
        assert url == (
            "https://opendap.co-ops.nos.noaa.gov/thredds/catalog/"
            "NOAA/NGOFS2/MODELS/2026/08/03/catalog.xml"
        )


# ============================================================
# 2. THREDDS 目录解析
# ============================================================
_MOCK_CATALOG = """<?xml version="1.0"?>
<catalog>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t21z.20260803.fields.f006.nc"/>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t21z.20260803.fields.f000.nc"/>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t21z.20260803.fields.f003.nc"/>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t21z.20260803.fields.n000.nc"/>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t12z.20260803.fields.f000.nc"/>
<dataset urlPath="NOAA/NGOFS2/MODELS/2026/08/03/ngofs2.t21z.20260803.stations.forecast.nc"/>
</catalog>"""


class TestCatalogParsing:
    def test_forecast_cycle_filter_and_sort(self, monkeypatch):
        monkeypatch.setattr(fcoops, "_fetch_text", lambda *a, **k: _MOCK_CATALOG)
        urls = fcoops.list_coops_field_urls(
            "NGOFS2", "20260803", cycle="t21z", kind="forecast"
        )
        names = [u.rsplit("/", 1)[-1] for u in urls]
        # 只留 t21z 的 fields.f*, 且按时次升序
        assert names == [
            "ngofs2.t21z.20260803.fields.f000.nc",
            "ngofs2.t21z.20260803.fields.f003.nc",
            "ngofs2.t21z.20260803.fields.f006.nc",
        ]
        assert all(u.startswith(fcoops.COOPS_THREDDS + "/dodsC/") for u in urls)

    def test_nowcast_kind(self, monkeypatch):
        monkeypatch.setattr(fcoops, "_fetch_text", lambda *a, **k: _MOCK_CATALOG)
        urls = fcoops.list_coops_field_urls(
            "NGOFS2", "20260803", cycle="t21z", kind="nowcast"
        )
        assert [u.rsplit("/", 1)[-1] for u in urls] == [
            "ngofs2.t21z.20260803.fields.n000.nc"
        ]

    def test_all_cycles(self, monkeypatch):
        monkeypatch.setattr(fcoops, "_fetch_text", lambda *a, **k: _MOCK_CATALOG)
        urls = fcoops.list_coops_field_urls(
            "NGOFS2", "20260803", cycle=None, kind="forecast"
        )
        # t21z f000/f003/f006 + t12z f000 = 4 个
        assert len(urls) == 4

    def test_empty_raises(self, monkeypatch):
        monkeypatch.setattr(fcoops, "_fetch_text", lambda *a, **k: "<catalog/>")
        with pytest.raises(RuntimeError):
            fcoops.list_coops_field_urls("NGOFS2", "20260803")


# ============================================================
# 3. AP 鲁棒性修复 (masked array / NaN 坐标)
# ============================================================
class TestUnstructuredHardening:
    def test_masked_arrays_normalized(self):
        lon = np.ma.masked_array([1.0, 2.0], mask=[False, False])
        u = np.ma.masked_array([[0.1, 0.2]], mask=[[False, True]])
        uv = uio.UnstructuredVelocity(
            lon=lon,
            lat=np.array([1.0, 2.0]),
            time=np.array([0.0]),
            u=u,
            v=np.zeros((1, 2)),
        )
        assert not np.ma.isMaskedArray(uv.lon)
        assert uv.u.dtype == np.float64
        assert np.isnan(uv.u[0, 1])  # mask → NaN

    def test_nan_coords_filtered_in_regular_grid(self):
        # 4 个有限点构成非退化三角 + 1 个 NaN 坐标点 (应被剔除, 不炸 qhull)
        lon = np.array([0.0, 2.0, 0.0, 2.0, np.nan])
        lat = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
        uv = uio.UnstructuredVelocity(
            lon=lon,
            lat=lat,
            time=np.array([0.0]),
            u=np.ones((1, 5)) * 0.1,
            v=np.zeros((1, 5)),
        )
        ds = uio.unstructured_to_regular_grid(
            uv, np.linspace(0, 2, 5), np.linspace(0, 1, 3)
        )
        # 不抛 qhull 错; 有有限值输出
        assert np.isfinite(ds["U"].values).any()


# ============================================================
# 4. fetch_fvcom_coops (mock netCDF4.Dataset, 无网络)
# ============================================================
class _FakeVar:
    def __init__(self, data, units=None):
        self._data = data
        if units is not None:
            self.units = units

    def __getitem__(self, idx):
        return self._data[idx]


class _FakeDataset:
    def __init__(self, lonc, latc, u, v, time_val, units):
        self.variables = {
            "lonc": _FakeVar(lonc),
            "latc": _FakeVar(latc),
            "u": _FakeVar(u),
            "v": _FakeVar(v),
            "time": _FakeVar(time_val, units=units),
        }

    def close(self):
        pass


def _fake_factory(lonc, latc, u3, v3, time_by_url, units):
    import netCDF4

    real_dataset = netCDF4.Dataset

    def factory(path, *a, **k):
        # 只对远端 OpenDAP URL 返回假数据; 本地文件 (缓存读写) 走真实 netCDF4
        if str(path).startswith("http"):
            return _FakeDataset(
                lonc, latc, u3, v3, np.array([time_by_url[path]]), units
            )
        return real_dataset(path, *a, **k)

    return factory


class TestFetch:
    def _setup(self, monkeypatch, tmp_path):
        import netCDF4

        lonc, latc = _fvcom_grid()
        u_data = _linear_u(latc)
        # (time=1, siglay=1, nele) masked array — 模拟 netCDF4 真实返回
        u3 = np.ma.masked_array(
            np.broadcast_to(u_data, (1, 1, len(lonc))).copy(), mask=False
        )
        v3 = np.ma.masked_array(np.zeros((1, 1, len(lonc))), mask=False)
        base = pd.Timestamp("2026-08-03").timestamp()
        urls = [
            fcoops.COOPS_THREDDS + "/dodsC/f000.nc",
            fcoops.COOPS_THREDDS + "/dodsC/f003.nc",
        ]
        time_by_url = {urls[0]: base + 0.0, urls[1]: base + 10800.0}
        monkeypatch.setattr(
            netCDF4,
            "Dataset",
            _fake_factory(
                lonc, latc, u3, v3, time_by_url, "seconds since 2026-08-03 00:00:00"
            ),
        )
        return urls

    def test_bbox_subset_and_stack(self, monkeypatch, tmp_path):
        urls = self._setup(monkeypatch, tmp_path)
        uv = fcoops.fetch_fvcom_coops(urls, -90.6, -89.9, 28.6, 29.4, use_cache=False)
        # bbox 内 3 列 x 3 行 = 9 单元
        assert uv.lon.shape == (9,)
        assert uv.u.shape == (2, 9)
        assert uv.time.shape == (2,)
        # 经度已归一到 [-180,180)
        assert uv.lon.min() >= -90.6 and uv.lon.max() <= -89.9
        assert uv.meta["source"] == "fvcom_coops"

    def test_time_ascending(self, monkeypatch, tmp_path):
        urls = self._setup(monkeypatch, tmp_path)
        # 故意乱序传入, 输出仍应升序
        uv = fcoops.fetch_fvcom_coops(
            list(reversed(urls)), -90.6, -89.9, 28.6, 29.4, use_cache=False
        )
        assert np.all(np.diff(uv.time) > 0)

    def test_empty_bbox_raises(self, monkeypatch, tmp_path):
        urls = self._setup(monkeypatch, tmp_path)
        with pytest.raises(RuntimeError, match="无 FVCOM 单元"):
            fcoops.fetch_fvcom_coops(urls, 0.0, 1.0, 0.0, 1.0, use_cache=False)

    def test_empty_urls_raises(self):
        with pytest.raises(RuntimeError):
            fcoops.fetch_fvcom_coops([], 0, 1, 0, 1)

    def test_cache_roundtrip(self, monkeypatch, tmp_path):
        urls = self._setup(monkeypatch, tmp_path)
        uv1 = fcoops.fetch_fvcom_coops(
            urls, -90.6, -89.9, 28.6, 29.4, cache_dir=tmp_path
        )
        # 第二次: 命中缓存 (把 netCDF4.Dataset 换成对远端 URL 抛错的,
        # 但放行本地文件读 — 证明没走网络, 只读了缓存)
        import netCDF4

        real_dataset = netCDF4.Dataset

        def _block_remote(path, *a, **k):
            if str(path).startswith("http"):
                raise AssertionError("不应再访问网络")
            return real_dataset(path, *a, **k)

        monkeypatch.setattr(netCDF4, "Dataset", _block_remote)
        uv2 = fcoops.fetch_fvcom_coops(
            urls, -90.6, -89.9, 28.6, 29.4, cache_dir=tmp_path
        )
        np.testing.assert_allclose(uv1.u, uv2.u)
        np.testing.assert_allclose(uv1.time, uv2.time)
        assert uv2.meta.get("cached") is True


# ============================================================
# 5. 一站式 → CurrentField2D
# ============================================================
class TestOneStop:
    def test_returns_current_field(self, monkeypatch):
        from flotsam_pipeline.numpy_advector import CurrentField2D

        lonc, latc = _fvcom_grid()
        lonc_n = fcoops._norm_lon(lonc)
        uv = uio.UnstructuredVelocity(
            lon=lonc_n,
            lat=latc,
            time=np.array([0.0, 3600.0]),
            u=np.tile(_linear_u(latc)[None, :], (2, 1)),
            v=np.zeros((2, len(latc))),
        )
        monkeypatch.setattr(
            fcoops, "list_coops_field_urls", lambda *a, **k: ["u1", "u2"]
        )
        monkeypatch.setattr(fcoops, "fetch_fvcom_coops", lambda *a, **k: uv)
        fld = fcoops.fetch_fvcom_coops_field(
            "NGOFS2", "20260803", -91.0, -89.0, 28.5, 29.5, resolution_deg=0.1
        )
        assert isinstance(fld, CurrentField2D)
        assert fld.U.shape[0] == 2  # 两个时刻
        assert np.isfinite(fld.U).any()


# ============================================================
# 6. 真实端到端 (网络不可达自动 skip, 仿 AI1b)
# ============================================================
class TestLiveEndToEnd:
    # CI1: NOAA THREDDS 滚动保留 ~30 天 (实测 08/03 已删, 留 08/07 起) —
    # 硬编码 20260803 曾使实况测试 5 周后静默 404-skip. 改动态昨日:
    # 服务正常时永远落在保留窗口内; 服务不可达仍如实 skip.
    def test_live_ngofs2_advect(self, tmp_path):
        from datetime import date, timedelta

        from flotsam_pipeline.numpy_advector import advect_2d

        ymd = (date.today() - timedelta(days=1)).strftime("%Y%m%d")
        try:
            urls = fcoops.list_coops_field_urls(
                "NGOFS2", ymd, cycle="t21z", kind="forecast"
            )
        except Exception as e:  # noqa: BLE001 - 网络/服务不可达 → skip
            pytest.skip(f"CO-OPS 目录不可达: {e}")

        try:
            fld = fcoops.fetch_fvcom_coops_field(
                "NGOFS2",
                ymd,
                -91.0,
                -89.5,
                28.5,
                29.5,
                cycle="t21z",
                kind="forecast",
                max_files=3,
                resolution_deg=0.02,
                cache_dir=tmp_path,
            )
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"NGOFS2 OpenDAP 不可达: {e}")

        # 场结构: 多时刻 + 有海洋覆盖
        assert fld.U.shape[0] >= 2
        coverage = float(np.isfinite(fld.U[0]).mean())
        assert coverage > 0.3, f"覆盖率过低 {coverage:.2f}"

        # 平流: 释放于密西西比三角洲口内点
        n = 12
        rng = np.random.default_rng(42)
        p0 = xr.Dataset(
            {
                "lon": ("p_id", -90.3 + rng.uniform(-0.1, 0.1, n)),
                "lat": ("p_id", 29.1 + rng.uniform(-0.1, 0.1, n)),
                "release_date": (
                    "p_id",
                    np.full(n, fld.time[0]).astype("datetime64[s]"),
                ),
                "p_id": ("p_id", np.arange(n)),
            }
        )
        out = advect_2d(
            fld,
            p0,
            start_time=float(fld.time[0]),
            dt=1800.0,
            num_timesteps=6,
            save_every=1,
        )
        # 诚实口径: 结构 + 有限位移即可, 数值不锁定 (业务场随时间变化)
        assert out.lon.shape == (n, 6)
        disp = np.sqrt(
            (out.lon.values[:, -1] - out.lon.values[:, 0]) ** 2
            + (out.lat.values[:, -1] - out.lat.values[:, 0]) ** 2
        )
        assert np.isfinite(disp).any()
