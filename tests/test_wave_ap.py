"""Wave AP 测试 — SCHISM/FVCOM 非结构网格流场接入 (unstructured_io).

ROADMAP Phase 4 "Coastal high-resolution hydrodynamics (SCHISM/FVCOM)"
的本地可完成部分: 非结构三角网格速度 → 规则 lon-lat 网格 (重心插值),
打通到 CurrentField2D / build_nested_field (W15) / advect_2d。

验证重点 (全部离线, 合成非结构场):
    1. UnstructuredVelocity 契约校验 (形状/长度);
    2. 重心插值对**线性速度场精确复现** (解析性质, 误差 < 1e-9);
    3. 凸包外查询点 → NaN (不外推, 诚实边界);
    4. SCHISM 两种布局解析 (hvel 标准 / u-v 简化) + 错误布局抛清晰错误;
    5. FVCOM 单元中心布局解析 (lonc/latc + siglay 表层);
    6. load_unstructured_nc 自动嗅探 + 显式 model;
    7. 一站式 unstructured_to_current_field → CurrentField2D 可平流;
    8. E2E: 非结构细场 → 规则化 → build_nested_field → advect_2d。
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

import flotsam_pipeline.unstructured_io as uio  # noqa: E402

T0 = float(pd.Timestamp("2024-06-01").timestamp())


# ============================================================
# 合成非结构场工厂
# ============================================================
def _tri_nodes():
    """规则节点抖动成非结构散点 (覆盖 [120,124]x[30,32])."""
    lon = np.linspace(120.0, 124.0, 21)
    lat = np.linspace(30.0, 32.0, 11)
    LON, LAT = np.meshgrid(lon, lat)
    rng = np.random.default_rng(7)
    return (
        LON.ravel() + rng.normal(0, 0.01, LON.size),
        LAT.ravel() + rng.normal(0, 0.01, LAT.size),
    )


def _linear_uv(lon, lat, a=0.05, b=0.01, c=0.03, d=0.008):
    """线性速度场 u=a+b*(lat-31), v=c+d*(lon-122) — 重心插值精确复现."""
    return a + b * (lat - 31.0), c + d * (lon - 122.0)


def _unstructured_linear(nt=3):
    lon, lat = _tri_nodes()
    u0, v0 = _linear_uv(lon, lat)
    times = T0 + np.arange(nt) * 3600.0
    u = np.repeat(u0[None, :], nt, axis=0)
    v = np.repeat(v0[None, :], nt, axis=0)
    return uio.UnstructuredVelocity(lon=lon, lat=lat, time=times, u=u, v=v)


# ============================================================
# 契约校验
# ============================================================
class TestContract:
    def test_valid(self):
        uv = _unstructured_linear()
        assert uv.u.shape == (3, len(uv.lon))

    def test_lon_lat_mismatch(self):
        with pytest.raises(ValueError, match="lon/lat"):
            uio.UnstructuredVelocity(
                lon=np.zeros(5),
                lat=np.zeros(4),
                time=np.array([T0]),
                u=np.zeros((1, 5)),
                v=np.zeros((1, 5)),
            )

    def test_uv_shape_mismatch(self):
        with pytest.raises(ValueError, match="u/v 形状"):
            uio.UnstructuredVelocity(
                lon=np.zeros(5),
                lat=np.zeros(5),
                time=np.array([T0]),
                u=np.zeros((1, 4)),
                v=np.zeros((1, 5)),
            )


# ============================================================
# 重心插值 → 规则网格
# ============================================================
class TestBarycentricInterpolation:
    def test_linear_field_exact(self):
        """线性速度场: 重心插值应精确复现 (内点误差 < 1e-9)."""
        uv = _unstructured_linear()
        lon_grid = np.linspace(120.5, 123.5, 31)
        lat_grid = np.linspace(30.3, 31.7, 15)
        ds = uio.unstructured_to_regular_grid(uv, lon_grid, lat_grid)
        GLON, GLAT = np.meshgrid(lon_grid, lat_grid)
        u_exp, v_exp = _linear_uv(GLON, GLAT)
        # 凸包内点 (留边距避免凸包边界)
        mask = np.isfinite(ds.U.values[0])
        assert mask.sum() > 0.5 * GLON.size  # 大部分格点在凸包内
        np.testing.assert_allclose(ds.U.values[0][mask], u_exp[mask], atol=1e-9)
        np.testing.assert_allclose(ds.V.values[0][mask], v_exp[mask], atol=1e-9)

    def test_outside_hull_is_nan(self):
        """凸包外查询点 → NaN (不外推)."""
        uv = _unstructured_linear()
        # 网格远超非结构场覆盖 ([120,124]x[30,32])
        lon_grid = np.linspace(130.0, 132.0, 5)
        lat_grid = np.linspace(30.5, 31.5, 5)
        ds = uio.unstructured_to_regular_grid(uv, lon_grid, lat_grid)
        assert np.isnan(ds.U.values).all()
        assert np.isnan(ds.V.values).all()

    def test_time_dim_preserved(self):
        uv = _unstructured_linear(nt=4)
        ds = uio.unstructured_to_regular_grid(
            uv, np.linspace(121, 123, 5), np.linspace(30.5, 31.5, 5)
        )
        assert ds.U.shape[0] == 4
        assert len(ds.time) == 4

    def test_regular_grid_from_bbox(self):
        uv = _unstructured_linear()
        lon, lat = uio.regular_grid_from_bbox(uv, 0.1)
        assert lon.min() <= uv.lon.min() and lon.max() >= uv.lon.max()
        assert lat.min() <= uv.lat.min() and lat.max() >= uv.lat.max()
        with pytest.raises(ValueError):
            uio.regular_grid_from_bbox(uv, 0.0)


# ============================================================
# SCHISM 解析
# ============================================================
class TestParseSchism:
    def _hvel_ds(self):
        lon, lat = _tri_nodes()
        n = len(lon)
        nt, nsig = 3, 2
        u0, v0 = _linear_uv(lon, lat)
        hvel = np.zeros((nt, nsig, n, 2))
        hvel[:, 0, :, 0] = u0[None, :]  # 表层
        hvel[:, 0, :, 1] = v0[None, :]
        hvel[:, 1, :, :] = 0.0  # 深层 (不用)
        times = pd.date_range("2024-06-01", periods=nt, freq="h").values
        return xr.Dataset(
            {
                "hvel": (("time", "sigma", "node", "two"), hvel),
                "SCHISM_hgrid_node_x": ("node", lon),
                "SCHISM_hgrid_node_y": ("node", lat),
            },
            coords={"time": times},
        )

    def test_hvel_layout_surface(self):
        uv = uio.parse_schism_velocity(self._hvel_ds())
        assert uv.meta["source"] == "schism"
        assert uv.meta["layer"] == "surface"
        assert uv.u.shape == (3, len(uv.lon))
        # 表层速度 = 线性场
        u_exp, v_exp = _linear_uv(uv.lon, uv.lat)
        np.testing.assert_allclose(uv.u[0], u_exp, atol=1e-12)

    def test_simple_uv_layout(self):
        lon, lat = _tri_nodes()
        u0, v0 = _linear_uv(lon, lat)
        times = pd.date_range("2024-06-01", periods=2, freq="h").values
        ds = xr.Dataset(
            {
                "u": (("time", "node"), np.repeat(u0[None, :], 2, axis=0)),
                "v": (("time", "node"), np.repeat(v0[None, :], 2, axis=0)),
                "lon": ("node", lon),
                "lat": ("node", lat),
            },
            coords={"time": times},
        )
        uv = uio.parse_schism_velocity(ds)
        assert uv.meta["layout"] == "u/v (node)"
        assert uv.u.shape == (2, len(lon))

    def test_missing_coords_raises(self):
        ds = xr.Dataset(
            {"hvel": (("time", "sigma", "node", "two"), np.zeros((1, 1, 3, 2)))}
        )
        with pytest.raises(ValueError, match="节点坐标"):
            uio.parse_schism_velocity(ds)

    def test_missing_velocity_raises(self):
        lon, lat = _tri_nodes()
        ds = xr.Dataset(
            {"SCHISM_hgrid_node_x": ("node", lon), "SCHISM_hgrid_node_y": ("node", lat)}
        )
        with pytest.raises(ValueError, match="速度变量"):
            uio.parse_schism_velocity(ds)


# ============================================================
# FVCOM 解析
# ============================================================
class TestParseFvcom:
    def _fvcom_ds(self, with_siglay=True):
        lon, lat = _tri_nodes()
        nele = len(lon)
        u0, v0 = _linear_uv(lon, lat)
        times = pd.date_range("2024-06-01", periods=2, freq="h").values
        if with_siglay:
            u = np.repeat(u0[None, None, :], 2, axis=0)
            u = np.repeat(u, 2, axis=1)  # (time, siglay, nele)
            v = np.repeat(v0[None, None, :], 2, axis=0)
            v = np.repeat(v, 2, axis=1)
            dims = ("time", "siglay", "nele")
        else:
            u = np.repeat(u0[None, :], 2, axis=0)
            v = np.repeat(v0[None, :], 2, axis=0)
            dims = ("time", "nele")
        return xr.Dataset(
            {
                "u": (dims, u),
                "v": (dims, v),
                "lonc": ("nele", lon),
                "latc": ("nele", lat),
            },
            coords={"time": times},
        )

    def test_element_center_surface(self):
        uv = uio.parse_fvcom_velocity(self._fvcom_ds(with_siglay=True))
        assert uv.meta["source"] == "fvcom"
        assert "siglay=0" in uv.meta["layer"]
        u_exp, _ = _linear_uv(uv.lon, uv.lat)
        np.testing.assert_allclose(uv.u[0], u_exp, atol=1e-12)

    def test_2d_layout(self):
        uv = uio.parse_fvcom_velocity(self._fvcom_ds(with_siglay=False))
        assert uv.meta["layer"] == "depth-integrated/2d"
        assert uv.u.shape == (2, len(uv.lon))

    def test_missing_lonc_raises(self):
        ds = xr.Dataset(
            {
                "u": (("time", "nele"), np.zeros((1, 3))),
                "v": (("time", "nele"), np.zeros((1, 3))),
            }
        )
        with pytest.raises(ValueError, match="lonc"):
            uio.parse_fvcom_velocity(ds)


# ============================================================
# 自动嗅探 + 一站式
# ============================================================
class TestLoadAndOneStop:
    def test_auto_detect_schism(self, tmp_path):
        lon, lat = _tri_nodes()
        u0, v0 = _linear_uv(lon, lat)
        times = pd.date_range("2024-06-01", periods=2, freq="h").values
        ds = xr.Dataset(
            {
                "u": (("time", "node"), np.repeat(u0[None, :], 2, axis=0)),
                "v": (("time", "node"), np.repeat(v0[None, :], 2, axis=0)),
                "SCHISM_hgrid_node_x": ("node", lon),
                "SCHISM_hgrid_node_y": ("node", lat),
            },
            coords={"time": times},
        )
        p = tmp_path / "schism.nc"
        ds.to_netcdf(p)
        uv = uio.load_unstructured_nc(p)  # auto → schism
        assert uv.meta["source"] == "schism"

    def test_auto_detect_fvcom(self, tmp_path):
        lon, lat = _tri_nodes()
        u0, v0 = _linear_uv(lon, lat)
        times = pd.date_range("2024-06-01", periods=2, freq="h").values
        ds = xr.Dataset(
            {
                "u": (("time", "nele"), np.repeat(u0[None, :], 2, axis=0)),
                "v": (("time", "nele"), np.repeat(v0[None, :], 2, axis=0)),
                "lonc": ("nele", lon),
                "latc": ("nele", lat),
            },
            coords={"time": times},
        )
        p = tmp_path / "fvcom.nc"
        ds.to_netcdf(p)
        uv = uio.load_unstructured_nc(p)  # auto → fvcom
        assert uv.meta["source"] == "fvcom"

    def test_auto_unknown_raises(self, tmp_path):
        ds = xr.Dataset({"foo": ("x", np.zeros(3))})
        p = tmp_path / "x.nc"
        ds.to_netcdf(p)
        with pytest.raises(ValueError, match="无法自动识别"):
            uio.load_unstructured_nc(p)

    def test_to_current_field_and_advect(self):
        """一站式: 非结构 → CurrentField2D → advect_2d 平流不崩."""
        from flotsam_pipeline.numpy_advector import (
            CurrentField2D as PipelineField,
        )
        from numpy_advector import advect_2d

        uv = _unstructured_linear(nt=25)
        field = uio.unstructured_to_current_field(uv, resolution_deg=0.05)
        assert isinstance(field, PipelineField)
        # 在凸包内释放粒子平流
        p0 = xr.Dataset(
            {
                "lon": ("p_id", np.full(10, 122.0)),
                "lat": ("p_id", np.linspace(30.5, 31.5, 10)),
                "release_date": (
                    "p_id",
                    np.full(10, pd.Timestamp(T0, unit="s").to_datetime64()),
                ),
            },
            coords={"p_id": np.arange(10, dtype=np.int64)},
        )
        out = advect_2d(
            field=field,
            p0=p0,
            start_time=T0,
            dt=1800.0,
            num_timesteps=12,
            save_every=12,
            seed=42,
        )
        assert np.isfinite(out.lon.values).all()
        # 东向流 u≈0.05 → 终点经度应东移
        assert (out.lon.values[:, -1] > 122.0).all()

    def test_requires_grid_or_resolution(self):
        uv = _unstructured_linear()
        with pytest.raises(ValueError, match="resolution_deg"):
            uio.unstructured_to_current_field(uv)


# ============================================================
# E2E: 非结构细场 → 规则化 → build_nested_field (W15)
# ============================================================
class TestNestingIntegration:
    def _coarse_field(self):
        """粗背景场 (均匀东向 0.03)."""
        lon = np.linspace(119.0, 125.0, 31)
        lat = np.linspace(29.0, 33.0, 21)
        times = pd.date_range("2024-06-01", periods=25, freq="h").values
        LON, LAT = np.meshgrid(lon, lat)
        ds = xr.Dataset(
            {
                "U": (
                    ("lat", "lon", "time"),
                    np.repeat(np.full_like(LON, 0.03)[:, :, None], 25, axis=2),
                ),
                "V": (
                    ("lat", "lon", "time"),
                    np.repeat(np.zeros_like(LON)[:, :, None], 25, axis=2),
                ),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        return CurrentField2D(ds)

    def test_unstructured_fine_into_nesting(self):
        """非结构细场规则化后能进 build_nested_field, 内部≈细场."""
        from flotsam_pipeline.nesting import build_nested_field

        uv = _unstructured_linear(nt=25)  # 细场: 线性剪切
        fine = uio.unstructured_to_current_field(uv, resolution_deg=0.05)
        coarse = self._coarse_field()
        nested_ds = build_nested_field(coarse, fine)
        nested = CurrentField2D(nested_ds)
        # 细域内部 (远离边界) 应接近细场线性值, 而非粗场 0.03
        mid_lon, mid_lat = 122.0, 31.0
        u_mid, v_mid = nested.sample_uv(
            np.array([mid_lon]), np.array([mid_lat]), np.array([float(nested.time[0])])
        )
        u_exp, _ = _linear_uv(mid_lon, mid_lat)
        assert abs(u_mid[0] - u_exp) < 0.01  # 内部贴近细场
