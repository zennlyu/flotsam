"""Wave AJ 测试 — plasticparcels 内核移植 (AJ1) + CMEMS GLORYS12 接入 (AJ2).

AJ1: Leeway 风滑形式移植自 plasticparcels.kernels.WindageDrift (MIT,
允许直接复用, 已在 README Attribution 声明):
    u_obj = u_c + C_w * (u_w - u_c)
与既有 additive 形式 (dx += C_w*u_w*dt) 的区别: 风滑作用在"风减流"
的相对速度上 — 无风时物体以 (1-C_w)×流速漂移 (部分浸没物体比水慢),
而非原速. 默认保持 additive (回归保护), opt-in 切换.

AJ2: CMEMS GLORYS12 (001_030) 流场接入 — copernicusmarine 工具箱
懒加载; 归一化逻辑 (uo/vo→U/V, [0,360)→[-180,180), 表层切片) 离线可测;
真实拉取需免费注册账号, 无凭据自动 skip.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D, advect_2d  # noqa: E402

T0 = float(pd.Timestamp("2024-06-01").timestamp())


def _uniform_field(u=0.10, v=0.0):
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


def _run(field, wind_uv_fn=None, windage=0.0, wind_slip_form="additive"):
    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.array([122.0])),
            "lat": ("p_id", np.array([31.0])),
            "release_date": (
                "p_id",
                np.full(1, pd.Timestamp(T0, unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(1, dtype=np.int64)},
    )
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=T0,
        dt=600.0,
        num_timesteps=int(12 * 3600 / 600),
        save_every=int(12 * 3600 / 600),
        advection_scheme="taylor2",
        seed=42,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        wind_slip_form=wind_slip_form,
    )
    return float(out.lon.values[0, -1]), float(out.lat.values[0, -1])


class TestLeewaySlipForm:
    """AJ1: plasticparcels WindageDrift 的 Leeway 形式移植."""

    @staticmethod
    def _const_wind(u, v):
        def fn(lat, lon, t):
            return (
                np.full_like(np.atleast_1d(lat).astype(float), u),
                np.full_like(np.atleast_1d(lon).astype(float), v),
            )

        return fn

    def test_default_is_additive_legacy(self):
        """默认形式 = 旧行为: 与显式 additive 完全一致 (回归保护)."""
        field = _uniform_field()
        kw = dict(windage=0.02, wind_uv_fn=self._const_wind(5.0, 0.0))
        x_def, y_def = _run(field, **kw)
        x_add, y_add = _run(field, **kw, wind_slip_form="additive")
        assert (x_def, y_def) == (x_add, y_add)

    def test_zero_wind_scales_down_by_one_minus_w(self):
        """无风: leeway 终点位移 = (1−C_w) × 纯流位移 (线性场解析精确).

        物理: 部分浸没物体的速度介于水速与风速(=0)之间.
        """
        w = 0.02
        x_pure, _ = _run(_uniform_field(), windage=0.0)
        x_leeway, _ = _run(
            _uniform_field(),
            windage=w,
            wind_uv_fn=self._const_wind(0.0, 0.0),
            wind_slip_form="leeway",
        )
        disp_pure = x_pure - 122.0
        disp_leeway = x_leeway - 122.0
        assert disp_leeway == pytest.approx((1.0 - w) * disp_pure, rel=1e-6)

    def test_strong_wind_weak_current_approximates_additive(self):
        """强风弱流: leeway ≈ additive (差二阶小量, 相对差 < 2%)."""
        field = _uniform_field(u=0.05)
        kw = dict(windage=0.02, wind_uv_fn=self._const_wind(15.0, 3.0))
        x_add, _ = _run(field, **kw, wind_slip_form="additive")
        x_lew, _ = _run(field, **kw, wind_slip_form="leeway")
        assert abs(x_lew - x_add) / abs(x_add - 122.0) < 0.02

    def test_invalid_form_rejected(self):
        with pytest.raises(ValueError, match="wind_slip_form"):
            _run(
                _uniform_field(),
                windage=0.01,
                wind_uv_fn=self._const_wind(5.0, 0.0),
                wind_slip_form="bogus",
            )

    def test_no_wind_fn_unaffected(self):
        """不传风函数时两种形式等价 (分支未激活)."""
        field = _uniform_field()
        assert _run(field, windage=0.02) == _run(
            field, windage=0.02, wind_slip_form="leeway"
        )


# ============================================================
# AJ2 — CMEMS GLORYS12
# ============================================================


class TestGlorysNormalize:
    """归一化逻辑离线可测: uo/vo→U/V, [0,360)→[-180,180), 深度表层切片."""

    @staticmethod
    def _glorys_like_ds():
        lon = np.arange(118.0, 126.0, 0.25)  # [0,360) 约定, 32 格
        lat = np.array([28.0, 29.0, 30.0, 31.0])  # 升序
        depth = np.array([0.49, 1.5, 5.0])  # 表层在前
        times = pd.date_range("2024-06-01", periods=4, freq="D").values
        uo = np.stack(
            [0.10 + 0.001 * k * np.ones((len(lat), len(lon))) for k in range(4)],
            axis=0,
        )[:, :, :, None]
        uo = np.repeat(uo, len(depth), axis=3)  # (time,lat,lon,depth)
        vo = np.full_like(uo, 0.02)
        ds = xr.Dataset(
            {
                "uo": (("time", "lat", "lon", "depth"), uo),
                "vo": (("time", "lat", "lon", "depth"), vo),
            },
            coords={"time": times, "lat": lat, "lon": lon, "depth": depth},
        )
        return ds

    def test_normalize_renames_and_slices_surface(self):
        from flotsam_pipeline.cmems_currents import normalize_glorys

        out = normalize_glorys(self._glorys_like_ds())
        assert {"U", "V"} <= set(out.data_vars)
        assert set(out.U.dims) == {"time", "lat", "lon"}
        assert "depth" not in out.dims
        # 数值保真: 表层切片后与输入一致 (该经度段本已升序, 重排恒等)
        np.testing.assert_allclose(
            out.U.values, self._glorys_like_ds().uo.isel(depth=0).values
        )

    def test_normalize_lon_convention(self):
        from flotsam_pipeline.cmems_currents import normalize_glorys

        out = normalize_glorys(self._glorys_like_ds())
        lon = out.lon.values
        assert lon.min() >= -180.0 and lon.max() < 180.0
        assert np.all(np.diff(lon) > 0)  # 升序
        assert ((lon > 122.0) & (lon < 123.0)).sum() > 0

    def test_normalize_output_feeds_kernel(self):
        """归一化产物可直接构造 CurrentField2D 并积分 (端到端冒烟)."""
        from flotsam_pipeline.cmems_currents import normalize_glorys

        field = CurrentField2D(normalize_glorys(self._glorys_like_ds()))
        x, _ = _run(field)
        # u≈0.1 m/s × 12h ≈ 4.3 km ≈ 0.039°
        assert x == pytest.approx(122.0 + 0.039, abs=0.01)


class TestGlorysLiveFetch:
    """真实 CMEMS 拉取 — 需 copernicusmarine 安装 + 免费账号登录; 否则 skip."""

    def test_live_glorys_small_window(self):
        try:
            import copernicusmarine  # noqa: F401
        except ImportError:
            pytest.skip("copernicusmarine 未安装")
        from flotsam_pipeline.cmems_currents import fetch_glorys_currents

        # GLORYS my 是再分析存档 (止于 2024-12), 不是近实时产品 —
        # 用与浮标验证战役同口径的历史窗口 (2024-06)
        start = pd.Timestamp("2024-06-01", tz="UTC").timestamp()
        try:
            ds = fetch_glorys_currents(
                121.0,
                123.0,
                30.0,
                32.0,
                start_unix=start,
                duration_h=48.0,
            )
        except RuntimeError as e:
            pytest.skip(f"CMEMS 不可用 (未登录/配额/服务异常): {e}")
        from flotsam_pipeline.numpy_advector import CurrentField2D

        fld = CurrentField2D(ds)
        assert np.isfinite(fld.U).any()
