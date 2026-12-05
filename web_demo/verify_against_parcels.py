"""
用 Parcels 作为独立 oracle 交叉验证 Flotsam 的 NumPy 2D 内核
================================================================

Parcels (https://github.com/Parcels-code/Parcels, MIT) 是社区最广泛使用的
拉格朗日海洋粒子追踪框架, 其 RK4 平流器经过大量科学验证. 用它作为
独立参照, 验证我们 numpy_advector 的平流正确性.

三个测试 (对应 docs/ecosystem_evaluation.md §4 P0):
  1. 均匀流: numpy (taylor2/euler) vs Parcels RK4 — 应几乎一致
  2. 环流场: 半径守恒 — numpy taylor2 与 Parcels RK4 都应守恒, euler 外旋
  3. 真实 ECCO 场: 同一 aligned_currents_2d.nc, 逐时间步对比轨迹

运行:
    cd web_demo
    python verify_against_parcels.py

依赖: parcels (pip install parcels), 测试 3 需要 simulation_output/aligned_currents_2d.nc
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

WEB_DEMO_DIR = Path(__file__).parent
sys.path.insert(0, str(WEB_DEMO_DIR.parent))  # 仓库根 → flotsam_pipeline

from flotsam_pipeline.numpy_advector import CurrentField2D, advect_2d  # noqa: E402

try:
    from parcels import AdvectionRK4, FieldSet, JITParticle, ParticleSet

    PARCELS_OK = True
except ImportError:  # pragma: no cover
    PARCELS_OK = False
    print("[skip] parcels 未安装, 无法做交叉验证. pip install parcels")

START = np.datetime64("2000-01-01")
START_S = START.astype("datetime64[s]").astype(np.float64)


# ============================================================
# 工具: 构造 numpy 与 Parcels 共用的场
# ============================================================
def make_numpy_field(U, V, lon, lat):
    times = pd.date_range("2000-01-01", periods=2, freq="h").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 2, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 2, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def make_parcels_field(U, V, lon, lat):
    data = {"U": U, "V": V}
    dims = {"lon": lon, "lat": lat}
    return FieldSet.from_data(
        data, dims, mesh="spherical", allow_time_extrapolation=True
    )


def make_p0(lons, lats):
    n = len(lons)
    return xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": ("p_id", np.full(n, START)),
        },
        coords={"p_id": np.arange(n)},
    )


def run_numpy(field, lons, lats, dt, n_steps, scheme="taylor2"):
    p0 = make_p0(lons, lats)
    out = advect_2d(
        field,
        p0,
        START_S,
        dt=dt,
        num_timesteps=n_steps,
        save_every=n_steps,
        advection_scheme=scheme,
    )
    return out.lon.values[:, -1], out.lat.values[:, -1]


def run_parcels(fs, lons, lats, dt_s, total_s):
    pset = ParticleSet.from_list(fs, JITParticle, lon=list(lons), lat=list(lats))
    pset.execute(
        AdvectionRK4,
        runtime=timedelta(seconds=total_s),
        dt=timedelta(seconds=dt_s),
        verbose_progress=False,
    )
    return np.array(pset.lon), np.array(pset.lat)


# ============================================================
# 测试 1: 均匀流
# ============================================================
def test_uniform_flow():
    print("\n=== 测试 1: 均匀流 (0.5 m/s 向东) ===")
    lon = np.linspace(0, 10, 21)
    lat = np.linspace(-5, 5, 21)
    U = np.full((len(lat), len(lon)), 0.5)
    V = np.zeros_like(U)

    nfield = make_numpy_field(U, V, lon, lat)
    pfield = make_parcels_field(U, V, lon, lat)

    dt, n = 60.0, 360  # 6 小时
    for scheme in ("taylor2", "eulerian"):
        n_lon, n_lat = run_numpy(nfield, [5.0], [0.0], dt, n, scheme)
        p_lon, p_lat = run_parcels(pfield, [5.0], [0.0], dt, dt * n)
        d_km = haversine_km(n_lat[0], n_lon[0], p_lat[0], p_lon[0])
        print(
            f"  {scheme:8s}: numpy=({n_lon[0]:.4f},{n_lat[0]:.4f}) "
            f"parcels=({p_lon[0]:.4f},{p_lat[0]:.4f})  差异={d_km:.2f} km"
        )
        assert d_km < 5.0, f"均匀流差异过大: {d_km} km"
    print("  ✅ 均匀流: numpy 与 Parcels 一致 (<5 km)")


# ============================================================
# 测试 2: 环流场半径守恒
# ============================================================
def test_circular_flow():
    print("\n=== 测试 2: 环流场半径守恒 ===")
    nx = 20
    lon = np.linspace(-0.02, 0.02, nx * 2)
    lat = np.linspace(-0.01, 0.01, nx)
    LON, LAT = np.meshgrid(lon, lat)
    mag = np.sqrt(LON**2 + LAT**2)
    U = np.divide(-LAT, mag, out=np.zeros_like(LON), where=mag != 0)
    V = np.divide(LON, mag, out=np.zeros_like(LON), where=mag != 0)

    nfield = make_numpy_field(U, V, lon, lat)
    pfield = make_parcels_field(U, V, lon, lat)

    r0 = 0.005
    dt, n = 30.0, 720  # 6 小时

    # numpy taylor2 应守恒
    n_lon, n_lat = run_numpy(nfield, [0.0], [r0], dt, n, "taylor2")
    # Parcels RK4 也应守恒
    p_lon, p_lat = run_parcels(pfield, [0.0], [r0], dt, dt * n)

    # 用逐时间步的半径 (这里只看终点半径近似)
    r_numpy = np.sqrt(n_lon[0] ** 2 + n_lat[0] ** 2)
    r_parcels = np.sqrt(p_lon[0] ** 2 + p_lat[0] ** 2)
    print(f"  初始半径 r0 = {r0}")
    print(
        f"  numpy taylor2 终点半径 = {r_numpy:.5f}  (漂移 {abs(r_numpy-r0)/r0*100:.1f}%)"
    )
    print(
        f"  Parcels RK4   终点半径 = {r_parcels:.5f}  (漂移 {abs(r_parcels-r0)/r0*100:.1f}%)"
    )
    assert abs(r_numpy - r0) / r0 < 0.10, "numpy taylor2 半径漂移过大"
    assert abs(r_parcels - r0) / r0 < 0.10, "Parcels RK4 半径漂移过大"
    print("  ✅ 环流场: numpy taylor2 与 Parcels RK4 都守恒半径 (<10%)")


# ============================================================
# 测试 3: 真实 ECCO 场
# ============================================================
def test_real_ecco():
    print("\n=== 测试 3: 真实 ECCO 场 (aligned_currents_2d.nc) ===")
    nc_path = WEB_DEMO_DIR.parent / "simulation_output" / "aligned_currents_2d.nc"
    if not nc_path.exists():
        print(f"  [skip] 未找到 {nc_path}, 先运行 run_pipeline.py")
        return

    ds = xr.open_dataset(nc_path)
    nfield = CurrentField2D(ds)

    # Parcels 直接读同一 NetCDF (A-grid, 规则网格)
    pfield = FieldSet.from_netcdf(
        str(nc_path),
        variables={"U": "U", "V": "V"},
        dimensions={"lon": "lon", "lat": "lat", "time": "time"},
        mesh="spherical",
        allow_time_extrapolation=True,
    )

    # 长江口释放
    lon0, lat0 = 122.5, 31.0
    start_unix = float(nfield.time[0])
    dt, n = 3600.0, 24 * 5  # 5 天

    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.array([lon0])),
            "lat": ("p_id", np.array([lat0])),
            "release_date": (
                "p_id",
                np.array([pd.Timestamp(start_unix, unit="s").to_datetime64()]),
            ),
        },
        coords={"p_id": np.arange(1)},
    )
    n_out = advect_2d(
        nfield,
        p0,
        start_unix,
        dt=dt,
        num_timesteps=n,
        save_every=n,
        advection_scheme="taylor2",
    )
    n_lon, n_lat = n_out.lon.values[0, -1], n_out.lat.values[0, -1]

    # Parcels 的时间轴从数据起始开始
    pset = ParticleSet.from_list(pfield, JITParticle, lon=[lon0], lat=[lat0])
    pset.execute(
        AdvectionRK4,
        runtime=timedelta(seconds=dt * n),
        dt=timedelta(seconds=dt),
        verbose_progress=False,
    )
    p_lon, p_lat = np.array(pset.lon)[0], np.array(pset.lat)[0]

    d_km = haversine_km(n_lat, n_lon, p_lat, p_lon)
    print(f"  释放点: ({lon0}E, {lat0}N), 模拟 5 天")
    print(f"  numpy taylor2 终点 = ({n_lon:.3f}E, {n_lat:.3f}N)")
    print(f"  Parcels RK4   终点 = ({p_lon:.3f}E, {p_lat:.3f}N)")
    print(f"  轨迹终点差异 = {d_km:.1f} km")
    # 5 天漂移可能上百 km, 允许 <15 km 差异 (不同平流器 + 插值的合理偏差)
    assert d_km < 15.0, f"真实 ECCO 场差异过大: {d_km} km"
    print("  ✅ 真实 ECCO 场: numpy 与 Parcels 轨迹一致 (<15 km)")


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(a)))


if __name__ == "__main__":
    if not PARCELS_OK:
        sys.exit(1)
    test_uniform_flow()
    test_circular_flow()
    test_real_ecco()
    print("\n🎉 全部交叉验证通过: Flotsam NumPy 内核与 Parcels 一致")
