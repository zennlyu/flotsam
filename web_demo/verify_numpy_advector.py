"""
验证 numpy_advector 的正确性, 并跑端到端仿真.
1. 单元测试: 与 ADVECT 官方测试 (test_circular_drift) 相同的旋转场, 验证 Taylor2 不外旋
2. 端到端: 用真实 ECCO 数据跑 100 粒子 × 18 天
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# 让脚本能找到模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from flotsam_pipeline.numpy_advector import (
    CurrentField2D,
    XorshiftRNG,
    advect_2d,
    eulerian_displacement_2d,
    taylor2_displacement_2d,
)
from web_demo.run_pipeline import load_and_align_currents


# ============================================================
# 正确性测试: 旋转场 (移植自 tests/integration_tests/test_circular_drift.py)
# ============================================================
def make_circular_field():
    """构造纯旋转速度场: V = (-y, x) / r. 移植自 test_circular_drift.py:21-31"""
    nx = 40
    lon = np.linspace(-0.02, 0.02, nx * 2)
    lat = np.linspace(-0.01, 0.01, nx)
    LON, LAT = np.meshgrid(lon, lat)
    mag = np.sqrt(LON**2 + LAT**2)
    U = np.divide(-LAT, mag, out=np.zeros_like(LON), where=mag != 0)
    V = np.divide(LON, mag, out=np.zeros_like(LON), where=mag != 0)
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], U[:, :, np.newaxis]),
            "V": (["lat", "lon", "time"], V[:, :, np.newaxis]),
        },
        coords={
            "lon": lon,
            "lat": lat,
            "time": [np.datetime64("2000-01-01")],
        },
    )
    return ds, lon, lat


def test_circular_drift_numpy():
    """验证 Taylor2 在旋转场中保持半径, Euler 会外旋. 与 ADVECT 官方测试一致."""
    print("=" * 60)
    print("测试 1: 旋转场正确性 (对照 test_circular_drift.py)")
    print("=" * 60)

    ds, lon, lat = make_circular_field()
    field = CurrentField2D(ds)

    initial_radius = 0.005
    p0 = pd.DataFrame(
        {
            "p_id": [0],
            "lon": [0],
            "lat": [initial_radius],
            "release_date": [np.datetime64("2000-01-01")],
        }
    )
    p0 = xr.Dataset(p0.set_index("p_id"))

    dt_seconds = 30
    time_steps = 720  # 6 小时

    # Taylor2
    taylor = advect_2d(
        field=field,
        p0=p0,
        start_time=np.datetime64("2000-01-01")
        .astype("datetime64[s]")
        .astype(np.float64),
        dt=dt_seconds,
        num_timesteps=time_steps,
        save_every=1,
        advection_scheme="taylor2",
        eddy_diffusivity=0,
    )
    # Euler
    euler = advect_2d(
        field=field,
        p0=p0,
        start_time=np.datetime64("2000-01-01")
        .astype("datetime64[s]")
        .astype(np.float64),
        dt=dt_seconds,
        num_timesteps=time_steps,
        save_every=1,
        advection_scheme="eulerian",
        eddy_diffusivity=0,
    )

    # Taylor2 平均半径应保持在 5% 内
    taylor_r = np.sqrt(taylor.lon**2 + taylor.lat**2)
    euler_r = np.sqrt(euler.lon**2 + euler.lat**2)

    taylor_mean_r = float(taylor_r.mean())
    euler_final_r = float(euler_r.isel(time=-1))

    print(f"  初始半径: {initial_radius}")
    print(
        f"  Taylor2 平均半径: {taylor_mean_r:.6f} (偏差 {abs(taylor_mean_r - initial_radius)/initial_radius*100:.2f}%)"
    )
    print(
        f"  Euler 最终半径:   {euler_final_r:.6f} (放大 {euler_final_r/initial_radius:.2f}x)"
    )

    # 断言 (与 ADVECT 官方测试一致: rtol=0.05)
    assert (
        abs(taylor_mean_r - initial_radius) / initial_radius < 0.05
    ), "Taylor2 应保持半径"
    assert euler_final_r > initial_radius * 1.5, "Euler 应外旋"
    print("  ✅ Taylor2 保持半径, Euler 外旋 — 与 ADVECT 官方测试一致")


# ============================================================
# RNG 单元测试
# ============================================================
def test_rng():
    """验证 xorshift RNG 的统计性质."""
    print()
    print("=" * 60)
    print("测试 2: RNG 统计性质")
    print("=" * 60)
    rng = XorshiftRNG(n_particles=10000, seed=42)
    # 采样多轮, 让 state 充分混合 (xorshift32 前几轮相关性较高)
    samples = []
    for _ in range(100):
        samples.append(rng.random_normal(0, 1))
    samples = np.concatenate(samples)
    print(
        f"  正态分布: mean={samples.mean():.4f} (应~0), std={samples.std():.4f} (应~1)"
    )
    assert abs(samples.mean()) < 0.05
    assert abs(samples.std() - 1) < 0.1
    print("  ✅ RNG 统计正确")


# ============================================================
# 端到端: 真实 ECCO 数据
# ============================================================
def run_ecco_simulation():
    print()
    print("=" * 60)
    print("端到端: 真实 ECCO 数据仿真")
    print("=" * 60)

    output_dir = Path(__file__).parent.parent / "simulation_output"
    output_dir.mkdir(exist_ok=True)

    # 加载并对齐海流 (复用 run_pipeline 的逻辑)
    currents = load_and_align_currents()
    field = CurrentField2D(currents)

    # 模拟用户在北太平洋垃圾带丢垃圾
    DROP_LAT = 35.0
    DROP_LON = -150.0
    N_PARTICLES = 200
    SPREAD_DEG = 0.2
    RELEASE = np.datetime64("2015-01-10")
    SIM_DAYS = 18
    DT_HOURS = 1

    print(f"\n  释放点: ({DROP_LAT}°N, {DROP_LON}°E)")
    print(f"  粒子数: {N_PARTICLES} (概率云, 扩散 {SPREAD_DEG}°)")
    print(f"  仿真: {SIM_DAYS} 天, 步长 {DT_HOURS}h")

    # 创建 sourcefile
    rng = np.random.default_rng(42)
    p0 = pd.DataFrame(
        {
            "p_id": np.arange(N_PARTICLES),
            "lon": DROP_LON + rng.uniform(-SPREAD_DEG, SPREAD_DEG, N_PARTICLES),
            "lat": DROP_LAT + rng.uniform(-SPREAD_DEG, SPREAD_DEG, N_PARTICLES),
            "release_date": [RELEASE] * N_PARTICLES,
        }
    )
    p0 = xr.Dataset(p0.set_index("p_id"))

    # 跑仿真
    import time

    t0 = time.time()
    result = advect_2d(
        field=field,
        p0=p0,
        start_time=RELEASE.astype("datetime64[s]").astype(np.float64),
        dt=DT_HOURS * 3600,
        num_timesteps=SIM_DAYS * 24,
        save_every=6,
        advection_scheme="taylor2",
        eddy_diffusivity=10.0,
        seed=42,
    )
    elapsed = time.time() - t0
    print(f"\n  ⏱️  仿真耗时: {elapsed:.2f}s ({N_PARTICLES} 粒子 × {SIM_DAYS} 天)")

    # 统计
    final = result.isel(time=-1)
    valid = ~np.isnan(final.lon.values)
    print(f"  有效终点粒子: {valid.sum()}/{N_PARTICLES}")
    if valid.sum() > 0:
        print(
            f"  终点经度范围: {final.lon.values[valid].min():.2f} ~ {final.lon.values[valid].max():.2f}"
        )
        print(
            f"  终点纬度范围: {final.lat.values[valid].min():.2f} ~ {final.lat.values[valid].max():.2f}"
        )
        print(f"  经度漂移均值: {final.lon.values[valid].mean() - DROP_LON:.2f}°")
        print(f"  纬度漂移均值: {final.lat.values[valid].mean() - DROP_LAT:.2f}°")

    # 可视化
    print("\n  生成轨迹图...")
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        has_cartopy = True
    except ImportError:
        has_cartopy = False

    if has_cartopy:
        fig, axes = plt.subplots(
            1, 2, figsize=(16, 6), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        for ax, (mode, title) in zip(axes, [("traj", "轨迹"), ("density", "终点密度")]):
            ax.add_feature(cfeature.LAND, facecolor="lightgray")
            ax.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.3)
            ax.coastlines(resolution="110m")
            ax.gridlines(draw_labels=True)
            ax.set_extent([DROP_LON - 30, DROP_LON + 30, DROP_LAT - 20, DROP_LAT + 20])

            if mode == "traj":
                for pid in result.p_id.values[:50]:
                    traj = result.sel(p_id=pid)
                    ax.plot(
                        traj.lon,
                        traj.lat,
                        "-",
                        linewidth=0.4,
                        alpha=0.4,
                        transform=ccrs.PlateCarree(),
                    )
                ax.plot(
                    DROP_LON,
                    DROP_LAT,
                    "g^",
                    markersize=10,
                    transform=ccrs.PlateCarree(),
                    label="释放点",
                )
                ax.legend()
            else:
                final = result.isel(time=-1)
                valid = ~np.isnan(final.lon.values)
                ax.scatter(
                    final.lon.values[valid],
                    final.lat.values[valid],
                    c="red",
                    s=8,
                    alpha=0.5,
                    transform=ccrs.PlateCarree(),
                )
                ax.plot(
                    DROP_LON,
                    DROP_LAT,
                    "g^",
                    markersize=10,
                    transform=ccrs.PlateCarree(),
                    label="释放点",
                )
                ax.legend()
            ax.set_title(title)

        plt.tight_layout()
        out_plot = output_dir / "numpy_trajectory.png"
        plt.savefig(out_plot, dpi=150, bbox_inches="tight")
        print(f"  📊 轨迹图: {out_plot}")
        plt.close()
    else:
        print("  (cartopy 未安装, 跳过地图)")


def main():
    test_rng()
    test_circular_drift_numpy()
    run_ecco_simulation()
    print()
    print("=" * 60)
    print("✅ 全部完成! numpy 重写验证通过, 精度与 ADVECT 一致 (double, Taylor2)")
    print("=" * 60)


if __name__ == "__main__":
    main()
