"""
端到端验证: 从 ECCO 原始数据到单粒子漂移轨迹可视化
用途: 验证 "用户在地图上丢一个垃圾 → 看它漂去哪" 的核心流程

数据问题: EVEL/NVEL 时间戳不重叠, 需要插值到共同时间网格
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ADVECTOR.run_advector_2D import run_advector_2D

DATA_DIR = Path(__file__).parent.parent / "ocean data" / "unmasked"
OUTPUT_DIR = Path(__file__).parent.parent / "simulation_output"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_and_align_currents():
    """加载 EVEL/NVEL, 插值到共同日时间网格, 提取表面层, 重命名为 ADVECT 格式"""
    print("=" * 60)
    print("步骤 1: 加载并对齐海流数据")
    print("=" * 60)

    # 分别打开 EVEL 和 NVEL (parallel=True 在 M1 上会段错误, 用串行加载)
    print("  加载 EVEL (东向流速)...")
    u_ds = xr.open_mfdataset(
        str(DATA_DIR / "EVEL_2015*.nc"),
        data_vars="minimal",
        parallel=False,
        chunks=None,
    )
    print("  加载 NVEL (北向流速)...")
    v_ds = xr.open_mfdataset(
        str(DATA_DIR / "NVEL_2015*.nc"),
        data_vars="minimal",
        parallel=False,
        chunks=None,
    )

    print(
        f"  EVEL 时间点: {len(u_ds.time)} 个, {str(u_ds.time.values[0])[:10]} ~ {str(u_ds.time.values[-1])[:10]}"
    )
    print(
        f"  NVEL 时间点: {len(v_ds.time)} 个, {str(v_ds.time.values[0])[:10]} ~ {str(v_ds.time.values[-1])[:10]}"
    )

    # 找共同时间范围
    t_start = max(u_ds.time.values[0], v_ds.time.values[0])
    t_end = min(u_ds.time.values[-1], v_ds.time.values[-1])
    print(f"  共同时间范围: {str(t_start)[:10]} ~ {str(t_end)[:10]}")

    # 构建每日时间网格
    common_time = pd.date_range(start=t_start, end=t_end, freq="D")
    print(f"  插值到 {len(common_time)} 个日时间点")

    # 插值 U 和 V 到共同时间网格
    print("  插值 EVEL 到共同时间网格...")
    u_interp = u_ds.interp(time=common_time)
    print("  插值 NVEL 到共同时间网格...")
    v_interp = v_ds.interp(time=common_time)

    # 合并
    print("  合并 U/V...")
    currents = xr.merge([u_interp, v_interp], combine_attrs="override")

    # 重命名为 ADVECT 期望的变量名
    currents = currents.rename(
        {"longitude": "lon", "latitude": "lat", "EVEL": "U", "NVEL": "V"}
    )

    # 2D 仿真: 提取表面层 (depth 最近 0 的层)
    print("  提取表面层 (depth=0)...")
    if "Z" in currents.dims:
        currents = currents.sel(Z=0, method="nearest").drop_vars("Z")
    if "depth" in currents.dims:
        currents = currents.sel(depth=0, method="nearest").drop_vars("depth")

    print(f"  最终数据集: {currents.dims}")
    print(f"  变量: {list(currents.data_vars)}")
    return currents


def create_single_particle_sourcefile(
    lat: float, lon: float, release_date: datetime, out_path: Path
):
    """创建单粒子 sourcefile (模拟用户在地图上丢一个垃圾)"""
    print("=" * 60)
    print(f"步骤 2: 创建单粒子 sourcefile (用户点击位置)")
    print("=" * 60)
    print(f"  释放位置: lat={lat}, lon={lon}")
    print(f"  释放时间: {release_date}")

    p0 = pd.DataFrame(
        {
            "p_id": [0],
            "lon": [lon],
            "lat": [lat],
            "release_date": [np.datetime64(release_date)],
        }
    )
    ds = xr.Dataset(p0.set_index("p_id"))
    ds.attrs["title"] = "Single particle sourcefile for website demo"
    ds.to_netcdf(out_path)
    print(f"  保存到: {out_path}")


def create_multi_particle_sourcefile(
    center_lat: float,
    center_lon: float,
    release_date: datetime,
    out_path: Path,
    n_particles: int = 100,
    spread_deg: float = 0.1,
):
    """创建多粒子 sourcefile (在点击点周围撒粒子, 形成概率云)"""
    print("=" * 60)
    print(f"步骤 2: 创建多粒子 sourcefile (概率云, {n_particles} 个粒子)")
    print("=" * 60)
    print(f"  中心位置: lat={center_lat}, lon={center_lon}")
    print(f"  扩散半径: {spread_deg}° (~{spread_deg * 111:.0f} km)")

    rng = np.random.default_rng(42)
    lats = center_lat + rng.uniform(-spread_deg, spread_deg, n_particles)
    lons = center_lon + rng.uniform(-spread_deg, spread_deg, n_particles)

    p0 = pd.DataFrame(
        {
            "p_id": np.arange(n_particles),
            "lon": lons,
            "lat": lats,
            "release_date": [np.datetime64(release_date)] * n_particles,
        }
    )
    ds = xr.Dataset(p0.set_index("p_id"))
    ds.attrs["title"] = (
        f"Multi-particle sourcefile ({n_particles} particles) for website demo"
    )
    ds.to_netcdf(out_path)
    print(f"  保存到: {out_path}")


def preprocess_for_advector(currents: xr.Dataset) -> xr.Dataset:
    """ADVECT preprocessor: 确保变量名和维度符合要求"""
    # open_2d_currents 内部会处理 depth 提取, 但我们已经提取了, 所以这里直接返回
    return currents


def run_simulation(
    sourcefile_path: Path,
    currents: xr.Dataset,
    advection_start: datetime,
    num_days: int,
    eddy_diffusivity: float = 10.0,
):
    """运行 ADVECT 2D 仿真"""
    print("=" * 60)
    print(f"步骤 3: 运行 2D 平流仿真 ({num_days} 天)")
    print("=" * 60)

    # 把对齐后的 currents 保存为临时 netcdf, 让 ADVECT 通过文件路径加载
    currents_cache = OUTPUT_DIR / "aligned_currents_2d.nc"
    print(f"  缓存对齐后的海流数据到: {currents_cache}")
    currents.to_netcdf(currents_cache)

    out_dir = OUTPUT_DIR / sourcefile_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    out_paths = run_advector_2D(
        sourcefile_path=str(sourcefile_path),
        output_directory=str(out_dir),
        u_water_path=str(currents_cache),
        v_water_path=str(currents_cache),  # 同一个文件含 U 和 V
        advection_start_date=advection_start,
        timestep=timedelta(hours=1),
        num_timesteps=24 * num_days,
        eddy_diffusivity=eddy_diffusivity,
        advection_scheme="taylor2",
        save_period=6,  # 每 6 小时保存一次
        memory_utilization=0.4,
        opencl_device=(0,),  # 跳过交互式设备选择, 直接用平台 0
        show_progress_bar=True,
        water_preprocessor=preprocess_for_advector,
        overwrite_existing_files=True,
    )
    print(f"  输出文件: {out_paths}")
    return out_paths


def plot_trajectory(out_paths, title_suffix=""):
    """可视化轨迹"""
    print("=" * 60)
    print("步骤 4: 可视化轨迹")
    print("=" * 60)

    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ds = xr.open_dataset(out_paths[0])
    print(f"  加载轨迹数据: {len(ds.p_id)} 个粒子, {len(ds.time)} 个时间点")
    print(f"  时间范围: {str(ds.time.values[0])[:10]} ~ {str(ds.time.values[-1])[:10]}")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 6),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    for ax, (mode, label) in zip(
        axes, [("trajectories", "轨迹"), ("endpoints", "终点分布")]
    ):
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.3)
        ax.coastlines(resolution="110m")
        ax.gridlines(draw_labels=True)

        if mode == "trajectories":
            for pid in ds.p_id.values:
                traj = ds.sel(p_id=pid)
                ax.plot(
                    traj.lon,
                    traj.lat,
                    "-",
                    linewidth=0.5,
                    alpha=0.3,
                    transform=ccrs.PlateCarree(),
                )
            # 标记起点
            ax.plot(
                ds.isel(time=0).lon,
                ds.isel(time=0).lat,
                "g^",
                markersize=8,
                transform=ccrs.PlateCarree(),
                label="起点",
            )
        else:
            # 终点散点
            final = ds.isel(time=-1)
            ax.scatter(
                final.lon,
                final.lat,
                c="red",
                s=10,
                alpha=0.5,
                transform=ccrs.PlateCarree(),
                label="终点",
            )
            ax.plot(
                ds.isel(time=0).lon,
                ds.isel(time=0).lat,
                "g^",
                markersize=8,
                transform=ccrs.PlateCarree(),
                label="起点",
            )

        ax.set_title(f"{label}{title_suffix}")
        ax.legend(loc="upper left")
        ax.set_global()

    plt.tight_layout()
    out_plot = OUTPUT_DIR / f"trajectory_plot{title_suffix.replace(' ', '_')}.png"
    plt.savefig(out_plot, dpi=150, bbox_inches="tight")
    print(f"  轨迹图保存到: {out_plot}")
    plt.close()
    return out_plot


def main():
    # ---- 参数: 模拟用户在地图上丢垃圾的位置 ----
    # 示例: 太平洋垃圾带附近 (北太平洋副热带环流)
    DROP_LAT = 35.0
    DROP_LON = -150.0
    RELEASE_DATE = datetime(2015, 1, 10)  # 数据覆盖范围内
    SIM_DAYS = 20  # 仿真天数 (受数据时间范围限制)
    N_PARTICLES = 100  # 概率云粒子数
    SPREAD_DEG = 0.2  # 初始扩散半径 (度)

    # 步骤 1: 加载并对齐海流数据
    currents = load_and_align_currents()

    # 步骤 2: 创建 sourcefile (概率云)
    sourcefile_path = OUTPUT_DIR / "web_demo_source.nc"
    create_multi_particle_sourcefile(
        center_lat=DROP_LAT,
        center_lon=DROP_LON,
        release_date=RELEASE_DATE,
        out_path=sourcefile_path,
        n_particles=N_PARTICLES,
        spread_deg=SPREAD_DEG,
    )

    # 步骤 3: 运行仿真
    out_paths = run_simulation(
        sourcefile_path=sourcefile_path,
        currents=currents,
        advection_start=RELEASE_DATE,
        num_days=SIM_DAYS,
        eddy_diffusivity=10.0,
    )

    # 步骤 4: 可视化
    plot_trajectory(out_paths, title_suffix=f" ({N_PARTICLES} particles, {SIM_DAYS}d)")

    print("\n" + "=" * 60)
    print("✅ 端到端验证完成!")
    print("=" * 60)
    print(f"  释放点: ({DROP_LAT}°N, {DROP_LON}°E)")
    print(f"  仿真时长: {SIM_DAYS} 天")
    print(f"  粒子数: {N_PARTICLES}")
    print(f"  输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
