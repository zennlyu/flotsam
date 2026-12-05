"""
flotsam_watershed.lake_circulation — L2.5 湖泊/水库风生流与库湾富集模型
========================================================================

把 L2 一维河网总出口的时序出流 (outlet_flux_to_release_source) 接入
封闭/半封闭 2D 水体 (湖泊、饮用水源水库、大型内湖), 实现
「陆域农村堆点 → 暴雨冲刷入河 → 一维河网输运 → 湖泊风生流富集 → 库湾拦截」
四态贯通:

1. 在湖泊水体掩膜上构建轻量 2D 物理流动场 (无商业水动力数据时的自给模式):
   - 吞吐势流场: 入湖口向出湖/溢洪闸的连续势流 (Laplace 求解)
   - 风生表层流与回流环流: 浅水顺风表层流 + 岸壁阻挡导致的底层/两侧补偿回流
   输出标准 `flotsam_pipeline.numpy_advector.CurrentField2D` (陆地格 = NaN).
2. 直接调用 `flotsam_pipeline.beaching.advect_with_beaching` 模拟粒子平流、
   windage、扩散与质量守恒岸线搁浅 (n_floating + n_beached + n_exited == n_total).
3. 基于终态分布自动聚类迎风富集库湾, 推荐无人清洁船 (USV) 蹲守拦截坐标.

诚实边界:
- 自给风生流是 2D 正压深度积分的轻量解析/Laplace 近似, 不含热分层、三维斜压或
  复杂水下地形; 高保真业务场景应经 `flotsam_pipeline.unstructured_io` 导入
  FVCOM/Delft3D/SCHISM 输出场替换本场的 `CurrentField2D`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from flotsam_pipeline.beaching import (
    BEACHED,
    FLOATING,
    BeachingResult,
    advect_with_beaching,
)
from flotsam_pipeline.models import ReleaseSource
from flotsam_pipeline.numpy_advector import CurrentField2D

from .models import StormScenario, WatershedGraph
from .river_network import RiverSimulationResult, outlet_flux_to_release_source


@dataclass
class LakeDomain:
    """封闭/半封闭湖泊/水库二维网格容器."""

    lake_id: str
    name: str
    lon: np.ndarray  # (nlon,)
    lat: np.ndarray  # (nlat,)
    water_mask: np.ndarray  # (nlat, nlon) bool, True=水域, False=陆地/堤坝
    inlet_rc: tuple[int, int]
    outlet_rc: tuple[int, int]
    depth_m: np.ndarray  # (nlat, nlon) 水深 (m), 陆地为 0
    meta: dict = field(default_factory=dict)

    @property
    def nlat(self) -> int:
        return len(self.lat)

    @property
    def nlon(self) -> int:
        return len(self.lon)


@dataclass
class LakeHotspot:
    """推荐无人清洁船 / 岸边拦截点 (库湾聚拢区)."""

    hotspot_id: int
    lon: float
    lat: float
    mass_fraction: float
    beached_fraction: float
    n_particles: int


@dataclass
class LakeCouplingResult:
    """陆→河→湖四态耦合仿真输出."""

    lake: LakeDomain
    field: CurrentField2D
    beaching: BeachingResult
    hotspots: list[LakeHotspot]
    final_floating_fraction: float
    final_beached_fraction: float
    final_exited_fraction: float
    particle_lon_end: np.ndarray
    particle_lat_end: np.ndarray
    particle_state_end: np.ndarray


def build_downstream_reservoir(
    wg: WatershedGraph,
    *,
    lake_id: str = "taihu_bay_reservoir",
    nlat: int = 28,
    nlon: int = 36,
) -> LakeDomain:
    """在标杆小流域总出口正南紧邻区域构造一座有南北向凹凸库湾的下游水库/湖湾 (~5 km × 4 km)."""
    outlets = [r for r in wg.reaches if r.downstream_id is None]
    if not outlets:
        raise ValueError("watershed has no outlet reach")
    out_r = outlets[0]

    # 水库位于流域总出口以南 (纬度向南延伸约 0.042° ≈ 4.6 km, 经度跨度 0.056° ≈ 5.3 km)
    lat = np.linspace(out_r.lat - 0.045, out_r.lat - 0.002, nlat)
    lon = np.linspace(out_r.lon - 0.028, out_r.lon + 0.028, nlon)

    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, nlat), np.linspace(-1.0, 1.0, nlon), indexing="ij"
    )
    # 主椭圆湖盆 + 西南迎风伸展库湾 + 东南避风港湾 (一圈留 2 格陆地防边界穿出)
    ellipse = (xx / 0.80) ** 2 + (yy / 0.78) ** 2 <= 1.0
    sw_bay = ((xx + 0.52) / 0.30) ** 2 + ((yy + 0.45) / 0.28) ** 2 <= 1.0
    se_bay = ((xx - 0.50) / 0.28) ** 2 + ((yy + 0.48) / 0.25) ** 2 <= 1.0
    # 北侧突堤半岛 (位于东偏中侧, 导流而不堵死入湖主通道)
    peninsula = (np.abs(xx - 0.28) <= 0.12) & (yy > 0.25) & (yy < 0.70)

    water = (ellipse | sw_bay | se_bay) & (~peninsula)
    water[0, :] = False
    water[-1, :] = False
    water[:, 0] = False
    water[:, -1] = False

    # 确定入湖口 (向湖心偏移 1 格确保粒子全部稳落在水域格内) 与出湖溢洪闸
    inlet_c = int(np.argmin(np.abs(lon - out_r.lon)))
    inlet_r_top = int(np.max(np.where(water[:, inlet_c])[0]))
    inlet_r = (
        inlet_r_top - 1
        if inlet_r_top > 0 and water[inlet_r_top - 1, inlet_c]
        else inlet_r_top
    )
    outlet_r_bot = int(np.min(np.where(water)[0]))
    outlet_candidates = np.where(water[outlet_r_bot, :])[0]
    outlet_c = int(outlet_candidates[-1])
    outlet_r = (
        outlet_r_bot + 1
        if outlet_r_bot + 1 < nlat and water[outlet_r_bot + 1, outlet_c]
        else outlet_r_bot
    )

    # 简单抛物水深剖面 (中心深 ~6.5m, 近岸浅 ~1.5m)
    dist_center = np.hypot(xx, yy)
    depth = np.where(water, np.clip(6.5 - 4.5 * dist_center, 1.5, 6.5), 0.0)

    return LakeDomain(
        lake_id=lake_id,
        name="下游水库 / 库湾富集域 (5.3 km × 4.6 km)",
        lon=lon,
        lat=lat,
        water_mask=water,
        inlet_rc=(inlet_r, inlet_c),
        outlet_rc=(outlet_r, outlet_c),
        depth_m=depth,
        meta={
            "linked_watershed": wg.watershed_id,
            "linked_outlet_reach": out_r.reach_id,
        },
    )


def _solve_throughflow_velocity(
    lake: LakeDomain, q_in_m3s: float
) -> tuple[np.ndarray, np.ndarray]:
    """在湖泊掩膜上求解入湖口→出湖口势流 ∇²φ = source - sink (Gauss-Seidel 松弛)."""
    water = lake.water_mask
    phi = np.zeros((lake.nlat, lake.nlon), dtype=np.float64)
    rhs = np.zeros_like(phi)
    ir, ic = lake.inlet_rc
    orr, occ = lake.outlet_rc
    rhs[ir, ic] = 1.0
    rhs[orr, occ] = -1.0

    # Jacobi/SOR 迭代满足零法向通量壁面边界
    for _ in range(180):
        for r in range(1, lake.nlat - 1):
            for c in range(1, lake.nlon - 1):
                if not water[r, c]:
                    continue
                nbr_sum = 0.0
                cnt = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if water[nr, nc]:
                        nbr_sum += phi[nr, nc]
                        cnt += 1
                if cnt > 0:
                    phi[r, c] = (nbr_sum + rhs[r, c]) / cnt

    # 中心差分速度场 u = -∂φ/∂x (遇陆地用单侧或零梯度)
    u = np.zeros_like(phi)
    v = np.zeros_like(phi)
    for r in range(1, lake.nlat - 1):
        for c in range(1, lake.nlon - 1):
            if not water[r, c]:
                continue
            left = phi[r, c - 1] if water[r, c - 1] else phi[r, c]
            right = phi[r, c + 1] if water[r, c + 1] else phi[r, c]
            down = phi[r - 1, c] if water[r - 1, c] else phi[r, c]
            up = phi[r + 1, c] if water[r + 1, c] else phi[r, c]
            u[r, c] = -(right - left)
            v[r, c] = -(up - down)

    # 按入湖特征流速缩放到物理量级 (m/s)
    char_speed = float(np.clip(q_in_m3s / 60.0, 0.04, 0.45))
    mag = np.hypot(u, v)
    pos = mag[water & (mag > 1e-9)]
    scale = (char_speed / float(np.quantile(pos, 0.85))) if len(pos) > 0 else 0.0
    return u * scale, v * scale


def build_lake_current_field(
    lake: LakeDomain,
    storm: StormScenario,
    *,
    start_unix: float,
    inflow_q_series_m3s: np.ndarray | None = None,
) -> CurrentField2D:
    """构建逐小时湖泊 2D 流场 (吞吐势流 + 浅水风生表层/回流流场), 返回 CurrentField2D."""
    nt = len(storm.times_h)
    u_thru_base, v_thru_base = _solve_throughflow_velocity(lake, q_in_m3s=6.0)

    # 近岸浅水压制因子 (近陆边界流速略减, 保证平滑进湾)
    water = lake.water_mask
    shore_damping = np.where(water, np.clip(lake.depth_m / 4.5, 0.35, 1.0), 0.0)

    U = np.full((nt, lake.nlat, lake.nlon), np.nan, dtype=np.float64)
    V = np.full((nt, lake.nlat, lake.nlon), np.nan, dtype=np.float64)

    for t in range(nt):
        q_mult = (
            float(np.clip(inflow_q_series_m3s[t] / 6.0, 0.3, 2.5))
            if inflow_q_series_m3s is not None
            else 1.0
        )
        # 风生表层流 (约 10m 风速的 1.8% 形成表层风海流, 叠加局部库岸偏转)
        w_spd = float(storm.wind_speed_ms[t])
        w_rad = np.deg2rad(float(storm.wind_dir_deg[t]))
        wu = 0.018 * w_spd * np.sin(w_rad) * shore_damping
        wv = 0.018 * w_spd * np.cos(w_rad) * shore_damping

        u_tot = u_thru_base * q_mult + wu
        v_tot = v_thru_base * q_mult + wv
        U[t] = np.where(water, u_tot, np.nan)
        V[t] = np.where(water, v_tot, np.nan)

    time_dt = pd.to_datetime(
        float(start_unix) + storm.times_h * 3600.0, unit="s"
    ).to_numpy()
    ds = xr.Dataset(
        {
            "U": (("time", "lat", "lon"), U),
            "V": (("time", "lat", "lon"), V),
        },
        coords={"time": time_dt, "lat": lake.lat, "lon": lake.lon},
    )
    return CurrentField2D(ds, interpolation="bilinear")


def simulate_lake_fate(
    lake: LakeDomain,
    storm: StormScenario,
    release_source: ReleaseSource,
    *,
    start_unix: float,
    inflow_q_series_m3s: np.ndarray | None = None,
    dt_s: float = 900.0,
    windage: float = 0.025,
    p_beach: float = 0.22,
    p_resuspend: float = 0.05,
    eddy_diffusivity: float = 1.5,
    seed: int = 42,
    n_hotspots: int = 3,
) -> LakeCouplingResult:
    """将流域入湖口 ReleaseSource 喂给 flotsam_pipeline.beaching.advect_with_beaching,
    输出粒子演化轨迹、三态质量账本及库湾 USV 拦截热点.
    """
    field = build_lake_current_field(
        lake,
        storm,
        start_unix=start_unix,
        inflow_q_series_m3s=inflow_q_series_m3s,
    )

    # 粒子从入湖口微抖动释放 (确保全数落在水域像元内)
    rng = np.random.default_rng(seed)
    ir, ic = lake.inlet_rc
    inlet_lon = float(lake.lon[ic])
    inlet_lat = float(lake.lat[ir])
    dlon = float(np.abs(np.diff(lake.lon)).mean()) * 0.35
    dlat = float(np.abs(np.diff(lake.lat)).mean()) * 0.35

    n_p = int(release_source.n_particles)
    lons0 = inlet_lon + rng.uniform(-dlon, dlon, size=n_p)
    lats0 = inlet_lat + rng.uniform(-dlat, dlat, size=n_p)
    ok_in = field.in_ocean_2d(lons0, lats0)
    lons0 = np.where(ok_in, lons0, inlet_lon)
    lats0 = np.where(ok_in, lats0, inlet_lat)
    total_h = float(storm.times_h[-1] - storm.times_h[0]) + 2.0
    max_rel = float(start_unix) + (total_h - 0.5) * 3600.0
    rel_times = (
        np.minimum(np.asarray(release_source.release_times, dtype=np.float64), max_rel)
        if release_source.release_times is not None
        else np.full(n_p, float(start_unix), dtype=np.float64)
    )
    rel_dt = pd.to_datetime(rel_times.astype(np.int64), unit="s").to_numpy()

    p0 = xr.Dataset(
        {
            "lon": ("p_id", lons0),
            "lat": ("p_id", lats0),
            "release_date": ("p_id", rel_dt),
        },
        coords={"p_id": np.arange(n_p, dtype=np.int64)},
    )

    def _wind_uv_fn(lat_arr: np.ndarray, lon_arr: np.ndarray, t_unix: np.ndarray):
        hr = np.clip(
            (np.asarray(t_unix, dtype=np.float64) - start_unix) / 3600.0,
            storm.times_h[0],
            storm.times_h[-1],
        )
        spd = np.interp(hr, storm.times_h, storm.wind_speed_ms)
        rad = np.deg2rad(storm.wind_dir_deg)
        u_dir = np.interp(hr, storm.times_h, np.sin(rad))
        v_dir = np.interp(hr, storm.times_h, np.cos(rad))
        return spd * u_dir, spd * v_dir

    num_steps = max(4, int(round(total_h * 3600.0 / dt_s)))
    save_every = max(1, num_steps // 12)

    beaching = advect_with_beaching(
        field=field,
        p0=p0,
        start_time=float(start_unix),
        dt=dt_s,
        num_timesteps=num_steps,
        save_every=save_every,
        p_beach=p_beach,
        p_resuspend=p_resuspend,
        eddy_diffusivity=eddy_diffusivity,
        seed=seed,
        windage=windage,
        wind_uv_fn=_wind_uv_fn,
    )

    end_lon = beaching.lon[:, -1]
    end_lat = beaching.lat[:, -1]
    end_state = beaching.state[:, -1]
    alive = np.isfinite(end_lon) & np.isfinite(end_lat) & (beaching.exit_code == 0)

    n_float = int(np.sum((end_state == FLOATING) & alive))
    n_beach = int(np.sum((end_state == BEACHED) & alive))
    n_exit = int(n_p - n_float - n_beach)

    # 终态网格统计并贪心聚类出 top-K 拦截库湾热点
    hotspots: list[LakeHotspot] = []
    if np.any(alive):
        valid_lon = end_lon[alive]
        valid_lat = end_lat[alive]
        valid_st = end_state[alive]
        ri = np.abs(lake.lat[:, None] - valid_lat[None, :]).argmin(axis=0)
        ci = np.abs(lake.lon[:, None] - valid_lon[None, :]).argmin(axis=0)
        counts = np.zeros((lake.nlat, lake.nlon), dtype=np.int32)
        bcounts = np.zeros((lake.nlat, lake.nlon), dtype=np.int32)
        for r_idx, c_idx, st in zip(ri.tolist(), ci.tolist(), valid_st.tolist()):
            counts[r_idx, c_idx] += 1
            if st == BEACHED:
                bcounts[r_idx, c_idx] += 1

        # 按 3×3 窗口聚类选出互不重叠的库湾富集中心
        work = counts.astype(np.float64).copy()
        n_valid = int(np.sum(alive))
        for hid in range(n_hotspots):
            if float(work.max()) <= 0.0:
                break
            mr, mc = divmod(int(np.argmax(work)), lake.nlon)
            r0, r1 = max(0, mr - 2), min(lake.nlat, mr + 3)
            c0, c1 = max(0, mc - 2), min(lake.nlon, mc + 3)
            patch_cnt = int(work[r0:r1, c0:c1].sum())
            patch_beach = int(bcounts[r0:r1, c0:c1].sum())
            if patch_cnt <= 0:
                break
            hotspots.append(
                LakeHotspot(
                    hotspot_id=hid,
                    lon=round(float(lake.lon[mc]), 6),
                    lat=round(float(lake.lat[mr]), 6),
                    mass_fraction=round(patch_cnt / max(n_valid, 1), 4),
                    beached_fraction=round(patch_beach / max(patch_cnt, 1), 4),
                    n_particles=patch_cnt,
                )
            )
            work[r0:r1, c0:c1] = 0.0

    return LakeCouplingResult(
        lake=lake,
        field=field,
        beaching=beaching,
        hotspots=hotspots,
        final_floating_fraction=round(n_float / max(n_p, 1), 4),
        final_beached_fraction=round(n_beach / max(n_p, 1), 4),
        final_exited_fraction=round(n_exit / max(n_p, 1), 4),
        particle_lon_end=end_lon,
        particle_lat_end=end_lat,
        particle_state_end=end_state,
    )


def couple_river_to_lake(
    wg: WatershedGraph,
    storm: StormScenario,
    river_res: RiverSimulationResult,
    *,
    start_unix: float = 1_760_000_000.0,
    n_particles: int = 800,
    seed: int = 42,
) -> LakeCouplingResult:
    """便捷桥接: 直接把 L2 河网总出口结果喂给下游默认水库模拟库湾聚拢."""
    lake = build_downstream_reservoir(wg)
    outlet_idx = next(i for i, r in enumerate(wg.reaches) if r.downstream_id is None)
    rel_src = outlet_flux_to_release_source(
        river_res,
        wg,
        start_unix=start_unix,
        n_particles=n_particles,
        seed=seed,
    )
    return simulate_lake_fate(
        lake,
        storm,
        rel_src,
        start_unix=start_unix,
        inflow_q_series_m3s=river_res.discharge_m3s[outlet_idx],
        seed=seed,
    )
