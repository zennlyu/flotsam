"""
flotsam_watershed.river_network — L2 一维有向河网「滞留—释放」输运引擎
========================================================================

基于 Newbould, Powell & Whelan (2021, Frontiers in Water) 概率行程模型
与 van Emmerik 等 (2022, Frontiers in Water) “河流即塑料蓄水池”范式:
- 常态基流下, 河道弯道、植被、水葫芦与桥墩/堰坝大量滞留漂浮垃圾 (蓄水池);
- 暴雨涨水突破临界流量 Q_crit 后, 滞留垃圾按流量超额幂次非线性脉冲清空;
- 支持任意 DAG 树状河网拓扑排序、时间子步稳定积分与严格质量守恒校验;
- 流域总出口的时序出流通量可直接转换为 `flotsam_pipeline.models.ReleaseSource`,
  无缝替代现有 `river_forcing.py` 的单点线性水库并接入下游湖泊/海洋 2D 内核.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flotsam_pipeline.models import ReleaseSource

from .models import Reach, StormScenario, WatershedGraph


@dataclass
class RiverTransportParams:
    """L2 河道滞留—释放物理参数 (文献范围先验, 支持按示踪数据校准)."""

    lambda_base_per_km: float = 0.22  # 平直光洁河段基础滞留率 (1/km)
    alpha_curv: float = 1.20  # 弯道曲率增滞系数
    alpha_veg: float = 1.40  # 岸线植被增滞系数
    alpha_hyacinth: float = 2.60  # 水葫芦增滞系数 (Schreyers 等报道可困住 ~80%)
    alpha_struct: float = 1.80  # 桥墩/堰坝/涵洞卡口增滞系数
    mu_base_per_h: float = 0.004  # 基流常态缓慢释放率 (1/h)
    mu_flood_per_h: float = 0.35  # 洪水超临界释放强度 (1/h)
    flood_exponent_eta: float = 1.8  # 洪水释放非线性幂次
    vel_coeff_a: float = 0.42  # 流量→流速幂律系数 v = a * Q^b (m/s)
    vel_exp_b: float = 0.38  # 经验水力几何指数 (0.35-0.45)
    runoff_to_q_gain: float = 0.14  # 降雨(mm/h)→单河段区间汇流增幅系数
    recession_h: float = 8.0  # 河段汇流线性水库退水时间常数 (h)


@dataclass
class RiverSimulationResult:
    """L2 一维河网时序输运仿真结果 (严格质量守恒)."""

    reach_ids: list[str]
    times_h: np.ndarray  # (nt,)
    discharge_m3s: np.ndarray  # (n_reaches, nt) 逐河段流量
    velocity_ms: np.ndarray  # (n_reaches, nt) 逐河段流速
    mobile_t: np.ndarray  # (n_reaches, nt) 末态移动态存量
    trapped_t: np.ndarray  # (n_reaches, nt) 末态滞留态存量
    pass_flux_t: np.ndarray  # (n_reaches, nt) 逐河段出流过境通量 (拦截前, t/h)
    intercepted_t: np.ndarray  # (n_reaches, nt) 逐河段拦截量 (t/h)
    outlet_export_series_t: np.ndarray  # (nt,) 总出口断面逐小时出流通量 (t/h)
    total_input_t: float
    total_intercepted_t: float
    total_exported_t: float
    final_mobile_t: float
    final_trapped_t: float
    mass_balance_err_t: float


def topological_order(reaches: list[Reach]) -> list[int]:
    """对有向河网做从上游源头到下游出口的拓扑排序 (检测环路并报错)."""
    id_to_idx = {r.reach_id: i for i, r in enumerate(reaches)}
    in_deg = [0] * len(reaches)
    for r in reaches:
        if r.downstream_id is not None:
            if r.downstream_id not in id_to_idx:
                raise ValueError(
                    f"reach {r.reach_id} references unknown downstream {r.downstream_id}"
                )
            in_deg[id_to_idx[r.downstream_id]] += 1

    queue = [i for i, d in enumerate(in_deg) if d == 0]
    order: list[int] = []
    while queue:
        u = queue.pop(0)
        order.append(u)
        ds = reaches[u].downstream_id
        if ds is not None:
            v = id_to_idx[ds]
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if len(order) != len(reaches):
        raise ValueError("river network contains a cycle")
    return order


def reach_trapping_rate_per_km(reach: Reach, params: RiverTransportParams) -> float:
    """计算单河段单位距离滞留强度 λ_trap (1/km)."""
    factor = (
        1.0
        + params.alpha_curv * reach.curvature
        + params.alpha_veg * reach.veg_frac
        + params.alpha_hyacinth * reach.hyacinth_frac
        + params.alpha_struct * reach.struct_factor
    )
    return float(params.lambda_base_per_km * factor)


def reach_release_rate_per_h(
    q_m3s: float | np.ndarray,
    reach: Reach,
    params: RiverTransportParams,
) -> np.ndarray:
    """计算单河段流量驱动的非线性再释放速率 μ_rel (1/h)."""
    q = np.asarray(q_m3s, dtype=np.float64)
    excess = np.maximum(0.0, (q - reach.q_crit_m3s) / max(reach.q_crit_m3s, 1e-6))
    return params.mu_base_per_h + params.mu_flood_per_h * (
        excess**params.flood_exponent_eta
    )


def compute_reach_hydraulics(
    wg: WatershedGraph,
    storm: StormScenario,
    params: RiverTransportParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """由降雨时间序列经上游累积 + 线性水库计算逐河段流量 Q(m³/s) 与流速 v(m/s)."""
    p = params or RiverTransportParams()
    order = topological_order(wg.reaches)
    id_to_idx = wg.reach_index()
    nt = len(storm.times_h)
    n_reaches = len(wg.reaches)

    # 先对降雨做线性水库产流响应
    decay = float(np.exp(-1.0 / max(p.recession_h, 0.5)))
    runoff_idx = np.zeros(nt, dtype=np.float64)
    for t in range(nt):
        prev = runoff_idx[t - 1] if t > 0 else 0.0
        runoff_idx[t] = float(storm.precip_mm_h[t]) + prev * decay

    # 统计每条河段的上游累计分支数 (决定汇水面积缩放)
    upstream_weight = np.ones(n_reaches, dtype=np.float64)
    for u in order:
        ds = wg.reaches[u].downstream_id
        if ds is not None:
            upstream_weight[id_to_idx[ds]] += upstream_weight[u]

    discharge = np.zeros((n_reaches, nt), dtype=np.float64)
    velocity = np.zeros((n_reaches, nt), dtype=np.float64)
    for idx, reach in enumerate(wg.reaches):
        q_local = (
            reach.q_base_m3s + p.runoff_to_q_gain * upstream_weight[idx] * runoff_idx
        )
        discharge[idx] = np.maximum(q_local, 0.05)
        # 坡度微调流速
        slope_adj = (max(reach.slope, 1e-4) / 0.003) ** 0.15
        velocity[idx] = np.clip(
            p.vel_coeff_a * (discharge[idx] ** p.vel_exp_b) * slope_adj, 0.05, 3.5
        )

    return discharge, velocity


def simulate_river_network(
    wg: WatershedGraph,
    storm: StormScenario,
    lateral_inflow_t: np.ndarray,
    *,
    initial_trapped_t: np.ndarray | None = None,
    interceptions: dict[str, float] | None = None,
    include_background: bool = True,
    params: RiverTransportParams | None = None,
    substeps: int = 6,
) -> RiverSimulationResult:
    """运行全河网 L2 滞留—释放时序质量守恒仿真.

    Args:
        wg: 流域图
        storm: 暴雨气象剧本
        lateral_inflow_t: (n_reaches, nt) 来自 L1-B 陆域的逐小时入河质量 (t)
        initial_trapped_t: (n_reaches,) 暴雨前河道蓄水池内已滞留的初始存量 (t)
        interceptions: {reach_id: efficiency} 河段拦污布设方案
        include_background: 是否加入各河段背景入河通量 (按降雨强度分配)
        params: 物理参数
        substeps: 每小时内部子步数 (确保显式积分绝对稳定非负)
    """
    p = params or RiverTransportParams()
    order = topological_order(wg.reaches)
    id_to_idx = wg.reach_index()
    n_reaches = len(wg.reaches)
    nt = len(storm.times_h)
    substeps = max(int(substeps), 1)
    dt_h = 1.0 / substeps

    lat_in = np.asarray(lateral_inflow_t, dtype=np.float64)
    if lat_in.shape != (n_reaches, nt):
        raise ValueError(f"lateral_inflow_t shape {lat_in.shape} != {(n_reaches, nt)}")

    # 背景弥散通量按小时降水权重注入
    bg_in = np.zeros((n_reaches, nt), dtype=np.float64)
    if include_background:
        w_t = storm.precip_mm_h + 0.5
        w_t = w_t / float(w_t.sum())
        for i, reach in enumerate(wg.reaches):
            if reach.background_flux_t > 0.0:
                bg_in[i] = reach.background_flux_t * w_t

    total_lat_in = lat_in + bg_in

    discharge, velocity = compute_reach_hydraulics(wg, storm, p)
    lam_per_km = np.array(
        [reach_trapping_rate_per_km(r, p) for r in wg.reaches], dtype=np.float64
    )
    lengths_km = np.array([r.length_m / 1000.0 for r in wg.reaches], dtype=np.float64)

    eff = np.zeros(n_reaches, dtype=np.float64)
    if interceptions:
        for rid, eta in interceptions.items():
            if rid in id_to_idx:
                eff[id_to_idx[rid]] = float(np.clip(eta, 0.0, 1.0))

    m_mob = np.zeros(n_reaches, dtype=np.float64)
    m_trap = (
        np.asarray(initial_trapped_t, dtype=np.float64).copy()
        if initial_trapped_t is not None
        else np.zeros(n_reaches, dtype=np.float64)
    )
    if m_trap.shape != (n_reaches,):
        raise ValueError(f"initial_trapped_t shape {m_trap.shape} != {(n_reaches,)}")

    total_input = float(m_trap.sum() + total_lat_in.sum())

    mobile_hist = np.zeros((n_reaches, nt), dtype=np.float64)
    trapped_hist = np.zeros((n_reaches, nt), dtype=np.float64)
    pass_hist = np.zeros((n_reaches, nt), dtype=np.float64)
    int_hist = np.zeros((n_reaches, nt), dtype=np.float64)
    outlet_series = np.zeros(nt, dtype=np.float64)

    for t in range(nt):
        for _ in range(substeps):
            inflow_from_up = np.zeros(n_reaches, dtype=np.float64)
            for u in order:
                reach = wg.reaches[u]
                # 1. 注入本子步侧向入河量 + 上游传递量
                m_mob[u] += total_lat_in[u, t] / substeps + inflow_from_up[u]

                # 2. 滞留态 → 移动态 (洪水释放)
                mu_h = float(reach_release_rate_per_h(discharge[u, t], reach, p))
                f_rel = 1.0 - float(np.exp(-mu_h * dt_h))
                dm_rel = m_trap[u] * f_rel
                m_trap[u] -= dm_rel
                m_mob[u] += dm_rel

                # 3. 移动态竞争分配: 滞留 vs 顺流移出 (精确解析分数, 绝不出现负质量)
                v_km_h = float(velocity[u, t]) * 3.6
                k_trap = lam_per_km[u] * v_km_h  # 1/h
                k_adv = v_km_h / max(lengths_km[u], 1e-3)  # 1/h
                k_tot = k_trap + k_adv
                if k_tot > 0.0 and m_mob[u] > 0.0:
                    f_leave = 1.0 - float(np.exp(-k_tot * dt_h))
                    dm_leave = m_mob[u] * f_leave
                    dm_trap_new = dm_leave * (k_trap / k_tot)
                    dm_pass = dm_leave * (k_adv / k_tot)
                    m_mob[u] -= dm_leave
                    m_trap[u] += dm_trap_new
                else:
                    dm_pass = 0.0

                # 4. 河段出口拦截 vs 向下游/总出口输出
                dm_int = dm_pass * eff[u]
                dm_out = dm_pass - dm_int

                pass_hist[u, t] += dm_pass
                int_hist[u, t] += dm_int

                ds = reach.downstream_id
                if ds is None:
                    outlet_series[t] += dm_out
                else:
                    inflow_from_up[id_to_idx[ds]] += dm_out

        mobile_hist[:, t] = m_mob
        trapped_hist[:, t] = m_trap

    final_mob = float(m_mob.sum())
    final_trap = float(m_trap.sum())
    total_int = float(int_hist.sum())
    total_exp = float(outlet_series.sum())
    err = abs((final_mob + final_trap + total_int + total_exp) - total_input)

    return RiverSimulationResult(
        reach_ids=[r.reach_id for r in wg.reaches],
        times_h=storm.times_h.copy(),
        discharge_m3s=discharge,
        velocity_ms=velocity,
        mobile_t=mobile_hist,
        trapped_t=trapped_hist,
        pass_flux_t=pass_hist,
        intercepted_t=int_hist,
        outlet_export_series_t=outlet_series,
        total_input_t=total_input,
        total_intercepted_t=total_int,
        total_exported_t=total_exp,
        final_mobile_t=final_mob,
        final_trapped_t=final_trap,
        mass_balance_err_t=float(err),
    )


def estimate_reach_transmission(
    wg: WatershedGraph,
    storm: StormScenario,
    *,
    params: RiverTransportParams | None = None,
) -> np.ndarray:
    """估计暴雨窗口内每条河段的等效单段过境透过率 τ_e ∈ (0, 1] (供 L3 MILP 流量耦合约束使用).

    通过单段单位脉冲响应直接从 L2 物理求解器校准, 避免 MILP 与时域仿真出现结构性漂移.
    """
    n_reaches = len(wg.reaches)
    nt = len(storm.times_h)
    tau = np.zeros(n_reaches, dtype=np.float64)

    # 暴雨中段 (加权降水中心) 注入单位 1t 脉冲, 测量窗口内穿过该河段出口的份额
    w_t = storm.precip_mm_h + 0.1
    w_t = w_t / float(w_t.sum())

    for i in range(n_reaches):
        lat = np.zeros((n_reaches, nt), dtype=np.float64)
        lat[i] = w_t
        res = simulate_river_network(
            wg,
            storm,
            lat,
            include_background=False,
            params=params,
        )
        tau[i] = float(np.clip(res.pass_flux_t[i].sum(), 0.05, 1.0))
    return tau


def outlet_flux_to_release_source(
    result: RiverSimulationResult,
    wg: WatershedGraph,
    *,
    start_unix: float,
    n_particles: int = 2000,
    seed: int = 42,
) -> ReleaseSource:
    """将流域总出口的时序塑料出流转换为 flotsam_pipeline.models.ReleaseSource,
    直接无缝对接下游湖泊/河口/海洋 2D 平流内核.
    """
    outlets = [r for r in wg.reaches if r.downstream_id is None]
    if not outlets:
        raise ValueError("watershed has no outlet reach (downstream_id is None)")
    outlet = outlets[0]

    series = np.maximum(result.outlet_export_series_t, 0.0)
    total = float(series.sum())
    rng = np.random.default_rng(seed)

    if total <= 0.0:
        release_times = np.full(n_particles, float(start_unix), dtype=np.float64)
    else:
        probs = series / total
        hour_idx = rng.choice(len(series), size=n_particles, p=probs)
        jitter_s = rng.uniform(0.0, 3600.0, size=n_particles)
        release_times = float(start_unix) + result.times_h[hour_idx] * 3600.0 + jitter_s
        release_times.sort()

    return ReleaseSource(
        lon=outlet.lon,
        lat=outlet.lat,
        strength=max(total, 1e-6),
        n_particles=int(n_particles),
        label=f"{wg.watershed_id}:{outlet.reach_id}",
        release_times=release_times,
    )
