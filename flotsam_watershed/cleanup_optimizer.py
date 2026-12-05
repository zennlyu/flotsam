"""
flotsam_watershed.cleanup_optimizer — L3 源头清扫 × 河道拦截双层联合运筹求解器
==============================================================================

在统一预算与暴雨截止时间窗约束下, 联合决定:
  1. 上层 MILP (`scipy.optimize.milp`, 纯 SciPy 零新增求解器依赖):
     - 哪些农村露天垃圾堆应抢在暴雨前由环卫车/人工队岸上清空 (y_i ∈ {0, 1})
     - 哪些河道卡口应布放移动拦污栅/无人船拦截过境垃圾 (z_j ∈ {0, 1})
     - 精确线性耦合陆→河转移矩阵 A_{i->e} 与河段下游传递 τ_e (McCormick 线性化)
  2. 下层路网 Multi-Trip CVRP (`scipy.sparse.csgraph.dijkstra`):
     - 在真实乡道路网最短路矩阵上, 为环卫清运车 (仅 truck_accessible 路段) 与
       人工清扫队分别生成带载重容量、中转站卸载往返与暴雨截止时间窗的具体路线
  3. 物理闭环核算 (禁止用线性近似自吹):
     - 求解出的所有策略最终一律回灌到完整非线性时域 L2 物理求解器
       `simulate_river_network` 进行统一口径评分, 保证对比绝对公平.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .land_mobilization import MobilizationResult
from .models import (
    CleanupPlan,
    DumpSite,
    InterceptionOrder,
    LandWorkOrder,
    StormScenario,
    VehicleRoute,
    WatershedGraph,
)
from .river_network import (
    RiverTransportParams,
    estimate_reach_transmission,
    simulate_river_network,
)


@dataclass
class CleanupOptimizerConfig:
    """L3 源—汇联合运筹参数与车队规格."""

    budget_limit: float = 6500.0  # 总应急清扫与拦截预算 (元)
    w_local_per_t: float = 1.0  # 清除 1 t 陆域堆点的环境效用权重
    w_water_per_t: float = 9.0  # 阻止 1 t 垃圾经河口输出的生态/治理效用权重
    w_mid_intercept_per_t: float = 1.5  # 河道中游截留 (防河段沿线污染) 附加效用权重
    lambda_cost_per_yuan: float = 0.0002  # 成本正则项 (避免无意义的预算浪费)

    # 陆域车队与人工队规格 (暴雨前可用班次)
    n_trucks: int = 2
    truck_capacity_t: float = 8.0
    truck_speed_kmh: float = 26.0
    truck_cost_per_km: float = 4.5
    truck_load_h_per_t: float = 0.35

    n_manual_crews: int = 2
    manual_capacity_t: float = 2.0
    manual_speed_kmh: float = 5.5
    manual_cost_per_km: float = 14.0
    manual_load_h_per_t: float = 1.10

    max_shift_h: float = 16.0  # 暴雨前有效作业时长上限 (h)


def compute_road_distance_matrices(wg: WatershedGraph) -> tuple[np.ndarray, np.ndarray]:
    """用 scipy.sparse.csgraph.dijkstra 计算乡道路网两套最短路矩阵 (km):
    (truck_dist_km, all_dist_km).
    """
    n_nodes = max((n.node_id for n in wg.road_nodes), default=0) + 1
    rows_all, cols_all, data_all = [], [], []
    rows_trk, cols_trk, data_trk = [], [], []

    for e in wg.road_edges:
        for a, b in ((e.u, e.v), (e.v, e.u)):
            rows_all.append(a)
            cols_all.append(b)
            data_all.append(e.length_km)
            if e.truck_accessible:
                rows_trk.append(a)
                cols_trk.append(b)
                data_trk.append(e.length_km)

    g_all = csr_matrix((data_all, (rows_all, cols_all)), shape=(n_nodes, n_nodes))
    g_trk = csr_matrix((data_trk, (rows_trk, cols_trk)), shape=(n_nodes, n_nodes))
    d_all = dijkstra(g_all, directed=False)
    d_trk = dijkstra(g_trk, directed=False)
    return d_trk, d_all


def _baseline_linear_pass(
    wg: WatershedGraph,
    sites: list[DumpSite],
    sensitivity_A: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """无干预 (y=0, I=0) 时线性河网模型的逐河段最大过境质量 M_e^max (紧致 Big-M 上界)."""
    from .river_network import topological_order

    order = topological_order(wg.reaches)
    id_to_idx = wg.reach_index()
    n_r = len(wg.reaches)
    p_base = np.zeros(n_r, dtype=np.float64)

    land_by_reach = np.zeros(n_r, dtype=np.float64)
    for i, s in enumerate(sites):
        land_by_reach += sensitivity_A[i] * s.mass_t

    inflow_up = np.zeros(n_r, dtype=np.float64)
    for u in order:
        total_in = wg.reaches[u].background_flux_t + land_by_reach[u] + inflow_up[u]
        p_base[u] = tau[u] * total_in
        ds = wg.reaches[u].downstream_id
        if ds is not None:
            inflow_up[id_to_idx[ds]] += p_base[u]
    return p_base


def _estimate_site_total_cost(
    site: DumpSite,
    wg: WatershedGraph,
    d_trk: np.ndarray,
    d_all: np.ndarray,
    cfg: CleanupOptimizerConfig,
) -> float:
    """估计单点清理的综合费用 (基础作业费 + 中转站往返运输费)."""
    depot = wg.depot_node_id
    nid = site.road_node_id
    if site.access_mode == "truck":
        dist = float(d_trk[depot, nid])
        if not np.isfinite(dist):
            dist = float(d_all[depot, nid])
        haul_cost = (2.0 * dist * cfg.truck_cost_per_km) if np.isfinite(dist) else 150.0
    else:
        dist = float(d_all[depot, nid])
        haul_cost = (
            (2.0 * dist * cfg.manual_cost_per_km) if np.isfinite(dist) else 350.0
        )
    return float(site.land_cleanup_cost + haul_cost)


def plan_multitrip_cvrp(
    wg: WatershedGraph,
    selected_sites: list[DumpSite],
    d_trk: np.ndarray,
    d_all: np.ndarray,
    cfg: CleanupOptimizerConfig,
) -> tuple[list[LandWorkOrder], list[VehicleRoute], set[str]]:
    """下层启发式 Multi-Trip CVRP: 按最早暴雨截止时间窗 + 最近邻排班, 含中转站卸载往返.

    Returns:
        (land_orders, vehicle_routes, executed_site_ids)
    """
    depot = wg.depot_node_id
    transfer = wg.transfer_node_id
    orders: list[LandWorkOrder] = []
    routes: list[VehicleRoute] = []
    executed_ids: set[str] = set()

    def _route_group(
        group_sites: list[DumpSite],
        unit_prefix: str,
        unit_type: str,
        n_units: int,
        cap_t: float,
        speed_kmh: float,
        cost_per_km: float,
        load_h_per_t: float,
        dist_mat: np.ndarray,
    ) -> None:
        if not group_sites or n_units <= 0:
            return

        # 按暴雨截止时间升序、入河逃逸量降序排序 (EDF 优先保高危点)
        remaining = sorted(
            group_sites,
            key=lambda s: (s.storm_deadline_h, -(s.mass_t * s.escape_risk), -s.mass_t),
        )
        # 维护每台作业单元的状态
        units = [
            {
                "unit_id": f"{unit_prefix}_{k+1}",
                "cur_node": depot,
                "cur_time_h": 0.0,
                "cur_load_t": 0.0,
                "trips": [[]],
                "dist_km": 0.0,
                "mass_t": 0.0,
                "site_cost": 0.0,
            }
            for k in range(n_units)
        ]

        for site in remaining:
            if site.mass_t > cap_t + 1e-9:
                continue  # 单点超过单车额定载重时暂不并入整车直装趟次
            # 挑出能在截止时间前完成、且综合增量时间最短的作业单元
            best_choice = None
            for u_idx, u in enumerate(units):
                d_to = float(dist_mat[u["cur_node"], site.road_node_id])
                d_to_tr = float(dist_mat[u["cur_node"], transfer])
                d_tr_site = float(dist_mat[transfer, site.road_node_id])
                d_site_depot = float(dist_mat[site.road_node_id, depot])
                if not np.isfinite(d_site_depot):
                    continue

                need_unload = (u["cur_load_t"] + site.mass_t > cap_t) and (
                    u["cur_load_t"] > 0.0
                )
                if need_unload:
                    if not (np.isfinite(d_to_tr) and np.isfinite(d_tr_site)):
                        continue
                    extra_km = d_to_tr + d_tr_site
                    unload_h = 0.25
                else:
                    if not np.isfinite(d_to):
                        continue
                    extra_km = d_to
                    unload_h = 0.0

                travel_h = extra_km / max(speed_kmh, 0.5)
                service_h = max(0.25, site.mass_t * load_h_per_t)
                arrival_h = u["cur_time_h"] + unload_h + travel_h
                finish_h = arrival_h + service_h
                ret_h = d_site_depot / max(speed_kmh, 0.5)

                if (
                    arrival_h <= site.storm_deadline_h
                    and (finish_h + ret_h) <= cfg.max_shift_h
                ):
                    score = finish_h + 0.05 * extra_km
                    if best_choice is None or score < best_choice[0]:
                        best_choice = (
                            score,
                            u_idx,
                            need_unload,
                            extra_km,
                            unload_h,
                            arrival_h,
                            finish_h,
                        )

            if best_choice is None:
                continue  # 受暴雨截止时间或班次上限约束无法安全抵达, 诚实跳过

            _, u_idx, need_unload, extra_km, _, arrival_h, finish_h = best_choice
            u = units[u_idx]
            if need_unload:
                u["trips"].append([])
                u["cur_load_t"] = 0.0
            u["trips"][-1].append(site.site_id)
            u["cur_node"] = site.road_node_id
            u["cur_time_h"] = finish_h
            u["cur_load_t"] += site.mass_t
            u["dist_km"] += extra_km
            u["mass_t"] += site.mass_t
            u["site_cost"] += site.land_cleanup_cost
            executed_ids.add(site.site_id)

            orders.append(
                LandWorkOrder(
                    order_id=f"WO_{len(orders)+1:03d}_{site.site_id}",
                    site_id=site.site_id,
                    lon=site.lon,
                    lat=site.lat,
                    est_mass_t=round(site.mass_t, 3),
                    mass_ci90_t=tuple(round(v, 3) for v in site.mass_ci90_t()),
                    escape_risk=round(site.escape_risk, 4),
                    access_mode=site.access_mode,
                    assigned_unit_id=u["unit_id"],
                    cleanup_cost=round(
                        site.land_cleanup_cost + extra_km * cost_per_km, 2
                    ),
                    deadline_h=round(site.storm_deadline_h, 2),
                    arrival_h=round(arrival_h, 2),
                )
            )

        for u in units:
            non_empty_trips = [t for t in u["trips"] if t]
            if not non_empty_trips:
                continue
            d_ret = float(dist_mat[u["cur_node"], depot])
            if np.isfinite(d_ret):
                u["dist_km"] += d_ret
                u["cur_time_h"] += d_ret / max(speed_kmh, 0.5)
            total_cost = u["site_cost"] + u["dist_km"] * cost_per_km
            routes.append(
                VehicleRoute(
                    unit_id=u["unit_id"],
                    unit_type=unit_type,
                    capacity_t=cap_t,
                    trips=non_empty_trips,
                    total_distance_km=round(u["dist_km"], 3),
                    total_mass_t=round(u["mass_t"], 3),
                    total_time_h=round(u["cur_time_h"], 2),
                    total_cost=round(total_cost, 2),
                )
            )

    truck_sites = [s for s in selected_sites if s.access_mode == "truck"]
    manual_sites = [s for s in selected_sites if s.access_mode != "truck"]

    _route_group(
        truck_sites,
        "TRUCK",
        "truck",
        cfg.n_trucks,
        cfg.truck_capacity_t,
        cfg.truck_speed_kmh,
        cfg.truck_cost_per_km,
        cfg.truck_load_h_per_t,
        d_trk,
    )
    _route_group(
        manual_sites,
        "CREW",
        "manual_crew",
        cfg.n_manual_crews,
        cfg.manual_capacity_t,
        cfg.manual_speed_kmh,
        cfg.manual_cost_per_km,
        cfg.manual_load_h_per_t,
        d_all,
    )
    return orders, routes, executed_ids


def _evaluate_plan_with_l2_physics(
    wg: WatershedGraph,
    all_sites: list[DumpSite],
    executed_site_ids: set[str],
    selected_reach_ids: set[str],
    land_orders: list[LandWorkOrder],
    vehicle_routes: list[VehicleRoute],
    storm: StormScenario,
    mob: MobilizationResult,
    cfg: CleanupOptimizerConfig,
    strategy_name: str,
    river_params: RiverTransportParams | None = None,
) -> CleanupPlan:
    """用完整非线性时域 L2 物理求解器对任意策略做统一口径闭环核算."""
    id_to_idx = wg.reach_index()
    n_r = len(wg.reaches)

    # 1. 基线 (无任何干预) L2 出口总量
    base_res = simulate_river_network(
        wg,
        storm,
        mob.lateral_inflow_t,
        interceptions=None,
        include_background=True,
        params=river_params,
    )
    base_export = float(base_res.total_exported_t)

    # 2. 扣除已清扫陆域堆点后的剩余侧向入河通量 (优先逐堆点精确减除, 无逐堆缓存时按河段份额缩放)
    if mob.site_lateral_inflow_t is not None and len(all_sites) > 0:
        keep_mask = np.array(
            [s.site_id not in executed_site_ids for s in all_sites], dtype=bool
        )
        post_lat = (
            mob.site_lateral_inflow_t[keep_mask].sum(axis=0)
            if np.any(keep_mask)
            else np.zeros_like(mob.lateral_inflow_t)
        )
    else:
        removed_mass_by_reach = np.zeros(n_r, dtype=np.float64)
        total_mass_by_reach = np.zeros(n_r, dtype=np.float64)
        for i, s in enumerate(all_sites):
            contrib = mob.sensitivity_A[i] * s.mass_t
            total_mass_by_reach += contrib
            if s.site_id in executed_site_ids:
                removed_mass_by_reach += contrib

        post_lat = mob.lateral_inflow_t.copy()
        for r_idx in range(n_r):
            if total_mass_by_reach[r_idx] > 1e-12:
                keep_ratio = max(
                    0.0, 1.0 - removed_mass_by_reach[r_idx] / total_mass_by_reach[r_idx]
                )
                post_lat[r_idx] *= keep_ratio

    int_dict = {
        r.reach_id: r.intercept_efficiency
        for r in wg.reaches
        if r.reach_id in selected_reach_ids and r.intercept_feasible
    }
    post_res = simulate_river_network(
        wg,
        storm,
        post_lat,
        interceptions=int_dict,
        include_background=True,
        params=river_params,
    )
    post_export = float(post_res.total_exported_t)
    reduction_t = max(0.0, base_export - post_export)
    reduction_pct = (100.0 * reduction_t / base_export) if base_export > 1e-9 else 0.0

    # 构建河道拦截指令清单
    interceptions: list[InterceptionOrder] = []
    int_cost_total = 0.0
    for r in wg.reaches:
        if r.reach_id in int_dict:
            r_idx = id_to_idx[r.reach_id]
            exp_pass = float(post_res.pass_flux_t[r_idx].sum())
            exp_int = float(post_res.intercepted_t[r_idx].sum())
            int_cost_total += r.intercept_cost
            interceptions.append(
                InterceptionOrder(
                    reach_id=r.reach_id,
                    lon=r.lon,
                    lat=r.lat,
                    device_type=(
                        "usv_interceptor" if r.width_m >= 16.0 else "mobile_boom"
                    ),
                    expected_pass_t=round(exp_pass, 3),
                    expected_intercept_t=round(exp_int, 3),
                    cost=round(r.intercept_cost, 2),
                    efficiency=r.intercept_efficiency,
                )
            )

    land_cost_total = sum(vr.total_cost for vr in vehicle_routes)
    total_cost = land_cost_total + int_cost_total
    local_cleared = sum(s.mass_t for s in all_sites if s.site_id in executed_site_ids)
    mid_int_t = float(post_res.total_intercepted_t)

    utility = (
        cfg.w_local_per_t * local_cleared
        + cfg.w_water_per_t * reduction_t
        + cfg.w_mid_intercept_per_t * mid_int_t
        - cfg.lambda_cost_per_yuan * total_cost
    )

    return CleanupPlan(
        watershed_id=wg.watershed_id,
        strategy_name=strategy_name,
        budget_limit=round(cfg.budget_limit, 2),
        total_cost=round(total_cost, 2),
        land_orders=land_orders,
        vehicle_routes=vehicle_routes,
        interceptions=interceptions,
        baseline_river_export_t=round(base_export, 4),
        post_plan_river_export_t=round(post_export, 4),
        river_reduction_t=round(reduction_t, 4),
        river_reduction_pct=round(reduction_pct, 2),
        local_mass_cleared_t=round(local_cleared, 3),
        utility_score=round(utility, 4),
        meta={
            "n_sites_considered": len(all_sites),
            "n_sites_cleaned": len(executed_site_ids),
            "n_reaches_intercepted": len(interceptions),
            "river_intercepted_t": round(mid_int_t, 4),
            "cost_per_ton_river_reduced": (
                round(total_cost / reduction_t, 2) if reduction_t > 1e-6 else None
            ),
            "l2_mass_balance_err_t": post_res.mass_balance_err_t,
        },
    )


def solve_joint_cleanup_milp(
    wg: WatershedGraph,
    sites: list[DumpSite],
    storm: StormScenario,
    mob: MobilizationResult,
    *,
    config: CleanupOptimizerConfig | None = None,
    river_params: RiverTransportParams | None = None,
) -> CleanupPlan:
    """求解 L3 源头清扫 × 河道卡口拦截双层联合最优方案 (scipy.optimize.milp + CVRP)."""
    cfg = config or CleanupOptimizerConfig()
    d_trk, d_all = compute_road_distance_matrices(wg)
    tau = estimate_reach_transmission(wg, storm, params=river_params)
    p_base = _baseline_linear_pass(wg, sites, mob.sensitivity_A, tau)

    n_s = len(sites)
    n_r = len(wg.reaches)
    # 决策变量布局: [y_0..y_{ns-1}, z_0..z_{nr-1}, P_0..P_{nr-1}, I_0..I_{nr-1}]
    n_vars = n_s + 3 * n_r
    idx_y = lambda i: i
    idx_z = lambda e: n_s + e
    idx_P = lambda e: n_s + n_r + e
    idx_I = lambda e: n_s + 2 * n_r + e

    site_costs = np.array(
        [_estimate_site_total_cost(s, wg, d_trk, d_all, cfg) for s in sites],
        dtype=np.float64,
    )
    reach_costs = np.array([r.intercept_cost for r in wg.reaches], dtype=np.float64)
    outlets = {i for i, r in enumerate(wg.reaches) if r.downstream_id is None}
    id_to_idx = wg.reach_index()

    # 目标向量 c (milp 最小化 c^T x = -Utility)
    c = np.zeros(n_vars, dtype=np.float64)
    for i, s in enumerate(sites):
        c[idx_y(i)] = (
            cfg.lambda_cost_per_yuan * site_costs[i] - cfg.w_local_per_t * s.mass_t
        )
    for e in range(n_r):
        c[idx_z(e)] = cfg.lambda_cost_per_yuan * reach_costs[e]
        c[idx_I(e)] -= cfg.w_mid_intercept_per_t
        if e in outlets:
            c[idx_P(e)] += cfg.w_water_per_t
            c[idx_I(e)] -= cfg.w_water_per_t

    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[: n_s + n_r] = 1  # y, z 为 0-1 整数变量

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    ub[:n_s] = 1.0
    for e, r in enumerate(wg.reaches):
        ub[idx_z(e)] = 1.0 if r.intercept_feasible else 0.0
        ub[idx_P(e)] = max(p_base[e] * 1.05 + 1e-6, 1.0)
        ub[idx_I(e)] = max(r.intercept_efficiency * p_base[e] * 1.05 + 1e-6, 1.0)

    # 约束构建
    A_rows: list[np.ndarray] = []
    b_lo: list[float] = []
    b_hi: list[float] = []

    # 1. 每条河段流量守恒等式:
    #    P_e + tau_e * sum_i A_{i,e} M_i y_i - tau_e * sum_{u in in(e)} (P_u - I_u)
    #    == tau_e * (B_e + sum_i A_{i,e} M_i)
    upstream_of: dict[int, list[int]] = {e: [] for e in range(n_r)}
    for u, r in enumerate(wg.reaches):
        if r.downstream_id is not None:
            upstream_of[id_to_idx[r.downstream_id]].append(u)

    for e, r in enumerate(wg.reaches):
        row = np.zeros(n_vars, dtype=np.float64)
        row[idx_P(e)] = 1.0
        land_total_e = 0.0
        for i, s in enumerate(sites):
            coeff = float(mob.sensitivity_A[i, e] * s.mass_t)
            if coeff > 0.0:
                row[idx_y(i)] = tau[e] * coeff
                land_total_e += coeff
        for u in upstream_of[e]:
            row[idx_P(u)] = -tau[e]
            row[idx_I(u)] = tau[e]
        rhs = tau[e] * (r.background_flux_t + land_total_e)
        A_rows.append(row)
        b_lo.append(rhs)
        b_hi.append(rhs)

    # 2. McCormick 拦截上界约束:
    #    (a) I_e - eta_e * P_e <= 0
    #    (b) I_e - (eta_e * M_max_e) * z_e <= 0
    for e, r in enumerate(wg.reaches):
        r1 = np.zeros(n_vars, dtype=np.float64)
        r1[idx_I(e)] = 1.0
        r1[idx_P(e)] = -r.intercept_efficiency
        A_rows.append(r1)
        b_lo.append(-np.inf)
        b_hi.append(0.0)

        r2 = np.zeros(n_vars, dtype=np.float64)
        r2[idx_I(e)] = 1.0
        r2[idx_z(e)] = -r.intercept_efficiency * max(p_base[e], 1e-6)
        A_rows.append(r2)
        b_lo.append(-np.inf)
        b_hi.append(0.0)

    # 3. 总预算约束
    r_bud = np.zeros(n_vars, dtype=np.float64)
    r_bud[:n_s] = site_costs
    r_bud[n_s : n_s + n_r] = reach_costs
    A_rows.append(r_bud)
    b_lo.append(-np.inf)
    b_hi.append(cfg.budget_limit)

    # 4. 陆域车队与人工队暴雨前总运力温和上界 (防止 MILP 选出远超单班次能跑完的点)
    #    按单班次保守可完成趟次上限约束
    r_trk_cap = np.zeros(n_vars, dtype=np.float64)
    r_man_cap = np.zeros(n_vars, dtype=np.float64)
    for i, s in enumerate(sites):
        if s.access_mode == "truck":
            r_trk_cap[idx_y(i)] = s.mass_t
        else:
            r_man_cap[idx_y(i)] = s.mass_t
    A_rows.append(r_trk_cap)
    b_lo.append(-np.inf)
    b_hi.append(cfg.n_trucks * cfg.truck_capacity_t * 3.5)

    A_rows.append(r_man_cap)
    b_lo.append(-np.inf)
    b_hi.append(cfg.n_manual_crews * cfg.manual_capacity_t * 2.0)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(A_rows), b_lo, b_hi),
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed to solve: {res.message}")

    x = res.x
    selected_sites = [sites[i] for i in range(n_s) if x[idx_y(i)] > 0.5]
    selected_reach_ids = {
        wg.reaches[e].reach_id for e in range(n_r) if x[idx_z(e)] > 0.5
    }

    land_orders, vehicle_routes, executed_ids = plan_multitrip_cvrp(
        wg, selected_sites, d_trk, d_all, cfg
    )
    return _evaluate_plan_with_l2_physics(
        wg,
        sites,
        executed_ids,
        selected_reach_ids,
        land_orders,
        vehicle_routes,
        storm,
        mob,
        cfg,
        strategy_name="joint_milp_cvrp",
        river_params=river_params,
    )


def solve_baseline_strategies(
    wg: WatershedGraph,
    sites: list[DumpSite],
    storm: StormScenario,
    mob: MobilizationResult,
    *,
    config: CleanupOptimizerConfig | None = None,
    river_params: RiverTransportParams | None = None,
) -> dict[str, CleanupPlan]:
    """在同一流域、同一预算、同一物理引擎下生成 4 种策略的公平对照:
    1. no_action: 无干预基线
    2. end_of_pipe_only: 传统末端河口/干流被动拦污 (不进村清源)
    3. naive_land_greedy: 传统按重量从大到小陆上清扫 (忽视暴雨逃逸与河道耦合)
    4. joint_milp_cvrp: Flotsam-Watershed 源—汇联合 MILP + Multi-Trip CVRP
    """
    cfg = config or CleanupOptimizerConfig()
    d_trk, d_all = compute_road_distance_matrices(wg)

    # 策略 1: 无干预
    plan_none = _evaluate_plan_with_l2_physics(
        wg, sites, set(), set(), [], [], storm, mob, cfg, "no_action", river_params
    )

    # 策略 2: 末端拦污优先 (从下游总出口往上游在预算内依次布设)
    end_reaches = [r for r in reversed(wg.reaches) if r.intercept_feasible]
    chosen_reaches: set[str] = set()
    spent = 0.0
    for r in end_reaches:
        if spent + r.intercept_cost <= cfg.budget_limit:
            chosen_reaches.add(r.reach_id)
            spent += r.intercept_cost
    plan_eop = _evaluate_plan_with_l2_physics(
        wg,
        sites,
        set(),
        chosen_reaches,
        [],
        [],
        storm,
        mob,
        cfg,
        "end_of_pipe_only",
        river_params,
    )

    # 策略 3: 传统陆上大堆贪心 (按吨位从大到小选点, 不考虑暴雨逃逸风险与河道拦截)
    by_mass = sorted(sites, key=lambda s: -s.mass_t)
    naive_selected: list[DumpSite] = []
    spent_land = 0.0
    for s in by_mass:
        est_c = _estimate_site_total_cost(s, wg, d_trk, d_all, cfg)
        if spent_land + est_c <= cfg.budget_limit:
            naive_selected.append(s)
            spent_land += est_c
    orders_n, routes_n, exec_n = plan_multitrip_cvrp(
        wg, naive_selected, d_trk, d_all, cfg
    )
    plan_naive = _evaluate_plan_with_l2_physics(
        wg,
        sites,
        exec_n,
        set(),
        orders_n,
        routes_n,
        storm,
        mob,
        cfg,
        "naive_land_greedy",
        river_params,
    )

    # 策略 4: 源—汇联合 MILP + CVRP
    plan_joint = solve_joint_cleanup_milp(
        wg, sites, storm, mob, config=cfg, river_params=river_params
    )

    return {
        "no_action": plan_none,
        "end_of_pipe_only": plan_eop,
        "naive_land_greedy": plan_naive,
        "joint_milp_cvrp": plan_joint,
    }
