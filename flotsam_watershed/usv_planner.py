"""
flotsam_watershed.usv_planner — 水库/湖泊 USV 无人清洁船避障调度与河海交接
=========================================================================

在 L2.5 下游水库/封闭内湖物理耦合的基础上, 补齐水域侧闭环执行与下游河口交接:

1. **水域可航行最短路图 (`build_water_nav_graph`)**:
   - 在 `lake.water_mask` (True=水域, False=陆地/堤坝/岛屿) 上构建 8 邻域稀疏航行图,
   - 对角移动强制校验相邻两正交格均通航, 彻底杜绝航线"切半岛/穿陆地",
   - 基于 `scipy.sparse.csgraph.dijkstra` 计算码头 ↔ 库湾热点的真实水路里程与前驱路径。
2. **USV 无人船队多趟拦截排班 (`plan_usv_interception`)**:
   - 按载重容量 `capacity_t`、作业班次时长上限 `max_shift_h`、单船固定出动费与可选预算上限,
     规划多艘 USV 绕岸前往库湾热点 `BAY#k` 巡收与回码头卸驳的多趟路径。
3. **Lagrangian 粒子时序演化帧提取 (`extract_lake_animation_frames`)**:
   - 直接复用 `flotsam_pipeline.beaching.advect_with_beaching` 的保存步轨迹,
     输出控制台 4D 回放用的标准化逐帧粒子位置与漂浮/搁浅状态。
4. **湖口/河口→开阔洋无缝交接摘要 (`build_estuary_handover_summary`)**:
   - 将净逃逸通量打包为可对接 `flotsam_pipeline` 近岸/大洋内核的交接契约元数据。

诚实边界:
- 本调度器假设水库内可航区域无动态水下暗礁或通航管制冲突;
- 无人船打捞回收率 `skim_efficiency` 采用经验打捞比例 (C 级先验), 实际湖湾作业须依
  风浪等级与岸边浅滩吃水深度标定。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from flotsam_pipeline.beaching import FLOATING
from flotsam_pipeline.models import ReleaseSource

from .lake_circulation import LakeCouplingResult, LakeDomain
from .models import StormScenario, WatershedGraph


@dataclass
class UsvFleetConfig:
    """水面无人清洁船 (USV) 船队与成本先验规格."""

    n_usvs: int = 2
    capacity_t: float = 1.6  # 单趟最大打捞载荷 (t)
    speed_kmh: float = 8.5  # 巡航航速 (km/h)
    skim_rate_t_per_h: float = 0.70  # 满负荷收捞速率 (t/h)
    skim_efficiency: float = 0.78  # 漂浮/浅湾富集塑料单次作业可拦截比例
    cost_per_km: float = 6.5  # 航行能耗与折旧单价 (元/km)
    fixed_launch_cost: float = 240.0  # 单艘 USV 离泊出动固定成本 (元)
    max_shift_h: float = 12.0  # 暴雨后库湾拦截有效窗口上限 (h)


@dataclass
class UsvRoute:
    """单艘 USV 无人船的多趟次避障水面路径与收捞清单."""

    unit_id: str
    visited_hotspots: list[int]
    trips: list[list[int]]
    total_distance_km: float
    total_mass_intercepted_t: float
    total_time_h: float
    total_cost: float
    waypoint_coords: list[list[float]]  # [[lon, lat], ...] 全部严格位于水域像元中心
    stop_schedule: list[dict] = field(default_factory=list)


@dataclass
class UsvPlan:
    """水库/湖泊 USV 拦污打捞方案与下游河口/开阔洋交接账本."""

    lake_id: str
    dock_lon: float
    dock_lat: float
    inlet_mass_t: float
    total_intercepted_t: float
    interception_pct: float
    estuary_residual_t: float
    total_cost: float
    routes: list[UsvRoute]
    honest_note: str

    def to_dict(self) -> dict:
        return {
            "lake_id": self.lake_id,
            "dock_lon": round(self.dock_lon, 6),
            "dock_lat": round(self.dock_lat, 6),
            "inlet_mass_t": round(self.inlet_mass_t, 4),
            "total_intercepted_t": round(self.total_intercepted_t, 4),
            "interception_pct": round(self.interception_pct, 2),
            "estuary_residual_t": round(self.estuary_residual_t, 4),
            "total_cost": round(self.total_cost, 2),
            "routes": [asdict(r) for r in self.routes],
            "honest_note": self.honest_note,
        }


@dataclass
class WaterNavGraph:
    """基于水体掩膜的 8 邻域可航最短路容器."""

    lake: LakeDomain
    idx_to_rc: list[tuple[int, int]]
    rc_to_idx: dict[tuple[int, int], int]
    graph: csr_matrix


def _geo_dist_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    coslat = max(float(np.cos(np.deg2rad(0.5 * (lat1 + lat2)))), 1e-3)
    return float(np.hypot((lon2 - lon1) * 111.32 * coslat, (lat2 - lat1) * 111.32))


def build_water_nav_graph(lake: LakeDomain) -> WaterNavGraph:
    """在 lake.water_mask 上构建严格避开陆地/半岛的可航行图."""
    water = np.asarray(lake.water_mask, dtype=bool)
    rs, cs = np.where(water)
    idx_to_rc = [(int(r), int(c)) for r, c in zip(rs.tolist(), cs.tolist())]
    rc_to_idx = {rc: i for i, rc in enumerate(idx_to_rc)}

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    for u, (r, c) in enumerate(idx_to_rc):
        lon_u, lat_u = float(lake.lon[c]), float(lake.lat[r])
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < lake.nlat and 0 <= nc < lake.nlon):
                continue
            if not water[nr, nc]:
                continue
            # 对角防切角: 要求相邻两正交格均为水体, 确保路径永不擦陆穿过岸角
            if dr != 0 and dc != 0:
                if not (water[r + dr, c] and water[r, c + dc]):
                    continue
            v = rc_to_idx[(nr, nc)]
            if v <= u:
                continue
            dist = max(
                _geo_dist_km(lon_u, lat_u, float(lake.lon[nc]), float(lake.lat[nr])),
                1e-4,
            )
            rows.extend([u, v])
            cols.extend([v, u])
            data.extend([dist, dist])

    n_nodes = len(idx_to_rc)
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    return WaterNavGraph(
        lake=lake, idx_to_rc=idx_to_rc, rc_to_idx=rc_to_idx, graph=graph
    )


def _snap_to_nearest_water(nav: WaterNavGraph, lon: float, lat: float) -> int:
    if not nav.idx_to_rc:
        return -1
    best_i = 0
    best_d = float("inf")
    lake = nav.lake
    coslat = max(float(np.cos(np.deg2rad(lat))), 1e-3)
    for idx, (r, c) in enumerate(nav.idx_to_rc):
        d = ((float(lake.lon[c]) - lon) * coslat) ** 2 + (float(lake.lat[r]) - lat) ** 2
        if d < best_d:
            best_d = d
            best_i = idx
    return best_i


def find_dock_cell(nav: WaterNavGraph) -> int:
    """选择入湖口附近可航水体像元作为 USV 停泊与卸驳母港."""
    if not nav.idx_to_rc:
        return -1
    ir, ic = nav.lake.inlet_rc
    ir = min(max(ir, 0), nav.lake.nlat - 1)
    ic = min(max(ic, 0), nav.lake.nlon - 1)
    if (ir, ic) in nav.rc_to_idx:
        return nav.rc_to_idx[(ir, ic)]
    return _snap_to_nearest_water(nav, float(nav.lake.lon[ic]), float(nav.lake.lat[ir]))


def _reconstruct_coords(
    nav: WaterNavGraph,
    pred_row: np.ndarray,
    src_idx: int,
    dst_idx: int,
) -> list[list[float]]:
    if src_idx == dst_idx or dst_idx < 0:
        r, c = nav.idx_to_rc[src_idx]
        return [[round(float(nav.lake.lon[c]), 6), round(float(nav.lake.lat[r]), 6)]]
    path_idx: list[int] = []
    cur = int(dst_idx)
    steps = 0
    max_steps = len(nav.idx_to_rc) + 5
    while cur != -9999 and cur != src_idx and steps < max_steps:
        path_idx.append(cur)
        cur = int(pred_row[cur])
        steps += 1
    path_idx.append(int(src_idx))
    path_idx.reverse()
    out: list[list[float]] = []
    for idx in path_idx:
        r, c = nav.idx_to_rc[idx]
        out.append([round(float(nav.lake.lon[c]), 6), round(float(nav.lake.lat[r]), 6)])
    return out


def plan_usv_interception(
    lake_res: LakeCouplingResult,
    *,
    total_inlet_mass_t: float,
    budget_cap: float | None = None,
    config: UsvFleetConfig | None = None,
) -> UsvPlan:
    """在水库可航水域栅格上规划 USV 多趟次打捞调度, 避免陆地穿行."""
    cfg = config or UsvFleetConfig()
    lake = lake_res.lake
    nav = build_water_nav_graph(lake)
    dock_idx = find_dock_cell(nav)

    if dock_idx < 0 or not lake_res.hotspots or total_inlet_mass_t <= 1e-9:
        dock_r, dock_c = lake.inlet_rc
        dock_lon = float(lake.lon[min(max(dock_c, 0), lake.nlon - 1)])
        dock_lat = float(lake.lat[min(max(dock_r, 0), lake.nlat - 1)])
        residual = max(0.0, float(total_inlet_mass_t) * (1.0 - 0.0))
        return UsvPlan(
            lake_id=lake.lake_id,
            dock_lon=dock_lon,
            dock_lat=dock_lat,
            inlet_mass_t=float(total_inlet_mass_t),
            total_intercepted_t=0.0,
            interception_pct=0.0,
            estuary_residual_t=round(residual, 4),
            total_cost=0.0,
            routes=[],
            honest_note="无有效库湾热点或入湖负荷为零, 未出动 USV 船队.",
        )

    dock_r, dock_c = nav.idx_to_rc[dock_idx]
    dock_lon, dock_lat = float(lake.lon[dock_c]), float(lake.lat[dock_r])

    # 映射各热点到可航水体像元并计算有效可打捞量 (纯搁浅极高点按折减效率)
    hotspot_nodes: list[dict] = []
    for h in lake_res.hotspots:
        widx = _snap_to_nearest_water(nav, h.lon, h.lat)
        if widx < 0:
            continue
        # 漂浮 + 浅水湾未硬化部分可由 USV 收捞; 深度搁浅部分效率按经验折减
        avail_eff = cfg.skim_efficiency * (1.0 - 0.42 * float(h.beached_fraction))
        rec_mass = max(
            0.0, float(total_inlet_mass_t) * float(h.mass_fraction) * avail_eff
        )
        if rec_mass <= 1e-4:
            continue
        hotspot_nodes.append(
            {
                "hotspot_id": int(h.hotspot_id),
                "water_idx": widx,
                "lon": float(lake.lon[nav.idx_to_rc[widx][1]]),
                "lat": float(lake.lat[nav.idx_to_rc[widx][0]]),
                "recoverable_t": rec_mass,
            }
        )

    if not hotspot_nodes:
        return UsvPlan(
            lake_id=lake.lake_id,
            dock_lon=dock_lon,
            dock_lat=dock_lat,
            inlet_mass_t=float(total_inlet_mass_t),
            total_intercepted_t=0.0,
            interception_pct=0.0,
            estuary_residual_t=round(float(total_inlet_mass_t), 4),
            total_cost=0.0,
            routes=[],
            honest_note="热点全数搁浅且可收捞量为零, 建议转岸线人工捡拾.",
        )

    # 只对 {码头} ∪ {热点集合} 批量求 Dijkstra 距离矩阵与前驱表
    key_indices = [dock_idx] + [hn["water_idx"] for hn in hotspot_nodes]
    dist_mat, pred_mat = dijkstra(
        nav.graph, directed=False, indices=key_indices, return_predecessors=True
    )
    node_pos_map = {widx: pos for pos, widx in enumerate(key_indices)}

    # 过滤从母港不可达的孤立水域热点
    unassigned = [
        hn for hn in hotspot_nodes if np.isfinite(dist_mat[0, hn["water_idx"]])
    ]

    routes: list[UsvRoute] = []
    budget_used = 0.0
    for u_i in range(max(1, int(cfg.n_usvs))):
        if not unassigned:
            break
        cur_pos = 0  # 从母港 dock 出发
        cur_widx = dock_idx
        cur_load = 0.0
        cur_time_h = 0.0
        cur_dist_km = 0.0
        launched_cost = cfg.fixed_launch_cost
        if budget_cap is not None and (budget_used + launched_cost) > budget_cap + 1e-6:
            break

        trips: list[list[int]] = [[]]
        visited_ids: list[int] = []
        stop_sched: list[dict] = []
        coords_poly: list[list[float]] = [[round(dock_lon, 6), round(dock_lat, 6)]]
        intercepted_this_usv = 0.0

        while unassigned:
            best_score = -1.0
            best_idx = -1
            best_meta: dict | None = None

            for idx_cand, cand in enumerate(unassigned):
                cand_widx = cand["water_idx"]
                cand_pos = node_pos_map[cand_widx]
                mass_take = min(float(cand["recoverable_t"]), cfg.capacity_t)
                need_reload = (cur_load + mass_take) > cfg.capacity_t + 1e-9

                if need_reload and cur_widx != dock_idx:
                    d_to_dock = float(dist_mat[cur_pos, dock_idx])
                    d_dock_to_c = float(dist_mat[0, cand_widx])
                    d_c_to_dock = float(dist_mat[cand_pos, dock_idx])
                    leg_km = d_to_dock + d_dock_to_c
                    unload_h = 0.25
                else:
                    leg_km = float(dist_mat[cur_pos, cand_widx])
                    d_c_to_dock = float(dist_mat[cand_pos, dock_idx])
                    unload_h = 0.0

                if not (np.isfinite(leg_km) and np.isfinite(d_c_to_dock)):
                    continue
                skim_h = mass_take / max(cfg.skim_rate_t_per_h, 0.1)
                ret_h = d_c_to_dock / max(cfg.speed_kmh, 0.5)
                travel_h = leg_km / max(cfg.speed_kmh, 0.5)
                end_time_with_return = cur_time_h + unload_h + travel_h + skim_h + ret_h
                if end_time_with_return > cfg.max_shift_h + 1e-6:
                    continue

                projected_cost = (
                    budget_used
                    + launched_cost
                    + (cur_dist_km + leg_km + d_c_to_dock) * cfg.cost_per_km
                )
                if budget_cap is not None and projected_cost > budget_cap + 1e-6:
                    continue

                # 目标: 单位航程与耗时拦获最多质量
                score = mass_take / max(travel_h + skim_h + 0.05, 0.05)
                if score > best_score:
                    best_score = score
                    best_idx = idx_cand
                    best_meta = {
                        "need_reload": need_reload and cur_widx != dock_idx,
                        "leg_km": leg_km,
                        "travel_h": travel_h,
                        "skim_h": skim_h,
                        "unload_h": unload_h,
                        "mass_take": mass_take,
                    }

            if best_idx < 0 or best_meta is None:
                break

            chosen = unassigned.pop(best_idx)
            c_widx = chosen["water_idx"]
            c_pos = node_pos_map[c_widx]

            if best_meta["need_reload"]:
                seg_back = _reconstruct_coords(
                    nav, pred_mat[cur_pos], cur_widx, dock_idx
                )
                coords_poly.extend(seg_back[1:])
                cur_dist_km += float(dist_mat[cur_pos, dock_idx])
                cur_time_h += (
                    float(dist_mat[cur_pos, dock_idx]) / max(cfg.speed_kmh, 0.5)
                    + best_meta["unload_h"]
                )
                cur_widx = dock_idx
                cur_pos = 0
                cur_load = 0.0
                if trips[-1]:
                    trips.append([])

                seg_go = _reconstruct_coords(nav, pred_mat[0], dock_idx, c_widx)
                coords_poly.extend(seg_go[1:])
                d_leg = float(dist_mat[0, c_widx])
            else:
                seg_go = _reconstruct_coords(nav, pred_mat[cur_pos], cur_widx, c_widx)
                coords_poly.extend(seg_go[1:])
                d_leg = best_meta["leg_km"]

            cur_dist_km += d_leg
            cur_time_h += d_leg / max(cfg.speed_kmh, 0.5)
            arrive_h = round(cur_time_h, 2)
            cur_time_h += best_meta["skim_h"]
            cur_load += best_meta["mass_take"]
            intercepted_this_usv += best_meta["mass_take"]

            hid = chosen["hotspot_id"]
            trips[-1].append(hid)
            visited_ids.append(hid)
            stop_sched.append(
                {
                    "hotspot_id": hid,
                    "lon": round(chosen["lon"], 6),
                    "lat": round(chosen["lat"], 6),
                    "arrival_h": arrive_h,
                    "intercepted_t": round(best_meta["mass_take"], 4),
                }
            )
            cur_widx = c_widx
            cur_pos = c_pos

            # 若该热点还有超出单船容量的剩余可收质量, 将残余重新挂入待指派队列
            rem = float(chosen["recoverable_t"]) - best_meta["mass_take"]
            if rem > 0.05:
                chosen_rem = dict(chosen)
                chosen_rem["recoverable_t"] = rem
                unassigned.append(chosen_rem)

        if visited_ids:
            # 最终返航母港卸驳
            if cur_widx != dock_idx:
                seg_home = _reconstruct_coords(
                    nav, pred_mat[cur_pos], cur_widx, dock_idx
                )
                coords_poly.extend(seg_home[1:])
                d_home = float(dist_mat[cur_pos, dock_idx])
                cur_dist_km += d_home
                cur_time_h += d_home / max(cfg.speed_kmh, 0.5)
            route_cost = launched_cost + cur_dist_km * cfg.cost_per_km
            budget_used += route_cost
            routes.append(
                UsvRoute(
                    unit_id=f"USV_{u_i + 1}",
                    visited_hotspots=visited_ids,
                    trips=[t for t in trips if t],
                    total_distance_km=round(cur_dist_km, 3),
                    total_mass_intercepted_t=round(intercepted_this_usv, 4),
                    total_time_h=round(cur_time_h, 2),
                    total_cost=round(route_cost, 2),
                    waypoint_coords=coords_poly,
                    stop_schedule=stop_sched,
                )
            )

    tot_int = float(sum(r.total_mass_intercepted_t for r in routes))
    tot_int = min(tot_int, float(total_inlet_mass_t))
    tot_cost = float(sum(r.total_cost for r in routes))
    pct = (
        (tot_int / float(total_inlet_mass_t) * 100.0)
        if total_inlet_mass_t > 1e-9
        else 0.0
    )
    residual = max(0.0, float(total_inlet_mass_t) - tot_int)

    return UsvPlan(
        lake_id=lake.lake_id,
        dock_lon=dock_lon,
        dock_lat=dock_lat,
        inlet_mass_t=round(float(total_inlet_mass_t), 4),
        total_intercepted_t=round(tot_int, 4),
        interception_pct=round(pct, 2),
        estuary_residual_t=round(residual, 4),
        total_cost=round(tot_cost, 2),
        routes=routes,
        honest_note=(
            "基于 lake.water_mask 8 邻域 Dijkstra 避障路径规划 (绝不穿陆地); "
            "打捞率 skim_efficiency 为 C 级先验参数, 实战须按风浪与水草密度修正."
        ),
    )


def extract_lake_animation_frames(
    lake_res: LakeCouplingResult,
    storm: StormScenario,
    *,
    max_particles: int = 200,
) -> dict:
    """从 BeachingResult 提取轻量化的逐帧水库粒子轨迹, 供控制台 4D 时序回放."""
    b = lake_res.beaching
    n_p, n_save = b.lon.shape
    total_h = (
        float(storm.times_h[-1] - storm.times_h[0]) if len(storm.times_h) else 48.0
    )
    times_h = [round(float(x), 2) for x in np.linspace(0.0, total_h, max(1, n_save))]

    if n_p == 0 or n_save == 0:
        return {"times_h": times_h, "frames": [[] for _ in times_h]}

    if n_p > max_particles:
        pick = np.linspace(0, n_p - 1, max_particles, dtype=int)
    else:
        pick = np.arange(n_p, dtype=int)

    frames: list[list[list]] = []
    for k in range(n_save):
        pts: list[list] = []
        lo_col = b.lon[pick, k]
        la_col = b.lat[pick, k]
        st_col = b.state[pick, k]
        ok = np.isfinite(lo_col) & np.isfinite(la_col) & (b.exit_code[pick] == 0)
        for lo, la, st in zip(
            lo_col[ok].tolist(), la_col[ok].tolist(), st_col[ok].tolist()
        ):
            pts.append([round(float(lo), 6), round(float(la), 6), int(st)])
        frames.append(pts)

    return {"times_h": times_h, "frames": frames}


def build_estuary_handover_summary(
    release_source: ReleaseSource,
    usv_plan: UsvPlan,
    wg: WatershedGraph,
) -> dict:
    """生成下接 flotsam_pipeline 开阔洋/河口内核的交接契约摘要."""
    out_r = next((r for r in wg.reaches if r.downstream_id is None), wg.reaches[-1])
    rel_t = (
        np.asarray(release_source.release_times, dtype=np.float64)
        if release_source.release_times is not None
        else np.array([], dtype=np.float64)
    )
    t0 = float(rel_t.min()) if len(rel_t) else 0.0
    t1 = float(rel_t.max()) if len(rel_t) else 0.0
    float_share = float(getattr(usv_plan, "estuary_residual_t", 0.0))
    return {
        "schema": "flotsam.release-source-handover/v1",
        "watershed_id": wg.watershed_id,
        "outlet_reach_id": out_r.reach_id,
        "outlet_lon": round(float(out_r.lon), 6),
        "outlet_lat": round(float(out_r.lat), 6),
        "n_particles": int(len(rel_t)),
        "watershed_export_t": usv_plan.inlet_mass_t,
        "usv_intercepted_t": usv_plan.total_intercepted_t,
        "net_downstream_residual_t": round(float_share, 4),
        "t_start_unix": t0,
        "t_end_unix": t1,
        "honest_note": (
            "该交接包已封装为 flotsam_pipeline.models.ReleaseSource 兼容时间分布, "
            "可直接喂入大洋/近岸平流模块继续向近海追踪 (经 `outlet_flux_to_release_source`)."
        ),
    }
