"""
② mission_planner — 概率场 + 无人机约束 + 风窗口 → 巡航计划
============================================================

v0.2 贪心规划算法 (可替换, 见架构文档 §2.②):
1. 概率场按"期望发现量"排序取 top-K 目标格
2. 目标格按距离聚类, 每簇分配一架无人机
3. 每机: 基地 → 簇内航点 (最近邻排序) → 基地, 受航程约束裁剪
4. 时间调度: 所有出击落在风窗口内

设计参考: docs/agentic_pipeline_architecture.md §2.②
"""

from __future__ import annotations

import numpy as np

from .models import (
    DroneSpec,
    MissionPlan,
    ProbabilityField,
    Sortie,
    Waypoint,
    WindWindow,
)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(a)))


def select_target_cells(
    pf: ProbabilityField,
    top_k: int = 20,
    min_prob: float = 1e-4,
) -> list[tuple[int, int, float]]:
    """按期望发现量选 top-K 目标格.

    Returns:
        [(lat_idx, lon_idx, expected_value)] 降序
    """
    cell_area = pf.cell_area_km2()
    expected = pf.prob * cell_area  # 概率 × 面积 = 期望发现权重
    flat = expected.ravel()
    order = np.argsort(flat)[::-1]
    targets = []
    for idx in order:
        if len(targets) >= top_k:
            break
        yi, xi = divmod(int(idx), pf.nlon)
        if flat[idx] < min_prob:
            break
        targets.append((yi, xi, float(flat[idx])))
    return targets


def cluster_targets(
    targets: list[tuple[int, int, float]],
    pf: ProbabilityField,
    cluster_radius_km: float = 30.0,
) -> list[list[tuple[int, int, float]]]:
    """贪心距离聚类: 依次取最远未分配点为种子, 吸收半径内的点."""
    remaining = list(targets)
    clusters = []
    centers_lon = np.array([pf.lon[t[1]] for t in targets])
    centers_lat = np.array([pf.lat[t[0]] for t in targets])

    while remaining:
        # 选剩余点中离所有已建簇中心最远的作为新种子 (分散覆盖)
        seed = remaining[0]
        if clusters:
            max_min_d = -1.0
            for t in remaining:
                tl = (pf.lon[t[1]], pf.lat[t[0]])
                min_d = min(
                    haversine_km(tl[1], tl[0], pf.lon[c[0][1]], pf.lat[c[0][0]])
                    for c in clusters
                )
                if min_d > max_min_d:
                    max_min_d = min_d
                    seed = t
        cluster = [seed]
        remaining.remove(seed)
        slon, slat = pf.lon[seed[1]], pf.lat[seed[0]]
        for t in list(remaining):
            if (
                haversine_km(pf.lat[t[0]], pf.lon[t[1]], slat, slon)
                <= cluster_radius_km
            ):
                cluster.append(t)
                remaining.remove(t)
        clusters.append(cluster)
    return clusters


def plan_sortie(
    drone_id: int,
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
    t_start: float,
) -> Sortie | None:
    """为单簇规划一条航线: 基地 → 最近邻遍历簇内格 → 基地, 航程约束裁剪."""
    if not cluster:
        return None

    # 簇内航点 (最近邻排序, 从基地出发)
    points = [(pf.lon[xi], pf.lat[yi]) for yi, xi, _ in cluster]
    route = [(spec.base_lon, spec.base_lat)]
    unvisited = list(points)
    cur = route[0]
    while unvisited:
        nxt = min(unvisited, key=lambda p: haversine_km(cur[1], cur[0], p[1], p[0]))
        route.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    route.append((spec.base_lon, spec.base_lat))  # 返航

    # 航程约束裁剪: 必须为返航预留油量.
    # 规则: 累计 outbound 距离 + 当前点到基地的直线返航距离 <= max_range
    max_range = spec.range_km
    trimmed = [route[0]]
    dist = 0.0
    for i in range(1, len(route) - 1):  # 不含最后的返航点
        leg = haversine_km(route[i - 1][1], route[i - 1][0], route[i][1], route[i][0])
        back = haversine_km(route[i][1], route[i][0], spec.base_lat, spec.base_lon)
        if dist + leg + back > max_range:
            break  # 再往前就回不来了, 停止扩展
        trimmed.append(route[i])
        dist += leg
    # 加上返航段
    back_leg = haversine_km(
        trimmed[-1][1], trimmed[-1][0], spec.base_lat, spec.base_lon
    )
    trimmed.append((spec.base_lon, spec.base_lat))
    dist += back_leg

    # 时间推算
    speed_kmh = spec.cruise_speed_ms * 3.6
    duration_h = dist / speed_kmh
    # 续航约束
    duration_h = min(duration_h, spec.endurance_h)
    t_end = t_start + duration_h * 3600

    waypoints = []
    t = t_start
    for i, (lo, la) in enumerate(trimmed):
        waypoints.append(Waypoint(lon=lo, lat=la, t_arrive=t))
        if i + 1 < len(trimmed):
            leg = haversine_km(la, lo, trimmed[i + 1][1], trimmed[i + 1][0])
            t += leg / speed_kmh * 3600

    return Sortie(
        drone_id=drone_id,
        waypoints=waypoints,
        t_start=t_start,
        t_end=t_end,
        target_cells=[(yi, xi) for yi, xi, _ in cluster],
        distance_km=dist,
    )


def find_wind_windows(
    t_start: float,
    t_end: float,
    wind_uv_fn=None,
    lat: float = 31.0,
    lon: float = 122.0,
    max_wind_ms: float = 12.0,
    step_h: float = 1.0,
) -> list[WindWindow]:
    """扫描时间轴, 找出风速低于阈值的连续可飞窗口.

    wind_uv_fn: fn(lat, lon, t) -> (u, v); None = 始终可飞 (无风约束).
    """
    if wind_uv_fn is None:
        return [WindWindow(t_start=t_start, t_end=t_end, max_wind_ms=0.0)]

    windows = []
    t = t_start
    step = step_h * 3600
    cur_start = None
    cur_max = 0.0
    while t <= t_end:
        u, v = wind_uv_fn(np.array([lat]), np.array([lon]), np.array([t]))
        speed = float(np.sqrt(u[0] ** 2 + v[0] ** 2))
        flyable = speed <= max_wind_ms
        if flyable and cur_start is None:
            cur_start = t
            cur_max = speed
        elif flyable:
            cur_max = max(cur_max, speed)
        elif cur_start is not None:
            windows.append(WindWindow(t_start=cur_start, t_end=t, max_wind_ms=cur_max))
            cur_start = None
        t += step
    if cur_start is not None:
        windows.append(WindWindow(t_start=cur_start, t_end=t_end, max_wind_ms=cur_max))
    return windows


def plan_mission(
    pf: ProbabilityField,
    spec: DroneSpec,
    t_start: float,
    planning_horizon_h: float = 24.0,
    top_k: int = 20,
    cluster_radius_km: float = 30.0,
    wind_uv_fn=None,
) -> MissionPlan:
    """端到端任务规划: 概率场 → 目标格 → 聚类 → 分机 → 风窗口调度.

    Args:
        pf: 漂移概率场
        spec: 无人机队规格
        t_start: 规划起始时刻 (unix seconds)
        planning_horizon_h: 规划时长 (小时)
        wind_uv_fn: 风场函数 (用于风窗口判定); None = 无风约束
    """
    t_end = t_start + planning_horizon_h * 3600

    # 1. 风窗口
    center_lat = float(pf.lat.mean())
    center_lon = float(pf.lon.mean())
    windows = find_wind_windows(
        t_start, t_end, wind_uv_fn, center_lat, center_lon, spec.max_wind_ms
    )

    # 2. 目标格 + 聚类
    targets = select_target_cells(pf, top_k=top_k)
    clusters = cluster_targets(targets, pf, cluster_radius_km)

    # 3. 分机: 每架无人机领一个簇 (按期望价值降序分配)
    clusters.sort(key=lambda c: sum(t[2] for t in c), reverse=True)
    sorties = []
    for i, cluster in enumerate(clusters[: spec.n_drones]):
        # 调度到第一个风窗口 (v0.2 简化: 所有机同窗口并行)
        if windows:
            s_t = windows[0].t_start
        else:
            s_t = t_start  # 无窗口 = 无风约束
        sortie = plan_sortie(i, cluster, pf, spec, s_t)
        if sortie:
            sorties.append(sortie)

    return MissionPlan(
        sorties=sorties,
        wind_windows=windows,
        meta={
            "planning_horizon_h": planning_horizon_h,
            "top_k": top_k,
            "n_clusters": len(clusters),
            "n_targets": len(targets),
        },
    )
