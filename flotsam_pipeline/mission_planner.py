"""
② mission_planner — 概率场 + 无人机约束 + 风窗口 → 巡航计划
============================================================

贪心规划算法 (可替换, 见架构文档 §2.②):
1. 概率场按"期望发现量"排序取 top-K 目标格
2. 目标格按距离聚类, 每簇分配一架无人机
3. 每机: 基地 → 簇内覆盖路径 → 基地, 受航程约束裁剪
4. 时间调度: 所有出击落在风窗口内

覆盖路径 (v0.3):
    boustrophedon — 往返"割草机"测绘线: 簇包围盒内按幅宽间距铺设平行线,
    逐线交替方向. 这是真实无人机测绘的标准覆盖模式, 保证条带连续无缝.
    nearest — v0.2 最近邻跳跃路径 (保留, 供对比/回退).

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


def boustrophedon_lines(
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
    max_lines: int = 24,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """为簇生成 boustrophedon (往返割草机) 覆盖线.

    关键: 探测幅宽 (swath) 远小于格距, 所以覆盖线必须**穿过目标格中心**
    才能真正检测到塑料. 做法: 把簇内格按纬度分行 (同一纬度带的格归一行),
    每行铺一条东西向线, 线的纬度 = 该行格的纬度, 经度跨该行格中心的
    min..max. 逐行交替方向即成割草机往返.

    相比"包围盒均匀铺线", 这种方式: (1) 线穿过格中心 → 与最近邻同等覆盖;
    (2) 只跨有格的经度 → 不飞空格; (3) 按纬度系统化扫描 → 真实测绘模式.
    不做半格外延 — 线已穿过格中心, 外延只会浪费航程 (触发航程裁剪).

    Returns:
        [(west_end, east_end)] 每条线两端 (lon, lat), 自南向北排列.
    """
    res = float(pf.meta.get("grid_res_deg", 0.0))
    if res <= 0 and len(pf.lat) > 1:
        res = float(abs(pf.lat[1] - pf.lat[0]))
    if res <= 0:
        res = 0.1

    # 按纬度分行: 用格纬度索引分组 (同 yi = 同一纬度带)
    rows: dict[int, list[tuple[int, int, float]]] = {}
    for yi, xi, v in cluster:
        rows.setdefault(yi, []).append((yi, xi, v))

    # 最小线长: 单格行 (min==max) 会退化为点, 无法定义航向;
    # 对称外扩到至少 min_span, 保证线有非零长度且仍穿过格中心.
    min_span = res / 2

    lines = []
    for yi in sorted(rows.keys()):
        cells = rows[yi]
        lons = [float(pf.lon[xi]) for _, xi, _ in cells]
        la = float(pf.lat[yi])
        lo_min, lo_max = min(lons), max(lons)
        if lo_max - lo_min < min_span:
            mid = (lo_min + lo_max) / 2
            lo_min, lo_max = mid - min_span / 2, mid + min_span / 2
        lines.append(((lo_min, la), (lo_max, la)))

    # 线数上限 (超大簇时取价值最高的行)
    if len(lines) > max_lines:
        row_value = {yi: sum(v for _, _, v in rows[yi]) for yi in rows}
        keep = set(
            sorted(rows.keys(), key=lambda yi: row_value[yi], reverse=True)[:max_lines]
        )
        lines = [
            ln for yi, ln in zip(sorted(rows.keys()), lines) if yi in keep
        ]
    return lines


def _cells_under_lines(
    lines: list[tuple[tuple[float, float], tuple[float, float]]],
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
) -> list[tuple[int, int]]:
    """返回被覆盖线条带扫过的簇内格 (用于 Sortie.target_cells)."""
    swath_deg = (spec.swath_width_m / 1000.0) / 111.32
    res = float(pf.meta.get("grid_res_deg", 0.0))
    if res <= 0 and len(pf.lat) > 1:
        res = float(abs(pf.lat[1] - pf.lat[0]))
    tol = max(swath_deg, res) / 2 + 1e-9
    covered = []
    for yi, xi, _ in cluster:
        la, lo = float(pf.lat[yi]), float(pf.lon[xi])
        for (w, e) in lines:
            if w[1] - tol <= la <= e[1] + tol and w[0] - tol <= lo <= e[0] + tol:
                covered.append((yi, xi))
                break
    return covered


def plan_sortie(
    drone_id: int,
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
    t_start: float,
    path_mode: str = "boustrophedon",
) -> Sortie | None:
    """为单簇规划一条航线: 基地 → 簇内覆盖路径 → 基地, 航程约束裁剪.

    path_mode:
        boustrophedon — 往返测绘线 (默认, 真实无人机测绘标准模式)
        nearest — v0.2 最近邻跳跃路径
    """
    if not cluster:
        return None

    if path_mode == "boustrophedon":
        lines = boustrophedon_lines(cluster, pf, spec)
        # 交替方向: 奇数线西→东, 偶数线东→西 (割草机往返)
        segs = []
        for i, (w, e) in enumerate(lines):
            segs.append([w, e] if i % 2 == 0 else [e, w])
    elif path_mode == "boustrophedon_pca":
        # W8: 沿簇 PCA 主轴的扫描线 (斜向狭长簇转场更短)
        from .vrp_planner import pca_sweep_lines

        lines = pca_sweep_lines(cluster, pf, spec)
        segs = []
        for i, (w, e) in enumerate(lines):
            segs.append([w, e] if i % 2 == 0 else [e, w])
    elif path_mode == "nearest":
        points = [(pf.lon[xi], pf.lat[yi]) for yi, xi, _ in cluster]
        unvisited = list(points)
        segs = []
        cur = (spec.base_lon, spec.base_lat)
        while unvisited:
            nxt = min(
                unvisited, key=lambda p: haversine_km(cur[1], cur[0], p[1], p[0])
            )
            segs.append([nxt])
            unvisited.remove(nxt)
            cur = nxt
        target_cells = [(yi, xi) for yi, xi, _ in cluster]
    else:
        raise ValueError(f"未知 path_mode: {path_mode!r}")

    # 航程约束裁剪: 必须为返航预留油量.
    # 按段推进: 累计距离 + 段末到基地直线返航距离 <= max_range 才纳入该段
    max_range = spec.range_km
    route = [(spec.base_lon, spec.base_lat)]
    included: list[list[tuple[float, float]]] = []
    dist = 0.0
    for seg in segs:
        tentative = dist
        cur = route[-1]
        for pt in seg:
            tentative += haversine_km(cur[1], cur[0], pt[1], pt[0])
            cur = pt
        back = haversine_km(cur[1], cur[0], spec.base_lat, spec.base_lon)
        if tentative + back > max_range:
            break  # 再往前就回不来了, 停止扩展
        route.extend(seg)
        included.append(seg)
        dist = tentative
    # 加上返航段
    back_leg = haversine_km(
        route[-1][1], route[-1][0], spec.base_lat, spec.base_lon
    )
    route.append((spec.base_lon, spec.base_lat))
    dist += back_leg

    if path_mode == "boustrophedon":
        # 只保留被实际飞过的线扫到的格
        flown_lines = []
        for i, seg in enumerate(included):
            w, e = lines[i]
            flown_lines.append((w, e))
        target_cells = _cells_under_lines(flown_lines, cluster, pf, spec)
    elif path_mode == "boustrophedon_pca":
        # 斜线: 用点到线段距离判定覆盖 (W8)
        from .vrp_planner import cells_under_segments

        flown_lines = [lines[i] for i in range(len(included))]
        target_cells = cells_under_segments(flown_lines, cluster, pf, spec)

    # 时间推算
    speed_kmh = spec.cruise_speed_ms * 3.6
    duration_h = dist / speed_kmh
    # 续航约束
    duration_h = min(duration_h, spec.endurance_h)
    t_end = t_start + duration_h * 3600

    waypoints = []
    t = t_start
    for i, (lo, la) in enumerate(route):
        waypoints.append(Waypoint(lon=lo, lat=la, t_arrive=t))
        if i + 1 < len(route):
            leg = haversine_km(la, lo, route[i + 1][1], route[i + 1][0])
            t += leg / speed_kmh * 3600

    return Sortie(
        drone_id=drone_id,
        waypoints=waypoints,
        t_start=t_start,
        t_end=t_end,
        target_cells=target_cells,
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
    path_mode: str = "boustrophedon",
    multi_window: bool = False,
) -> MissionPlan:
    """端到端任务规划: 概率场 → 目标格 → 聚类 → 分机 → 风窗口调度.

    Args:
        pf: 漂移概率场
        spec: 无人机队规格
        t_start: 规划起始时刻 (unix seconds)
        planning_horizon_h: 规划时长 (小时)
        wind_uv_fn: 风场函数 (用于风窗口判定); None = 无风约束
        path_mode: 覆盖路径模式 (boustrophedon | boustrophedon_pca | nearest)
        multi_window: True = 架次按时序铺到多个风窗口 (W8);
            False = 全部塞第一个窗口 (v0.2 行为, 默认向后兼容)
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
    chosen = clusters[: spec.n_drones]

    # 4. 起飞时刻调度
    if multi_window:
        from .vrp_planner import schedule_across_windows

        starts = schedule_across_windows(
            len(chosen), windows, t_start, spec.endurance_h
        )
    else:
        s_t = windows[0].t_start if windows else t_start
        starts = [s_t] * len(chosen)

    sorties = []
    for i, cluster in enumerate(chosen):
        sortie = plan_sortie(i, cluster, pf, spec, starts[i], path_mode=path_mode)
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
            "path_mode": path_mode,
        },
    )
