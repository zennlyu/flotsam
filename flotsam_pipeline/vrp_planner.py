"""
②b vrp_planner — VRP/TSP 航线优化 (W8)
========================================

针对 mission_planner 的三个工程短板 (见 ITERATION_STATE W8):
1. boustrophedon 扫描线固定东西向 → 斜向狭长簇要多飞很多转场
2. 所有架次塞 windows[0] → 多风窗口时浪费后续窗口
3. 机间分配只按簇价值降序 → 无空间/时序考量

本模块提供**纯 numpy 启发式**升级 (OR-Tools 作为可选依赖不强制):

- `cluster_principal_axis`: 簇内格 PCA 主轴方向 (局部 km 平面)
- `pca_sweep_lines`: 沿主轴旋转的 boustrophedon 扫描线 — 狭长斜向簇
  的总线长显著短于东西向 (转场段减少)
- `cells_under_segments`: 任意方向线段的覆盖判定 (点到线段距离),
  替代仅支持东西向的 _cells_under_lines
- `schedule_across_windows`: 把架次按时序铺到多个风窗口 (而非全塞第一个)

设计原则: 全部为**纯函数**, 不修改 mission_planner 默认行为;
经 plan_sortie(path_mode="boustrophedon_pca") 与
plan_mission(multi_window=True) opt-in 接入, 供 A/B 对比.

诚实边界:
- PCA 在局部切平面 (等距圆柱近似) 计算, 高纬度/大区域有投影误差;
  巡航区通常 <2°, 误差可忽略
- 主轴对近圆簇 (特征值接近) 方向不稳定, 此时东西向与 PCA 差异很小,
  不会更差 (线长下界由簇包围盒在主轴上的投影决定)
- 多窗口调度是贪心时序铺排, 非全局最优 VRP; 机间空间分配仍按簇价值
"""

from __future__ import annotations

from .geo import KM_PER_DEG_LAT

import numpy as np

from .models import DroneSpec, ProbabilityField, WindWindow


def _cluster_xy_km(
    cluster: list[tuple[int, int, float]], pf: ProbabilityField
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """簇内格中心 → 局部切平面 km 坐标 (x 东, y 北).

    Returns: (x, y, lon0, lat0), lon0/lat0 为展开原点 (簇质心).
    """
    lats = np.array([float(pf.lat[yi]) for yi, xi, v in cluster])
    lons = np.array([float(pf.lon[xi]) for yi, xi, v in cluster])
    lat0 = float(lats.mean())
    lon0 = float(lons.mean())
    x = (lons - lon0) * KM_PER_DEG_LAT * np.cos(np.deg2rad(lat0))
    y = (lats - lat0) * KM_PER_DEG_LAT
    return x, y, lon0, lat0


def cluster_principal_axis(
    cluster: list[tuple[int, int, float]], pf: ProbabilityField
) -> float:
    """簇内格分布的 PCA 主轴方向角 (弧度, 自正东逆时针).

    单格或重合点返回 0.0 (东西向). 用协方差矩阵特征分解,
    主轴 = 最大特征值对应特征向量.
    """
    if len(cluster) < 2:
        return 0.0
    x, y, _, _ = _cluster_xy_km(cluster, pf)
    pts = np.stack([x - x.mean(), y - y.mean()], axis=1)
    cov = np.cov(pts.T)
    if not np.all(np.isfinite(cov)):
        return 0.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    return float(np.arctan2(principal[1], principal[0]))


def pca_sweep_lines(
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
    max_lines: int = 24,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """沿簇 PCA 主轴的 boustrophedon 扫描线.

    步骤: 格中心 → km → 旋转 −θ 使主轴水平 → 按旋转后 y 分行
    (bin 宽 = 格距) → 每行铺线 (跨该行 x 的 min..max) → 旋转回 +θ → 转回经纬度.

    与 mission_planner.boustrophedon_lines 同返回格式:
        [(west_end, east_end)] 每线两端 (lon, lat), 按旋转系 y 自南向北.
    """
    if not cluster:
        return []
    res = float(pf.meta.get("grid_res_deg", 0.0))
    if res <= 0 and len(pf.lat) > 1:
        res = float(abs(pf.lat[1] - pf.lat[0]))
    if res <= 0:
        res = 0.1
    res_km = res * KM_PER_DEG_LAT

    x, y, lon0, lat0 = _cluster_xy_km(cluster, pf)
    vals = np.array([v for _, _, v in cluster])
    theta = cluster_principal_axis(cluster, pf)
    ca, sa = np.cos(-theta), np.sin(-theta)
    xr = x * ca - y * sa
    yr = x * sa + y * ca

    # 按旋转系 y 分行 (bin 宽 = 格距, 四舍五入归箱)
    bin_idx = np.round(yr / res_km).astype(int)
    lines_r = []  # (x_min, x_max, y_line, value)
    for b in np.unique(bin_idx):
        m = bin_idx == b
        xr_b = xr[m]
        x_min, x_max = float(xr_b.min()), float(xr_b.max())
        # 单格行退化为点 → 对称外扩到至少半格, 保证线有非零长度
        if x_max - x_min < res_km / 2:
            mid = (x_min + x_max) / 2
            x_min, x_max = mid - res_km / 4, mid + res_km / 4
        lines_r.append((x_min, x_max, float(yr[m].mean()), float(vals[m].sum())))

    # 自南向北 (旋转系 y 升序)
    lines_r.sort(key=lambda L: L[2])

    # 线数上限: 保留价值最高的 max_lines 条, 再按 y 重排
    if len(lines_r) > max_lines:
        lines_r = sorted(
            sorted(lines_r, key=lambda L: L[3], reverse=True)[:max_lines],
            key=lambda L: L[2],
        )

    # 旋转回 +θ 并转回经纬度
    ca2, sa2 = np.cos(theta), np.sin(theta)
    coslat = np.cos(np.deg2rad(lat0))
    lines = []
    for x_min, x_max, y_line, _ in lines_r:
        ends = []
        for xe in (x_min, x_max):
            xb = xe * ca2 - y_line * sa2
            yb = xe * sa2 + y_line * ca2
            lon = lon0 + xb / (KM_PER_DEG_LAT * coslat)
            lat = lat0 + yb / KM_PER_DEG_LAT
            ends.append((float(lon), float(lat)))
        lines.append((ends[0], ends[1]))
    return lines


def _point_segment_dist_km(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    """点 (px,py) 到线段 (a,b) 的最短距离 (km 平面坐标)."""
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    len2 = abx * abx + aby * aby
    if len2 <= 1e-12:
        return float(np.hypot(apx, apy))
    t = (apx * abx + apy * aby) / len2
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * abx, ay + t * aby
    return float(np.hypot(px - cx, py - cy))


def cells_under_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    cluster: list[tuple[int, int, float]],
    pf: ProbabilityField,
    spec: DroneSpec,
) -> list[tuple[int, int]]:
    """被任意方向线段的条带扫过的簇内格 (点到线段距离 ≤ 半幅宽+半格距).

    与 mission_planner._cells_under_lines 等价, 但支持斜线 (PCA 主轴).
    """
    swath_km = spec.swath_width_m / 1000.0
    res = float(pf.meta.get("grid_res_deg", 0.0))
    if res <= 0 and len(pf.lat) > 1:
        res = float(abs(pf.lat[1] - pf.lat[0]))
    if res <= 0:
        res = 0.1
    tol = max(swath_km, res * KM_PER_DEG_LAT) / 2 + 1e-9

    lat0 = float(pf.lat.mean())
    coslat = np.cos(np.deg2rad(lat0))
    lon0 = float(pf.lon.mean())

    def to_xy(lon, lat):
        return (
            (lon - lon0) * KM_PER_DEG_LAT * coslat,
            (lat - lat0) * KM_PER_DEG_LAT,
        )

    seg_xy = [(*to_xy(w[0], w[1]), *to_xy(e[0], e[1])) for w, e in segments]
    covered = []
    for yi, xi, _ in cluster:
        px, py = to_xy(float(pf.lon[xi]), float(pf.lat[yi]))
        for ax, ay, bx, by in seg_xy:
            if _point_segment_dist_km(px, py, ax, ay, bx, by) <= tol:
                covered.append((yi, xi))
                break
    return covered


def total_line_length_km(
    lines: list[tuple[tuple[float, float], tuple[float, float]]],
) -> float:
    """扫描线总长 (km, 不含转场). 用于 A/B 对比 PCA vs 东西向."""
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in lines:
        total += np.hypot(
            (lon2 - lon1) * KM_PER_DEG_LAT * np.cos(np.deg2rad((lat1 + lat2) / 2)),
            (lat2 - lat1) * KM_PER_DEG_LAT,
        )
    return float(total)


def schedule_across_windows(
    n_sorties: int,
    windows: list[WindWindow],
    t_start: float,
    sortie_duration_h: float,
    turnaround_h: float = 0.25,
) -> list[float]:
    """把 n 个架次按时序贪心铺到多个风窗口.

    每个窗口从 t_start 起依次排架次 (间隔 turnaround), 放不下则移到下一窗口;
    所有窗口都放不下时, 剩余架次排在最后一个窗口起点 (尽力而为).
    无窗口 (无风约束) 时全部从 t_start 依次排.

    Returns:
        每个架次的起飞时刻 (unix seconds), 长度 = n_sorties.
    """
    if n_sorties <= 0:
        return []
    dur = sortie_duration_h * 3600
    gap = turnaround_h * 3600
    if not windows:
        return [t_start + i * (dur + gap) for i in range(n_sorties)]

    starts = []
    wi = 0
    cursor = max(windows[0].t_start, t_start)
    for _ in range(n_sorties):
        # 找能容纳 [cursor, cursor+dur] 的窗口
        while wi < len(windows):
            w = windows[wi]
            c = max(cursor, w.t_start)
            if c + dur <= w.t_end:
                starts.append(c)
                cursor = c + dur + gap
                break
            wi += 1
            if wi < len(windows):
                cursor = max(windows[wi].t_start, t_start)
        else:
            # 所有窗口耗尽: 排在最后一个窗口起点 (尽力而为)
            starts.append(windows[-1].t_start)
    return starts
