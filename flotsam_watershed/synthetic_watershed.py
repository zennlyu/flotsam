"""
flotsam_watershed.synthetic_watershed — 确定性标杆合成小流域生成器
====================================================================

构造一座约 36 km² (6 km × 6 km, 150 m 格距, 40×40) 的南方典型城乡结合小流域:
- 地形: 北高南低的树状河谷 DEM, 严格下切河道保证 100% 陆域像元经 D8 闭合汇入河网
- 河网: 6 条有向河段 (西支丘陵 + 东支农田大棚区 → 中游汇合干流 → 总出口断面)
- 地物: 含硬化村道、裸土废弃坑塘、草坡、丘陵灌木、常规农田及**大棚/地膜高虚警区**
- 路网: 镇级环卫中转站 + 连通乡道 (卡车可达) + 丘陵陡坡小路 (仅人工可达)
- 真值堆点 (三类典型结构, 专门检验 L3 源—汇联合运筹智慧):
    A. 临河乡道高逃逸堆点 (车可达、便宜、暴雨必入河 → 应优先岸上抢清)
    B. 西支无路陡坡散落群 (人工清运极贵、同汇入 R_WEST_MID → 应放弃爬山、下游卡口截胡)
    C. 平地干坑大吨位混杂堆 (重量最大但几乎不入河 → 传统按重量贪心会踩坑浪费预算)

诚实边界:
- 这是用于算法正确性、质量守恒与机制对比的**确定性合成流域** (B/C 级),
  不代表任何具体行政区的真实踏勘数据; 真实地理数据经 `flotsam.watershed-graph/v1`
  同构接入.
"""

from __future__ import annotations

import numpy as np

from .models import (
    LANDUSE_BARE,
    LANDUSE_FARMLAND,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
    LANDUSE_RIVER,
    LANDUSE_SHRUB,
    WASTE_BULK_DENSITY_T_PER_M3,
    DumpSite,
    Reach,
    RoadEdge,
    RoadNode,
    StormScenario,
    WatershedGraph,
)


def _cell_center(
    lon: np.ndarray, lat: np.ndarray, row: int, col: int
) -> tuple[float, float]:
    return float(lon[col]), float(lat[row])


def _dist_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    coslat = np.cos(np.deg2rad(0.5 * (lat1 + lat2)))
    dx = (lon2 - lon1) * 111.32 * coslat
    dy = (lat2 - lat1) * 111.32
    return float(np.hypot(dx, dy))


def build_benchmark_watershed(
    watershed_id: str = "taihu_synthetic_36km2",
) -> WatershedGraph:
    """构建确定性标杆合成小流域 (40×40, 150m 分辨率, 约 6km × 6km)."""
    nlat, nlon = 40, 40
    # 长三角近郊典型坐标 (6 km × 6 km)
    lat = np.linspace(
        31.100, 31.154, nlat
    )  # 南→北, 行 0 在最南(出口), 行 39 在最北(源头)
    lon = np.linspace(120.100, 120.163, nlon)

    # 1. 定义 6 条有向河段在网格中的像素折线 (从北向南汇聚到行 0, 列 20)
    #    行号递减 = 向南流向总出口
    reach_cells: dict[int, list[tuple[int, int]]] = {
        0: [(r, 10) for r in range(36, 26, -1)],  # R_WEST_UP
        1: [
            (r, 10 + (26 - r) // 2) for r in range(26, 16, -1)
        ],  # R_WEST_MID -> (17, 14)
        2: [(r, 30) for r in range(36, 26, -1)],  # R_EAST_UP
        3: [
            (r, 30 - (26 - r) // 2) for r in range(26, 16, -1)
        ],  # R_EAST_MID -> (17, 26)
        4: (
            [(16, c) for c in range(15, 26)]  # 东西支汇合段
            + [(r, 20) for r in range(15, 7, -1)]  # R_MAIN_MID
        ),
        5: [(r, 20) for r in range(7, -1, -1)],  # R_OUTLET
    }

    reach_mask = np.full((nlat, nlon), -1, dtype=np.int32)
    for rid_idx, cells in reach_cells.items():
        for r, c in cells:
            reach_mask[r, c] = rid_idx

    # 2. 用 8 邻域 Dijkstra 从河道像元向外生长无洼地 V 型河谷 DEM:
    #    保证每个陆域像元都存在严格单调下坡路径通往最近河段 (100% D8 闭合, 零内流坑),
    #    同时保留西部丘陵较陡 (2.6 m/格)、东部平原较缓 (0.95 m/格) 的地貌非均质性.
    import heapq

    river_bed_elev = np.full((nlat, nlon), np.nan, dtype=np.float64)
    dem_m = np.full((nlat, nlon), np.inf, dtype=np.float64)
    dist_to_river_cells = np.full((nlat, nlon), np.inf, dtype=np.float64)
    pq: list[tuple[float, int, int, float]] = []

    for r in range(nlat):
        for c in range(nlon):
            if reach_mask[r, c] >= 0:
                branch_bonus = 0.25 * abs(c - 20) if r == 16 else 0.0
                z = 4.0 + 0.55 * r + branch_bonus
                river_bed_elev[r, c] = z
                dem_m[r, c] = z
                dist_to_river_cells[r, c] = 0.0
                heapq.heappush(pq, (z, r, c, 0.0))

    d8_steps = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, float(np.sqrt(2.0))),
        (-1, 1, float(np.sqrt(2.0))),
        (1, -1, float(np.sqrt(2.0))),
        (1, 1, float(np.sqrt(2.0))),
    )
    while pq:
        z_cur, cr, cc, d_cur = heapq.heappop(pq)
        if z_cur > dem_m[cr, cc] + 1e-12:
            continue
        for dr, dc, step_len in d8_steps:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < nlat and 0 <= nc < nlon):
                continue
            if reach_mask[nr, nc] >= 0:
                continue
            valley_slope = 2.6 if nc < 18 else (0.95 if nc > 22 else 1.55)
            z_next = z_cur + valley_slope * step_len
            if z_next < dem_m[nr, nc] - 1e-12:
                dem_m[nr, nc] = z_next
                dist_to_river_cells[nr, nc] = d_cur + step_len
                heapq.heappush(pq, (z_next, nr, nc, d_cur + step_len))

    yy, xx = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")

    # 3. 土地利用分类
    landuse = np.full((nlat, nlon), LANDUSE_FARMLAND, dtype=np.int32)
    # 西部丘陵林灌与草坡
    landuse[:, :15] = LANDUSE_SHRUB
    landuse[(dist_to_river_cells <= 2.5) & (xx < 18)] = LANDUSE_GRASS
    # 东部平原大规模塑料大棚与地膜农田 (高视觉虚警带)
    landuse[18:35, 24:38] = LANDUSE_GREENHOUSE
    landuse[6:17, 25:37] = LANDUSE_FARMLAND
    # 河堤草坡与废弃坑塘/裸土
    landuse[(dist_to_river_cells > 0) & (dist_to_river_cells <= 1.8)] = LANDUSE_GRASS
    for r0, c0 in [
        (12, 18),
        (14, 22),
        (21, 25),
        (24, 28),
        (9, 17),
        (19, 15),
        (30, 8),
        (27, 11),
    ]:
        landuse[
            max(0, r0 - 1) : min(nlat, r0 + 2), max(0, c0 - 1) : min(nlon, c0 + 2)
        ] = LANDUSE_BARE
    # 两条主乡道走廊硬化
    landuse[10, 12:36] = LANDUSE_PAVED
    landuse[22, 16:36] = LANDUSE_PAVED
    landuse[4:34, 23] = LANDUSE_PAVED
    # 河道覆写为最高优先级
    landuse[reach_mask >= 0] = LANDUSE_RIVER

    # 4. 构造距乡道 / 距村落 / 距正规垃圾转运站距离场 (单位 m)
    cell_m = 150.0
    road_cells = np.argwhere(landuse == LANDUSE_PAVED)
    villages = np.array(
        [[10, 23], [22, 23], [11, 31], [28, 33], [15, 16], [30, 14]], dtype=np.float64
    )
    transfer_cell = np.array([10.0, 23.0])

    road_dist_m = np.zeros((nlat, nlon), dtype=np.float64)
    village_dist_m = np.zeros((nlat, nlon), dtype=np.float64)
    transfer_dist_m = np.zeros((nlat, nlon), dtype=np.float64)
    for r in range(nlat):
        for c in range(nlon):
            dr = np.hypot(road_cells[:, 0] - r, road_cells[:, 1] - c).min()
            dv = np.hypot(villages[:, 0] - r, villages[:, 1] - c).min()
            dt = float(np.hypot(transfer_cell[0] - r, transfer_cell[1] - c))
            road_dist_m[r, c] = float(dr) * cell_m
            village_dist_m[r, c] = float(dv) * cell_m
            transfer_dist_m[r, c] = dt * cell_m

    # 5. 构建 6 条一维有向河段属性
    def _mid_coord(idx: int) -> tuple[float, float]:
        pts = reach_cells[idx]
        mr, mc = pts[len(pts) // 2]
        return _cell_center(lon, lat, mr, mc)

    reaches = [
        Reach(
            reach_id="R_WEST_UP",
            downstream_id="R_WEST_MID",
            length_m=1500.0,
            slope=0.008,
            width_m=6.0,
            curvature=0.35,
            veg_frac=0.55,
            hyacinth_frac=0.05,
            struct_factor=0.15,
            q_base_m3s=0.6,
            q_crit_m3s=3.2,
            lon=_mid_coord(0)[0],
            lat=_mid_coord(0)[1],
            intercept_feasible=False,  # 峡谷无施工通道
            intercept_cost=3500.0,
            intercept_efficiency=0.50,
            background_flux_t=0.05,
        ),
        Reach(
            reach_id="R_WEST_MID",
            downstream_id="R_MAIN_MID",
            length_m=1650.0,
            slope=0.004,
            width_m=10.0,
            curvature=0.55,
            veg_frac=0.45,
            hyacinth_frac=0.20,
            struct_factor=0.50,  # 桥墩与滚水堰天然卡口
            q_base_m3s=1.2,
            q_crit_m3s=4.5,
            lon=_mid_coord(1)[0],
            lat=_mid_coord(1)[1],
            intercept_feasible=True,
            intercept_cost=1600.0,  # 关键低成本卡口拦截点!
            intercept_efficiency=0.72,
            background_flux_t=0.10,
        ),
        Reach(
            reach_id="R_EAST_UP",
            downstream_id="R_EAST_MID",
            length_m=1500.0,
            slope=0.003,
            width_m=7.0,
            curvature=0.25,
            veg_frac=0.30,
            hyacinth_frac=0.35,
            struct_factor=0.20,
            q_base_m3s=0.7,
            q_crit_m3s=3.5,
            lon=_mid_coord(2)[0],
            lat=_mid_coord(2)[1],
            intercept_feasible=True,
            intercept_cost=1800.0,
            intercept_efficiency=0.62,
            background_flux_t=0.08,
        ),
        Reach(
            reach_id="R_EAST_MID",
            downstream_id="R_MAIN_MID",
            length_m=1650.0,
            slope=0.0025,
            width_m=11.0,
            curvature=0.40,
            veg_frac=0.40,
            hyacinth_frac=0.45,  # 水葫芦富集带
            struct_factor=0.35,
            q_base_m3s=1.4,
            q_crit_m3s=4.8,
            lon=_mid_coord(3)[0],
            lat=_mid_coord(3)[1],
            intercept_feasible=True,
            intercept_cost=1750.0,
            intercept_efficiency=0.68,
            background_flux_t=0.12,
        ),
        Reach(
            reach_id="R_MAIN_MID",
            downstream_id="R_OUTLET",
            length_m=1800.0,
            slope=0.0018,
            width_m=18.0,
            curvature=0.30,
            veg_frac=0.25,
            hyacinth_frac=0.15,
            struct_factor=0.40,
            q_base_m3s=2.8,
            q_crit_m3s=8.5,
            lon=_mid_coord(4)[0],
            lat=_mid_coord(4)[1],
            intercept_feasible=True,
            intercept_cost=3200.0,  # 宽干流洪水流速高 (>2 m/s), 拦污锚固贵且潜流漏失大
            intercept_efficiency=0.45,
            background_flux_t=0.15,
        ),
        Reach(
            reach_id="R_OUTLET",
            downstream_id=None,
            length_m=1200.0,
            slope=0.0012,
            width_m=24.0,
            curvature=0.15,
            veg_frac=0.15,
            hyacinth_frac=0.10,
            struct_factor=0.25,
            q_base_m3s=3.2,
            q_crit_m3s=9.5,
            lon=_mid_coord(5)[0],
            lat=_mid_coord(5)[1],
            intercept_feasible=True,
            intercept_cost=4200.0,  # 24m 宽行洪河口布设成本极高, 洪峰下潜逃逸明显
            intercept_efficiency=0.35,
            background_flux_t=0.0,
        ),
    ]

    # 6. 构建乡道路网图 (12 个节点: 0=镇级中转站/车场, 1-8=乡道节点, 9-11=西支陡坡小路节点)
    node_grid = [
        (0, 10, 23, "depot"),  # 车场兼正规中转站
        (1, 10, 16, "village"),  # 西南村口
        (2, 10, 31, "village"),  # 东南村口
        (3, 15, 23, "junction"),  # 汇合桥头
        (4, 22, 23, "village"),  # 中北中心村
        (5, 22, 16, "junction"),  # 西支中游桥头
        (6, 22, 31, "junction"),  # 东支农田路
        (7, 29, 23, "junction"),  # 北部乡道末端
        (8, 29, 32, "village"),  # 东北大棚村
        (9, 26, 11, "site_access"),  # 西支陡坡小路入口
        (10, 31, 9, "site_access"),  # 西北峡谷深处
        (11, 34, 11, "site_access"),  # 西北山脊沟壑
    ]
    road_nodes = [
        RoadNode(
            node_id=nid,
            lon=_cell_center(lon, lat, r, c)[0],
            lat=_cell_center(lon, lat, r, c)[1],
            kind=kind,
        )
        for nid, r, c, kind in node_grid
    ]
    node_map = {n.node_id: n for n in road_nodes}

    raw_edges = [
        (0, 1, True),
        (0, 2, True),
        (0, 3, True),
        (1, 5, True),
        (2, 6, True),
        (3, 4, True),
        (4, 5, True),
        (4, 6, True),
        (4, 7, True),
        (6, 8, True),
        (7, 8, True),
        # 西支丘陵无卡车路, 仅人工小路
        (5, 9, False),
        (9, 10, False),
        (10, 11, False),
    ]
    road_edges = [
        RoadEdge(
            u=u,
            v=v,
            length_km=round(
                _dist_km(
                    node_map[u].lon, node_map[u].lat, node_map[v].lon, node_map[v].lat
                )
                * 1.18,
                3,
            ),
            truck_accessible=truck_ok,
        )
        for u, v, truck_ok in raw_edges
    ]

    return WatershedGraph(
        watershed_id=watershed_id,
        name="长三角近郊标杆合成小流域 (36 km²)",
        lon=lon,
        lat=lat,
        dem_m=dem_m,
        landuse=landuse,
        road_dist_m=road_dist_m,
        village_dist_m=village_dist_m,
        transfer_station_dist_m=transfer_dist_m,
        reach_mask=reach_mask,
        reaches=reaches,
        road_nodes=road_nodes,
        road_edges=road_edges,
        depot_node_id=0,
        transfer_node_id=0,
        meta={
            "kind": "synthetic_benchmark",
            "cell_size_m": cell_m,
            "area_km2": round((nlat * cell_m / 1000.0) * (nlon * cell_m / 1000.0), 2),
            "honest_note": "确定性合成标杆流域, 用于物理自洽与运筹机制对比, 非真实踏勘数据",
        },
    )


def build_benchmark_dump_sites(wg: WatershedGraph) -> list[DumpSite]:
    """生成 14 处结构清晰的农村露天垃圾堆真值 (A 临河抢险 / B 陡坡贵点 / C 平地大堆)."""
    # (site_id, row, col, mass_t, waste_class, access_mode, road_node_id, base_cost, rebound_days, last_cleaned_days)
    specs = [
        # --- Group A: 临河乡道高逃逸堆点 (卡车可达、成本低、暴雨极易冲入河) ---
        ("S_A1_EAST_BANK", 23, 27, 2.4, "film_bag", "truck", 6, 650.0, 18.0, 26.0),
        ("S_A2_EAST_CULVERT", 20, 26, 2.8, "packaging", "truck", 6, 720.0, 20.0, 30.0),
        ("S_A3_MAIN_BRIDGE", 14, 21, 3.1, "bottle_cup", "truck", 3, 680.0, 14.0, 22.0),
        ("S_A4_MAIN_SLOPE", 11, 19, 2.2, "film_bag", "truck", 1, 620.0, 16.0, 28.0),
        ("S_A5_EAST_DITCH", 27, 29, 2.0, "agri_mulch", "truck", 8, 760.0, 25.0, 40.0),
        # --- Group B: 西支无路陡坡散落群 (人工清理极贵, 全部汇入 R_WEST_MID) ---
        ("S_B1_GORGE_N", 34, 11, 1.5, "film_bag", "manual", 11, 3200.0, 35.0, 60.0),
        ("S_B2_GORGE_W", 32, 9, 1.8, "packaging", "manual", 10, 3400.0, 30.0, 55.0),
        ("S_B3_GORGE_M", 29, 9, 1.6, "bottle_cup", "manual", 10, 3100.0, 28.0, 50.0),
        ("S_B4_RAVINE_1", 26, 12, 1.7, "film_bag", "manual", 9, 2900.0, 32.0, 48.0),
        ("S_B5_RAVINE_2", 24, 10, 1.4, "packaging", "manual", 9, 2800.0, 30.0, 45.0),
        # --- Group C: 平地远离河道的大吨位混杂/建筑垃圾堆 (重量大但暴雨几乎不入河) ---
        ("S_C1_FLAT_PIT_E", 10, 35, 6.2, "bulky_mixed", "truck", 2, 1150.0, 45.0, 90.0),
        ("S_C2_FLAT_YARD", 12, 34, 5.5, "bulky_mixed", "truck", 2, 1080.0, 50.0, 80.0),
        ("S_C3_VILLAGE_DRY", 21, 36, 4.8, "bulky_mixed", "truck", 6, 980.0, 40.0, 70.0),
        ("S_C4_NORTH_PAD", 31, 24, 4.5, "bulky_mixed", "truck", 7, 1020.0, 45.0, 75.0),
    ]

    sites: list[DumpSite] = []
    for sid, r, c, mass_t, wclass, access, nid, cost, reb_d, last_d in specs:
        lo, la = _cell_center(wg.lon, wg.lat, r, c)
        rho = WASTE_BULK_DENSITY_T_PER_M3[wclass]
        sites.append(
            DumpSite(
                site_id=sid,
                lon=lo,
                lat=la,
                row=r,
                col=c,
                mass_t=mass_t,
                volume_m3=round(mass_t / rho, 2),
                waste_class=wclass,
                access_mode=access,
                road_node_id=nid,
                land_cleanup_cost=cost,
                rebound_period_days=reb_d,
                last_cleaned_days_ago=last_d,
                presence_prob=1.0,
                mass_sigma_log=0.25,
            )
        )
    return sites


def build_storm_scenario(
    name: str = "48h_convective_storm",
    peak_precip_mm_h: float = 34.0,
    peak_wind_ms: float = 14.5,
) -> StormScenario:
    """构建 48h 典型对流暴雨剧本: 0-18h 备战窗口, 18-34h 暴雨阵风洪峰, 34-48h 退水."""
    times_h = np.arange(48, dtype=np.float64)
    # 高斯型暴雨主峰位于 t=26h, σ=4.2h
    precip = peak_precip_mm_h * np.exp(-0.5 * ((times_h - 26.0) / 4.2) ** 2)
    precip[times_h < 16.0] = 0.2  # 暴雨前 16 小时基本无雨, 可安全巡检与抢清
    # 风速: 暴雨前 16h 为 2.4-3.0 m/s 静稳适飞窗, 暴雨期阵风飙升至 peak_wind_ms
    wind_speed = 2.5 + (peak_wind_ms - 2.5) * np.exp(
        -0.5 * ((times_h - 25.0) / 4.2) ** 2
    )
    # 偏东风吹向西偏南 (245°), 推动轻质垃圾向河谷方向迁移
    wind_dir_deg = np.full_like(times_h, 245.0)

    return StormScenario(
        name=name,
        times_h=times_h,
        precip_mm_h=np.round(precip, 3),
        wind_speed_ms=np.round(wind_speed, 3),
        wind_dir_deg=wind_dir_deg,
        meta={
            "total_precip_mm": round(float(precip.sum()), 1),
            "storm_onset_h": 18.0,
            "storm_peak_h": 26.0,
        },
    )
