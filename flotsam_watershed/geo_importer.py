"""
flotsam_watershed.geo_importer — 真实地理数据 (DEM / GeoJSON / Open-Meteo) 静态包导入器
======================================================================================

落实双轨制架构的地理导入侧 (零 GDAL / rasterio / geopandas / osmnx 重依赖,
纯 Python stdlib + NumPy / SciPy):

1. **ESRI ASCII DEM 解析 (`parse_esri_ascii_dem`)**:
   直接读取 QGIS / Copernicus DEM / SRTM 导出的 `.asc` 高程文件.
2. **Priority-Flood 洼地填平与自动水系提取 (`fill_dem_depressions`, `extract_stream_network_from_dem`)**:
   对真实含噪声 DEM 做严格水文填洼, 按 D8 汇水累积面积提取树状河网骨架并切分为
   带长度/纵比降/几何宽度与拦截成本参数的 `Reach` DAG.
3. **纯矢量 GeoJSON 栅格化与路网图构建 (`build_watershed_from_geojson`)**:
   消费标准 GeoJSON FeatureCollection (乡道路网 LineString、村落/中转站 Point、
   大棚/农田/林地 Polygon), 自动计算距离场与土地利用掩膜, 输出合法的
   `WatershedGraph` (`flotsam.watershed-graph/v1`).
4. **Open-Meteo 流域实时气象强迫 (`fetch_watershed_storm_openmeteo`)**:
   拉取真实逐小时降雨 + 10m 风速/风向转成 `StormScenario`, 离线自动降级.

诚实边界:
- 本导入器直接消费标准开放文本格式 (`.asc` + `.geojson`), 若源头是 GeoTIFF/Shapefile,
  只需在外部用 `gdal_translate -of AAIGrid` / `ogr2ogr -f GeoJSON` 一次转换即可零依赖接入.
- 由 DEM 自动切分的河段宽度与临界洪水流量 `q_crit` 采用汇水面积经验幂律先验,
  上线前仍须对照当地水文站断面资料核实.
"""

from __future__ import annotations

import heapq
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .models import (
    LANDUSE_BARE,
    LANDUSE_FARMLAND,
    LANDUSE_GRASS,
    LANDUSE_GREENHOUSE,
    LANDUSE_PAVED,
    LANDUSE_RIVER,
    LANDUSE_SHRUB,
    WASTE_BULK_DENSITY_T_PER_M3,
    WASTE_CLASSES,
    DumpSite,
    Reach,
    RoadEdge,
    RoadNode,
    StormScenario,
    WatershedGraph,
)
from .synthetic_watershed import build_storm_scenario

_LANDUSE_STR_MAP: dict[str, int] = {
    "paved": LANDUSE_PAVED,
    "road": LANDUSE_PAVED,
    "bare": LANDUSE_BARE,
    "bare_soil": LANDUSE_BARE,
    "wasteland": LANDUSE_BARE,
    "grass": LANDUSE_GRASS,
    "grassland": LANDUSE_GRASS,
    "shrub": LANDUSE_SHRUB,
    "forest": LANDUSE_SHRUB,
    "shrub_forest": LANDUSE_SHRUB,
    "farmland": LANDUSE_FARMLAND,
    "cropland": LANDUSE_FARMLAND,
    "greenhouse": LANDUSE_GREENHOUSE,
    "greenhouse_mulch": LANDUSE_GREENHOUSE,
    "mulch": LANDUSE_GREENHOUSE,
    "river": LANDUSE_RIVER,
}

_D8_DIRS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, float(np.sqrt(2.0))),
    (-1, 1, float(np.sqrt(2.0))),
    (1, -1, float(np.sqrt(2.0))),
    (1, 1, float(np.sqrt(2.0))),
)


# ============================================================
# 1. ESRI ASCII DEM (.asc) 解析
# ============================================================
def parse_esri_ascii_dem(
    source: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解析 ESRI ASCII Grid (.asc), 返回升序排列的 (lon, lat, dem_m).

    说明: ASCII Grid 首行在最北 (最大纬度), 本函数自动翻转为南→北升序,
    与 WatershedGraph / ProbabilityField 网格约定一致.
    """
    text = (
        Path(source).read_text(encoding="utf-8")
        if isinstance(source, Path)
        or (
            isinstance(source, str)
            and "\n" not in source
            and len(source) < 260
            and Path(source).is_file()
        )
        else str(source)
    )
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 7:
        raise ValueError("ESRI ASCII DEM too short")

    header: dict[str, float] = {}
    row_start = 0
    for i, ln in enumerate(lines[:10]):
        parts = ln.split()
        if len(parts) == 2 and parts[0].lower() in (
            "ncols",
            "nrows",
            "xllcorner",
            "yllcorner",
            "xllcenter",
            "yllcenter",
            "cellsize",
            "nodata_value",
        ):
            header[parts[0].lower()] = float(parts[1])
            row_start = i + 1
        else:
            break

    for req_key in ("ncols", "nrows", "cellsize"):
        if req_key not in header:
            raise ValueError(f"ASC header missing {req_key}")
    ncols = int(header["ncols"])
    nrows = int(header["nrows"])
    cellsize = float(header["cellsize"])
    if ncols < 2 or nrows < 2 or cellsize <= 0.0:
        raise ValueError(
            f"Invalid ASC dimensions/cellsize: ncols={ncols}, nrows={nrows}, cellsize={cellsize}"
        )
    nodata = float(header.get("nodata_value", -9999.0))

    if "xllcenter" in header:
        x0 = header["xllcenter"]
    elif "xllcorner" in header:
        x0 = header["xllcorner"] + 0.5 * cellsize
    else:
        raise ValueError("ASC header missing xllcenter/xllcorner")

    if "yllcenter" in header:
        y0 = header["yllcenter"]
    elif "yllcorner" in header:
        y0 = header["yllcorner"] + 0.5 * cellsize
    else:
        raise ValueError("ASC header missing yllcenter/yllcorner")

    data_vals: list[float] = []
    for ln in lines[row_start:]:
        data_vals.extend(float(tok) for tok in ln.split())
    if len(data_vals) != nrows * ncols:
        raise ValueError(
            f"ASC value count {len(data_vals)} != nrows*ncols ({nrows*ncols})"
        )

    raw = np.asarray(data_vals, dtype=np.float64).reshape((nrows, ncols))
    # ASCII 行 0 为最北 → 翻转使 row 0 为最南 (升序 lat)
    dem = raw[::-1, :].copy()
    valid = (dem != nodata) & np.isfinite(dem)
    if not np.any(valid):
        raise ValueError("ASC DEM contains no valid elevation cells")
    if not np.all(valid):
        _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
        dem = dem[nearest_idx[0], nearest_idx[1]]

    lon = x0 + np.arange(ncols, dtype=np.float64) * cellsize
    lat = y0 + np.arange(nrows, dtype=np.float64) * cellsize
    return lon, lat, dem


# ============================================================
# 2. Priority-Flood 填洼 + D8 水系提取与河段切分
# ============================================================
def fill_dem_depressions(dem_m: np.ndarray, *, min_epsilon: float = 1e-4) -> np.ndarray:
    """Barnes et al. (2014) Priority-Flood 洼地填平算法.

    确保任意内部像元都可单调下坡流向网格边界出口, 彻底消除真实 DEM 噪声坑洼.
    """
    dem = np.asarray(dem_m, dtype=np.float64)
    nlat, nlon = dem.shape
    filled = dem.copy()
    visited = np.zeros((nlat, nlon), dtype=bool)
    pq: list[tuple[float, int, int]] = []

    for r in range(nlat):
        for c in range(nlon):
            if r == 0 or r == nlat - 1 or c == 0 or c == nlon - 1:
                visited[r, c] = True
                heapq.heappush(pq, (float(filled[r, c]), r, c))

    while pq:
        z_cur, cr, cc = heapq.heappop(pq)
        for dr, dc, _ in _D8_DIRS:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < nlat and 0 <= nc < nlon and not visited[nr, nc]:
                visited[nr, nc] = True
                # 加极小递增坡降防止产生绝对平地死循环
                z_min_drain = z_cur + min_epsilon
                if filled[nr, nc] < z_min_drain:
                    filled[nr, nc] = z_min_drain
                heapq.heappush(pq, (float(filled[nr, nc]), nr, nc))
    return filled


def _d8_flow_accumulation(
    filled_dem: np.ndarray, cell_size_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 D8 下游格坐标与上游汇水累积格数."""
    nlat, nlon = filled_dem.shape
    next_r = np.full((nlat, nlon), -1, dtype=np.int32)
    next_c = np.full((nlat, nlon), -1, dtype=np.int32)
    slope = np.zeros((nlat, nlon), dtype=np.float64)

    for r in range(1, nlat - 1):
        for c in range(1, nlon - 1):
            z0 = filled_dem[r, c]
            best_s = -1.0
            br, bc = -1, -1
            for dr, dc, mult in _D8_DIRS:
                nr, nc = r + dr, c + dc
                drop = z0 - filled_dem[nr, nc]
                if drop > 0.0:
                    s = drop / (mult * cell_size_m)
                    if s > best_s:
                        best_s = s
                        br, bc = nr, nc
            next_r[r, c] = br
            next_c[r, c] = bc
            slope[r, c] = max(best_s, 1e-4)

    # 按高程从高到低拓扑顺序累加汇水面积
    acc = np.ones((nlat, nlon), dtype=np.int32)
    order = np.argsort(-filled_dem.ravel())
    for idx in order.tolist():
        r, c = divmod(idx, nlon)
        nr, nc = int(next_r[r, c]), int(next_c[r, c])
        if nr >= 0:
            acc[nr, nc] += acc[r, c]
    return next_r, next_c, acc


def extract_stream_network_from_dem(
    lon: np.ndarray,
    lat: np.ndarray,
    dem_m: np.ndarray,
    *,
    stream_threshold_cells: int = 24,
    max_reach_cells: int = 12,
    single_outlet: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[Reach]]:
    """从 DEM 自动填洼、提取河网并切分为有向 Reach DAG.

    Returns:
        (filled_dem_m, reach_mask, reaches)
    """
    nlat, nlon = dem_m.shape
    dlat_m = float(np.abs(np.diff(lat)).mean()) * 111_320.0 if len(lat) > 1 else 150.0
    coslat = max(float(np.cos(np.deg2rad(float(lat.mean())))), 1e-3)
    dlon_m = (
        float(np.abs(np.diff(lon)).mean()) * 111_320.0 * coslat
        if len(lon) > 1
        else dlat_m
    )
    cell_m = 0.5 * (dlat_m + dlon_m)

    filled = fill_dem_depressions(dem_m)
    next_r, next_c, acc = _d8_flow_accumulation(filled, cell_m)

    # 选择主河网出口 (汇水量最大的格), 提取河道连通树
    is_stream = acc >= max(4, int(stream_threshold_cells))
    if not np.any(is_stream):
        # 兜底阈值下调, 保证至少存在一条河道
        is_stream = acc >= max(3, int(0.02 * nlat * nlon))

    if single_outlet and np.any(is_stream):
        # 找全局汇水面积最大的出口格, 仅保留能流入该主出口的河网分支 (单出口树状水系)
        main_idx = int(np.argmax(acc))
        mr, mc = divmod(main_idx, nlon)
        while int(next_r[mr, mc]) >= 0:
            mr, mc = int(next_r[mr, mc]), int(next_c[mr, mc])
        rev_adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for sr, sc in np.argwhere(is_stream).tolist():
            nr, nc = int(next_r[sr, sc]), int(next_c[sr, sc])
            if nr >= 0:
                rev_adj.setdefault((nr, nc), []).append((sr, sc))
        connected = np.zeros_like(is_stream)
        stack = [(mr, mc)]
        while stack:
            cur = stack.pop()
            if connected[cur]:
                continue
            if is_stream[cur] or cur == (mr, mc):
                connected[cur] = True
                stack.extend(rev_adj.get(cur, []))
        is_stream = connected

    # 统计每个河道像元的河道入度 (判断汇合点)
    in_stream = np.zeros((nlat, nlon), dtype=np.int32)
    stream_cells = np.argwhere(is_stream)
    for r, c in stream_cells.tolist():
        nr, nc = int(next_r[r, c]), int(next_c[r, c])
        if nr >= 0 and is_stream[nr, nc]:
            in_stream[nr, nc] += 1

    # 沿拓扑顺序切分河段: 遇源头(in_stream==0)或汇合点(in_stream>=2)或达 max_reach_cells 起新段
    reach_mask = np.full((nlat, nlon), -1, dtype=np.int32)
    reach_cell_lists: list[list[tuple[int, int]]] = []
    # 从高到低遍历所有河道格, 为未归属格分配河段链
    ordered_stream = sorted(
        [(int(r), int(c)) for r, c in stream_cells.tolist()],
        key=lambda rc: (-float(filled[rc[0], rc[1]]), int(acc[rc[0], rc[1]])),
    )

    for sr, sc in ordered_stream:
        if reach_mask[sr, sc] >= 0:
            continue
        seg: list[tuple[int, int]] = []
        cr, cc = sr, sc
        while True:
            reach_mask[cr, cc] = len(reach_cell_lists)
            seg.append((cr, cc))
            nr, nc = int(next_r[cr, cc]), int(next_c[cr, cc])
            if nr < 0 or not is_stream[nr, nc]:
                break
            if reach_mask[nr, nc] >= 0:
                break
            # 若下游格是汇合点且本段已有像素, 在汇合点前断开让汇合点自己起下游干流
            if in_stream[nr, nc] >= 2:
                break
            if len(seg) >= max_reach_cells:
                break
            cr, cc = nr, nc
        reach_cell_lists.append(seg)

    # 根据末格下游指针建立 reach_id -> downstream_id 拓扑关系
    n_reaches = len(reach_cell_lists)
    reaches: list[Reach] = []
    for idx, seg in enumerate(reach_cell_lists):
        tail_r, tail_c = seg[-1]
        head_r, head_c = seg[0]
        nr, nc = int(next_r[tail_r, tail_c]), int(next_c[tail_r, tail_c])
        ds_idx = (
            int(reach_mask[nr, nc])
            if (nr >= 0 and is_stream[nr, nc] and reach_mask[nr, nc] != idx)
            else -1
        )
        ds_id = f"R_{ds_idx:03d}" if ds_idx >= 0 else None

        mid_r, mid_c = seg[len(seg) // 2]
        seg_len_m = max(cell_m, len(seg) * cell_m)
        dz = max(0.05, float(filled[head_r, head_c] - filled[tail_r, tail_c]))
        slope = float(np.clip(dz / seg_len_m, 0.0005, 0.08))
        area_km2 = float(acc[tail_r, tail_c]) * (cell_m * cell_m) / 1e6
        width_m = float(np.clip(3.5 * (area_km2**0.35), 3.0, 40.0))
        q_base = float(np.clip(0.18 * area_km2, 0.25, 15.0))
        q_crit = float(max(2.0, q_base * 4.2))
        # 粗估河段弯度: 端点直线距离 vs 路径长度
        straight = float(np.hypot(tail_r - head_r, tail_c - head_c)) * cell_m
        curv = float(np.clip(1.0 - straight / max(seg_len_m, 1.0), 0.1, 0.7))

        reaches.append(
            Reach(
                reach_id=f"R_{idx:03d}",
                downstream_id=ds_id,
                length_m=round(seg_len_m, 1),
                slope=round(slope, 5),
                width_m=round(width_m, 2),
                curvature=round(curv, 3),
                veg_frac=0.35,
                hyacinth_frac=0.15,
                struct_factor=0.30 if ds_id is not None else 0.20,
                q_base_m3s=round(q_base, 3),
                q_crit_m3s=round(q_crit, 3),
                lon=round(float(lon[mid_c]), 6),
                lat=round(float(lat[mid_r]), 6),
                intercept_feasible=width_m <= 28.0,
                intercept_cost=round(1200.0 + 95.0 * width_m, 1),
                intercept_efficiency=round(
                    float(np.clip(0.75 - 0.01 * width_m, 0.35, 0.75)), 2
                ),
                background_flux_t=0.05,
            )
        )

    return filled, reach_mask, reaches


# ============================================================
# 3. 纯 Python GeoJSON 矢量解析与栅格化
# ============================================================
def _points_in_polygon(
    gx: np.ndarray, gy: np.ndarray, ring: list[list[float]]
) -> np.ndarray:
    """向量化射线法判定二维网格中心点是否落在闭合多边形内."""
    poly = np.asarray(ring, dtype=np.float64)
    n = len(poly)
    inside = np.zeros(gx.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        cond_y = (yi > gy) != (yj > gy)
        denom = (yj - yi) if abs(yj - yi) > 1e-15 else 1e-15
        x_int = (xj - xi) * (gy - yi) / denom + xi
        inside ^= cond_y & (gx < x_int)
        j = i
    return inside


def _rasterize_segment_cells(
    lon: np.ndarray,
    lat: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> list[tuple[int, int]]:
    """将线段 (lon1, lat1)-(lon2, lat2) 密集采样映射到栅格 (row, col) 列表."""
    n_steps = max(4, int(max(len(lon), len(lat)) * 1.5))
    ts = np.linspace(0.0, 1.0, n_steps)
    xs = p1[0] + (p2[0] - p1[0]) * ts
    ys = p1[1] + (p2[1] - p1[1]) * ts
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for x, y in zip(xs.tolist(), ys.tolist()):
        if not (lon[0] <= x <= lon[-1] and lat[0] <= y <= lat[-1]):
            continue
        r = int(np.argmin(np.abs(lat - y)))
        c = int(np.argmin(np.abs(lon - x)))
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


def _geo_dist_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    coslat = max(float(np.cos(np.deg2rad(0.5 * (lat1 + lat2)))), 1e-3)
    return float(np.hypot((lon2 - lon1) * 111.32 * coslat, (lat2 - lat1) * 111.32))


def build_watershed_from_geojson(
    *,
    watershed_id: str,
    name: str,
    dem_asc: str | Path | None = None,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    dem_m: np.ndarray | None = None,
    geojson: dict | str | Path,
    stream_threshold_cells: int = 24,
) -> WatershedGraph:
    """从 ESRI ASCII DEM + 标准 GeoJSON FeatureCollection 自动构建 WatershedGraph.

    GeoJSON 要素约定 (`properties.layer`):
    - `"road"` (LineString): 乡道路网, 可选 `truck_accessible: bool` (默认 True)
    - `"landuse"` (Polygon): 地物分区, `landuse` 取值如 `greenhouse` / `farmland` / `shrub` / `bare`
    - `"village"` / `"depot"` / `"transfer"` (Point): 聚落与环卫收运站/中转站
    """
    if dem_asc is not None:
        lon_arr, lat_arr, dem_arr = parse_esri_ascii_dem(dem_asc)
    elif lon is not None and lat is not None and dem_m is not None:
        lon_arr = np.asarray(lon, dtype=np.float64)
        lat_arr = np.asarray(lat, dtype=np.float64)
        dem_arr = np.asarray(dem_m, dtype=np.float64)
    else:
        raise ValueError("must provide dem_asc or (lon, lat, dem_m)")

    gj = (
        json.loads(Path(geojson).read_text(encoding="utf-8"))
        if isinstance(geojson, Path)
        or (isinstance(geojson, str) and not geojson.lstrip().startswith("{"))
        else (json.loads(geojson) if isinstance(geojson, str) else geojson)
    )
    if gj.get("type") != "FeatureCollection":
        raise ValueError("geojson must be a FeatureCollection")

    filled_dem, reach_mask, reaches = extract_stream_network_from_dem(
        lon_arr,
        lat_arr,
        dem_arr,
        stream_threshold_cells=stream_threshold_cells,
    )
    nlat, nlon = filled_dem.shape
    gx, gy = np.meshgrid(lon_arr, lat_arr)
    dlat_m = float(np.abs(np.diff(lat_arr)).mean()) * 111_320.0 if nlat > 1 else 150.0
    coslat = max(float(np.cos(np.deg2rad(float(lat_arr.mean())))), 1e-3)
    dlon_m = (
        float(np.abs(np.diff(lon_arr)).mean()) * 111_320.0 * coslat
        if nlon > 1
        else dlat_m
    )
    cell_m = 0.5 * (dlat_m + dlon_m)

    landuse = np.full((nlat, nlon), LANDUSE_FARMLAND, dtype=np.int32)
    road_mask = np.zeros((nlat, nlon), dtype=bool)
    village_mask = np.zeros((nlat, nlon), dtype=bool)
    transfer_mask = np.zeros((nlat, nlon), dtype=bool)

    road_nodes: list[RoadNode] = []
    road_edges: list[RoadEdge] = []
    coord_to_nid: dict[tuple[float, float], int] = {}

    def _get_or_add_node(pt_lon: float, pt_lat: float, kind: str = "junction") -> int:
        key = (round(pt_lon, 5), round(pt_lat, 5))
        if key in coord_to_nid:
            nid = coord_to_nid[key]
            if (
                kind in ("depot", "transfer", "village")
                and road_nodes[nid].kind == "junction"
            ):
                road_nodes[nid].kind = kind
            return nid
        nid = len(road_nodes)
        coord_to_nid[key] = nid
        road_nodes.append(
            RoadNode(node_id=nid, lon=float(pt_lon), lat=float(pt_lat), kind=kind)
        )
        return nid

    depot_nid = 0
    transfer_nid = 0
    has_depot = False
    has_transfer = False

    features = gj.get("features", [])
    # 先栅格化面状地物, 再栅格化线状道路与点状设施
    for feat in features:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        layer = str(props.get("layer", "")).lower()

        if layer == "landuse" and gtype == "Polygon":
            lu_code = _LANDUSE_STR_MAP.get(
                str(props.get("landuse", "farmland")).lower(), LANDUSE_FARMLAND
            )
            rings = geom.get("coordinates", [])
            if rings:
                mask = _points_in_polygon(gx, gy, rings[0])
                landuse[mask] = lu_code

    for feat in features:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        layer = str(props.get("layer", "")).lower()

        if layer == "road" and gtype == "LineString":
            coords = geom.get("coordinates", [])
            truck_ok = bool(props.get("truck_accessible", True))
            for k in range(len(coords) - 1):
                p1 = (float(coords[k][0]), float(coords[k][1]))
                p2 = (float(coords[k + 1][0]), float(coords[k + 1][1]))
                u = _get_or_add_node(p1[0], p1[1], "junction")
                v = _get_or_add_node(p2[0], p2[1], "junction")
                if u != v:
                    road_edges.append(
                        RoadEdge(
                            u=u,
                            v=v,
                            length_km=round(
                                _geo_dist_km(p1[0], p1[1], p2[0], p2[1]), 3
                            ),
                            truck_accessible=truck_ok,
                        )
                    )
                for r, c in _rasterize_segment_cells(lon_arr, lat_arr, p1, p2):
                    road_mask[r, c] = True
                    if truck_ok:
                        landuse[r, c] = LANDUSE_PAVED

        elif layer in ("village", "depot", "transfer") and gtype == "Point":
            coords = geom.get("coordinates", [])
            if len(coords) >= 2:
                px, py = float(coords[0]), float(coords[1])
                r = int(np.argmin(np.abs(lat_arr - py)))
                c = int(np.argmin(np.abs(lon_arr - px)))
                if layer == "village":
                    village_mask[r, c] = True
                elif layer == "transfer":
                    transfer_mask[r, c] = True
                elif layer == "depot":
                    village_mask[r, c] = True
                    transfer_mask[r, c] = True

                # 绑定到最近已有路网节点或新建接入节点
                if road_nodes:
                    dists = [_geo_dist_km(px, py, n.lon, n.lat) for n in road_nodes]
                    nearest_idx = int(np.argmin(dists))
                    if dists[nearest_idx] <= 0.25:
                        nid = nearest_idx
                        if layer in ("depot", "transfer"):
                            road_nodes[nid].kind = layer
                    else:
                        nid = _get_or_add_node(px, py, layer)
                        road_edges.append(
                            RoadEdge(
                                u=nid,
                                v=nearest_idx,
                                length_km=round(dists[nearest_idx], 3),
                                truck_accessible=True,
                            )
                        )
                else:
                    nid = _get_or_add_node(px, py, layer)

                if layer == "depot" and not has_depot:
                    depot_nid = nid
                    has_depot = True
                if layer == "transfer" and not has_transfer:
                    transfer_nid = nid
                    has_transfer = True

    if not has_transfer and has_depot:
        transfer_nid = depot_nid

    if not np.any(road_mask):
        road_mask[nlat // 2, nlon // 2] = True
    if not np.any(village_mask):
        village_mask[nlat // 2, nlon // 2] = True
    if not np.any(transfer_mask):
        transfer_mask = village_mask.copy()

    if not road_nodes:
        road_nodes.append(
            RoadNode(
                node_id=0,
                lon=float(lon_arr[nlon // 2]),
                lat=float(lat_arr[nlat // 2]),
                kind="depot",
            )
        )

    road_dist_m = distance_transform_edt(~road_mask) * cell_m
    village_dist_m = distance_transform_edt(~village_mask) * cell_m
    transfer_dist_m = distance_transform_edt(~transfer_mask) * cell_m
    landuse[reach_mask >= 0] = LANDUSE_RIVER

    return WatershedGraph(
        watershed_id=watershed_id,
        name=name,
        lon=lon_arr,
        lat=lat_arr,
        dem_m=filled_dem,
        landuse=landuse,
        road_dist_m=road_dist_m,
        village_dist_m=village_dist_m,
        transfer_station_dist_m=transfer_dist_m,
        reach_mask=reach_mask,
        reaches=reaches,
        road_nodes=road_nodes,
        road_edges=road_edges,
        depot_node_id=depot_nid,
        transfer_node_id=transfer_nid,
        meta={
            "kind": "imported_asc_geojson",
            "cell_size_m": round(cell_m, 1),
            "n_reaches_extracted": len(reaches),
            "honest_note": "由 DEM Priority-Flood 自动提取水系并栅格化 GeoJSON, 参数仍需本地校准",
        },
    )


# ============================================================
# 4. Open-Meteo 流域逐小时降水与风场接入 (离线自动降级)
# ============================================================
def fetch_watershed_storm_openmeteo(
    lat: float,
    lon: float,
    *,
    start_date: str | None = None,
    hours: int = 48,
    timeout_s: float = 12.0,
) -> StormScenario:
    """从 Open-Meteo 拉取真实流域逐小时降雨与 10m 风速风向 (离线失败自动回退合成剧本)."""
    try:
        if start_date is None:
            url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(
                {
                    "latitude": f"{lat:.4f}",
                    "longitude": f"{lon:.4f}",
                    "hourly": "precipitation,wind_speed_10m,wind_direction_10m",
                    "wind_speed_unit": "ms",
                    "forecast_days": 3,
                    "timezone": "UTC",
                }
            )
        else:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            end_str = datetime.fromtimestamp(
                start_dt.timestamp() + max(hours, 24) * 3600, tz=timezone.utc
            ).strftime("%Y-%m-%d")
            url = (
                "https://archive-api.open-meteo.com/v1/archive?"
                + urllib.parse.urlencode(
                    {
                        "latitude": f"{lat:.4f}",
                        "longitude": f"{lon:.4f}",
                        "hourly": "precipitation,wind_speed_10m,wind_direction_10m",
                        "wind_speed_unit": "ms",
                        "start_date": start_date,
                        "end_date": end_str,
                        "timezone": "UTC",
                    }
                )
            )

        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        hourly = payload["hourly"]
        n = min(hours, len(hourly["precipitation"]))
        precip = np.nan_to_num(
            np.asarray(hourly["precipitation"][:n], dtype=np.float64)
        )
        w_spd = np.nan_to_num(
            np.asarray(hourly["wind_speed_10m"][:n], dtype=np.float64)
        )
        # 气象来向 → 物理吹向 (+180°)
        w_dir_from = np.nan_to_num(
            np.asarray(hourly["wind_direction_10m"][:n], dtype=np.float64)
        )
        w_dir_to = (w_dir_from + 180.0) % 360.0
        return StormScenario(
            name=f"openmeteo_{lat:.2f}_{lon:.2f}",
            times_h=np.arange(n, dtype=np.float64),
            precip_mm_h=precip,
            wind_speed_ms=w_spd,
            wind_dir_deg=w_dir_to,
            meta={"source": "open-meteo", "lat": lat, "lon": lon},
        )
    except Exception:  # noqa: BLE001 - 离线/超时统一安全降级
        fallback = build_storm_scenario(name="offline_climatology_fallback")
        fallback.meta["source"] = "offline_fallback"
        return fallback


# ============================================================
# 5. 内置“真实格式文本”南方乡镇示教样例 (离线端到端检验用)
# ============================================================
def build_southern_township_geojson_fixture() -> tuple[str, dict]:
    """生成一套完全符合真实 GIS 交换规范的 ESRI ASCII DEM 文本 + GeoJSON FeatureCollection."""
    nrows, ncols = 32, 32
    lon0, lat0, cell = 119.820, 30.210, 0.0016
    # 构造东西两翼夹击中央溪谷、并含微小人工噪声坑洼的地形 (考验 Priority-Flood)
    yy, xx = np.meshgrid(np.arange(nrows), np.arange(ncols), indexing="ij")
    dem = (
        18.0
        + 0.55 * yy
        + 1.15 * np.abs(xx - 15.5)
        + 0.35 * np.sin(xx * 0.7) * np.cos(yy * 0.6)
    )
    # 故意埋入 2 个 2m 深噪声坑 (考验填洼消除)
    dem[14, 10] -= 3.2
    dem[22, 22] -= 2.8

    # ASCII 文件行 0 为最北 (row = nrows - 1)
    asc_lines = [
        f"ncols         {ncols}",
        f"nrows         {nrows}",
        f"xllcenter     {lon0:.6f}",
        f"yllcenter     {lat0:.6f}",
        f"cellsize      {cell:.6f}",
        "NODATA_value  -9999",
    ]
    for r in range(nrows - 1, -1, -1):
        asc_lines.append(" ".join(f"{dem[r, c]:.2f}" for c in range(ncols)))
    asc_text = "\n".join(asc_lines) + "\n"

    def _p(c_idx: float, r_idx: float) -> list[float]:
        return [round(lon0 + c_idx * cell, 6), round(lat0 + r_idx * cell, 6)]

    geojson = {
        "type": "FeatureCollection",
        "features": [
            # 西侧山丘林灌
            {
                "type": "Feature",
                "properties": {"layer": "landuse", "landuse": "shrub"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [_p(0, 0), _p(11, 0), _p(11, 31), _p(0, 31), _p(0, 0)]
                    ],
                },
            },
            # 东侧大棚地膜农业区 (高视觉虚警带)
            {
                "type": "Feature",
                "properties": {"layer": "landuse", "landuse": "greenhouse"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [_p(19, 13), _p(30, 13), _p(30, 26), _p(19, 26), _p(19, 13)]
                    ],
                },
            },
            # 镇级主干乡道
            {
                "type": "Feature",
                "properties": {"layer": "road", "truck_accessible": True},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_p(17, 4), _p(17, 14), _p(17, 25), _p(26, 25)],
                },
            },
            {
                "type": "Feature",
                "properties": {"layer": "road", "truck_accessible": True},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_p(11, 14), _p(17, 14), _p(27, 14)],
                },
            },
            {
                "type": "Feature",
                "properties": {"layer": "road", "truck_accessible": False},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_p(11, 14), _p(6, 20), _p(5, 27)],
                },
            },
            # 镇中转站与自然村
            {
                "type": "Feature",
                "properties": {"layer": "depot", "name": "镇环卫中转站"},
                "geometry": {"type": "Point", "coordinates": _p(17, 6)},
            },
            {
                "type": "Feature",
                "properties": {"layer": "village", "name": "溪东村"},
                "geometry": {"type": "Point", "coordinates": _p(24, 15)},
            },
            {
                "type": "Feature",
                "properties": {"layer": "village", "name": "岭西村"},
                "geometry": {"type": "Point", "coordinates": _p(11, 14)},
            },
        ],
    }
    return asc_text, geojson


def build_township_demo_sites(wg: WatershedGraph) -> list[DumpSite]:
    """为导入的南方乡镇小流域生成贴合地形/路网结构的示范露天垃圾堆点 (用于全链路演练)."""
    node_coords = np.array([[n.lon, n.lat] for n in wg.road_nodes], dtype=np.float64)
    node_ids = [n.node_id for n in wg.road_nodes]
    truck_nodes = {e.u for e in wg.road_edges if e.truck_accessible} | {
        e.v for e in wg.road_edges if e.truck_accessible
    }

    candidates = [
        ("TW_BANK_1", 10, 16, 2.5, "film_bag", 650.0, 16.0, 22.0),
        ("TW_BANK_2", 14, 17, 2.9, "packaging", 710.0, 18.0, 26.0),
        ("TW_BRIDGE", 18, 16, 3.2, "bottle_cup", 690.0, 14.0, 21.0),
        ("TW_DITCH_E", 23, 21, 2.3, "agri_mulch", 780.0, 24.0, 32.0),
        ("TW_SLOPE_W1", 21, 7, 1.8, "film_bag", 2950.0, 34.0, 50.0),
        ("TW_SLOPE_W2", 25, 6, 1.9, "packaging", 3150.0, 32.0, 48.0),
        ("TW_SLOPE_W3", 27, 8, 1.6, "bottle_cup", 2850.0, 30.0, 45.0),
        ("TW_FLAT_E1", 14, 27, 5.4, "bulky_mixed", 1050.0, 45.0, 70.0),
        ("TW_FLAT_N1", 26, 25, 4.9, "bulky_mixed", 980.0, 42.0, 65.0),
    ]
    sites: list[DumpSite] = []
    for sid, r, c, mass_t, wclass, base_cost, reb_d, last_d in candidates:
        rr = min(max(r, 1), wg.nlat - 2)
        cc = min(max(c, 1), wg.nlon - 2)
        # 确保不落在河道格里
        if wg.reach_mask[rr, cc] >= 0:
            for dc in (-2, 2, -3, 3):
                if 0 <= cc + dc < wg.nlon and wg.reach_mask[rr, cc + dc] < 0:
                    cc += dc
                    break
        lo = float(wg.lon[cc])
        la = float(wg.lat[rr])
        dists = (node_coords[:, 0] - lo) ** 2 + (node_coords[:, 1] - la) ** 2
        nid = node_ids[int(np.argmin(dists))]
        truck_ok = (nid in truck_nodes) and (wg.road_dist_m[rr, cc] <= 750.0)
        rho = WASTE_BULK_DENSITY_T_PER_M3[wclass]
        sites.append(
            DumpSite(
                site_id=sid,
                lon=lo,
                lat=la,
                row=rr,
                col=cc,
                mass_t=mass_t,
                volume_m3=round(mass_t / rho, 2),
                waste_class=wclass,
                access_mode="truck" if truck_ok else "manual",
                road_node_id=nid,
                land_cleanup_cost=base_cost,
                rebound_period_days=reb_d,
                last_cleaned_days_ago=last_d,
                presence_prob=1.0,
                mass_sigma_log=0.25,
            )
        )
    return sites


def build_custom_sites_from_prior(
    wg: WatershedGraph, *, n_sites: int = 8, seed: int = 17
) -> list[DumpSite]:
    """为任意外部上传的 DEM+GeoJSON 流域按路网与微地形先验自动布设模拟偷倒点 (供离线闭环演练)."""
    rng = np.random.default_rng(seed)
    land = wg.reach_mask < 0
    if not np.any(land) or not wg.road_nodes:
        return []

    node_coords = np.array([[n.lon, n.lat] for n in wg.road_nodes], dtype=np.float64)
    node_ids = [n.node_id for n in wg.road_nodes]
    truck_nodes = {e.u for e in wg.road_edges if e.truck_accessible} | {
        e.v for e in wg.road_edges if e.truck_accessible
    }

    # 优先挑选远离水体内部、邻近道路 (40..700m)、且有一定坡地/临河风险的陆域像元
    from scipy.ndimage import uniform_filter

    tpi = wg.dem_m - uniform_filter(wg.dem_m, size=5, mode="nearest")
    river_dist_m = distance_transform_edt(wg.reach_mask < 0) * wg.cell_size_m
    road_score = np.exp(-(((wg.road_dist_m - 180.0) / 360.0) ** 2))
    riv_score = np.exp(-(((river_dist_m - 220.0) / 480.0) ** 2))
    score = road_score + 1.2 * riv_score + np.clip(-tpi / 3.0, 0.0, 0.8)
    score = np.where(land, score, -1.0)
    # 边界留 1 格缓冲
    score[0, :] = -1.0
    score[-1, :] = -1.0
    score[:, 0] = -1.0
    score[:, -1] = -1.0

    flat = np.argsort(score.ravel())[::-1]
    chosen_rc: list[tuple[int, int]] = []
    min_sep = max(3, min(wg.nlat, wg.nlon) // 7)
    for idx in flat.tolist():
        r, c = divmod(idx, wg.nlon)
        if score[r, c] <= 0.0:
            break
        if any(abs(r - rr) + abs(c - cc) < min_sep for rr, cc in chosen_rc):
            continue
        chosen_rc.append((r, c))
        if len(chosen_rc) >= max(1, int(n_sites)):
            break

    sites: list[DumpSite] = []
    for k, (r, c) in enumerate(chosen_rc):
        lo, la = float(wg.lon[c]), float(wg.lat[r])
        dists = (node_coords[:, 0] - lo) ** 2 + (node_coords[:, 1] - la) ** 2
        nid = node_ids[int(np.argmin(dists))]
        truck_ok = (nid in truck_nodes) and (wg.road_dist_m[r, c] <= 800.0)
        wclass = WASTE_CLASSES[k % len(WASTE_CLASSES)]
        rho = WASTE_BULK_DENSITY_T_PER_M3[wclass]
        mass_t = round(float(rng.uniform(1.8, 5.2)), 2)
        base_cost = round(
            float(620.0 + (0.0 if truck_ok else 1950.0) + mass_t * 65.0), 1
        )
        reb_d = round(float(14.0 + (k % 3) * 12.0), 1)
        last_d = round(float(reb_d * rng.uniform(1.1, 1.5)), 1)
        sites.append(
            DumpSite(
                site_id=f"CUST_{k + 1:02d}",
                lon=lo,
                lat=la,
                row=int(r),
                col=int(c),
                mass_t=mass_t,
                volume_m3=round(mass_t / rho, 2),
                waste_class=wclass,
                access_mode="truck" if truck_ok else "manual",
                road_node_id=nid,
                land_cleanup_cost=base_cost,
                rebound_period_days=reb_d,
                last_cleaned_days_ago=last_d,
                presence_prob=1.0,
                mass_sigma_log=0.25,
            )
        )
    return sites
