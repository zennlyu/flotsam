"""
unstructured_io — SCHISM/FVCOM 非结构网格流场接入 (AP, ROADMAP Phase 4)
=========================================================================

河口/近岸高分辨率水动力模型 (SCHISM / FVCOM) 输出在**非结构三角网格**
上, 而 Flotsam 的 advect_2d / build_nested_field 消费**规则 lon-lat 网格**
(CurrentField2D)。本模块填上这条缝:

    SCHISM/FVCOM NetCDF ─parse─► UnstructuredVelocity ─重心插值─►
    规则网格 xr.Dataset ─► CurrentField2D ─► build_nested_field (W15)
    ─► advect_2d

即 W15 `nesting.py` 预留的"本地高分辨率模型接口"的非结构网格侧落地:
nesting 消费任意两个 CurrentField2D, 本模块负责把本地模型输出变成
其中之一 (细场)。

方法:
    - 节点/单元中心速度 → scipy.spatial.Delaunay 三角剖分
    - 查询点重心坐标插值 (find_simplex + transform), 逐时刻加权
    - 凸包外查询点 → NaN (诚实: 不外推; 交给 nesting 的粗场回退)

SCHISM/FVCOM 标准输出布局 (薄解析器, 只做变量名/维度归一):
    SCHISM: SCHISM_hgrid_node_x/y (节点坐标) + hvel (time, sigma, node, 2),
            取表层 sigma=0; 或简化布局 u/v (time, node)。
    FVCOM:  lon/lat (节点) + lonc/latc (单元中心) + u/v (time, siglay, nele),
            速度在单元中心, 取表层 siglay=0, 用单元中心做插值节点。

诚实边界:
    - 重心插值是一阶 (线性) 重构, 非守恒重映射 — 对平流驱动足够
      (粒子追踪消费的是点速度, 不是通量), 但不用于通量诊断;
    - FVCOM 单元中心速度用中心点做散点插值, 忽略单元形状 (一阶近似);
    - 解析器按文档化标准变量布局实现; 已用真实 NOAA NGOFS2 (墨西哥湾
      FVCOM, OpenDAP) 端到端验证 (Wave AQ), 布局不符时抛清晰错误;
    - 凸包外 NaN 由调用方决定回退 (nesting 自动退回粗场)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _to_float64(a) -> np.ndarray:
    """任意数组 → float64 ndarray; netCDF4 masked array → NaN 填充.

    真实模型输出 (netCDF4-python 读 FVCOM/SCHISM) 常返回 masked array
    (缺测/陆地单元), 而 scipy Delaunay 拒绝 masked array 输入。统一在
    入口归一: mask 位置填 NaN, 下游重心插值对 NaN 顶点自然传播。

    注意: 须先判 isMaskedArray 再 asarray — np.asarray 会剥掉 mask。
    """
    if np.ma.isMaskedArray(a):
        a = np.ma.filled(a, np.nan)
    return np.asarray(a).astype(np.float64)


@dataclass
class UnstructuredVelocity:
    """非结构网格速度场 (节点或单元中心散点)."""

    lon: np.ndarray          # (n_pts,) 度
    lat: np.ndarray          # (n_pts,) 度
    time: np.ndarray         # (nt,) unix seconds, 升序
    u: np.ndarray            # (nt, n_pts) m/s
    v: np.ndarray            # (nt, n_pts) m/s
    meta: dict = field(default_factory=dict)   # 来源/层位/布局等

    def __post_init__(self):
        # 归一 masked array / dtype (真实 netCDF4 输出常见)
        self.lon = _to_float64(self.lon)
        self.lat = _to_float64(self.lat)
        self.time = _to_float64(self.time)
        self.u = _to_float64(self.u)
        self.v = _to_float64(self.v)
        n = len(self.lon)
        if len(self.lat) != n:
            raise ValueError("lon/lat 长度不一致")
        if self.u.shape != (len(self.time), n) or \
                self.v.shape != (len(self.time), n):
            raise ValueError(
                f"u/v 形状须为 (nt, n_pts)={(len(self.time), n)}, "
                f"得到 {self.u.shape}/{self.v.shape}"
            )


# ============================================================
# 薄解析器: SCHISM / FVCOM 标准布局 → UnstructuredVelocity
# ============================================================
def _decode_time_unix(da) -> np.ndarray:
    """xarray 时间坐标 → unix seconds (兼容已解码/未解码)."""
    t = np.asarray(da.values)
    if np.issubdtype(t.dtype, np.datetime64):
        return t.astype("datetime64[s]").astype(np.float64)
    return t.astype(np.float64)


def parse_schism_velocity(ds: xr.Dataset) -> UnstructuredVelocity:
    """SCHISM 输出 Dataset → UnstructuredVelocity (表层).

    支持两种布局:
      1. 标准: SCHISM_hgrid_node_x/y + hvel (time, sigma, node, 2)
      2. 简化: lon/lat (node) + u/v (time, node)
    """
    # 节点坐标
    if "SCHISM_hgrid_node_x" in ds and "SCHISM_hgrid_node_y" in ds:
        lon = np.asarray(ds["SCHISM_hgrid_node_x"].values, dtype=np.float64)
        lat = np.asarray(ds["SCHISM_hgrid_node_y"].values, dtype=np.float64)
    elif "lon" in ds and "lat" in ds and "hvel" not in ds:
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
    else:
        raise ValueError(
            "SCHISM 布局缺节点坐标 (需 SCHISM_hgrid_node_x/y 或 lon/lat)"
        )

    if "hvel" in ds:
        hvel = ds["hvel"]                      # (time, sigma, node, 2)
        if hvel.ndim != 4 or hvel.shape[-1] != 2:
            raise ValueError(
                f"hvel 须为 (time, sigma, node, 2), 得到 {hvel.shape}"
            )
        surf = hvel.isel(sigma=0)              # 表层
        u = np.asarray(surf[..., 0].values, dtype=np.float64)   # (time, node)
        v = np.asarray(surf[..., 1].values, dtype=np.float64)
        time = _decode_time_unix(ds[hvel.dims[0]])
        layout = "hvel (node, surface sigma=0)"
    elif "u" in ds and "v" in ds:
        u = np.asarray(ds["u"].values, dtype=np.float64)
        v = np.asarray(ds["v"].values, dtype=np.float64)
        if u.ndim != 2:
            raise ValueError(f"简化布局 u 须为 (time, node), 得到 {u.shape}")
        time = _decode_time_unix(ds[ds["u"].dims[0]])
        layout = "u/v (node)"
    else:
        raise ValueError("SCHISM 布局缺速度变量 (需 hvel 或 u/v)")

    return UnstructuredVelocity(
        lon=lon, lat=lat, time=time, u=u, v=v,
        meta={"source": "schism", "layout": layout, "layer": "surface"},
    )


def parse_fvcom_velocity(ds: xr.Dataset) -> UnstructuredVelocity:
    """FVCOM 输出 Dataset → UnstructuredVelocity (表层, 单元中心).

    FVCOM 速度在单元中心: lonc/latc (nele) + u/v (time, siglay, nele),
    取表层 siglay=0, 用单元中心做插值散点 (一阶近似, 见诚实边界)。
    """
    if "lonc" not in ds or "latc" not in ds:
        raise ValueError("FVCOM 布局缺单元中心坐标 (需 lonc/latc)")
    if "u" not in ds or "v" not in ds:
        raise ValueError("FVCOM 布局缺速度变量 (需 u/v)")

    lon = np.asarray(ds["lonc"].values, dtype=np.float64)
    lat = np.asarray(ds["latc"].values, dtype=np.float64)
    u_da, v_da = ds["u"], ds["v"]
    if u_da.ndim == 3:                         # (time, siglay, nele)
        u = np.asarray(u_da.isel(siglay=0).values, dtype=np.float64)
        v = np.asarray(v_da.isel(siglay=0).values, dtype=np.float64)
        layer = "surface siglay=0"
    elif u_da.ndim == 2:                       # (time, nele)
        u = np.asarray(u_da.values, dtype=np.float64)
        v = np.asarray(v_da.values, dtype=np.float64)
        layer = "depth-integrated/2d"
    else:
        raise ValueError(
            f"FVCOM u 须为 (time, siglay, nele) 或 (time, nele), 得到 {u_da.shape}"
        )
    time = _decode_time_unix(ds[u_da.dims[0]])
    return UnstructuredVelocity(
        lon=lon, lat=lat, time=time, u=u, v=v,
        meta={"source": "fvcom", "layout": "u/v (element center)",
              "layer": layer},
    )


# ============================================================
# 重心插值 → 规则网格
# ============================================================
def unstructured_to_regular_grid(
    uv: UnstructuredVelocity,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
) -> xr.Dataset:
    """非结构散点速度 → 规则 lon-lat 网格 xr.Dataset (CurrentField2D 兼容).

    重心坐标插值 (scipy Delaunay): 查询点落在某三角形内 → 三顶点
    速度按重心权重线性组合; 凸包外 → NaN (不外推)。

    Args:
        uv: UnstructuredVelocity
        lon_grid, lat_grid: 目标规则网格坐标 (1D, 升序)

    Returns:
        xr.Dataset: U, V (time, lat, lon), 坐标 lon/lat/time。
    """
    from scipy.spatial import Delaunay

    # 剔除坐标非有限的散点 (真实输出偶有缺测坐标); qhull 拒绝 NaN。
    # 速度 NaN 不剔除 — 由重心插值自然传播为规则网格 NaN。
    finite = np.isfinite(uv.lon) & np.isfinite(uv.lat)
    if not finite.all():
        uv = UnstructuredVelocity(
            lon=uv.lon[finite], lat=uv.lat[finite], time=uv.time,
            u=uv.u[:, finite], v=uv.v[:, finite], meta=dict(uv.meta),
        )

    pts = np.column_stack([uv.lon, uv.lat])
    tri = Delaunay(pts)

    glon, glat = np.meshgrid(np.asarray(lon_grid), np.asarray(lat_grid))
    qpts = np.column_stack([glon.ravel(), glat.ravel()])

    simplex = tri.find_simplex(qpts)           # -1 = 凸包外
    inside = simplex >= 0
    s = simplex[inside]                        # 凸包内查询点所在三角形

    # 重心权重 (scipy 约定): transform[i, :, 2] 是偏移 r_i (顶点0位置),
    # transform[i, :2, :2] 是逆雅可比 T_i; b = T_i @ (x - r_i) 给前两个
    # 重心坐标, 第三个 = 1 - b0 - b1。
    n_inside = int(inside.sum())
    weights = np.empty((n_inside, 3))
    vtx = tri.simplices[s] if n_inside else np.zeros((0, 3), dtype=int)
    if n_inside:
        # scipy 约定 (2D): transform[i, :2, :2] = T_i, transform[i, 2, :] = r_i
        # (顶点 2 位置); b = T_i @ (x - r_i) 给顶点 0/1 的重心权重,
        # 顶点 2 权重 = 1 - b0 - b1。对齐 tri.simplices[s] 的三列。
        delta = qpts[inside] - tri.transform[s, 2, :]
        b = np.einsum("ijk,ik->ij", tri.transform[s, :2, :2], delta)
        weights[:, 0] = b[:, 0]                    # 顶点 0
        weights[:, 1] = b[:, 1]                    # 顶点 1
        weights[:, 2] = 1.0 - b[:, 0] - b[:, 1]    # 顶点 2

    nlat, nlon = len(lat_grid), len(lon_grid)
    nt = len(uv.time)
    U = np.full((nt, nlat, nlon), np.nan)
    V = np.full((nt, nlat, nlon), np.nan)
    idx = inside.reshape(nlat, nlon)

    if n_inside:
        w0, w1, w2 = weights[:, 0], weights[:, 1], weights[:, 2]
        i0, i1, i2 = vtx[:, 0], vtx[:, 1], vtx[:, 2]
        for k in range(nt):
            u_vals = w0 * uv.u[k][i0] + w1 * uv.u[k][i1] + w2 * uv.u[k][i2]
            v_vals = w0 * uv.v[k][i0] + w1 * uv.v[k][i1] + w2 * uv.v[k][i2]
            U[k][idx] = u_vals
            V[k][idx] = v_vals

    time_dt = pd.to_datetime(uv.time, unit="s").to_numpy().astype("datetime64[s]")
    return xr.Dataset(
        {
            "U": (["time", "lat", "lon"], U),
            "V": (["time", "lat", "lon"], V),
        },
        coords={"lon": np.asarray(lon_grid), "lat": np.asarray(lat_grid),
                "time": time_dt},
    )


def regular_grid_from_bbox(
    uv: UnstructuredVelocity,
    resolution_deg: float,
    margin_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """按非结构场覆盖范围 + 分辨率生成规则网格坐标 (convenience).

    用 linspace 保证端点覆盖非结构场 min/max (含 margin), 步长 ≈ resolution。
    """
    if resolution_deg <= 0:
        raise ValueError("resolution_deg 须 > 0")
    lo_lon = float(uv.lon.min()) - margin_deg
    hi_lon = float(uv.lon.max()) + margin_deg
    lo_lat = float(uv.lat.min()) - margin_deg
    hi_lat = float(uv.lat.max()) + margin_deg
    n_lon = max(2, int(np.ceil((hi_lon - lo_lon) / resolution_deg)) + 1)
    n_lat = max(2, int(np.ceil((hi_lat - lo_lat) / resolution_deg)) + 1)
    lon = np.linspace(lo_lon, hi_lon, n_lon)
    lat = np.linspace(lo_lat, hi_lat, n_lat)
    return lon, lat


def load_unstructured_nc(
    path: str | Path,
    model: str = "auto",
) -> UnstructuredVelocity:
    """读 SCHISM/FVCOM NetCDF → UnstructuredVelocity.

    model: "schism" | "fvcom" | "auto" (按变量名嗅探)。
    """
    ds = xr.open_dataset(path)
    if model == "auto":
        if "hvel" in ds or "SCHISM_hgrid_node_x" in ds:
            model = "schism"
        elif "lonc" in ds and "latc" in ds:
            model = "fvcom"
        else:
            raise ValueError(
                "无法自动识别模型布局 (需 hvel/SCHISM_hgrid_node_x → "
                "schism, 或 lonc/latc → fvcom); 请显式指定 model="
            )
    if model == "schism":
        return parse_schism_velocity(ds)
    if model == "fvcom":
        return parse_fvcom_velocity(ds)
    raise ValueError(f"未知 model={model!r} (须为 schism/fvcom/auto)")


# ============================================================
# 一站式: 非结构场 → CurrentField2D (可直接喂 nesting / advect_2d)
# ============================================================
def unstructured_to_current_field(
    uv: UnstructuredVelocity,
    resolution_deg: float | None = None,
    lon_grid: np.ndarray | None = None,
    lat_grid: np.ndarray | None = None,
):
    """非结构速度 → CurrentField2D.

    给定 resolution_deg 自动生成覆盖网格, 或显式给定 lon_grid/lat_grid。
    """
    from .numpy_advector import CurrentField2D

    if lon_grid is None or lat_grid is None:
        if resolution_deg is None:
            raise ValueError("须给定 resolution_deg 或 lon_grid+lat_grid")
        lon_grid, lat_grid = regular_grid_from_bbox(uv, resolution_deg)
    ds = unstructured_to_regular_grid(uv, lon_grid, lat_grid)
    return CurrentField2D(ds)
