"""
flotsam_watershed.models — 流域陆—河—湖清扫系统核心数据契约
============================================================

定义农村露天垃圾风险先验、一维有向河网、高保真巡检观测、
源—汇联合清扫方案及无人机复飞验收核销的数据结构。

设计原则:
- 与 flotsam_pipeline 保持严格单向依赖 (flotsam_watershed → flotsam_pipeline)
- 全部数值字段显式标注单位 (_m, _km, _t, _m3, _h, _m3s)
- 所有物理先验常数显式声明出处与不确定性边界
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ============================================================
# 版本化 JSON 契约标识 (与 docs/contracts.md 体系对齐)
# ============================================================
WATERSHED_GRAPH_SCHEMA = "flotsam.watershed-graph/v1"
SITE_OBSERVATIONS_SCHEMA = "flotsam.site-observations/v1"
CLEANUP_PLAN_SCHEMA = "flotsam.cleanup-plan/v1"
CLEANUP_VERIFICATION_SCHEMA = "flotsam.cleanup-verification/v1"

# ============================================================
# 地表类型与垃圾类别常数 (工程先验, 均可在外场校准覆盖)
# ============================================================
LANDUSE_PAVED = 0  # 硬化路面 / 村道 / 晒场
LANDUSE_BARE = 1  # 裸土 / 荒地 / 废弃坑塘
LANDUSE_GRASS = 2  # 草地 / 河堤草坡
LANDUSE_SHRUB = 3  # 灌木 / 林地
LANDUSE_FARMLAND = 4  # 常规农田
LANDUSE_GREENHOUSE = 5  # 塑料大棚 / 白色地膜高发农田 (高视觉虚警区)
LANDUSE_RIVER = 6  # 河道水体像元

LANDUSE_NAMES: dict[int, str] = {
    LANDUSE_PAVED: "paved",
    LANDUSE_BARE: "bare_soil",
    LANDUSE_GRASS: "grassland",
    LANDUSE_SHRUB: "shrub_forest",
    LANDUSE_FARMLAND: "farmland",
    LANDUSE_GREENHOUSE: "greenhouse_mulch",
    LANDUSE_RIVER: "river_channel",
}

WASTE_CLASSES: tuple[str, ...] = (
    "film_bag",  # 轻质塑料袋/薄膜 (风启动阈值最低)
    "bottle_cup",  # 饮料瓶/硬质杯 (径流浮起后易长距离漂移)
    "packaging",  # 食品包装袋/发泡餐盒
    "agri_mulch",  # 废弃农膜/农药瓶
    "bulky_mixed",  # 农村混杂生活/建筑垃圾堆
)

# 堆积密度工程先验 (t/m³) — 用于 3D 体积估测转吨位; 真实混杂堆方差大,
# 必须配合 mass_sigma_log 输出 90% 置信区间, 严禁当精确称重使用.
WASTE_BULK_DENSITY_T_PER_M3: dict[str, float] = {
    "film_bag": 0.14,
    "bottle_cup": 0.18,
    "packaging": 0.16,
    "agri_mulch": 0.22,
    "bulky_mixed": 0.72,
}


# ============================================================
# ① 流域地形、河网与路网拓扑
# ============================================================
@dataclass
class Reach:
    """一维有向河网中的单条河段 (L2 输运单元)."""

    reach_id: str
    downstream_id: str | None  # None = 流域总出口断面 (接河口/湖泊)
    length_m: float
    slope: float  # 河床纵比降 (无量纲, >0)
    width_m: float
    curvature: float  # 弯道曲率指标 [0, 1]
    veg_frac: float  # 岸线植被覆盖率 [0, 1]
    hyacinth_frac: float  # 水葫芦/漂浮植物覆盖率 [0, 1]
    struct_factor: float  # 桥墩/滚水坝/涵洞卡口系数 [0, 1]
    q_base_m3s: float  # 基流流量 (m³/s)
    q_crit_m3s: float  # 触发滞留物非线性释放的临界洪水流量 (m³/s)
    lon: float
    lat: float
    intercept_feasible: bool = True
    intercept_cost: float = 1800.0  # 布放移动拦污栅/USV 固定成本 (元)
    intercept_efficiency: float = 0.65  # 拦截过境漂浮物比例 (0-1)
    background_flux_t: float = 0.0  # 未观测到的上游/弥散背景入河量 (t)


@dataclass
class RoadNode:
    """路网节点 (用于下层 CVRP 最短路矩阵计算)."""

    node_id: int
    lon: float
    lat: float
    kind: str = "junction"  # depot | transfer | village | junction | site_access


@dataclass
class RoadEdge:
    """无向路网路段."""

    u: int
    v: int
    length_km: float
    truck_accessible: bool = True  # False = 仅人工/三轮可达小路


@dataclass
class WatershedGraph:
    """流域统一空间容器: 陆域 DEM/GIS 栅格 + 1D 河网 + 乡道路网."""

    watershed_id: str
    name: str
    lon: np.ndarray  # (nlon,) 格中心经度, 升序
    lat: np.ndarray  # (nlat,) 格中心纬度, 升序
    dem_m: np.ndarray  # (nlat, nlon) 高程 (m)
    landuse: np.ndarray  # (nlat, nlon) int, LANDUSE_* 编码
    road_dist_m: np.ndarray  # (nlat, nlon) 距最近可通行乡道距离 (m)
    village_dist_m: np.ndarray  # (nlat, nlon) 距最近自然村中心距离 (m)
    transfer_station_dist_m: np.ndarray  # (nlat, nlon) 距最近正规垃圾转运站距离 (m)
    reach_mask: np.ndarray  # (nlat, nlon) int, -1=陆地, >=0=reaches索引
    reaches: list[Reach]
    road_nodes: list[RoadNode]
    road_edges: list[RoadEdge]
    depot_node_id: int = 0
    transfer_node_id: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def nlat(self) -> int:
        return len(self.lat)

    @property
    def nlon(self) -> int:
        return len(self.lon)

    @property
    def cell_size_m(self) -> float:
        """近似单格边长 (m), 取经纬均值用于局部地形坡度与流长计算."""
        dlat_m = (
            float(np.abs(np.diff(self.lat)).mean()) * 111_320.0
            if self.nlat > 1
            else 100.0
        )
        coslat = max(float(np.cos(np.deg2rad(float(self.lat.mean())))), 1e-3)
        dlon_m = (
            float(np.abs(np.diff(self.lon)).mean()) * 111_320.0 * coslat
            if self.nlon > 1
            else dlat_m
        )
        return 0.5 * (dlat_m + dlon_m)

    def reach_index(self) -> dict[str, int]:
        return {r.reach_id: idx for idx, r in enumerate(self.reaches)}


# ============================================================
# ② 气象强迫剧本 (暴雨 + 阵风)
# ============================================================
@dataclass
class StormScenario:
    """流域未来 T 小时的逐小时降水与阵风强迫."""

    name: str
    times_h: np.ndarray  # (nt,) 小时刻度, 如 [0, 1, ..., 47]
    precip_mm_h: np.ndarray  # (nt,) 逐小时降水量 (mm/h)
    wind_speed_ms: np.ndarray  # (nt,) 10m 阵风风速 (m/s)
    wind_dir_deg: np.ndarray  # (nt,) 风吹向 (弧度转度, 0=向北, 90=向东)
    meta: dict = field(default_factory=dict)

    @property
    def duration_h(self) -> float:
        return float(len(self.times_h))


# ============================================================
# ③ 陆域露天垃圾堆点与观测契约
# ============================================================
@dataclass
class DumpSite:
    """陆域非正规/露天垃圾堆点 (真值或贝叶斯同化后的推断实体)."""

    site_id: str
    lon: float
    lat: float
    row: int
    col: int
    mass_t: float  # 期望质量 (吨)
    volume_m3: float  # 期望体积 (m³)
    waste_class: str = "bulky_mixed"
    access_mode: str = "truck"  # truck (环卫车直达) | manual (无路陡坡人工)
    road_node_id: int = 0
    land_cleanup_cost: float = 800.0  # 单点陆上清理基准作业费 (元, 不含路网行驶费)
    rebound_period_days: float = 21.0  # 历史特征反弹周期 (天)
    last_cleaned_days_ago: float = 35.0
    presence_prob: float = 1.0  # 存在后验概率 [0, 1]
    mass_sigma_log: float = 0.30  # 对数质量标准差 (计算 90% 置信区间)
    escape_risk: float = 0.0  # 未来 T 小时入河逃逸比例 [0, 1]
    target_reach_id: str | None = None  # 经 D8 汇水最终入河的河段 ID
    storm_deadline_h: float = 36.0  # 暴雨触发冲刷前的最晚清扫截止时刻 (h)

    def mass_ci90_t(self) -> tuple[float, float]:
        """对数正态 90% 置信区间 (±1.645σ)."""
        m = max(self.mass_t, 1e-6)
        lo = float(m * np.exp(-1.645 * self.mass_sigma_log))
        hi = float(m * np.exp(1.645 * self.mass_sigma_log))
        return (lo, hi)


@dataclass
class SiteObservation:
    """高保真陆—河—湖巡检观测 (严格超集兼容 flotsam.observations/v1)."""

    t: float  # unix seconds
    lon: float
    lat: float
    count: int  # 检出团块/件数 (兼容原 Observation)
    confidence: float  # 视觉分类置信度 [0, 1]
    drone_id: int = 0
    domain: str = "land"  # land | river | lake | ocean
    area_m2: float = 0.0
    volume_m3: float = 0.0  # 低空倾斜摄影 3D 估测体积 (m³)
    volume_sigma_m3: float = 0.0  # 体积估测标准差 (m³)
    waste_class: str = "bulky_mixed"
    change_type: str = "persistent"  # new | persistent | cleared
    site_ref: str = ""


# ============================================================
# ④ L3 清扫运筹工单与验收核销契约
# ============================================================
@dataclass
class LandWorkOrder:
    """单处陆域堆点的清扫工单."""

    order_id: str
    site_id: str
    lon: float
    lat: float
    est_mass_t: float
    mass_ci90_t: tuple[float, float]
    escape_risk: float
    access_mode: str
    assigned_unit_id: str
    cleanup_cost: float
    deadline_h: float
    arrival_h: float


@dataclass
class VehicleRoute:
    """单台清运车 / 单支人工清扫队的多趟次路线 (Multi-Trip CVRP)."""

    unit_id: str
    unit_type: str  # truck | manual_crew
    capacity_t: float
    trips: list[list[str]]  # 每趟次访问的 site_id 序列 (自动含中转站卸载)
    total_distance_km: float
    total_mass_t: float
    total_time_h: float
    total_cost: float


@dataclass
class InterceptionOrder:
    """河道卡口 / 库湾拦截布设指令."""

    reach_id: str
    lon: float
    lat: float
    device_type: str  # mobile_boom | usv_interceptor
    expected_pass_t: float
    expected_intercept_t: float
    cost: float
    efficiency: float


@dataclass
class CleanupPlan:
    """L3 区域清扫与河道拦截联合方案."""

    watershed_id: str
    strategy_name: str
    budget_limit: float
    total_cost: float
    land_orders: list[LandWorkOrder]
    vehicle_routes: list[VehicleRoute]
    interceptions: list[InterceptionOrder]
    baseline_river_export_t: float
    post_plan_river_export_t: float
    river_reduction_t: float
    river_reduction_pct: float
    local_mass_cleared_t: float
    utility_score: float
    meta: dict = field(default_factory=dict)


@dataclass
class CleanupVerification:
    """无人机复飞 3D 体积差分验收核销结果 (防外包造假)."""

    order_id: str
    site_id: str
    verified_at: float
    before_volume_m3: float
    after_volume_m3: float
    removal_ratio: float
    verified: bool
    rebound_forecast_days: float
    note: str = ""
