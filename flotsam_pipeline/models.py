"""
Flotsam Agentic Pipeline — 数据契约
====================================

五层管线 (predict → plan → survey → assimilate → report) 之间
唯一耦合点. 各层只依赖这里的 dataclass, 不依赖彼此实现.

设计参考: docs/agentic_pipeline_architecture.md §3
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ============================================================
# ① 概率场
# ============================================================
@dataclass
class ReleaseSource:
    """塑料释放源 (河流口 / 事故点).

    Attributes:
        lon, lat: 释放位置 (度)
        strength: 相对源强度 (多源叠加时的权重, 无量纲, 通常 0-1)
        n_particles: 该源释放的粒子数
        label: 人类可读名称 (用于报告)
        release_times: 逐粒子释放时刻 (unix seconds, 长度 = n_particles);
            None = 全部在模拟起始时刻同时释放. 用于时变输入
            (如降水驱动的河流动态排放, 见 river_forcing.py).
    """

    lon: float
    lat: float
    strength: float = 1.0
    n_particles: int = 2000
    label: str = ""
    release_times: np.ndarray | None = None


@dataclass
class ProbabilityField:
    """漂移概率场: 规则网格上粒子到达的概率密度.

    prob 归一化: sum(prob) == 1 (所有源加权叠加后).
    uncertainty: 格内粒子到达时间标准差 (秒), 越大越值得实地确认.
    """

    lon: np.ndarray  # (nlon,) 格中心经度, 升序
    lat: np.ndarray  # (nlat,) 格中心纬度, 升序
    prob: np.ndarray  # (nlat, nlon) 归一化概率
    uncertainty: np.ndarray  # (nlat, nlon) 到达时间标准差 (s)
    meta: dict = field(default_factory=dict)  # 时长/粒子数/源列表等

    @property
    def nlon(self) -> int:
        return len(self.lon)

    @property
    def nlat(self) -> int:
        return len(self.lat)

    def cell_area_km2(self) -> np.ndarray:
        """每格面积 (km²), 随纬度变化. 用于概率 → 期望密度换算."""
        dlon = np.abs(np.diff(self.lon)).mean() if len(self.lon) > 1 else 0.0
        dlat = np.abs(np.diff(self.lat)).mean() if len(self.lat) > 1 else 0.0
        # 1 度纬度 ≈ 111.32 km; 1 度经度 ≈ 111.32 * cos(lat) km
        # 数值与 flotsam_pipeline.geo.KM_PER_DEG_LAT 同源但刻意内联:
        # 本模块是零内部依赖的数据契约 (架构规则 2).
        lat_km = dlat * 111.32
        lon_km = dlon * 111.32 * np.cos(np.deg2rad(self.lat))
        return np.outer(lon_km, lat_km)  # (nlat, nlon)


# ============================================================
# ② 任务规划
# ============================================================
@dataclass
class DroneSpec:
    """无人机队规格 (同构机队假设).

    Attributes:
        n_drones: 机队数量
        range_km: 单次任务最大航程 (往返含)
        cruise_speed_ms: 巡航速度 (m/s)
        max_wind_ms: 抗风上限 (m/s), 超过则不飞
        endurance_h: 单次续航 (小时)
        swath_width_m: 观测幅宽 (相机视场地面投影, m)
        p_detect: 幅宽内单粒子检测概率 (0-1)
        p_false_alarm: 单采样点虚警概率 p(误报|无塑料) (0-1, 默认 0 =
            不注入). >0 时仿真器沿航迹生成与真检出不可区分的虚警观测 —
            闭环假阳性稳健性试验的数据侧注入点 (AW)
        base_lon, base_lat: 基地位置 (度)
    """

    n_drones: int = 5
    range_km: float = 80.0
    cruise_speed_ms: float = 15.0
    max_wind_ms: float = 12.0
    endurance_h: float = 2.0
    swath_width_m: float = 200.0
    p_detect: float = 0.6
    p_false_alarm: float = 0.0
    base_lon: float = 121.8
    base_lat: float = 31.3


@dataclass
class WindWindow:
    """可飞行的时间窗口 (风速低于阈值).

    Attributes:
        t_start, t_end: unix seconds
        max_wind_ms: 窗口内的最大风速 (用于报告)
    """

    t_start: float
    t_end: float
    max_wind_ms: float = 0.0


@dataclass
class Waypoint:
    lon: float
    lat: float
    t_arrive: float  # unix seconds


@dataclass
class Sortie:
    """单架无人机的一次出击."""

    drone_id: int
    waypoints: list[Waypoint]
    t_start: float
    t_end: float
    target_cells: list[tuple[int, int]] = field(
        default_factory=list
    )  # (lat_idx, lon_idx)
    distance_km: float = 0.0
    round: int | None = None  # 自适应循环轮次 (CA4; None = 未打标/单轮, 后向兼容)

    @property
    def duration_h(self) -> float:
        return (self.t_end - self.t_start) / 3600.0


@dataclass
class MissionPlan:
    """蜂群巡航计划."""

    sorties: list[Sortie]
    wind_windows: list[WindWindow]
    meta: dict = field(default_factory=dict)

    @property
    def n_sorties(self) -> int:
        return len(self.sorties)

    @property
    def total_distance_km(self) -> float:
        return sum(s.distance_km for s in self.sorties)


# ============================================================
# ③ 观测
# ============================================================
@dataclass
class Observation:
    """一次检测事件."""

    t: float  # unix seconds
    lon: float
    lat: float
    count: int  # 检测到的粒子数
    confidence: float  # 0-1, 受风况/光照影响
    drone_id: int = -1


# ============================================================
# ④ 后验分布场
# ============================================================
@dataclass
class DistributionField:
    """同化后的区域塑料分布场模型.

    density: 每格估计的塑料粒子面密度 (相对单位, 归一化后 sum==1).
    confidence: 每格置信度 0-1 (观测覆盖度驱动).
    """

    lon: np.ndarray
    lat: np.ndarray
    density: np.ndarray  # (nlat, nlon)
    confidence: np.ndarray  # (nlat, nlon)
    meta: dict = field(default_factory=dict)

    @property
    def nlon(self) -> int:
        return len(self.lon)

    @property
    def nlat(self) -> int:
        return len(self.lat)


# ============================================================
# ⑤ 报告
# ============================================================
@dataclass
class SurveyReport:
    """区域污染分布场报告."""

    markdown: str
    netcdf_path: str | None
    total_estimated: float  # 估计总粒子量 (相对单位)
    hotspots: list[dict]  # [{lon, lat, density, rank}]
    coverage_percent: float  # 高概率区被观测覆盖的比例
    meta: dict = field(default_factory=dict)
