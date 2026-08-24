"""
regions — 河口区域注册表
==========================

把端到端 demo 从"长江口硬编码"泛化为**任意河口区域**: 每个区域定义
bbox、释放源 (河口位置 + 强度)、无人机基地位置. 新增区域 = 加一条注册.

这是 ROADMAP Phase 4 "社区活动: 为你自己城市的河口生成漂移概率图" 的
基础设施 — 区域定义与管线代码解耦.

用法:
    from flotsam_pipeline.regions import get_region, list_regions
    region = get_region("yangtze")
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import ReleaseSource


@dataclass
class RegionSpec:
    """一个河口区域的完整定义.

    Attributes:
        key: 注册键名 (CLI --region 参数)
        name: 人类可读名称 (报告标题)
        bbox: (lon_min, lon_max, lat_min, lat_max), lon ∈ [-180, 180)
        sources: 释放源列表 (河口位置 + 相对强度)
        base_lon, base_lat: 无人机基地 (沿岸/岛屿)
        center_lon, center_lat: 区域中心 (风场/波浪拉取中心); None = bbox 中心
    """

    key: str
    name: str
    bbox: tuple[float, float, float, float]
    sources: list[ReleaseSource] = field(default_factory=list)
    base_lon: float = 0.0
    base_lat: float = 0.0
    center_lon: float | None = None
    center_lat: float | None = None

    @property
    def center(self) -> tuple[float, float]:
        if self.center_lon is not None and self.center_lat is not None:
            return self.center_lon, self.center_lat
        lon_min, lon_max, lat_min, lat_max = self.bbox
        return (lon_min + lon_max) / 2, (lat_min + lat_max) / 2


# ============================================================
# 注册表 — 全球主要塑料输入河口
# ============================================================
REGIONS: dict[str, RegionSpec] = {
    "yangtze": RegionSpec(
        key="yangtze",
        name="长江口—杭州湾海域",
        bbox=(121.0, 125.0, 29.5, 33.0),
        sources=[
            ReleaseSource(
                lon=121.9, lat=32.0, strength=1.0, n_particles=1200, label="苏北口"
            ),
            ReleaseSource(
                lon=122.3, lat=31.2, strength=1.0, n_particles=1200, label="长江口"
            ),
            ReleaseSource(
                lon=121.8, lat=30.2, strength=1.0, n_particles=1200, label="杭州湾"
            ),
        ],
        base_lon=121.9,  # 崇明岛
        base_lat=31.6,
    ),
    "pearl": RegionSpec(
        key="pearl",
        name="珠江口海域",
        bbox=(112.5, 116.0, 20.5, 23.5),
        sources=[
            ReleaseSource(
                lon=113.6, lat=22.3, strength=1.0, n_particles=1200, label="珠江口"
            ),
            ReleaseSource(
                lon=114.1, lat=22.5, strength=0.6, n_particles=800, label="深圳湾"
            ),
            ReleaseSource(
                lon=113.2, lat=21.9, strength=0.5, n_particles=700, label="磨刀门"
            ),
        ],
        base_lon=114.0,  # 深圳沿岸
        base_lat=22.5,
    ),
    "yellow": RegionSpec(
        key="yellow",
        name="黄河口—莱州湾海域",
        bbox=(118.0, 121.5, 36.5, 38.5),
        sources=[
            ReleaseSource(
                lon=119.2, lat=37.7, strength=1.0, n_particles=1200, label="黄河口"
            ),
            ReleaseSource(
                lon=118.9, lat=37.0, strength=0.5, n_particles=700, label="小清河口"
            ),
        ],
        base_lon=118.7,  # 东营
        base_lat=37.5,
    ),
    "mekong": RegionSpec(
        key="mekong",
        name="湄公河口海域",
        bbox=(105.5, 109.5, 8.5, 11.5),
        sources=[
            ReleaseSource(
                lon=106.7, lat=10.0, strength=1.0, n_particles=1200, label="湄公河口"
            ),
            ReleaseSource(
                lon=107.2, lat=10.5, strength=0.5, n_particles=700, label="同奈河口"
            ),
        ],
        base_lon=106.7,  # 胡志明市沿岸
        base_lat=10.6,
    ),
    "ganges": RegionSpec(
        key="ganges",
        name="恒河—布拉马普特拉河三角洲海域",
        bbox=(89.0, 93.0, 20.5, 23.5),
        sources=[
            ReleaseSource(
                lon=90.5, lat=22.0, strength=1.0, n_particles=1200, label="梅克纳河口"
            ),
            ReleaseSource(
                lon=89.5, lat=21.7, strength=0.7, n_particles=900, label="胡格利河口"
            ),
        ],
        base_lon=90.8,
        base_lat=22.4,
    ),
    "mississippi": RegionSpec(
        key="mississippi",
        name="密西西比河口—墨西哥湾",
        bbox=(-91.0, -87.5, 27.5, 30.5),
        sources=[
            ReleaseSource(
                lon=-89.2,
                lat=29.1,
                strength=1.0,
                n_particles=1200,
                label="密西西比河口",
            ),
            ReleaseSource(
                lon=-90.1, lat=29.7, strength=0.4, n_particles=600, label="阿查法拉亚湾"
            ),
        ],
        base_lon=-89.9,  # 新奥尔良沿岸
        base_lat=29.9,
    ),
    "nile": RegionSpec(
        key="nile",
        name="尼罗河口—地中海东南部",
        bbox=(29.5, 33.5, 30.0, 33.0),
        sources=[
            ReleaseSource(
                lon=31.1, lat=31.4, strength=1.0, n_particles=1200, label="尼罗河口"
            ),
        ],
        base_lon=30.0,  # 亚历山大港
        base_lat=31.2,
    ),
    "amazon": RegionSpec(
        key="amazon",
        name="亚马逊河口海域",
        bbox=(-52.0, -47.0, -2.0, 2.0),
        sources=[
            ReleaseSource(
                lon=-50.0, lat=0.2, strength=1.0, n_particles=1200, label="亚马逊河口"
            ),
        ],
        base_lon=-50.7,  # 马卡帕
        base_lat=0.0,
    ),
    "rhine": RegionSpec(
        key="rhine",
        name="莱茵河—马斯河口—北海南部",
        bbox=(2.5, 6.5, 50.5, 53.5),
        sources=[
            ReleaseSource(
                lon=4.0, lat=51.9, strength=1.0, n_particles=1200, label="莱茵河口"
            ),
            ReleaseSource(
                lon=4.7, lat=52.9, strength=0.5, n_particles=700, label="艾默伊登"
            ),
        ],
        base_lon=4.0,  # 鹿特丹
        base_lat=51.9,
    ),
}


def list_regions() -> list[str]:
    """所有已注册区域的键名."""
    return sorted(REGIONS.keys())


def get_region(key: str) -> RegionSpec:
    """按键名取区域定义.

    Raises:
        KeyError: 未注册的区域 (错误信息列出所有可用键)
    """
    if key not in REGIONS:
        raise KeyError(f"未知区域 {key!r}. 可用区域: {', '.join(list_regions())}")
    return REGIONS[key]
