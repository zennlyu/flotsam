"""
⑪ satellite_io — 卫星遥感观测契约适配器 (W11)
===============================================

把**卫星塑料检测结果**适配成管线统一的 `flotsam.observations/v1` 观测契约
(复用 observation_io 的校验), 使卫星与无人机观测走**同一条同化通路**.

为什么需要适配层: 卫星检测 (如 Sentinel-2 MSI 漂浮物光谱指数) 的原始输出
与无人机逐粒子计数语义不同 —
- 卫星给的是**聚合斑块** (像元/面积/光谱指数), 不是逐件计数
- 卫星置信度受**云量/太阳耀光/水质**干扰, 需折算
- 卫星没有 drone_id, 需要一个专用源标识

本模块只做**格式层 + 语义映射**, 不做真实遥感处理 (大气校正/云掩膜/
分类器训练是独立的未来工作, 见诚实边界). 输入用 `SatelliteDetection`
数据类描述, 输出是标准 `Observation` 列表, 可直接喂给 assimilate /
assimilate_bayesian / run_pipeline --observations.

语义映射 (可配置, 全部显式声明为假设):
- count: 由检测面积折算的**代理件数** = round(area_m2 / item_area_m2),
  item_area_m2 = 单件塑料的假设地面投影面积. 这是工程假设, 不是测量.
- confidence: classifier_confidence × (1 − cloud_fraction)^cloud_sensitivity,
  云量越高置信度越低.
- drone_id: 固定 SATELLITE_SOURCE_ID (负值, 与真实无人机 id ≥0 及默认
  −1 区分), 报告/统计可据此分离卫星与无人机观测.

诚实边界:
- 真实 Sentinel-2 处理链 (L2A 大气校正 → 漂浮物指数 → 分类器 → 检测)
  **不在本模块**, 是未来工作; 本模块消费"已经检测好的结果".
- count 是面积代理, 与无人机真实计数的**口径不同**, 同化时两者权重
  都经 confidence 调节, 但绝对量纲不可直接比较 (报告应注明源).
- 提供 make_synthetic_satellite_detections 生成**模拟**检测, 供离线 E2E
  (上传→回放→同化) 验证接线, 不代表真实卫星能力.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Observation
from .observation_io import observations_from_dict, observations_to_dict

# 卫星观测的专用源标识 (负值; 真实无人机 id ≥ 0, Observation 默认 −1)
SATELLITE_SOURCE_ID = -100


@dataclass
class SatelliteDetection:
    """一条卫星塑料检测 (适配层输入契约).

    Attributes:
        t: 检测时刻 (unix seconds, 通常取影像获取时间)
        lon, lat: 检测斑块中心 (度)
        area_m2: 检测到的塑料斑块面积 (m²), 用于折算代理件数
        classifier_confidence: 分类器输出的检测置信度 ∈[0,1]
        cloud_fraction: 该像元/斑块上空的云量分数 ∈[0,1] (0=晴)
        plastic_index: 漂浮物光谱指数 (可选, 展示/诊断用, 不参与折算)
        scene_id: 影像景号 (可选, 溯源用)
    """

    t: float
    lon: float
    lat: float
    area_m2: float
    classifier_confidence: float
    cloud_fraction: float = 0.0
    plastic_index: float | None = None
    scene_id: str = ""


def detection_to_observation(
    det: SatelliteDetection,
    item_area_m2: float = 1.0,
    cloud_sensitivity: float = 1.0,
    source_id: int = SATELLITE_SOURCE_ID,
) -> Observation:
    """单条卫星检测 → 标准 Observation.

    Args:
        det: 卫星检测
        item_area_m2: 单件塑料假设地面投影面积 (m²), 用于面积→件数折算
        cloud_sensitivity: 云量惩罚指数 (1=线性, >1 更严苛)
        source_id: 源标识 (默认卫星专用负值)
    """
    if item_area_m2 <= 0:
        raise ValueError(f"item_area_m2 须为正, 得到 {item_area_m2}")
    if not (0.0 <= det.classifier_confidence <= 1.0):
        raise ValueError(
            f"classifier_confidence 须在 [0,1], 得到 {det.classifier_confidence}"
        )
    if not (0.0 <= det.cloud_fraction <= 1.0):
        raise ValueError(f"cloud_fraction 须在 [0,1], 得到 {det.cloud_fraction}")
    if det.area_m2 < 0:
        raise ValueError(f"area_m2 须非负, 得到 {det.area_m2}")

    # 面积 → 代理件数 (至少 1 件: 既然检测到, 就记为非零证据)
    count = max(1, int(round(det.area_m2 / item_area_m2)))
    # 云量惩罚 → 置信度
    confidence = det.classifier_confidence * (
        (1.0 - det.cloud_fraction) ** cloud_sensitivity
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return Observation(
        t=float(det.t),
        lon=float(det.lon),
        lat=float(det.lat),
        count=count,
        confidence=confidence,
        drone_id=source_id,
    )


def satellite_to_observations(
    detections: list[SatelliteDetection],
    item_area_m2: float = 1.0,
    cloud_sensitivity: float = 1.0,
    source_id: int = SATELLITE_SOURCE_ID,
) -> list[Observation]:
    """批量卫星检测 → Observation 列表 (逐条 detection_to_observation)."""
    return [
        detection_to_observation(
            d, item_area_m2, cloud_sensitivity, source_id
        )
        for d in detections
    ]


def satellite_observations_roundtrip(
    observations: list[Observation],
    region_name: str = "",
    meta: dict | None = None,
) -> list[Observation]:
    """卫星观测 → observations/v1 dict → 回读 (经 observation_io 校验).

    这一步确保卫星适配产物**通过统一契约校验** (与无人机观测同一闸门),
    任何越界值在此被拒绝. 返回回读后的 Observation 列表.
    """
    base_meta = {"source": "satellite", "source_id": SATELLITE_SOURCE_ID}
    if meta:
        base_meta.update(meta)
    d = observations_to_dict(
        observations, region_name=region_name, meta=base_meta
    )
    return observations_from_dict(d)


# ============================================================
# 模拟检测 (离线 E2E, 不代表真实卫星能力)
# ============================================================
def make_synthetic_satellite_detections(
    lon0: float,
    lat0: float,
    t_start: float,
    n: int = 12,
    spread_deg: float = 0.3,
    seed: int = 7,
    mean_area_m2: float = 50.0,
    mean_confidence: float = 0.8,
    mean_cloud: float = 0.1,
) -> list[SatelliteDetection]:
    """生成围绕 (lon0, lat0) 的模拟卫星检测 (高斯散布).

    供"上传→回放→同化"的离线 E2E 验证接线; 数值是合成的, 只保证
    格式与量纲合法, 不模拟真实遥感物理.
    """
    rng = np.random.default_rng(seed)
    dets = []
    for i in range(n):
        dets.append(
            SatelliteDetection(
                t=float(t_start + i * 60.0),
                lon=float(lon0 + rng.normal(0.0, spread_deg)),
                lat=float(lat0 + rng.normal(0.0, spread_deg)),
                area_m2=float(max(1.0, rng.normal(mean_area_m2, mean_area_m2 / 3))),
                classifier_confidence=float(
                    np.clip(rng.normal(mean_confidence, 0.1), 0.0, 1.0)
                ),
                cloud_fraction=float(np.clip(rng.normal(mean_cloud, 0.05), 0.0, 1.0)),
                plastic_index=float(np.clip(rng.normal(0.6, 0.15), 0.0, 1.0)),
                scene_id=f"S2-syn-{i:03d}",
            )
        )
    return dets
