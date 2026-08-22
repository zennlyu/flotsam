"""
⑫ citizen_io — 公民科学观测入口适配器 (W12)
=============================================

把**公众/志愿者目击报告**适配成管线统一的 `flotsam.observations/v1`
观测契约 (复用 observation_io 校验), 与无人机 (drone_id≥0)、卫星
(drone_id=−100) 走**同一条同化通路**.

公民科学与专业观测的本质差异 — 适配层要处理的:
- **位置不精确**: 公众常给"某海滩附近"而非坐标; 需容差与置信度折减
- **计数不专业**: 目击者估的"一堆/很多"要映射到保守件数
- **无设备元数据**: 没有幅宽/检测概率, 置信度只能来自报告质量自评

语义映射 (显式声明为假设):
- count: 由 abundance 等级映射的**保守件数** (abundance_scale),
  默认 {1:1, 2:5, 3:20, 4:100} — 宁可低估, 避免公众高估污染同化.
- confidence: report_quality (报告质量自评 0-1) × location_penalty,
  location_penalty 随位置不确定半径增大而衰减 (位置越模糊越不可信).
- drone_id: 固定 CITIZEN_SOURCE_ID (−200, 与无人机≥0 / 卫星−100 区分).

诚实边界:
- 公民观测是**低置信补充证据**, 不能替代专业巡航; 同化时其权重经
  confidence 自然压低, 但报告偏差 (选择性上报热点、漏报无塑料区)
  是系统性误差, 本模块不建模 (贝叶斯同化的未检出负似然需要"有巡查
  计划"前提, 公民报告不满足, 故只作检出正证据).
- 提供 make_synthetic_citizen_reports 生成模拟报告供离线 E2E, 不代表
  真实公众行为.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Observation
from .observation_io import observations_from_dict, observations_to_dict

# 公民观测专用源标识 (负值; 无人机≥0, 卫星−100)
CITIZEN_SOURCE_ID = -200

# abundance 等级 → 保守件数 (默认映射, 可覆盖)
DEFAULT_ABUNDANCE_SCALE = {1: 1, 2: 5, 3: 20, 4: 100}


@dataclass
class CitizenReport:
    """一条公民科学目击报告 (适配层输入契约).

    Attributes:
        t: 报告时刻 (unix seconds, 通常取目击时间)
        lon, lat: 目击位置 (度)
        abundance: 丰度等级 1-4 (1=零星, 2=一些, 3=较多, 4=大量)
        report_quality: 报告质量自评 ∈[0,1] (清晰度/距离/经验)
        location_radius_m: 位置不确定半径 (m); 0=精确坐标
        note: 自由备注 (可选, 展示用)
        reporter_id: 报告者匿名 id (可选, 溯源用)
    """

    t: float
    lon: float
    lat: float
    abundance: int
    report_quality: float
    location_radius_m: float = 0.0
    note: str = ""
    reporter_id: str = ""


def _location_penalty(radius_m: float, falloff_m: float = 500.0) -> float:
    """位置不确定半径 → 置信度惩罚 ∈(0,1].

    radius=0 → 1 (精确); radius 越大惩罚越重, 指数衰减
    exp(−radius/falloff). falloff=500m: 500m 半径 → 0.37, 1km → 0.14.
    """
    if radius_m <= 0:
        return 1.0
    return float(np.exp(-radius_m / max(falloff_m, 1e-6)))


def report_to_observation(
    rep: CitizenReport,
    abundance_scale: dict[int, int] | None = None,
    location_falloff_m: float = 500.0,
    source_id: int = CITIZEN_SOURCE_ID,
) -> Observation:
    """单条公民报告 → 标准 Observation.

    Args:
        rep: 公民报告
        abundance_scale: 丰度等级→件数映射; None=DEFAULT_ABUNDANCE_SCALE
        location_falloff_m: 位置惩罚衰减尺度 (m)
        source_id: 源标识 (默认公民专用负值)
    """
    scale = abundance_scale or DEFAULT_ABUNDANCE_SCALE
    if rep.abundance not in scale:
        raise ValueError(
            f"abundance 等级 {rep.abundance} 不在映射表 {sorted(scale)} 中"
        )
    if not (0.0 <= rep.report_quality <= 1.0):
        raise ValueError(f"report_quality 须在 [0,1], 得到 {rep.report_quality}")
    if rep.location_radius_m < 0:
        raise ValueError(f"location_radius_m 须非负, 得到 {rep.location_radius_m}")

    count = int(scale[rep.abundance])
    confidence = rep.report_quality * _location_penalty(
        rep.location_radius_m, location_falloff_m
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return Observation(
        t=float(rep.t),
        lon=float(rep.lon),
        lat=float(rep.lat),
        count=count,
        confidence=confidence,
        drone_id=source_id,
    )


def citizen_to_observations(
    reports: list[CitizenReport],
    abundance_scale: dict[int, int] | None = None,
    location_falloff_m: float = 500.0,
    source_id: int = CITIZEN_SOURCE_ID,
) -> list[Observation]:
    """批量公民报告 → Observation 列表."""
    return [
        report_to_observation(r, abundance_scale, location_falloff_m, source_id)
        for r in reports
    ]


def citizen_observations_roundtrip(
    observations: list[Observation],
    region_name: str = "",
    meta: dict | None = None,
) -> list[Observation]:
    """公民观测 → observations/v1 dict → 回读 (经 observation_io 校验).

    确保公民适配产物通过统一契约校验闸门 (与无人机/卫星同一通路).
    """
    base_meta = {"source": "citizen_science", "source_id": CITIZEN_SOURCE_ID}
    if meta:
        base_meta.update(meta)
    d = observations_to_dict(
        observations, region_name=region_name, meta=base_meta
    )
    return observations_from_dict(d)


# ============================================================
# 模拟报告 (离线 E2E, 不代表真实公众行为)
# ============================================================
def make_synthetic_citizen_reports(
    lon0: float,
    lat0: float,
    t_start: float,
    n: int = 10,
    spread_deg: float = 0.2,
    seed: int = 13,
) -> list[CitizenReport]:
    """生成围绕 (lon0, lat0) 的模拟公民报告 (高斯散布).

    供"上传→回放→同化"离线 E2E 验证接线; 数值合成, 只保证格式量纲合法.
    """
    rng = np.random.default_rng(seed)
    reps = []
    for i in range(n):
        reps.append(
            CitizenReport(
                t=float(t_start + i * 120.0),
                lon=float(lon0 + rng.normal(0.0, spread_deg)),
                lat=float(lat0 + rng.normal(0.0, spread_deg)),
                abundance=int(rng.integers(1, 5)),  # 1-4
                report_quality=float(np.clip(rng.normal(0.7, 0.15), 0.0, 1.0)),
                location_radius_m=float(max(0.0, rng.normal(200.0, 150.0))),
                note=f"synthetic report {i}",
                reporter_id=f"citizen-{i:03d}",
            )
        )
    return reps
