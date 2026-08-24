"""
③f hardware_adapter — 真实飞控接入的翻译层 (RFC 0002 模式 2)
=============================================================

RFC 0002 承诺"真实硬件接入 = 实现 SurveyExecutor 协议的一个类"。但任何
真实适配器都要跨过**两条翻译缝**, 本模块把这两条缝做成可复用的契约,
让真实飞控 (MavLink / DJI Cloud API / 自研) 只需实现一个方法:

    缝 1 (出站): MissionPlan → 飞控航点线格式 (waypoints_to_dict)
        规划层的数据契约 → 飞控能吃的 JSON (schema 版本化, 双时间戳).
    缝 2 (入站): 机载视觉原始检出 → 校验后的 Observation
        (detections_to_observations, 复用 observation_io 的同一套校验规则,
        保证硬件观测与人工上传/仿真观测走完全相同的边界约束).

`HardwareSurveyExecutor` 是抽象基类: 子类只实现 `fly_mission(plan) ->
list[dict]` (把航点发给飞控并取回原始检出), 基类负责两条缝的翻译与校验,
并实现完整的 `SurveyExecutor` 协议 — 上下游 (规划/同化/报告) 无感知。

诚实边界 (务必): 本模块**不含任何具体飞控驱动, 也不虚构硬件能力** —
`fly_mission` 是抽象方法, 必须由真实适配器实现。用户当前无真实无人机,
闭环仍走仿真 (DroneSimulator) 或人工机组 (ReplayExecutor)。本模块只是
把"将来接硬件时要写的翻译代码"提前标准化并测试。

设计参考: docs/rfcs/0002-drone-task-planner-api.md "模式 2"
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .models import DroneSpec, MissionPlan, Observation, Sortie
from .observation_io import _validate_observation

WAYPOINTS_SCHEMA = "flotsam.waypoints/v1"


def _iso(t_unix: float) -> str:
    return pd.Timestamp(t_unix, unit="s").isoformat() + "Z"


# ============================================================
# 缝 1 (出站): MissionPlan → 飞控航点线格式
# ============================================================
def waypoints_to_dict(
    plan: MissionPlan, spec: DroneSpec, region_name: str = ""
) -> dict:
    """MissionPlan → 飞控航点线格式 (JSON 可序列化, schema 版本化).

    与 plan_io.plan_to_dict 的区别: plan_to_dict 是**数据契约** (给回放器/
    控制台), 本格式是**飞控线格式** — 只含飞控需要的字段 (逐航点经纬度 +
    预计到达 + 机队飞行参数), 双时间戳 (unix 机器权威 + ISO 人类可读),
    便于直接喂给 MavLink / DJI Cloud API / 自研飞控的任务上传接口。

    Args:
        plan: 任务计划
        spec: 机队规格 (巡航速度/幅宽/基地 — 飞控需要)
        region_name: 区域名 (展示用)
    """
    return {
        "schema": WAYPOINTS_SCHEMA,
        "generated_at": _iso(pd.Timestamp.now(tz="UTC").timestamp()),
        "region": region_name,
        "n_sorties": plan.n_sorties,
        "drone_spec": {
            "n_drones": spec.n_drones,
            "cruise_speed_ms": spec.cruise_speed_ms,
            "max_wind_ms": spec.max_wind_ms,
            "endurance_h": spec.endurance_h,
            "swath_width_m": spec.swath_width_m,
            "base_lon": spec.base_lon,
            "base_lat": spec.base_lat,
        },
        "sorties": [
            {
                "drone_id": s.drone_id,
                "t_start": s.t_start,
                "t_end": s.t_end,
                "start_iso": _iso(s.t_start),
                "end_iso": _iso(s.t_end),
                "waypoints": [
                    {
                        "lon": w.lon,
                        "lat": w.lat,
                        "t_arrive": w.t_arrive,
                        "t_arrive_iso": _iso(w.t_arrive),
                    }
                    for w in s.waypoints
                ],
            }
            for s in plan.sorties
        ],
    }


def waypoints_from_dict(d: dict) -> dict:
    """飞控航点线格式回读 (校验 schema 版本与结构).

    真实飞控是消费方, 本函数主要用于测试与自洽校验 (round-trip), 以及
    将来把线格式存档后的回读。
    """
    schema = d.get("schema", "")
    if schema != WAYPOINTS_SCHEMA:
        raise ValueError(f"未知/异版本的航点线格式 schema: {schema!r}")
    sorties = d.get("sorties")
    if not isinstance(sorties, list):
        raise ValueError("sorties 须为列表")
    for i, s in enumerate(sorties):
        if "drone_id" not in s:
            raise ValueError(f"架次 #{i} 缺少 drone_id")
        wps = s.get("waypoints")
        if not isinstance(wps, list):
            raise ValueError(f"架次 #{i} 的 waypoints 须为列表")
        for j, w in enumerate(wps):
            for key in ("lon", "lat", "t_arrive"):
                if key not in w:
                    raise ValueError(f"架次 #{i} 航点 #{j} 缺少 {key!r}")
    return d


# ============================================================
# 缝 2 (入站): 机载视觉原始检出 → 校验后的 Observation
# ============================================================
def detections_to_observations(raw_detections: list[dict]) -> list[Observation]:
    """机载视觉原始检出 (list[dict]) → 校验后的 list[Observation].

    复用 observation_io._validate_observation — 与人工上传/回放走**完全
    相同**的边界校验 (缺字段/非数字/非有限值/纬度越界/负或非整数 count/
    confidence 越界/布尔冒充数字, 均抛带索引的 ValueError)。这保证硬件
    观测进入同化层前与仿真/人工观测受同一套约束。

    每条原始检出至少含: t, lon, lat, count, confidence (drone_id 可选,
    缺省 -1)。返回按时间升序 (executor 保证 1)。
    """
    obs = [_validate_observation(o, i) for i, o in enumerate(raw_detections)]
    obs.sort(key=lambda o: o.t)
    return obs


# ============================================================
# 抽象基类: 真实飞控适配器只需实现 fly_mission
# ============================================================
class HardwareSurveyExecutor(ABC):
    """真实飞控适配器的抽象基类 (实现 SurveyExecutor 协议).

    子类只需实现一个方法:

        def fly_mission(self, waypoints: dict) -> list[dict]:
            '''把航点线格式发给飞控, 执行任务, 取回机载视觉原始检出.'''

    基类负责两条缝的翻译与校验:
    - 出站: `execute_plan` 把 MissionPlan 转成航点线格式交给 fly_mission
    - 入站: fly_mission 返回的原始检出经 detections_to_observations 校验

    这样真实适配器**不接触** MissionPlan/Observation 数据契约, 只处理
    线格式与原始检出 — 翻译责任全部收敛在本模块。并行调度/重试/失败架次
    重飞可在子类的 fly_mission 内自行实现。
    """

    def __init__(self, spec: DroneSpec, region_name: str = ""):
        self.spec = spec
        self.region_name = region_name

    @abstractmethod
    def fly_mission(self, waypoints: dict) -> list[dict]:
        """把航点线格式 (waypoints_to_dict 产物) 发给飞控并取回原始检出.

        Args:
            waypoints: `waypoints_to_dict` 的产物 (schema 版本化线格式)
        Returns:
            机载视觉原始检出 list[dict] (每条含 t/lon/lat/count/confidence)
        """
        ...

    def execute_plan(self, plan: MissionPlan) -> list[Observation]:
        """执行整个任务计划: 翻译 → fly_mission → 校验."""
        waypoints = waypoints_to_dict(plan, self.spec, self.region_name)
        raw = self.fly_mission(waypoints)
        return detections_to_observations(raw)

    def execute(
        self, sortie: Sortie, spec: DroneSpec | None = None
    ) -> list[Observation]:
        """执行单架次: 包成单架次计划走 execute_plan."""
        spec = spec or self.spec
        single = MissionPlan(sorties=[sortie], wind_windows=[])
        return self.execute_plan(single)


def validate_executor(executor: object) -> bool:
    """边界校验: 对象是否满足 SurveyExecutor 协议 (runtime_checkable).

    在把执行器交给 run_adaptive_loop 前调用, 尽早暴露接口缺失。
    """
    from .drone_simulator import SurveyExecutor

    return isinstance(executor, SurveyExecutor)
