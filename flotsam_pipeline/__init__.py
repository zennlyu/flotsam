"""
Flotsam Agentic Pipeline
========================

洋流/风场预测塑料流向 → 自动编排无人机蜂群巡航 → 观测同化 →
区域污染分布场模型 → 可汇报报告.

五层管线 (各层只依赖 models.py 的数据契约):

    ① probability_field  多源粒子释放 → 漂移概率场
    ② mission_planner    概率场 + 无人机约束 + 风窗口 → 巡航计划
    ③ drone_simulator    飞行计划 + ground truth → 观测 (可替换为真实硬件)
    ④ assimilation       先验 + 观测 → 后验分布场
    ⑤ report             后验 → markdown + NetCDF 报告

架构设计: docs/agentic_pipeline_architecture.md
端到端示例: python -m flotsam_pipeline.run_pipeline
"""

from .models import (
    DistributionField,
    DroneSpec,
    MissionPlan,
    Observation,
    ProbabilityField,
    ReleaseSource,
    Sortie,
    SurveyReport,
    Waypoint,
    WindWindow,
)

__all__ = [
    "DistributionField",
    "DroneSpec",
    "MissionPlan",
    "Observation",
    "ProbabilityField",
    "ReleaseSource",
    "Sortie",
    "SurveyReport",
    "Waypoint",
    "WindWindow",
]

__version__ = "0.2.0"
