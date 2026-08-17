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
    ⑥ adaptive_loop      多轮闭环: 同化 → 瞄准低置信高密度区 → 重规划

区域注册表 (regions.py): 9 个全球河口预注册, run_pipeline --region 参数化.
架构设计: docs/agentic_pipeline_architecture.md
端到端示例: python -m flotsam_pipeline.run_pipeline [--region yangtze]
"""

from .adaptive_loop import (
    AdaptiveSurveyResult,
    RoundStats,
    high_value_cells,
    mass_covered,
    run_adaptive_loop,
)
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
from .external_validation import (
    DrifterTrack,
    ValidationResult,
    fetch_gdp_drifters,
    make_synthetic_drifters,
    predict_endpoint,
    score_prediction,
    validate_against_drifters,
)
from .drone_simulator import (
    DroneSimulator,
    GroundTruthField,
    ReplayExecutor,
    SurveyExecutor,
)
from .decision_trace import (
    DECISION_TRACE_SCHEMA,
    DecisionTrace,
    RoundTrace,
    termination_from_rounds,
    trace_from_dict,
    trace_from_json,
    trace_from_result,
    trace_to_dict,
    trace_to_json,
)
from .flight_briefing import briefing_from_plan_json, render_briefing
from .hardware_adapter import (
    WAYPOINTS_SCHEMA,
    HardwareSurveyExecutor,
    detections_to_observations,
    validate_executor,
    waypoints_from_dict,
    waypoints_to_dict,
)
from .hycom_currents import (
    fetch_hycom_currents,
    fetch_hycom_historical,
    load_current_field,
)
from .observation_io import (
    SCHEMA as OBSERVATIONS_SCHEMA,
    observations_from_dict,
    observations_from_json,
    observations_to_dict,
    observations_to_json,
)
from .plan_io import (
    SCHEMA,
    plan_from_dict,
    plan_from_json,
    plan_to_dict,
    plan_to_json,
)
from .preflight import preflight_region, validate_region
from .recovery import (
    ACCOUNTING_SCHEMA,
    RECOVERY_SCHEMA,
    RecoveryAccounting,
    RecoveryExecutor,
    RecoveryPlan,
    RecoveryZone,
    ZoneAccounting,
    accounting_from_dict,
    accounting_from_json,
    accounting_to_dict,
    accounting_to_json,
    recovery_from_dict,
    recovery_from_json,
    recovery_to_dict,
    recovery_to_json,
)
from .regions import REGIONS, RegionSpec, get_region, list_regions
from .river_forcing import (
    dynamic_release_times,
    fetch_precipitation,
    runoff_from_precipitation,
    strength_multiplier,
)
from .stokes_drift import fetch_stokes_drift, make_stokes_uv_fn, stokes_speed_ms
from .validation_campaign import (
    CAMPAIGNS,
    Campaign,
    CampaignResult,
    render_campaign_report,
    run_campaign,
)
from .wind import get_wind_uv_fn

__all__ = [
    "ACCOUNTING_SCHEMA",
    "AdaptiveSurveyResult",
    "CAMPAIGNS",
    "Campaign",
    "CampaignResult",
    "DECISION_TRACE_SCHEMA",
    "DecisionTrace",
    "DistributionField",
    "DrifterTrack",
    "DroneSimulator",
    "DroneSpec",
    "GroundTruthField",
    "HardwareSurveyExecutor",
    "MissionPlan",
    "OBSERVATIONS_SCHEMA",
    "Observation",
    "ProbabilityField",
    "REGIONS",
    "RECOVERY_SCHEMA",
    "RegionSpec",
    "ReleaseSource",
    "ReplayExecutor",
    "RecoveryAccounting",
    "RecoveryExecutor",
    "RecoveryPlan",
    "RecoveryZone",
    "RoundStats",
    "RoundTrace",
    "SCHEMA",
    "Sortie",
    "SurveyExecutor",
    "SurveyReport",
    "WAYPOINTS_SCHEMA",
    "ValidationResult",
    "Waypoint",
    "WindWindow",
    "ZoneAccounting",
    "accounting_from_dict",
    "accounting_from_json",
    "accounting_to_dict",
    "accounting_to_json",
    "briefing_from_plan_json",
    "detections_to_observations",
    "dynamic_release_times",
    "fetch_gdp_drifters",
    "fetch_hycom_currents",
    "fetch_hycom_historical",
    "fetch_precipitation",
    "fetch_stokes_drift",
    "get_region",
    "get_wind_uv_fn",
    "high_value_cells",
    "list_regions",
    "load_current_field",
    "make_stokes_uv_fn",
    "make_synthetic_drifters",
    "mass_covered",
    "observations_from_dict",
    "observations_from_json",
    "observations_to_dict",
    "observations_to_json",
    "plan_from_dict",
    "plan_from_json",
    "plan_to_dict",
    "plan_to_json",
    "preflight_region",
    "predict_endpoint",
    "recovery_from_dict",
    "recovery_from_json",
    "recovery_to_dict",
    "recovery_to_json",
    "render_briefing",
    "render_campaign_report",
    "run_adaptive_loop",
    "run_campaign",
    "runoff_from_precipitation",
    "score_prediction",
    "stokes_speed_ms",
    "strength_multiplier",
    "termination_from_rounds",
    "trace_from_dict",
    "trace_from_json",
    "trace_from_result",
    "trace_to_dict",
    "trace_to_json",
    "validate_against_drifters",
    "validate_executor",
    "validate_region",
    "waypoints_from_dict",
    "waypoints_to_dict",
]

__version__ = "0.2.0"
