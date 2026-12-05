"""
flotsam_watershed — 陆—河—湖流域全自动清扫拟真与运筹平行包
==========================================================

与 flotsam_pipeline 保持严格单向依赖 (flotsam_watershed → flotsam_pipeline),
零新增 GIS/求解器重依赖 (纯 NumPy/SciPy), 覆盖:
  - L1-A: 农村露天垃圾空间风险先验场 (land_prior)
  - L1-B: 风/SCS-CN 径流脉冲启动与 D8 入河逃逸 (land_mobilization)
  - L2:   一维有向河网滞留—释放动力学与河口出流交接 (river_network)
  - 感知: 高保真纯 Python 流域无人机拟真器与联合贝叶斯防误报同化
          (watershed_simulator, site_assimilation)
  - L3:   源头清扫 × 河道卡口拦截双层联合 MILP + CVRP (cleanup_optimizer)
  - 契约: 4 套版本化双向 JSON 契约 (contracts)
"""

from .autonomy_bridge import (
    MultiweekReport,
    WatershedEvidenceLedger,
    export_watershed_mission_plan,
    ingest_external_detections,
    run_external_replay_step,
    run_multiweek_autonomy_cycle,
)
from .report_pdf import render_watershed_pdf
from .cleanup_optimizer import (
    CleanupOptimizerConfig,
    solve_baseline_strategies,
    solve_joint_cleanup_milp,
)
from .contracts import (
    cleanup_plan_from_json,
    cleanup_plan_to_json,
    site_observations_from_json,
    site_observations_to_flotsam_v1,
    site_observations_to_json,
    verifications_from_json,
    verifications_to_json,
    watershed_graph_from_json,
    watershed_graph_to_json,
)
from .geo_importer import (
    build_custom_sites_from_prior,
    build_southern_township_geojson_fixture,
    build_township_demo_sites,
    build_watershed_from_geojson,
    extract_stream_network_from_dem,
    fetch_watershed_storm_openmeteo,
    fill_dem_depressions,
    parse_esri_ascii_dem,
)
from .lake_circulation import (
    LakeCouplingResult,
    LakeDomain,
    LakeHotspot,
    build_downstream_reservoir,
    build_lake_current_field,
    couple_river_to_lake,
    simulate_lake_fate,
)
from .land_mobilization import compute_d8_routing, simulate_land_mobilization
from .land_prior import build_land_risk_prior, rank_survey_cells_eig
from .models import (
    CLEANUP_PLAN_SCHEMA,
    CLEANUP_VERIFICATION_SCHEMA,
    SITE_OBSERVATIONS_SCHEMA,
    WATERSHED_GRAPH_SCHEMA,
    CleanupPlan,
    CleanupVerification,
    DumpSite,
    Reach,
    SiteObservation,
    StormScenario,
    WatershedGraph,
)
from .river_calibration import (
    WATERSHED_CATALOG,
    CalibrationResult,
    StepRestCheckResult,
    TracerObservation,
    build_meander_tracer_reach_graph,
    fit_river_params_from_tracer_observations,
    load_watershed_bundle,
    verify_step_rest_equivalence,
)
from .river_network import (
    RiverTransportParams,
    estimate_reach_transmission,
    outlet_flux_to_release_source,
    simulate_river_network,
)
from .site_assimilation import WatershedBeliefField
from .synthetic_watershed import (
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_storm_scenario,
)
from .usv_planner import (
    UsvFleetConfig,
    UsvPlan,
    UsvRoute,
    build_estuary_handover_summary,
    build_water_nav_graph,
    extract_lake_animation_frames,
    plan_usv_interception,
)
from .watershed_simulator import (
    WatershedDroneSimulator,
    WatershedDroneSpec,
    WatershedSurveyExecutor,
)

# 与 flotsam_pipeline 同一个发行版 -> 同号; 将来独立发布再拆 (E-33)
from flotsam_pipeline._version import __version__ as __version__  # noqa: E402

__all__ = [
    "__version__",
    "WATERSHED_GRAPH_SCHEMA",
    "SITE_OBSERVATIONS_SCHEMA",
    "CLEANUP_PLAN_SCHEMA",
    "CLEANUP_VERIFICATION_SCHEMA",
    "WatershedGraph",
    "Reach",
    "DumpSite",
    "SiteObservation",
    "StormScenario",
    "CleanupPlan",
    "CleanupVerification",
    "build_benchmark_watershed",
    "build_benchmark_dump_sites",
    "build_storm_scenario",
    "build_land_risk_prior",
    "rank_survey_cells_eig",
    "compute_d8_routing",
    "simulate_land_mobilization",
    "RiverTransportParams",
    "simulate_river_network",
    "estimate_reach_transmission",
    "outlet_flux_to_release_source",
    "LakeDomain",
    "LakeHotspot",
    "LakeCouplingResult",
    "build_downstream_reservoir",
    "build_lake_current_field",
    "simulate_lake_fate",
    "couple_river_to_lake",
    "TracerObservation",
    "CalibrationResult",
    "StepRestCheckResult",
    "WATERSHED_CATALOG",
    "build_meander_tracer_reach_graph",
    "verify_step_rest_equivalence",
    "fit_river_params_from_tracer_observations",
    "load_watershed_bundle",
    "WatershedDroneSpec",
    "WatershedSurveyExecutor",
    "WatershedDroneSimulator",
    "WatershedBeliefField",
    "CleanupOptimizerConfig",
    "solve_joint_cleanup_milp",
    "solve_baseline_strategies",
    "watershed_graph_to_json",
    "watershed_graph_from_json",
    "site_observations_to_json",
    "site_observations_from_json",
    "site_observations_to_flotsam_v1",
    "cleanup_plan_to_json",
    "cleanup_plan_from_json",
    "verifications_to_json",
    "verifications_from_json",
    "parse_esri_ascii_dem",
    "fill_dem_depressions",
    "extract_stream_network_from_dem",
    "build_watershed_from_geojson",
    "fetch_watershed_storm_openmeteo",
    "build_southern_township_geojson_fixture",
    "build_township_demo_sites",
    "export_watershed_mission_plan",
    "ingest_external_detections",
    "run_external_replay_step",
    "WatershedEvidenceLedger",
    "MultiweekReport",
    "run_multiweek_autonomy_cycle",
    "render_watershed_pdf",
    "build_custom_sites_from_prior",
    "UsvFleetConfig",
    "UsvRoute",
    "UsvPlan",
    "build_water_nav_graph",
    "plan_usv_interception",
    "extract_lake_animation_frames",
    "build_estuary_handover_summary",
]
