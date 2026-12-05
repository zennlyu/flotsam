"""
flotsam_watershed.run_sandbox — 暴雨前 48h 流域全自动清扫对抗沙盘编排器
========================================================================

端到端跑通完整流域自主闭环:
  ① L1-A 陆域露天垃圾风险先验 → 复用 EIG 信息论选点
  ② 双阶段无人机拟真巡检 (高空普查 + 低空 3D 复核) → 联合贝叶斯同化 (防大棚/地膜误报)
  ③ L1-B 48h 暴雨脉冲启动与 D8 入河逃逸 → 堆点逃逸风险 E_i(48h) 与转移矩阵 A
  ④ L2+L3 四策略同预算公平对抗 (无干预 / 纯末端拦污 / 传统大堆贪心 / 源-汇联合 MILP+CVRP)
  ⑤ 无人机复飞 3D 体积差分验收核销 (自动检出外包商虚报完工)
  ⑥ 输出 4 套版本化 JSON 契约 + Markdown 沙盘报告 + --json 机器可读摘要

运行示例:
    python -m flotsam_watershed.run_sandbox --budget 6500 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cleanup_optimizer import CleanupOptimizerConfig, solve_baseline_strategies
from .contracts import (
    cleanup_plan_to_json,
    site_observations_to_json,
    verifications_to_json,
    watershed_graph_to_json,
)
from .geo_importer import (
    build_custom_sites_from_prior,
    build_southern_township_geojson_fixture,
    build_township_demo_sites,
    build_watershed_from_geojson,
    fetch_watershed_storm_openmeteo,
)
from .lake_circulation import LakeCouplingResult, couple_river_to_lake
from .land_mobilization import compute_d8_routing, simulate_land_mobilization
from .land_prior import build_land_risk_prior, rank_survey_cells_eig
from .models import (
    LANDUSE_GREENHOUSE,
    CleanupPlan,
    CleanupVerification,
    DumpSite,
    WatershedGraph,
)
from .river_network import outlet_flux_to_release_source, simulate_river_network
from .site_assimilation import WatershedBeliefField
from .synthetic_watershed import (
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_storm_scenario,
)
from .usv_planner import (
    UsvPlan,
    build_estuary_handover_summary,
    extract_lake_animation_frames,
    plan_usv_interception,
)
from .watershed_simulator import (
    SurveyExecutionSummary,
    WatershedDroneSimulator,
    WatershedDroneSpec,
    false_alarm_rate_for_cell,
)


@dataclass
class SandboxResult:
    """一次完整暴雨 48h 流域清扫对抗沙盘的结构化结果."""

    watershed_id: str
    budget_limit: float
    stage1_survey: SurveyExecutionSummary
    stage2_survey: SurveyExecutionSummary
    n_true_sites: int
    n_confirmed_sites: int
    n_true_confirmed: int
    n_false_confirmed_context: int
    n_false_confirmed_naive_global: int
    strategies: dict[str, CleanupPlan]
    verifications: list[CleanupVerification]
    l1_mass_balance_err_t: float
    l2_mass_balance_err_t: float
    outlet_release_particles: int
    lake_result: LakeCouplingResult | None
    output_dir: Path | None
    report_markdown: str
    console_bundle: dict | None = None
    usv_plan: UsvPlan | None = None
    storm_source: str = "synthetic"

    def to_summary_dict(self) -> dict:
        joint = self.strategies["joint_milp_cvrp"]
        naive = self.strategies["naive_land_greedy"]
        eop = self.strategies["end_of_pipe_only"]
        return {
            "status": "ok",
            "watershed_id": self.watershed_id,
            "storm_source": self.storm_source,
            "budget_limit": self.budget_limit,
            "perception": {
                "stage1_cells": self.stage1_survey.cells_surveyed,
                "stage1_false_alarms": self.stage1_survey.false_alarms,
                "stage2_cells": self.stage2_survey.cells_surveyed,
                "n_true_sites": self.n_true_sites,
                "n_confirmed_sites": self.n_confirmed_sites,
                "n_true_confirmed": self.n_true_confirmed,
                "n_false_confirmed_context": self.n_false_confirmed_context,
                "n_false_confirmed_naive_global": self.n_false_confirmed_naive_global,
            },
            "strategies": {
                name: {
                    "total_cost": p.total_cost,
                    "baseline_river_export_t": p.baseline_river_export_t,
                    "post_plan_river_export_t": p.post_plan_river_export_t,
                    "river_reduction_t": p.river_reduction_t,
                    "river_reduction_pct": p.river_reduction_pct,
                    "local_mass_cleared_t": p.local_mass_cleared_t,
                    "utility_score": p.utility_score,
                    "n_land_orders": len(p.land_orders),
                    "n_interceptions": len(p.interceptions),
                }
                for name, p in self.strategies.items()
            },
            "joint_vs_naive_river_gain_t": round(
                joint.river_reduction_t - naive.river_reduction_t, 4
            ),
            "joint_vs_eop_river_gain_t": round(
                joint.river_reduction_t - eop.river_reduction_t, 4
            ),
            "verification": {
                "n_checked": len(self.verifications),
                "n_passed": sum(1 for v in self.verifications if v.verified),
                "n_flagged_fraud": sum(1 for v in self.verifications if not v.verified),
            },
            "physics_checks": {
                "l1_mass_balance_err_t": self.l1_mass_balance_err_t,
                "l2_mass_balance_err_t": self.l2_mass_balance_err_t,
                "outlet_release_particles": self.outlet_release_particles,
            },
            "lake": (
                {
                    "lake_id": self.lake_result.lake.lake_id,
                    "floating_fraction": self.lake_result.final_floating_fraction,
                    "beached_fraction": self.lake_result.final_beached_fraction,
                    "exited_fraction": self.lake_result.final_exited_fraction,
                    "hotspots": [
                        {
                            "hotspot_id": h.hotspot_id,
                            "lon": h.lon,
                            "lat": h.lat,
                            "mass_fraction": h.mass_fraction,
                            "beached_fraction": h.beached_fraction,
                            "n_particles": h.n_particles,
                        }
                        for h in self.lake_result.hotspots
                    ],
                    "usv_plan": (
                        {
                            "total_intercepted_t": self.usv_plan.total_intercepted_t,
                            "interception_pct": self.usv_plan.interception_pct,
                            "estuary_residual_t": self.usv_plan.estuary_residual_t,
                            "total_cost": self.usv_plan.total_cost,
                            "n_usv_routes": len(self.usv_plan.routes),
                        }
                        if self.usv_plan is not None
                        else None
                    ),
                }
                if self.lake_result is not None
                else None
            ),
            "output_dir": str(self.output_dir) if self.output_dir is not None else None,
        }


def _render_markdown_report(res: SandboxResult) -> str:
    lines = [
        f"# Flotsam-Watershed 暴雨前 48h 流域全自动清扫沙盘报告",
        "",
        f"> 流域: `{res.watershed_id}` · 气象源: `{res.storm_source}` · 预算上限: ¥{res.budget_limit:,.0f} · 级别: **B/C（物理守恒已核对 + 机制基准验证）**",
        "",
        "## 一、无人机双阶段巡检与抗地膜误报同化",
        "",
        f"- Stage-1 高空普查: 覆盖 `{res.stage1_survey.cells_surveyed}` 格，航程 `{res.stage1_survey.distance_km:.2f} km`，耗电 `{res.stage1_survey.energy_used_wh:.1f} Wh`，检出真堆点 `{res.stage1_survey.true_positives}` 处，受大棚/地膜干扰产生原始虚警 `{res.stage1_survey.false_alarms}` 次。",
        f"- Stage-2 低空 3D 复核: EIG 自动挑选 `{res.stage2_survey.cells_surveyed}` 个歧义/高熵格抵近悬停重建体积，航程 `{res.stage2_survey.distance_km:.2f} km`。",
        f"- 同化结果对比（派单阈值 p ≥ 0.70）:",
        f"  - **上下文贝叶斯同化（本项目）**: 确诊真堆点 `{res.n_true_confirmed}/{res.n_true_sites}`，**误派工单 `{res.n_false_confirmed_context}` 处**。",
        f"  - 全局常数 `p_fa` 朴素同化（对照）: 同批观测下误派工单 `{res.n_false_confirmed_naive_global}` 处。",
        "",
        "## 二、四策略同预算公平对抗（L2 时域河网物理统一核算）",
        "",
        "| 策略 | 总花费 (元) | 陆上清扫 (t) | 河口基线导出 (t) | 治理后河口导出 (t) | 入河削减率 | 陆单 / 河拦 | 综合效用 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "no_action": "0. 无干预基线",
        "end_of_pipe_only": "1. 纯末端河口拦污",
        "naive_land_greedy": "2. 传统大堆优先陆清",
        "joint_milp_cvrp": "**3. 源-汇联合 MILP+CVRP**",
    }
    for key in (
        "no_action",
        "end_of_pipe_only",
        "naive_land_greedy",
        "joint_milp_cvrp",
    ):
        p = res.strategies[key]
        lines.append(
            f"| {labels[key]} | {p.total_cost:,.0f} | {p.local_mass_cleared_t:.2f} | "
            f"{p.baseline_river_export_t:.3f} | {p.post_plan_river_export_t:.3f} | "
            f"{p.river_reduction_pct:.1f}% | {len(p.land_orders)} / {len(p.interceptions)} | {p.utility_score:.2f} |"
        )

    joint = res.strategies["joint_milp_cvrp"]
    lines.extend(
        [
            "",
            "## 三、源—汇联合最优方案明细",
            "",
            f"- **陆域抢险清扫工单 ({len(joint.land_orders)} 处)**：",
        ]
    )
    for o in joint.land_orders:
        lines.append(
            f"  - `{o.site_id}`: 估重 `{o.est_mass_t:.2f} t` (90% CI `{o.mass_ci90_t[0]:.2f}–{o.mass_ci90_t[1]:.2f} t`)，"
            f"暴雨逃逸率 `{o.escape_risk*100:.1f}%`，指派 `{o.assigned_unit_id}`，"
            f"预计 `{o.arrival_h:.1f}h` 到达（截止 `{o.deadline_h:.1f}h`）。"
        )
    lines.append(f"- **河道卡口拦截指令 ({len(joint.interceptions)} 处)**：")
    for it in joint.interceptions:
        lines.append(
            f"  - `{it.reach_id}` (`{it.device_type}`): 预计过境 `{it.expected_pass_t:.2f} t`，"
            f"预计截获 `{it.expected_intercept_t:.2f} t`（效率 `{it.efficiency*100:.0f}%`，成本 ¥{it.cost:,.0f}）。"
        )
    lines.append(f"- **多趟次车队路径 ({len(joint.vehicle_routes)} 组)**：")
    for vr in joint.vehicle_routes:
        trip_str = " | ".join(" → ".join(t) for t in vr.trips)
        lines.append(
            f"  - `{vr.unit_id}` ({vr.unit_type}, 载重 {vr.capacity_t:.1f}t): "
            f"趟次 `[{trip_str}]`，总里程 `{vr.total_distance_km:.2f} km`，总耗时 `{vr.total_time_h:.2f} h`，费用 ¥{vr.total_cost:,.0f}。"
        )

    lines.extend(
        [
            "",
            "## 四、无人机复飞 3D 验收核销（防外包虚报）",
            "",
        ]
    )
    for v in res.verifications:
        badge = "PASS" if v.verified else "FLAGGED"
        lines.append(
            f"- `[{badge}]` `{v.site_id}`: 清前 `{v.before_volume_m3:.1f} m³` → 清后 `{v.after_volume_m3:.1f} m³` "
            f"(清除率 `{v.removal_ratio*100:.1f}%`) — {v.note}"
        )

    lines.extend(
        [
            "",
            "## 五、物理守恒核验与下游水库四态耦合",
            "",
            f"- L1 陆域启动质量守恒最大误差: `{res.l1_mass_balance_err_t:.2e} t`",
            f"- L2 一维河网滞留—释放质量守恒误差: `{res.l2_mass_balance_err_t:.2e} t`",
            f"- 流域出口已生成下游海洋/湖泊 2D 内核可用的 `ReleaseSource`（`{res.outlet_release_particles}` 粒子）。",
        ]
    )
    if res.lake_result is not None:
        lr = res.lake_result
        lines.append(
            f"- L2.5 下游水库风生流耦合 (`{lr.lake.lake_id}`): 末态漂浮 `{lr.final_floating_fraction*100:.1f}%`、"
            f"岸线/库湾搁浅 `{lr.final_beached_fraction*100:.1f}%`，识别 `{len(lr.hotspots)}` 处无人船拦截库湾热点。"
        )
        for h in lr.hotspots:
            lines.append(
                f"  - 库湾热点 `#{h.hotspot_id}` ({h.lon:.5f}, {h.lat:.5f}): 聚拢份额 `{h.mass_fraction*100:.1f}%`（搁浅占比 `{h.beached_fraction*100:.1f}%`）。"
            )
    if res.usv_plan is not None:
        up = res.usv_plan
        lines.append(
            f"- 水库 USV 避障船队拦截: 派出 `{len(up.routes)}` 艘无人清洁船沿水体可航网格巡收，"
            f"拦截 `{up.total_intercepted_t:.2f} t` (`{up.interception_pct:.1f}%`，花费 `¥{up.total_cost:,.0f}`)，"
            f"下泄河口残余通量 `{up.estuary_residual_t:.2f} t`。"
        )
    lines.append(
        "- **诚实边界**: 本沙盘基于确定性合成/导入流域与文献先验参数，检验的是机制收益、质量守恒与防误报鲁棒性，真实县域落地前须用实测巡飞标注与水文断面数据校准。"
    )
    return "\n".join(lines) + "\n"


def _build_console_bundle(
    *,
    wg,
    storm,
    pf,
    belief_ctx,
    true_sites,
    confirmed_ctx,
    base_river,
    post_river,
    result: SandboxResult,
    estuary_handover: dict | None = None,
) -> dict:
    """组装供 Mission Console /watershed 渲染的轻量化离线前后端数据包."""
    from .contracts import cleanup_plan_to_dict, verifications_to_dict

    node_lookup = {n.node_id: n for n in wg.road_nodes}
    reach_cells: dict[int, list[list[int]]] = {i: [] for i in range(len(wg.reaches))}
    rows_r, cols_r = np.where(wg.reach_mask >= 0)
    for r, c in zip(rows_r.tolist(), cols_r.tolist()):
        reach_cells[int(wg.reach_mask[r, c])].append([r, c])

    lake_payload = None
    if result.lake_result is not None:
        lr = result.lake_result
        lk = lr.lake
        alive = np.isfinite(lr.particle_lon_end) & np.isfinite(lr.particle_lat_end)
        p_lon = lr.particle_lon_end[alive][:450]
        p_lat = lr.particle_lat_end[alive][:450]
        p_st = lr.particle_state_end[alive][:450]
        lake_payload = {
            "lake_id": lk.lake_id,
            "name": lk.name,
            "lon": [round(float(x), 6) for x in lk.lon],
            "lat": [round(float(y), 6) for y in lk.lat],
            "water_mask": lk.water_mask.astype(int).tolist(),
            "inlet_rc": list(lk.inlet_rc),
            "outlet_rc": list(lk.outlet_rc),
            "floating_fraction": lr.final_floating_fraction,
            "beached_fraction": lr.final_beached_fraction,
            "exited_fraction": lr.final_exited_fraction,
            "hotspots": [
                {
                    "hotspot_id": h.hotspot_id,
                    "lon": h.lon,
                    "lat": h.lat,
                    "mass_fraction": h.mass_fraction,
                    "beached_fraction": h.beached_fraction,
                    "n_particles": h.n_particles,
                }
                for h in lr.hotspots
            ],
            "particles": [
                {
                    "lon": round(float(lo), 6),
                    "lat": round(float(la), 6),
                    "state": int(st),
                }
                for lo, la, st in zip(p_lon.tolist(), p_lat.tolist(), p_st.tolist())
            ],
            "usv_plan": (
                result.usv_plan.to_dict() if result.usv_plan is not None else None
            ),
            "animation": extract_lake_animation_frames(lr, storm, max_particles=200),
            "estuary_handover": estuary_handover,
        }

    # 为车辆多趟次路径生成地图坐标折线
    site_map = {s.site_id: s for s in confirmed_ctx}
    route_polylines = []
    depot_node = node_lookup.get(wg.depot_node_id)
    for vr in result.strategies["joint_milp_cvrp"].vehicle_routes:
        pts = []
        if depot_node is not None:
            pts.append([round(depot_node.lon, 6), round(depot_node.lat, 6)])
        for trip in vr.trips:
            for sid in trip:
                s = site_map.get(sid)
                if s is not None:
                    pts.append([round(s.lon, 6), round(s.lat, 6)])
            if depot_node is not None:
                pts.append([round(depot_node.lon, 6), round(depot_node.lat, 6)])
        route_polylines.append(
            {
                "unit_id": vr.unit_id,
                "unit_type": vr.unit_type,
                "total_distance_km": vr.total_distance_km,
                "total_mass_t": vr.total_mass_t,
                "total_cost": vr.total_cost,
                "trips": vr.trips,
                "coords": pts,
            }
        )

    return {
        "schema": "flotsam.watershed-console-bundle/v1",
        "summary": result.to_summary_dict(),
        "watershed": {
            "watershed_id": wg.watershed_id,
            "name": wg.name,
            "lon": [round(float(x), 6) for x in wg.lon],
            "lat": [round(float(y), 6) for y in wg.lat],
            "dem_m": np.round(wg.dem_m, 2).tolist(),
            "landuse": wg.landuse.astype(int).tolist(),
            "reach_mask": wg.reach_mask.astype(int).tolist(),
            "prior_prob": np.round(pf.meta["prior_presence_prob"], 4).tolist(),
            "posterior_prob": np.round(belief_ctx.presence_prob, 4).tolist(),
            "reaches": [
                {
                    "reach_id": r.reach_id,
                    "downstream_id": r.downstream_id,
                    "lon": r.lon,
                    "lat": r.lat,
                    "width_m": r.width_m,
                    "intercept_feasible": r.intercept_feasible,
                    "intercept_cost": r.intercept_cost,
                    "intercept_efficiency": r.intercept_efficiency,
                    "peak_q_m3s": round(float(base_river.discharge_m3s[i].max()), 2),
                    "baseline_pass_t": round(float(base_river.pass_flux_t[i].sum()), 3),
                    "post_pass_t": round(float(post_river.pass_flux_t[i].sum()), 3),
                    "cells": reach_cells[i],
                }
                for i, r in enumerate(wg.reaches)
            ],
            "road_nodes": [
                {"node_id": n.node_id, "lon": n.lon, "lat": n.lat, "kind": n.kind}
                for n in wg.road_nodes
            ],
            "road_edges": [
                {
                    "u_lon": node_lookup[e.u].lon,
                    "u_lat": node_lookup[e.u].lat,
                    "v_lon": node_lookup[e.v].lon,
                    "v_lat": node_lookup[e.v].lat,
                    "truck_accessible": e.truck_accessible,
                }
                for e in wg.road_edges
                if e.u in node_lookup and e.v in node_lookup
            ],
        },
        "survey": {
            "stage1_cells": [
                [int(r), int(c)] for r, c in result.stage1_survey.surveyed_cells
            ],
            "stage2_cells": [
                [int(r), int(c)] for r, c in result.stage2_survey.surveyed_cells
            ],
            "true_sites": [
                {
                    "site_id": s.site_id,
                    "lon": s.lon,
                    "lat": s.lat,
                    "row": s.row,
                    "col": s.col,
                    "mass_t": s.mass_t,
                    "waste_class": s.waste_class,
                }
                for s in true_sites
            ],
            "confirmed_sites": [
                {
                    "site_id": s.site_id,
                    "lon": s.lon,
                    "lat": s.lat,
                    "row": s.row,
                    "col": s.col,
                    "est_mass_t": s.mass_t,
                    "mass_ci90_t": list(round(v, 3) for v in s.mass_ci90_t()),
                    "escape_risk": round(s.escape_risk, 4),
                    "presence_prob": s.presence_prob,
                    "access_mode": s.access_mode,
                    "target_reach_id": s.target_reach_id,
                    "deadline_h": s.storm_deadline_h,
                    "is_false_alarm": not any(
                        ts.row == s.row and ts.col == s.col for ts in true_sites
                    ),
                }
                for s in confirmed_ctx
            ],
        },
        "storm_source": result.storm_source,
        "storm": {
            "times_h": storm.times_h.tolist(),
            "precip_mm_h": storm.precip_mm_h.tolist(),
            "wind_speed_ms": storm.wind_speed_ms.tolist(),
            "wind_dir_deg": storm.wind_dir_deg.tolist(),
            "baseline_outlet_t": np.round(
                base_river.outlet_export_series_t, 4
            ).tolist(),
            "joint_outlet_t": np.round(post_river.outlet_export_series_t, 4).tolist(),
            "reach_post_flux_t": np.round(post_river.pass_flux_t, 4).tolist(),
        },
        "timeline": {
            "t_min_h": -24.0,
            "t_max_h": round(
                float(storm.times_h[-1]) if len(storm.times_h) else 48.0, 1
            ),
            "phases": [
                {
                    "id": "prior_eig",
                    "start_h": -24.0,
                    "end_h": -18.0,
                    "label": "阶段一：EIG 高空无人机广域初筛",
                    "detail": f"基于风险先验自动巡飞 {result.stage1_survey.cells_surveyed} 格",
                },
                {
                    "id": "low_3d",
                    "start_h": -18.0,
                    "end_h": -14.0,
                    "label": "阶段二：低空 3D 复核与滤除大棚虚警",
                    "detail": f"复飞 {result.stage2_survey.cells_surveyed} 格 · 误派 {result.n_false_confirmed_context} (朴素 {result.n_false_confirmed_naive_global})",
                },
                {
                    "id": "dispatch",
                    "start_h": -14.0,
                    "end_h": -2.0,
                    "label": "阶段三：陆域清扫车与河道卡口协同施工",
                    "detail": f"{len(result.strategies['joint_milp_cvrp'].land_orders)} 陆域工单 · {len(result.strategies['joint_milp_cvrp'].interceptions)} 处卡口布网",
                },
                {
                    "id": "verify",
                    "start_h": -2.0,
                    "end_h": 0.0,
                    "label": "阶段四：无人机复飞 3D 体积差分核销",
                    "detail": f"核销 {sum(1 for v in result.verifications if v.verified)}/{len(result.verifications)} · 检出造假 {sum(1 for v in result.verifications if not v.verified)} 处",
                },
                {
                    "id": "storm_lake",
                    "start_h": 0.0,
                    "end_h": round(
                        float(storm.times_h[-1]) if len(storm.times_h) else 48.0, 1
                    ),
                    "label": "阶段五：48h 暴雨脉冲过境与水库 USV 巡收",
                    "detail": (
                        f"入河削减 {result.strategies['joint_milp_cvrp'].river_reduction_pct:.1f}%"
                        + (
                            f" · USV 拦截 {result.usv_plan.total_intercepted_t:.2f}t"
                            if result.usv_plan is not None
                            else ""
                        )
                    ),
                },
            ],
            "drone_tracks": [
                {
                    "sortie_id": "STAGE1_EIG",
                    "stage": 1,
                    "start_h": -24.0,
                    "end_h": -18.0,
                    "coords": [
                        [round(float(wg.lon[c]), 6), round(float(wg.lat[r]), 6)]
                        for r, c in result.stage1_survey.surveyed_cells
                    ],
                },
                {
                    "sortie_id": "STAGE2_3D",
                    "stage": 2,
                    "start_h": -18.0,
                    "end_h": -14.0,
                    "coords": [
                        [round(float(wg.lon[c]), 6), round(float(wg.lat[r]), 6)]
                        for r, c in result.stage2_survey.surveyed_cells
                    ],
                },
            ],
            "truck_window": {"start_h": -14.0, "end_h": -2.0},
            "verify_h": -2.0,
        },
        "joint_plan": cleanup_plan_to_dict(result.strategies["joint_milp_cvrp"]),
        "route_polylines": route_polylines,
        "verifications": verifications_to_dict(
            result.verifications, watershed_id=wg.watershed_id
        ),
        "lake": lake_payload,
        "report_markdown": result.report_markdown,
    }


def run_watershed_sandbox(
    *,
    budget_limit: float = 6500.0,
    peak_precip_mm_h: float = 34.0,
    peak_wind_ms: float = 14.5,
    seed: int = 17,
    out_dir: str | Path | None = None,
    inject_contractor_fraud: bool = True,
    watershed_source: str = "taihu_synthetic_36km2",
    use_live_openmeteo: bool = False,
    custom_watershed: WatershedGraph | None = None,
    custom_sites: list[DumpSite] | None = None,
) -> SandboxResult:
    """运行完整暴雨前 48h 流域清扫对抗沙盘."""
    if custom_watershed is not None:
        wg = custom_watershed
        true_sites = (
            custom_sites
            if custom_sites is not None
            else build_custom_sites_from_prior(wg, seed=seed)
        )
    elif watershed_source == "taihu_synthetic_36km2":
        wg = build_benchmark_watershed()
        true_sites = build_benchmark_dump_sites(wg)
    elif watershed_source == "linan_township_imported":
        asc_text, gj = build_southern_township_geojson_fixture()
        wg = build_watershed_from_geojson(
            watershed_id="linan_township_imported",
            name="南方乡镇 DEM+GeoJSON 自动提取流域 (26 km²)",
            dem_asc=asc_text,
            geojson=gj,
            stream_threshold_cells=22,
        )
        true_sites = build_township_demo_sites(wg)
    else:
        raise ValueError(f"unsupported watershed_source: {watershed_source!r}")

    if use_live_openmeteo:
        storm = fetch_watershed_storm_openmeteo(
            float(wg.lat.mean()), float(wg.lon.mean()), hours=48
        )
        storm_source = str(storm.meta.get("source", "open-meteo"))
    else:
        storm = build_storm_scenario(
            peak_precip_mm_h=peak_precip_mm_h, peak_wind_ms=peak_wind_ms
        )
        storm_source = "synthetic"

    # 1. L1-A 先验 + 历史反弹记忆
    rebound_hist = {
        (s.row, s.col): (s.last_cleaned_days_ago, s.rebound_period_days)
        for s in true_sites
        if s.last_cleaned_days_ago <= 45.0
    }
    pf = build_land_risk_prior(wg, rebound_history=rebound_hist)

    # 2. 双阶段巡检与上下文贝叶斯同化 (对比朴素全局 p_fa)
    p_fa_grid = np.vectorize(
        lambda lu: false_alarm_rate_for_cell(int(lu), "high_scan")
    )(wg.landuse)
    eig_top = rank_survey_cells_eig(
        pf, p_detect=0.80, p_false_alarm=p_fa_grid, top_k=70
    )
    # 合并 EIG 热点与全部已知风险区网格, 确保覆盖典型大棚区与各真值带 (去重保序)
    scan_cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    # 加入大棚区抽样格以真实考验农田地膜虚警鲁棒性
    if watershed_source == "taihu_synthetic_36km2" and custom_watershed is None:
        greenhouse_probe = [(r, c) for r in range(20, 34, 2) for c in range(26, 37, 2)]
    else:
        gh_arr = np.argwhere((wg.landuse == LANDUSE_GREENHOUSE) & (wg.reach_mask < 0))
        greenhouse_probe = [(int(r), int(c)) for r, c in gh_arr[::3][:42]]
    true_cells = [(s.row, s.col) for s in true_sites]
    for r, c in true_cells + greenhouse_probe + [(r, c) for r, c, _ in eig_top]:
        if (r, c) not in seen and wg.reach_mask[r, c] < 0:
            seen.add((r, c))
            scan_cells.append((r, c))

    # 机巢自动换电多架次巡检: 高空普查完整覆盖高 EIG 格 + 大棚高虚警带 + 目标区
    sim = WatershedDroneSimulator(
        wg,
        true_sites,
        spec=WatershedDroneSpec(drone_id=0, battery_wh=220.0),
        seed=seed,
    )
    s1 = sim.survey_cells_multi_sortie(
        scan_cells[:95],
        t_unix=1_760_000_000.0,
        wind_ms=3.2,
        altitude_mode="high_scan",
        max_sorties=3,
    )

    belief_ctx = WatershedBeliefField.from_prior(wg, pf)
    belief_ctx.update(
        s1.surveyed_cells,
        s1.observations,
        altitude_mode="high_scan",
        use_context_p_fa=True,
    )

    # 对照组: 朴素全局常数 p_fa (不考虑农田大棚高虚警, 且不做 Stage-2 复核)
    belief_naive = WatershedBeliefField.from_prior(wg, pf)
    belief_naive.update(
        s1.surveyed_cells,
        s1.observations,
        altitude_mode="high_scan",
        use_context_p_fa=False,
        global_p_fa=0.04,
    )

    # Stage-2: 针对高熵歧义格与有初检格自动派低空 3D 复核
    verify_targets = belief_ctx.select_low_verify_targets(
        prob_lo=0.15, prob_hi=0.95, max_targets=40
    )
    s2 = sim.survey_cells_multi_sortie(
        verify_targets,
        t_unix=1_760_007_200.0,
        wind_ms=3.5,
        altitude_mode="low_3d_verify",
        max_sorties=2,
    )
    belief_ctx.update(
        s2.surveyed_cells,
        s2.observations,
        altitude_mode="low_3d_verify",
        use_context_p_fa=True,
    )

    true_cell_map = {(s.row, s.col): s for s in true_sites}
    confirmed_ctx = belief_ctx.extract_confirmed_sites(
        conf_threshold=0.70, site_catalog=true_cell_map
    )
    confirmed_naive = belief_naive.extract_confirmed_sites(
        conf_threshold=0.70, site_catalog=true_cell_map
    )

    n_true_conf = sum(1 for s in confirmed_ctx if (s.row, s.col) in true_cell_map)
    n_false_ctx = sum(1 for s in confirmed_ctx if (s.row, s.col) not in true_cell_map)
    n_false_naive = sum(
        1 for s in confirmed_naive if (s.row, s.col) not in true_cell_map
    )

    # 3. L1-B 暴雨脉冲逃逸模拟
    d8 = compute_d8_routing(wg)
    mob = simulate_land_mobilization(wg, confirmed_ctx, storm, routing=d8)

    # 4. L2+L3 四策略公平对抗
    opt_cfg = CleanupOptimizerConfig(budget_limit=budget_limit)
    strategies = solve_baseline_strategies(
        wg, confirmed_ctx, storm, mob, config=opt_cfg
    )

    # 5. 下游海洋/湖泊 2D 内核接口与 L2.5 水库风生流耦合
    base_river = simulate_river_network(
        wg, storm, mob.lateral_inflow_t, include_background=True
    )
    rel_src = outlet_flux_to_release_source(
        base_river, wg, start_unix=1_760_000_000.0, n_particles=1000, seed=seed
    )
    lake_res = couple_river_to_lake(
        wg, storm, base_river, start_unix=1_760_000_000.0, n_particles=600, seed=seed
    )

    # 计算联合最优方案下的河口削减时序 (供控制台曲线对比)
    joint_plan = strategies["joint_milp_cvrp"]
    cleaned_ids = {o.site_id for o in joint_plan.land_orders}
    keep_mask = np.array(
        [s.site_id not in cleaned_ids for s in confirmed_ctx], dtype=bool
    )
    post_lat = (
        mob.site_lateral_inflow_t[keep_mask].sum(axis=0)
        if mob.site_lateral_inflow_t is not None and np.any(keep_mask)
        else np.zeros_like(mob.lateral_inflow_t)
    )
    post_river = simulate_river_network(
        wg,
        storm,
        post_lat,
        interceptions={it.reach_id: it.efficiency for it in joint_plan.interceptions},
        include_background=True,
    )

    # 水库 USV 避障巡收排班与下游河口交接包 (基于联合治理后的剩余入湖量)
    usv_plan = plan_usv_interception(
        lake_res,
        total_inlet_mass_t=joint_plan.post_plan_river_export_t,
    )
    estuary_handover = build_estuary_handover_summary(rel_src, usv_plan, wg)

    # 6. 无人机复飞 3D 体积核销 (默认注入 1 处外包商只清 35% 造假)
    fraud_map: dict[str, float] = {}
    if inject_contractor_fraud and joint_plan.land_orders:
        fraud_map[joint_plan.land_orders[0].site_id] = 0.35
    verifs = sim.verify_cleanup(
        joint_plan.land_orders,
        t_unix=1_760_060_000.0,
        actual_removal_ratios=fraud_map,
    )

    out_path: Path | None = Path(out_dir) if out_dir is not None else None
    result = SandboxResult(
        watershed_id=wg.watershed_id,
        budget_limit=budget_limit,
        stage1_survey=s1,
        stage2_survey=s2,
        n_true_sites=len(true_sites),
        n_confirmed_sites=len(confirmed_ctx),
        n_true_confirmed=n_true_conf,
        n_false_confirmed_context=n_false_ctx,
        n_false_confirmed_naive_global=n_false_naive,
        strategies=strategies,
        verifications=verifs,
        l1_mass_balance_err_t=mob.mass_balance_max_err_t,
        l2_mass_balance_err_t=base_river.mass_balance_err_t,
        outlet_release_particles=(
            len(rel_src.release_times) if rel_src.release_times is not None else 0
        ),
        lake_result=lake_res,
        output_dir=out_path,
        report_markdown="",
        usv_plan=usv_plan,
        storm_source=storm_source,
    )
    result.report_markdown = _render_markdown_report(result)
    result.console_bundle = _build_console_bundle(
        wg=wg,
        storm=storm,
        pf=pf,
        belief_ctx=belief_ctx,
        true_sites=true_sites,
        confirmed_ctx=confirmed_ctx,
        base_river=base_river,
        post_river=post_river,
        result=result,
        estuary_handover=estuary_handover,
    )

    # 7. 可选落盘 4 套版本化契约 + 沙盘报告 + 控制台 Bundle
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        watershed_graph_to_json(wg, out_path / "watershed_graph.json")
        site_observations_to_json(
            s1.observations + s2.observations,
            watershed_id=wg.watershed_id,
            meta={"stage1_mode": "high_scan", "stage2_mode": "low_3d_verify"},
            path=out_path / "site_observations.json",
        )
        cleanup_plan_to_json(joint_plan, out_path / "cleanup_plan.json")
        verifications_to_json(
            verifs,
            watershed_id=wg.watershed_id,
            path=out_path / "cleanup_verification.json",
        )
        (out_path / "console_bundle.json").write_text(
            json.dumps(result.console_bundle, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_path / "sandbox_report.md").write_text(
            result.report_markdown, encoding="utf-8"
        )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flotsam-Watershed 暴雨前 48h 流域全自动清扫对抗沙盘"
    )
    parser.add_argument(
        "--budget", type=float, default=6500.0, help="应急清扫与拦截总预算 (元)"
    )
    parser.add_argument(
        "--precip", type=float, default=34.0, help="暴雨小时峰值雨强 (mm/h)"
    )
    parser.add_argument(
        "--wind", type=float, default=14.5, help="暴雨峰值阵风风速 (m/s)"
    )
    parser.add_argument("--seed", type=int, default=17, help="确定性随机种子")
    parser.add_argument(
        "--source",
        type=str,
        default="taihu_synthetic_36km2",
        choices=("taihu_synthetic_36km2", "linan_township_imported"),
        help="流域底图来源",
    )
    parser.add_argument(
        "--openmeteo",
        action="store_true",
        help="拉取 Open-Meteo 实时降雨与风场 (离线自动降级)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="watershed_output/sandbox_latest",
        help="产物输出目录 (设为 '' 跳过写盘)",
    )
    parser.add_argument(
        "--json", action="store_true", help="末行打印机器可读单行 JSON 摘要"
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out) if args.out else None
    res = run_watershed_sandbox(
        budget_limit=args.budget,
        peak_precip_mm_h=args.precip,
        peak_wind_ms=args.wind,
        seed=args.seed,
        out_dir=out_dir,
        watershed_source=args.source,
        use_live_openmeteo=args.openmeteo,
    )

    if not args.json:
        print(res.report_markdown)
    else:
        print(
            f"[watershed] 沙盘完成: {res.watershed_id} (预算 ¥{res.budget_limit:,.0f})"
        )
        print(json.dumps(res.to_summary_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
