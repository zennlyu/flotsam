"""
端到端 agentic 管线编排 — 长江口 demo 场景
==========================================

跑通完整闭环:
    预测 (72h 概率场) → 规划 (5 机蜂群) → 巡航 (仿真观测)
    → 同化 (后验分布场) → 报告 (markdown + NetCDF)

运行:
    cd <repo root>
    python -m flotsam_pipeline.run_pipeline

需要: simulation_output/aligned_currents_2d.nc (先跑 web_demo/run_pipeline.py)
输出: pipeline_output/ (报告 + NetCDF + 中间产物)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))

from numpy_advector import CurrentField2D  # noqa: E402

from .assimilation import assimilate  # noqa: E402
from .drone_simulator import DroneSimulator, GroundTruthField  # noqa: E402
from .mission_planner import plan_mission  # noqa: E402
from .models import DroneSpec, ReleaseSource  # noqa: E402
from .probability_field import build_probability_field  # noqa: E402
from .report import generate_report  # noqa: E402


def main():
    t0 = time.time()
    print("=" * 60)
    print("Flotsam Agentic Pipeline — 长江口 demo 场景")
    print("=" * 60)

    # ---- 0. 加载流场 ----
    nc_path = REPO_ROOT / "simulation_output" / "aligned_currents_2d.nc"
    if not nc_path.exists():
        print(f"[error] 缺少 {nc_path}, 请先运行 web_demo/run_pipeline.py")
        sys.exit(1)
    ds = xr.open_dataset(nc_path)
    field = CurrentField2D(ds)
    start_unix = float(field.time[0])
    print(f"[0] 流场加载完成: {ds.U.shape}, 起始 {np.datetime64(int(start_unix), 's')}")

    # ---- 1. 预测: 多源 72h 漂移概率场 ----
    # 长江口 + 杭州湾两个释放源 (模拟河流输入)
    sources = [
        ReleaseSource(
            lon=122.0, lat=31.4, strength=1.0, n_particles=2000, label="长江口"
        ),
        ReleaseSource(
            lon=121.6, lat=30.6, strength=0.6, n_particles=1200, label="杭州湾"
        ),
    ]
    pf = build_probability_field(
        field,
        sources,
        duration_h=72.0,
        grid_res_deg=0.1,
        bbox=(121.0, 125.0, 29.5, 33.0),
        windage=0.02,  # 2% 风漂
    )
    print(
        f"[1] 概率场: {pf.nlat}x{pf.nlon} 网格, "
        f"峰值概率 {pf.prob.max():.4f}, 非零格 {(pf.prob > 0).sum()}"
    )

    # ---- 2. 规划: 5 机蜂群 + 风窗口 ----
    spec = DroneSpec(
        n_drones=5,
        range_km=120.0,
        cruise_speed_ms=20.0,
        max_wind_ms=12.0,
        endurance_h=2.5,
        swath_width_m=300.0,
        p_detect=0.6,
        base_lon=121.9,  # 崇明岛基地
        base_lat=31.6,
    )
    plan = plan_mission(
        pf,
        spec,
        t_start=start_unix,
        planning_horizon_h=12.0,
        top_k=25,
        cluster_radius_km=40.0,
    )
    print(
        f"[2] 任务计划: {plan.n_sorties} 架次, 总航程 {plan.total_distance_km:.1f} km, "
        f"{len(plan.wind_windows)} 个风窗口"
    )

    # ---- 3. 巡航: 仿真观测 ----
    # ground truth 从概率场采样 (仿真闭环; 真实场景替换为 SurveyExecutor 硬件实现)
    gt = GroundTruthField.from_probability_field(pf, n_particles=6000, seed=7)
    sim = DroneSimulator(gt, spec, sample_interval_s=30.0, seed=11)
    observations = sim.execute_plan(plan)
    total_detected = sum(o.count for o in observations)
    print(f"[3] 巡航仿真: {len(observations)} 次观测, 累计检出 {total_detected} 处聚集")

    # ---- 4. 同化: 后验分布场 ----
    dist = assimilate(pf, observations, alpha=2.0, swath_width_m=spec.swath_width_m)
    print(
        f"[4] 同化完成: 后验峰值 {dist.density.max():.4f}, "
        f"高置信格 {(dist.confidence > 0.5).sum()}"
    )

    # ---- 5. 报告 ----
    out_dir = REPO_ROOT / "pipeline_output"
    report = generate_report(
        dist, plan, observations, out_dir, region_name="长江口—杭州湾海域"
    )
    print(f"[5] 报告生成: {report.meta['report_path']}")
    print(f"    NetCDF: {report.netcdf_path}")
    print(f"    估计总量: {report.total_estimated:.0f} (相对单位)")
    print(f"    覆盖率: {report.coverage_percent:.1f}%")
    print(f"    热点 Top{len(report.hotspots)}:")
    for h in report.hotspots[:3]:
        print(
            f"      #{h['rank']} ({h['lon']:.2f}E, {h['lat']:.2f}N) "
            f"密度 {h['density']:.4f} 置信 {h['confidence']:.2f}"
        )

    print("=" * 60)
    print(f"✅ 全流程闭环完成, 耗时 {time.time() - t0:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
