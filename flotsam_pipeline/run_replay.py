"""run_replay - 离线回放 / 空跑预览 / 运行摘要输出

从 run_pipeline 拆出 (E-49): 三条与"跑一次完整闭环"并列的入口共享同一套
归档与摘要约定, 但不需要主流程的全部状态.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np


from .models import DroneSpec, MissionPlan, ReleaseSource
from .plan_io import plan_to_json
from .probability_field import build_probability_field
from .regions import get_region
from .report import generate_report
from .run_store import archive_run, promote_run_to_root

RUN_SUMMARY_SCHEMA = "flotsam.run-summary/v1"


def _run_offline_replay(args, staging_root: Path, root_dir: Path, t0: float) -> None:
    """离线回放: 对归档先验 (prior.nc) 同化上传观测, 跳过预测阶段.

    RFC 0002 模式 3 的事后上传路径: 机组按 mission_plan.json 飞行后,
    隔数小时/数天才上传观测. 此时流场已更新, 重跑预测会得到不同先验;
    正确做法是对**产出该计划的那个先验**做同化 — 即归档的 prior.nc.

    归档计划航迹 (AZ): prior.nc 同目录的 mission_plan.json 即机组实际飞行
    的计划, 默认自动加载为未检出负证据 (已巡查无检出的格压低后验), 与
    在线闭环语义对齐. 上传观测无归属航次, 其检出核心仍对所有计划保守
    屏蔽 — 上传虚警本身不被直接证伪 (bayes_assimilation 诚实边界).
    机组未按导出计划飞行时用 --no-replay-plan 关闭 (避免未实飞航迹被误
    当作"已巡查无检出").

    与在线模式的差异 (诚实边界):
    - 无流场 → 回收拦截点退回回收区质心 (不前向平流)
    - 无风场 → 风窗口为空 (报告如实标注)
    - 无演化 → 不产 evolution.nc (控制台自动禁用演化开关)
    """
    from .assimilation import assimilate
    from .drone_simulator import ReplayExecutor
    from .observation_io import observations_from_json
    from .probability_field import load_probability_field_nc

    prior_path = Path(args.prior)
    if not prior_path.exists():
        raise FileNotFoundError(f"先验概率场不存在: {prior_path}")
    pf = load_probability_field_nc(prior_path)

    region = get_region(args.region)
    bbox = region.bbox

    out_dir = staging_root / f"{region.key}_replay_{os.getpid()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print(f"Flotsam Agentic Pipeline — {region.name} (离线回放模式)")
    print("=" * 60)
    print(
        f"[0] 先验概率场: {pf.nlat}x{pf.nlon} 网格 ← {prior_path} "
        f"(跳过预测阶段: 不重拉流场/风场)"
    )

    # 观测回放
    uploaded = observations_from_json(Path(args.observations))
    executor = ReplayExecutor(uploaded)
    print(f"[2-4] 人工机组模式: 回放 {len(uploaded)} 条上传观测")

    # 同化: 直接对先验做单轮同化 (无巡航规划 — 观测已实际发生)
    spec = DroneSpec(
        n_drones=args.drones,
        swath_width_m=500.0,
        base_lon=region.base_lon,
        base_lat=region.base_lat,
    )
    observations = executor.execute_plan(MissionPlan(sorties=[], wind_windows=[]))

    # 归档计划 → 未检出负证据 (AZ): prior.nc 同目录的 mission_plan.json 聚合了
    # 产出该先验的运行的全部架次航迹; 模式 3 机组即按此计划飞行. 加载失败或
    # 0 架次 (如上一次回放的归档) 时退回仅检出更新 (旧行为).
    replay_plan = None
    if getattr(args, "replay_plan", True):
        archived_plan_path = prior_path.parent / "mission_plan.json"
        if archived_plan_path.exists():
            from .plan_io import plan_from_json

            try:
                candidate = plan_from_json(archived_plan_path)
            except (ValueError, OSError) as e:
                print(f"[2-4] 归档计划加载失败 ({e}), 退回仅检出更新")
            else:
                if candidate.n_sorties > 0:
                    replay_plan = candidate
                    print(
                        f"[2-4] 加载归档计划: {candidate.n_sorties} 架次 "
                        f"→ 未检出负证据启用"
                    )

    # BX/BY: 机组传感器虚警率 (--replay-false-alarm). 同化与证据标注共用同一口径:
    # >0 → 同化按机组真实虚警率建模虚警, 且 (有归档计划时) 附 BT 证据标注;
    # =0 (默认) → 同化退回标定默认 p_fa=0.05, 不标注 (逐位不变).
    _rp_fa = float(getattr(args, "replay_false_alarm", 0.0) or 0.0)

    if args.assimilator == "bayes":
        from .bayes_assimilation import assimilate_bayesian

        # 上传观测无归属航次 → 检出核心保守全屏蔽 (见 bayes_assimilation);
        # 虚警由显式 p_fa 似然 + 证据封顶抑制, 归档航迹另供未检出负证据 (AZ)
        dist = assimilate_bayesian(
            pf,
            observations,
            plan=replay_plan,
            swath_width_m=spec.swath_width_m,
            prior_robustness=args.prior_robustness,
            swath_scale_nondetect=args.swath_scale_nondetect,
            conserve_kernel_mass=args.conserve_kernel_mass,
            # BY: 机组给定虚警率时同化与其对齐 (此前固定 0.05, 与 BX 证据标注口径脱节)
            p_false_alarm=_rp_fa if _rp_fa > 0 else 0.05,
        )
    else:
        dist = assimilate(pf, observations, alpha=2.0, swath_width_m=spec.swath_width_m)
    total_detected = sum(o.count for o in observations)
    print(
        f"[2-4] 离线同化: {len(observations)} 次观测, 累计检出 {total_detected} 处聚集"
    )

    # 报告 (plan 为空 — 离线模式无巡航计划; 观测来自真实飞行)
    empty_plan = MissionPlan(
        sorties=[],
        wind_windows=[],
        meta={
            "n_rounds": 0,
            "wind_source": "offline-replay",
            "current_source": pf.meta.get("current_source", ""),
            "region": region.key,
            "offline_replay": True,
            "prior_path": str(prior_path),
        },
    )
    sources = [
        ReleaseSource(
            lon=s["lon"],
            lat=s["lat"],
            strength=s.get("strength", 1.0),
            n_particles=s.get("n_particles", 0),
            label=s.get("label", ""),
        )
        for s in pf.meta.get("sources", [])
    ]
    report = generate_report(
        dist,
        empty_plan,
        observations,
        out_dir,
        region_name=region.name,
        sources=sources,
        bbox=bbox,
        region_key=region.key,
        # 回放无规划/无仿真: 记录起作用的同化器 + 是否用了归档计划航迹 (AX/AZ)
        # + 同化稳健化系数 (BD) + 幅宽尺度负证据/核守恒开关 (BE)
        loop_config={
            "assimilator": args.assimilator,
            "replay_plan": replay_plan is not None,
            "prior_robustness": args.prior_robustness,
            "swath_scale_nondetect": args.swath_scale_nondetect,
            "conserve_kernel_mass": args.conserve_kernel_mass,
        },
    )
    print(f"[5] 报告生成: {report.meta['report_path']}")
    print(f"    覆盖率: {report.coverage_percent:.1f}%")

    # 任务计划 JSON (离线模式为空计划 — 观测来自真实飞行, 无仿真架次;
    # 仍需写出, 控制台 loadRun 依赖 mission_plan.json 才能加载该运行)
    plan_path = out_dir / "mission_plan.json"
    plan_to_json(empty_plan, plan_path, region_name=region.name)
    print(f"[6] 任务计划 JSON: {plan_path} (离线模式: 0 架次)")

    # 回收规划 (无流场 → 拦截点退回质心, 诚实标注)
    from .recovery import plan_recovery, recovery_to_json

    # BX: BT 证据质量标注接入离线回放 (human-in-the-loop) — 机组传感器虚警率 >0
    # 且加载到归档计划时, 按归档航迹计算每区巡航努力, 附 evidence_ratio 供专业
    # 用户人工降权贴在虚警地板上的弱区 (残留假区缓解). 默认 0 = 不标注逐位不变;
    # --no-replay-plan (无航迹) 时无法算努力, 亦不标注 (与 BT 生产仿真路径同口径).
    # BY: _rp_fa 已在同化前统一解析 (同化与证据标注共用同一口径).
    _rp_evidence = _rp_fa > 0 and replay_plan is not None
    recovery = plan_recovery(
        dist,
        current_field=None,
        t_start=None,
        horizon_h=0.0,
        conf_threshold=0.7,
        top_k=5,
        cluster_radius_km=15.0,
        evidence_observations=observations if _rp_evidence else None,
        evidence_plans=[replay_plan] if _rp_evidence else None,
        evidence_p_fa=_rp_fa if _rp_evidence else None,
        evidence_sample_interval_s=30.0,
        evidence_cruise_speed_ms=spec.cruise_speed_ms,
    )
    recovery_path = out_dir / "recovery_plan.json"
    recovery_to_json(recovery, recovery_path, region_name=region.name)
    print(
        f"[6b] 被动回收规划: {recovery.n_zones} 个回收区 "
        f"(离线模式: 拦截点 = 回收区质心, 无前向平流)"
    )

    # 先验随本次运行归档 (保持 runs/ 自洽)
    from .probability_field import save_probability_field_nc

    save_probability_field_nc(pf, out_dir / "prior.nc", region_name=region.name)

    # 归档 + 提升 + 清理 staging
    run_key = archive_run(out_dir, region.key, runs_dir=root_dir / "runs")
    print(f"[7] 运行归档: pipeline_output/runs/{run_key}/ (任务控制台可回放)")
    promote_run_to_root(out_dir, root_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[7b] 根 latest 布局已更新: {root_dir}")

    print("=" * 60)
    print(f"✅ 离线回放完成 ({region.name}), 耗时 {time.time() - t0:.1f}s")
    print("=" * 60)

    if args.json:
        run_dir = f"pipeline_output/runs/{run_key}"
        _emit_run_json(
            {
                "status": "ok",
                "mode": "offline-replay",
                "region": region.key,
                "run_key": run_key,
                "duration_s": round(time.time() - t0, 1),
                "artifacts": {
                    "run_dir": run_dir,
                    "manifest": f"{run_dir}/run_manifest.json",
                    "report_md": f"{run_dir}/pollution_report.md",
                    "field_nc": f"{run_dir}/distribution_field.nc",
                    "mission_plan": f"{run_dir}/mission_plan.json",
                    "recovery_plan": f"{run_dir}/recovery_plan.json",
                    "prior": f"{run_dir}/prior.nc",
                },
                "summary": {
                    "n_observations": len(observations),
                    "total_detected": int(total_detected),
                    "total_estimated": float(report.total_estimated),
                    "coverage_percent": float(report.coverage_percent),
                    "assimilator": args.assimilator,
                },
                "recovery": {
                    "n_zones": recovery.n_zones,
                    "confirmed_mass_fraction": float(recovery.confirmed_mass_fraction),
                },
            }
        )


def _emit_run_json(payload: dict) -> None:
    """--json: 打印机器可读的运行摘要 (供 agentic 编排器解析).

    人类可读的进度行照常打印到 stdout; 本函数把摘要作为**最后一行**
    JSON 打印 — 编排器取 stdout 最后一行 json.loads 即可, 无需解析
    中文进度文本. 失败路径不打印 (非零退出码即信号).
    契约: flotsam.run-summary/v1 (见 docs/contracts.md).
    """
    payload = {"schema": RUN_SUMMARY_SCHEMA, **payload}
    print(json.dumps(payload, ensure_ascii=False))


def _dry_run_preview(args, region) -> None:
    """干跑预览: 离线打印运行配置后退出 (无网络, 不写文件).

    与真实运行读取同一批参数/区域定义, 网格维度用与
    build_probability_field 相同的 arange 公式计算, 保证预览与实际一致.
    若给定 --observations/--prior, 本地校验文件存在与可解析 (不拉网络).
    """
    bbox = region.bbox
    lon_min, lon_max, lat_min, lat_max = bbox
    grid_res = 0.1  # 与 main() 中 build_probability_field 的 grid_res_deg 一致
    nlon = len(np.arange(lon_min, lon_max + grid_res / 2, grid_res))
    nlat = len(np.arange(lat_min, lat_max + grid_res / 2, grid_res))
    n_particles = sum(s.n_particles for s in region.sources)
    evo_frames = int(args.duration / 6.0)  # slice_h=6.0, 与 build_evolution 一致

    print("=" * 60)
    print(f"Flotsam Agentic Pipeline — {region.name}  [DRY RUN 干跑预览]")
    print("=" * 60)
    print("不拉取流场/风场 (无网络), 不写任何文件; 以下为本次运行的配置预览.")
    print()
    print(
        f"[区域] {region.key}: bbox lon [{lon_min}, {lon_max}], "
        f"lat [{lat_min}, {lat_max}]"
    )
    print(
        f"       中心 {region.center[0]:.2f}E, {region.center[1]:.2f}N; "
        f"基地 {region.base_lon:.2f}E, {region.base_lat:.2f}N"
    )
    print(
        f"       释放源 {len(region.sources)} 个: "
        + ", ".join(s.label or f"src{i}" for i, s in enumerate(region.sources))
    )

    # ---- 模式判定 (与 main() 相同逻辑) ----
    if args.prior:
        if not args.observations:
            print("\n✗ --prior 需要与 --observations 联用 (离线回放上传观测)")
            sys.exit(2)
        mode = "离线回放 (对归档先验同化上传观测, 跳过预测阶段)"
    elif args.observations:
        mode = "在线回放 (人工机组观测, 跳过仿真)"
    else:
        mode = "仿真闭环 (DroneSimulator + ground truth)"
    print(f"\n[模式] {mode}")
    fa_note = (
        f", 仿真虚警注入 p_fa={args.sim_false_alarm}"
        if args.sim_false_alarm > 0
        else ""
    )
    print(f"[同化] assimilator={args.assimilator}, targeter={args.targeter}{fa_note}")

    # ---- 输入文件本地校验 (不拉网络) ----
    if args.observations:
        from .observation_io import observations_from_json

        obs_path = Path(args.observations)
        if not obs_path.exists():
            print(f"\n✗ 观测文件不存在: {obs_path}")
            sys.exit(2)
        try:
            uploaded = observations_from_json(obs_path)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"\n✗ 观测文件解析失败: {e}")
            sys.exit(2)
        print(
            f"[输入] 观测 {len(uploaded)} 条 ← {obs_path} "
            f"(累计检出 {sum(o.count for o in uploaded)})"
        )
    if args.prior:
        from .probability_field import load_probability_field_nc

        prior_path = Path(args.prior)
        if not prior_path.exists():
            print(f"\n✗ 先验概率场不存在: {prior_path}")
            sys.exit(2)
        pf = load_probability_field_nc(prior_path)
        print(f"[输入] 先验概率场 {pf.nlat}x{pf.nlon} ← {prior_path}")
        print(
            "       (离线回放: 网格/源继承先验, 不重拉流场/风场, "
            "无演化/风窗口, 回收拦截点退回质心)"
        )
        print(
            "\n[预期产物] distribution_field.nc, pollution_report.md, "
            "mission_plan.json (空), recovery_plan.json, prior.nc, "
            "run_manifest.json → 归档 runs/ + 提升根 latest"
        )
        print("=" * 60)
        return

    # ---- 在线模式 (仿真 / 在线回放) 的预测与巡航配置 ----
    print(
        f"\n[预测] 时长 {args.duration:.0f}h; 网格 {nlat}x{nlon} "
        f"(分辨率 {grid_res}°); 粒子 {n_particles}"
    )
    print(
        f"       流场 {args.currents} (HYCOM 近实时优先, 失败降级 ECCO); "
        f"风场 {args.wind} (ERA5 优先, 失败降级气候态)"
    )
    print(
        f"       Stokes 漂移 {'开' if args.stokes else '关'}; "
        f"河流动态输入 {'开' if args.river_dynamic else '关'}"
    )
    print(f"[演化] {evo_frames} 帧快照 (t+6h → t+{int(args.duration)}h, 间隔 6h)")
    if args.ensemble >= 2:
        print(
            f"[集合] {args.ensemble} 成员扰动物理集合 (windage/扩散扰动) "
            f"→ ensemble.nc (均值 + 离散度)"
        )
    elif args.ensemble == 0:
        print("[集合] 关闭 (--ensemble 0)")
    print(
        f"[巡航] {args.drones} 架无人机, 最多 {args.rounds} 轮自适应; "
        f"航程 360km, 巡航 20m/s, 幅宽 500m, 抗风 12m/s, 续航 3h"
    )
    ens_artifact = "ensemble.nc, " if args.ensemble >= 2 else ""
    sa_artifact = "source_attribution.json, " if args.attribute_source else ""
    print(
        "\n[预期产物] prior.nc, distribution_field.nc, evolution.nc, "
        f"{ens_artifact}"
        f"mission_plan.json, recovery_plan.json, {sa_artifact}pollution_report.md, "
        "run_manifest.json → 归档 runs/ + 提升根 latest"
    )
    print("=" * 60)
