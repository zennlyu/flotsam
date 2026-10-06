"""
端到端 agentic 管线编排 — 任意河口区域
==========================================

跑通完整闭环 (多轮自适应):
    预测 (48h 概率场, 洋流+风+Stokes+河流动态) → [规划 (风窗口) → 巡航 → 同化] × N 轮 → 报告
    每轮同化后瞄准"高密度 × 低置信"格重规划, 直到置信质量收敛.

运行:
    cd <repo root>
    python -m flotsam_pipeline.run_pipeline [--region yangtze] [--wind era5|climate]
                                            [--currents hycom|ecco]

区域:
    --region 从 regions.py 注册表选择 (yangtze/pearl/yellow/mekong/ganges/
    mississippi/nile/amazon/rhine), 新增区域 = 在注册表加一条.
    --list-regions 列出所有可用区域.

流场源:
    hycom — HYCOM ESPC-D-V02 1/12° 近实时分析+8天预报 (需网络, 本地缓存)
    ecco  — ECCO 1° 离线气候态 (simulation_output/aligned_currents_2d.nc)
输出: pipeline_output/ (报告 + 地图 + NetCDF + 任务计划 JSON)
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

REPO_ROOT = Path(__file__).parent.parent

# --json 运行摘要契约 (stdout 末行单行 JSON, 见 docs/contracts.md)
RUN_SUMMARY_SCHEMA = "flotsam.run-summary/v1"

from .adaptive_loop import run_adaptive_loop  # noqa: E402
from .drone_simulator import DroneSimulator, GroundTruthField  # noqa: E402
from .forcing_cache import default_cache_dir as forcing_cache_dir  # noqa: E402
from .hycom_currents import load_current_field  # noqa: E402
from .models import DroneSpec, MissionPlan, ReleaseSource  # noqa: E402
from .plan_io import plan_to_json  # noqa: E402
from .probability_field import build_probability_field  # noqa: E402
from .regions import get_region, list_regions  # noqa: E402
from .report import generate_report  # noqa: E402
from .wind import get_wind_uv_fn  # noqa: E402

# 根 "latest" 布局的产物清单 (控制台 'latest' 伪运行读取这些文件)
LATEST_ARTIFACTS = (
    "run_manifest.json",
    "mission_plan.json",
    "recovery_plan.json",
    "source_attribution.json",
    "decision_trace.json",
    "distribution_field.nc",
    "evolution.nc",
    "prior.nc",
    "currents.nc",
    "ensemble.nc",
    "pollution_report.md",
    "distribution_map.png",
)


def _cleanup_stale_staging(staging_root: Path, max_age_h: float = 1.0) -> None:
    """清理崩溃运行遗留的 staging 目录 (超过 max_age_h 未更新才删).

    每次运行有独立 staging 子目录 (<region>_<pid>), 并发运行互不影响;
    只有陈旧遗留会被回收.
    """
    if not staging_root.exists():
        return
    now = time.time()
    for d in staging_root.iterdir():
        try:
            stale = d.is_dir() and now - d.stat().st_mtime > max_age_h * 3600
        except OSError:
            continue
        if stale:
            shutil.rmtree(d, ignore_errors=True)


def promote_run_to_root(run_dir: Path, root: Path) -> None:
    """把完整运行的产物提升到根 "latest" 布局 (控制台兼容).

    只在运行全程成功 (已归档) 后调用 — 中断的运行只留下 staging 目录,
    根目录永远是一次完整、自洽的运行.

    根目录被**精确镜像**为本次运行: 先删除根上所有已知产物, 再复制本次
    运行实际产出的文件. 这保证根不会残留上一次运行的产物 (如离线回放无
    evolution.nc/mission_plan.json 时, 不能留着旧运行的同名文件造成区域
    不一致).
    """
    root.mkdir(parents=True, exist_ok=True)
    for name in LATEST_ARTIFACTS:
        stale = root / name
        if stale.exists():
            stale.unlink()
    for name in LATEST_ARTIFACTS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, root / name)


def archive_run(out_dir: Path, region_key: str, runs_dir: Path | None = None) -> str:
    """把本次运行的产出复制到 runs/<region>_<UTC时间戳>/.

    任务控制台 (web_console) 按 runs/ 目录列出可回放的历史运行.

    Args:
        out_dir: 产物所在目录 (staging 目录或旧版平铺根目录)
        region_key: 区域键名 (run key 前缀)
        runs_dir: 归档根目录; None = out_dir/runs (旧版平铺布局兼容)
    """
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_key = f"{region_key}_{ts}"
    if runs_dir is None:
        runs_dir = out_dir / "runs"
    run_dir = runs_dir / run_key
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in LATEST_ARTIFACTS:
        if name == "distribution_map.png":
            continue  # 归档不含地图 PNG (根 latest 布局保留)
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, run_dir / name)
    return run_key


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
        dist = assimilate(
            pf, observations, alpha=2.0, swath_width_m=spec.swath_width_m
        )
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
    print(
        f"[同化] assimilator={args.assimilator}, targeter={args.targeter}{fa_note}"
    )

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


def _emit_run_json(payload: dict) -> None:
    """--json: 打印机器可读的运行摘要 (供 agentic 编排器解析).

    人类可读的进度行照常打印到 stdout; 本函数把摘要作为**最后一行**
    JSON 打印 — 编排器取 stdout 最后一行 json.loads 即可, 无需解析
    中文进度文本. 失败路径不打印 (非零退出码即信号).
    契约: flotsam.run-summary/v1 (见 docs/contracts.md).
    """
    payload = {"schema": RUN_SUMMARY_SCHEMA, **payload}
    print(json.dumps(payload, ensure_ascii=False))


def resolve_stokes(
    enabled: bool,
    fallback_enabled: bool,
    region_lat: float,
    region_lon: float,
    start_unix: float,
    stokes_end: float,
    wind_uv_fn=None,
    verbose: bool = True,
    cache_dir=None,
):
    """解析 Stokes 漂移函数 (AH2): 真实波浪 → 风查表降级 → 关闭.

    cache_dir: Open-Meteo Marine 拉取归档缓存 (AY, 真实数据可复现).
    Returns:
        (stokes_uv_fn, source): source ∈ {"marine", "wind-table", "off"}.
        "wind-table" 仅当 fallback_enabled 且 wind_uv_fn 可用.
    """
    if not enabled:
        return None, "off"
    try:
        from .stokes_drift import make_stokes_uv_fn

        fn = make_stokes_uv_fn(
            region_lat, region_lon, start_unix, stokes_end, cache_dir=cache_dir
        )
        if verbose:
            print("[stokes] 使用 Open-Meteo Marine 波浪 Stokes 漂移")
        return fn, "marine"
    except Exception as e:  # noqa: BLE001 - 网络失败进入降级链
        # AK1: 二级降级 — CMEMS 波浪 VSDX/VSDY (正式业务路径, 需免费登录)
        try:
            from .stokes_cmems import make_stokes_uv_fn_cmems

            fn = make_stokes_uv_fn_cmems(region_lat, region_lon, start_unix, stokes_end)
            if verbose:
                print(
                    f"[stokes] 波浪获取失败 ({e}), 使用 CMEMS 波浪 Stokes "
                    f"(VSDX/VSDY, 正式路径)"
                )
            return fn, "cmems-waves"
        except Exception as e2:  # noqa: BLE001 - 继续降级
            if fallback_enabled and wind_uv_fn is not None:
                from .stokes_fallback import FALLBACK_META, make_stokes_wind_fallback

                if verbose:
                    print(
                        f"[stokes] 波浪与 CMEMS 均不可用 ({e} / {e2}), "
                        f"降级为风查表近似 (~1.4% 风速; "
                        f"{FALLBACK_META['assumption']})"
                    )
                return make_stokes_wind_fallback(wind_uv_fn), "wind-table"
            if verbose:
                print(f"[stokes] 获取失败 ({e} / {e2}), 本次预测不含 Stokes 项")
            return None, "off"


def build_parser():
    """CLI 参数表 (CB3 提取: 测试与编排器可直接检视 choices/帮助, 不跑管线)."""
    parser = argparse.ArgumentParser(description="Flotsam agentic pipeline demo")
    parser.add_argument(
        "--region",
        default="yangtze",
        help="河口区域键名 (regions.py 注册表, 默认 yangtze)",
    )
    parser.add_argument(
        "--list-regions",
        action="store_true",
        help="列出所有可用区域后退出",
    )
    parser.add_argument(
        "--wind",
        choices=["era5", "climate"],
        default="era5",
        help="风场来源: era5=真实再分析风(失败降级气候态), climate=纯气候态 (默认 era5)",
    )
    parser.add_argument(
        "--currents",
        choices=["hycom", "ecco", "glorys"],
        default="hycom",
        help=(
            "流场来源: hycom=1/12°近实时(需网络,有缓存), ecco=1°离线气候态, "
            "glorys=CMEMS GLORYS12 1/12°再分析(需 copernicusmarine 包+凭据, "
            "失败降级 ECCO) (默认 hycom)"
        ),
    )
    parser.add_argument(
        "--stokes",
        action="store_true",
        default=True,
        help="启用波浪 Stokes 漂移 (Open-Meteo Marine, 默认开)",
    )
    parser.add_argument(
        "--no-stokes",
        dest="stokes",
        action="store_false",
        help="关闭 Stokes 漂移",
    )
    parser.add_argument(
        "--stokes-fallback",
        dest="stokes_fallback",
        action="store_true",
        default=True,
        help=(
            "波浪获取失败时降级为风查表 Stokes 近似 (~1.4%% 风速, PM "
            "充分发展海况; 默认开)"
        ),
    )
    parser.add_argument(
        "--no-stokes-fallback",
        dest="stokes_fallback",
        action="store_false",
        help="波浪获取失败时直接关闭 Stokes 项 (旧行为)",
    )
    parser.add_argument(
        "--ensemble-pos-jitter",
        type=float,
        default=0.0,
        help="集合成员的源位置抖动 σ (km, 默认 0 = 关闭; AI2)",
    )
    parser.add_argument(
        "--ensemble-time-jitter",
        type=float,
        default=0.0,
        help="集合成员的释放时刻抖动 σ (小时, 默认 0 = 关闭; AI2)",
    )
    parser.add_argument(
        "--river-dynamic",
        action="store_true",
        default=True,
        help="启用降水驱动的河流动态输入 (分批释放 + 时变源强, 默认开)",
    )
    parser.add_argument(
        "--no-river-dynamic",
        dest="river_dynamic",
        action="store_false",
        help="关闭河流动态输入 (恒定源强, 同时释放)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=48.0,
        help="漂移预测时长 (小时, 默认 48; 实测技巧在 72h 衰减到接近零, 可靠窗口 24-48h)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="自适应巡航最大轮数 (默认 5)",
    )
    parser.add_argument(
        "--drones",
        type=int,
        default=2,
        help="无人机数量 (默认 2; 增大可单轮覆盖更多目标簇)",
    )
    parser.add_argument(
        "--assimilator",
        choices=["bayes", "heuristic"],
        default="bayes",
        help=(
            "同化器: bayes=显式虚警率 log-odds 贝叶斯同化 (W5, 默认; "
            "未检出负证据 + p_fa 抑制虚警, AW 起接入生产管线), "
            "heuristic=乘性启发式 (无虚警建模, 仅 A/B 对照保留)"
        ),
    )
    parser.add_argument(
        "--targeter",
        choices=["eig", "heuristic"],
        default="eig",
        help=(
            "第 2 轮起的目标选择器: eig=期望信息增益 next-best-view "
            "(W6, 默认; 瞄准证据前沿, 已定论格不重访), "
            "heuristic=density×(1−confidence) (仅 A/B 对照保留)"
        ),
    )
    parser.add_argument(
        "--sim-false-alarm",
        type=float,
        default=0.0,
        metavar="P",
        help=(
            "仿真虚警注入率 p(误报|无塑料) ∈[0,1) (默认 0 = 不注入). "
            ">0 时 DroneSimulator 沿航迹生成与真检出不可区分的虚警观测, "
            "用于闭环假阳性稳健性试验 (AW). 同化器虚警模型自动与之匹配; "
            "未注入时贝叶斯同化采用默认传感器假设 p_fa=0.05"
        ),
    )
    parser.add_argument(
        "--prior-robustness",
        type=float,
        default=0.1,
        metavar="EPS",
        help=(
            "贝叶斯同化 ε-污染系数 ∈[0,1) (BD, 默认 0.1): '先验模型可能错'的"
            "稳健化 — 零先验支撑格的存在 odds 抬到 ε×baseline, 与先验矛盾的"
            "稀疏真实检出不被当虚警丢弃 (源清单错位情景的定位稳健性). "
            "0 = 纯模型先验 (旧行为); 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--swath-scale-nondetect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "幅宽尺度负证据 (BE, 默认开): 未检出似然按航迹实际覆盖份额 f 稀释 "
            "ln((1−p_d·f)/(1−p_fa·f)), 掩码收紧为足迹实际穿过的格, confidence "
            "门控按覆盖加权 — 修复整格负证据超发 ~2 个量级 (检出格被后续无关"
            "航次压低 / 未真看的格被虚假确认). --no-swath-scale-nondetect = "
            "旧行为 (整格负证据); 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--conserve-kernel-mass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "检出核证据守恒 (BE, 默认开): 检出高斯核窗口内归一 (Σ核权=1) — "
            "修复窄核 (σ~1km) 对粗网格 (10km) 的证据蒸发: 检出点偏离格中心时"
            "证据大部分丢失, 检出格后验取决于亚格位置 (离散化伪影). "
            "--no-conserve-kernel-mass = 旧行为; 仅 bayes 同化器生效"
        ),
    )
    parser.add_argument(
        "--ensemble",
        type=int,
        default=4,
        metavar="N",
        help=(
            "集合预报成员数 (默认 4 = 默认开启小集合, N2 A/B 评估结论). N≥2 时在"
            "预测阶段构建扰动物理集合并归档 ensemble.nc (成员均值 + 离散度), 供"
            "控制台渲染集合/不确定性图层 (W18). N=0 显式关闭 (成本敏感/批量场景)."
            "N=1 无效 (集合需 ≥2 成员). 增加约 N× 预测耗时 (实测全离线管线 +0.8s)."
            "A/B 依据: 孪生实验 CRPS 集合 5.10km vs 确定性 5.13km (无技巧损失), "
            "不确定性显式量化开箱即用."
        ),
    )
    parser.add_argument(
        "--observations",
        default=None,
        metavar="JSON",
        help=(
            "人工机组/外部观测 JSON 路径 (flotsam.observations/v1, 见 observation_io). "
            "给定后跳过仿真, 用 ReplayExecutor 回放真实观测进同化层 "
            "(RFC 0002 模式 3: human-in-the-loop)"
        ),
    )
    parser.add_argument(
        "--prior",
        default=None,
        metavar="NC",
        help=(
            "先验概率场 NetCDF 路径 (prior.nc, 由先前运行归档). 与 --observations "
            "联用 = 离线回放: 直接对同一先验同化上传观测, 跳过整个预测阶段 "
            "(不重拉流场/风场). 机组事后上传观测的标准路径."
        ),
    )
    parser.add_argument(
        "--replay-plan",
        dest="replay_plan",
        action="store_true",
        default=True,
        help=(
            "离线回放: 自动加载 --prior 同目录的归档 mission_plan.json, 把其航迹"
            "作为未检出负证据 — 已巡查无检出的格被压低后验, 与在线闭环语义对齐 "
            "(AZ). 默认开; 模式 3 机组按导出计划飞行时成立."
        ),
    )
    parser.add_argument(
        "--no-replay-plan",
        dest="replay_plan",
        action="store_false",
        help=(
            "离线回放不加载归档计划 (机组未按导出计划飞行/计划未知时关闭 — "
            "否则未实飞的规划航迹会被误当作'已巡查无检出', 误压真实聚集格)"
        ),
    )
    parser.add_argument(
        "--replay-false-alarm",
        type=float,
        default=0.0,
        metavar="P",
        help=(
            "离线回放: 机组传感器的单采样虚警率 p(误报|无塑料). >0 时两处生效且"
            "同口径 (BY): (1) 同化按该虚警率建模虚警似然 (替代标定默认 0.05); "
            "(2) 加载到归档计划 (--replay-plan) 时给回收区附 BT 证据质量标注 "
            "(evidence_ratio = 该区检出率/虚警地板), 供专业用户人工降权贴在地板上"
            "的弱区 (残留假区缓解, BX). 默认 0 = 同化退回标定默认 p_fa=0.05 且不"
            "标注 (逐位不变). 应取机组传感器真实虚警率."
        ),
    )
    parser.add_argument(
        "--attribute-source",
        dest="attribute_source",
        action="store_true",
        help=(
            "BQ 源溯源: 闭环定位后把已确认污染格沿流场反向平流逆推 duration "
            "(与正向预测同物理: windage=0.02 + 本次风场 + Stokes), 对区域源清单做"
            "质量加权归因, 落盘 source_attribution.json (schema "
            "flotsam.source-attribution/v1). 默认关 — 生产口径 (ERA5 风/Stokes/"
            "动态河流释放) 与孪生标定口径尚有差异, 先在需要溯源时显式开启; "
            "清单无法解释的部分如实记为 unattributed (清单错误/缺源信号)."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="区域预检: 校验区域定义 + 探测数据源可用性后退出 (不跑管线)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "干跑预览: 离线打印本次运行的配置/网格/模式/预期产物后退出. "
            "不拉取流场/风场 (无网络), 不写任何文件. 若给定 --observations/"
            "--prior 会本地校验文件存在与可解析."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "运行结束时在 stdout 最后一行打印机器可读的运行摘要 JSON "
            "(run_key/产物路径/关键数值/回收区数), 供 agentic 编排器解析. "
            "人类可读进度行不受影响; 失败时不打印 (非零退出码即信号)."
        ),
    )
    return parser


def main():
    parser = build_parser()  # 保留实例供 parser.error (usage+exit 语义)
    args = parser.parse_args()

    if args.list_regions:
        for key in list_regions():
            r = get_region(key)
            srcs = ", ".join(s.label for s in r.sources)
            print(f"  {key:<12} {r.name}  源: {srcs}")
        return

    region = get_region(args.region)
    bbox = region.bbox

    if not (0.0 <= args.sim_false_alarm < 1.0):
        parser.error(
            f"--sim-false-alarm 须 ∈ [0,1), 得到 {args.sim_false_alarm}"
        )

    if args.check:
        from .preflight import preflight_region

        ok = preflight_region(region)
        sys.exit(0 if ok else 1)

    if args.dry_run:
        _dry_run_preview(args, region)
        return

    t0 = time.time()
    root_dir = REPO_ROOT / "pipeline_output"
    # 产物先写入独立 staging 目录, 全程成功后才归档 + 提升到根 "latest" 布局.
    # 中断的运行 (kill/ENOSPC/Ctrl-C) 只留下 staging 目录, 根目录永远自洽 —
    # 避免半截运行污染控制台 'latest' 视图 (如 A 区域的 evolution.nc 配
    # B 区域的 manifest).
    staging_root = root_dir / ".staging"
    _cleanup_stale_staging(staging_root)

    # ---- 离线回放模式 (RFC 0002 模式 3 的事后上传路径) ----
    # --prior + --observations: 对归档的先验概率场直接同化上传观测,
    # 跳过整个预测阶段 (不重拉流场/风场).
    if args.prior:
        if not args.observations:
            parser.error("--prior 需要与 --observations 联用 (离线回放上传观测)")
        # BY: 机组虚警率 >0 时同时进入同化, 需满足同化的 0 < p_fa < p_d 约束
        # (回放检出率 p_d=0.75 默认). 提前在 CLI 给出可读错误, 避免同化层 traceback.
        _fa_chk = float(getattr(args, "replay_false_alarm", 0.0) or 0.0)
        if _fa_chk > 0 and not (_fa_chk < 0.75):
            parser.error(
                f"--replay-false-alarm 需满足 0 < p_fa < p_d (回放检出率 p_d=0.75), "
                f"得到 {_fa_chk}"
            )
        _run_offline_replay(args, staging_root, root_dir, t0)
        return

    out_dir = staging_root / f"{region.key}_{os.getpid()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print(f"Flotsam Agentic Pipeline — {region.name}")
    print("=" * 60)

    # ---- 0. 加载流场: HYCOM 1/12° 近实时优先, 可回退 ECCO 1° ----
    try:
        field, current_source = load_current_field(
            source=args.currents,
            bbox=bbox,
            duration_h=96.0,
            cache_dir=REPO_ROOT / "simulation_output" / "hycom_cache",
            verbose=True,
        )
    except RuntimeError as e:
        if args.currents in ("hycom", "glorys"):
            print(f"[warn] {args.currents.upper()} 不可用 ({e}), 降级 ECCO 离线流场")
            field, current_source = load_current_field(source="ecco", bbox=bbox)
        else:
            raise
    start_unix = float(field.time[0])
    print(
        f"[0] 流场加载完成 ({current_source}): {field.U.shape}, "
        f"起始 {np.datetime64(int(start_unix), 's')}"
    )

    # ---- 0a. 流场归档 (currents.nc) — 供控制台离线反向溯源 (W18) ----
    # 反向积分需要与正向同一份流场; 落盘后控制台无需重拉 HYCOM 即可
    # 对任意观测点做 backtrack + 源归因.
    from .hycom_currents import save_current_field_nc

    save_current_field_nc(field, out_dir / "currents.nc", region_name=region.name)
    print(f"[0a] 流场已归档 → {out_dir / 'currents.nc'}")

    # ---- 0b. 风场: ERA5 真实风优先, 离线自动降级气候态 ----
    # 覆盖 48h 漂移 + 多轮巡航 + 规划 horizon, 取 7 天窗口
    region_lon, region_lat = region.center
    wind_uv_fn, wind_source = get_wind_uv_fn(
        region_lat,
        region_lon,
        start_unix,
        start_unix + 7 * 24 * 3600,
        source=args.wind,
        verbose=True,
        cache_dir=forcing_cache_dir(),
    )

    # ---- 0c. Stokes 漂移: 波浪诱导表层输运 (Open-Meteo Marine) ----
    # AH2: 波浪获取失败时可选风查表降级 (PM 充分发展海况, ~1.37% 风速),
    # 不再直接丢弃 Stokes 项 — meta 标注 stokes_source="wind-table".
    stokes_end = start_unix + (args.duration / 24.0 + 1.0) * 24 * 3600
    stokes_uv_fn, stokes_source = resolve_stokes(
        enabled=args.stokes,
        fallback_enabled=args.stokes_fallback,
        region_lat=region_lat,
        region_lon=region_lon,
        start_unix=start_unix,
        stokes_end=stokes_end,
        wind_uv_fn=wind_uv_fn,
        cache_dir=forcing_cache_dir(),
    )

    # ---- 0d. 河流动态输入: 降水 → 径流 → 分批释放 + 时变源强 ----
    river_runoff = None  # (runoff, time_unix) 供各源共享
    river_source = "static"
    if args.river_dynamic:
        try:
            from .river_forcing import fetch_precipitation, runoff_from_precipitation

            # 流域代表点: 各释放源质心 (河口区降水作为径流代理)
            src_lat = float(np.mean([s.lat for s in region.sources]))
            src_lon = float(np.mean([s.lon for s in region.sources]))
            t_prec, precip = fetch_precipitation(
                src_lat,
                src_lon,
                start_unix - 3 * 24 * 3600,
                start_unix + (args.duration / 24.0 + 1.0) * 24 * 3600,
                cache_dir=forcing_cache_dir(),
            )
            river_runoff = (runoff_from_precipitation(precip), t_prec)
            river_source = "dynamic"
            print(
                f"[river] 降水驱动动态输入: 窗口总降水 {precip.sum():.1f} mm, "
                f"峰值径流指数 {river_runoff[0].max():.2f}"
            )
        except Exception as e:  # noqa: BLE001 - 网络失败降级为恒定源
            print(f"[river] 降水获取失败 ({e}), 使用恒定源强")

    # ---- 1. 预测: 多源漂移概率场 (洋流 + 风漂 + Stokes) ----
    # 区域注册表定义的沿岸河口源 (模拟多条河流输入), 空间分散 → 需多轮巡航
    # 防御性拷贝: 下方河流动态输入会就地写入 release_times / strength, 不能
    # 污染 get_region 返回的共享 REGIONS 源对象 — 否则同进程多次运行 (web 控制台
    # 后台任务) 会反复缩放源强, 测试中也会跨用例串扰 (孪生先验被改变 → 失明).
    from dataclasses import replace

    sources = [replace(s) for s in region.sources]

    # 河流动态输入: 按径流过程分批释放 + 缩放源强
    if river_runoff is not None:
        from .river_forcing import dynamic_release_times, strength_multiplier

        runoff, t_runoff = river_runoff
        mult = strength_multiplier(runoff, t_runoff, start_unix, args.duration)
        for i, src in enumerate(sources):
            src.release_times = dynamic_release_times(
                start_unix,
                args.duration,
                src.n_particles,
                runoff,
                t_runoff,
                base_fraction=0.3,
                seed=100 + i,
            )
            src.strength *= mult
        print(f"[river] 源强缩放 ×{mult:.2f}, 粒子按径流过程分批释放")

    pf = build_probability_field(
        field,
        sources,
        duration_h=args.duration,
        grid_res_deg=0.1,
        bbox=bbox,
        windage=0.02,  # 2% 风漂
        wind_uv_fn=wind_uv_fn,
        stokes_uv_fn=stokes_uv_fn,
        # BZ: 生产先验开启陆掩码源 → 最近湿格迁移 (粗格 ecco 防陆上点质量坍缩).
        # 细流场 hycom 源在湿格 → 不触发, 逐位不变; 受控孪生不开 (保真值几何).
        relocate_dry_sources=True,
    )
    pf.meta["wind_source"] = wind_source
    pf.meta["current_source"] = current_source
    pf.meta["stokes_source"] = stokes_source
    pf.meta["river_source"] = river_source
    pf.meta["region"] = region.key
    print(
        f"[1] 概率场: {pf.nlat}x{pf.nlon} 网格, "
        f"峰值概率 {pf.prob.max():.4f}, 非零格 {(pf.prob > 0).sum()} "
        f"(流场: {current_source}, 风源: {wind_source}, Stokes: {stokes_source})"
    )
    # BZ: 陆掩码源 → 最近湿格迁移的汇总告知 (逐源位移已在 meta 记录)
    for _mv in pf.meta.get("relocated_sources", []):
        print(
            f"[1] 源 {_mv['label']!r} ({_mv['from_lon']},{_mv['from_lat']}) "
            f"在流场陆掩码格 → 移到最近湿格 ({_mv['to_lon']:.3f},{_mv['to_lat']:.3f}), "
            f"位移 {_mv['dist_km']:.1f} km (粗格亚修正, 见 meta.relocated_sources)"
        )

    # ---- 1a. 先验概率场持久化 (prior.nc) ----
    # 归档先验, 使之后上传的观测可离线对同一先验同化 (--prior 回放).
    from .probability_field import save_probability_field_nc

    prior_path = out_dir / "prior.nc"
    save_probability_field_nc(pf, prior_path, region_name=region.name)
    print(f"[1a] 先验概率场已持久化 → {prior_path}")

    # ---- 1b. 概率场时间演化 (t+Δh 快照序列, 控制台动画数据源) ----
    from .evolution import build_evolution, save_evolution_nc

    evo = build_evolution(
        field,
        sources,
        duration_h=args.duration,
        slice_h=6.0,
        grid_res_deg=0.1,
        bbox=bbox,
        windage=0.02,
        wind_uv_fn=wind_uv_fn,
        stokes_uv_fn=stokes_uv_fn,
    )
    evo_path = out_dir / "evolution.nc"
    save_evolution_nc(evo, evo_path, region_name=region.name)
    print(
        f"[1b] 概率场时间演化: {evo.nt} 帧 (t+{evo.time_h[0]:.0f}h → "
        f"t+{evo.time_h[-1]:.0f}h, 间隔 {evo.meta['slice_h']:.0f}h) → {evo_path}"
    )

    # ---- 1c. 集合预报 (默认 N=4, N2) — 不确定性显式量化 (W18) ----
    # 扰动物理集合 (windage/扩散系数扰动), 归档 ensemble.nc 供控制台渲染
    # 集合均值 + 离散度图层. N2 A/B 评估 (孪生实验): CRPS 集合 vs 确定性
    # 无技巧损失 (5.10 vs 5.13 km), 成本 +0.8s → 默认开启小集合 (N=4);
    # --ensemble 0 显式关闭 (成本敏感/批量场景).
    if args.ensemble >= 2:
        from .ensemble import EnsembleConfig, build_ensemble, save_ensemble_nc

        ens = build_ensemble(
            field,
            sources,
            EnsembleConfig(
                n_members=args.ensemble,
                position_jitter_km=args.ensemble_pos_jitter,
                release_time_jitter_h=args.ensemble_time_jitter,
            ),
            duration_h=args.duration,
            grid_res_deg=0.1,
            bbox=bbox,
            windage=0.02,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )
        ens_path = out_dir / "ensemble.nc"
        save_ensemble_nc(ens, ens_path, region_name=region.name)
        jitter_note = ""
        if args.ensemble_pos_jitter > 0 or args.ensemble_time_jitter > 0:
            jitter_note = (
                f" + AI2 抖动 (pos σ={args.ensemble_pos_jitter}km,"
                f" t σ={args.ensemble_time_jitter}h)"
            )
        print(
            f"[1c] 集合预报: {ens.n_members} 成员 "
            f"(windage/扩散扰动{jitter_note}) → {ens_path}"
        )
    elif args.ensemble == 1:
        print("[1c] --ensemble 1 无效 (集合需 ≥2 成员), 跳过集合预报")

    # ---- 2-4. 多轮自适应闭环: 规划 → 巡航 → 同化 → 重规划 ----
    # 默认 2 架机 + 小聚类半径: 每轮只能服务部分目标簇 → 逼出多轮自适应重规划
    spec = DroneSpec(
        n_drones=args.drones,
        range_km=360.0,
        cruise_speed_ms=20.0,
        max_wind_ms=12.0,
        endurance_h=3.0,
        swath_width_m=500.0,
        p_detect=0.75,
        p_false_alarm=args.sim_false_alarm,
        base_lon=region.base_lon,
        base_lat=region.base_lat,
    )
    # 同化器 / 目标选择器 (AW: 贝叶斯 + EIG 成为生产默认 — 启发式无虚警建模,
    # 单条虚警即抬升后验并直通回收区; 贝叶斯用显式 p_fa 抑制 + 未检出负证据)
    from .bayes_assimilation import assimilate_bayesian
    from .eig_planner import select_eig_targets

    # 同化侧虚警模型: 仿真注入率已知则匹配之, 否则取默认传感器假设 0.05
    fa_model = spec.p_false_alarm if spec.p_false_alarm > 0 else 0.05
    if args.assimilator == "bayes":

        def assimilate_fn(prior, obs, all_plans, drone_spec):
            fa = drone_spec.p_false_alarm or 0.05
            return assimilate_bayesian(
                prior,
                obs,
                plan=all_plans,
                swath_width_m=drone_spec.swath_width_m,
                p_detect=drone_spec.p_detect,
                p_false_alarm=fa,
                prior_robustness=args.prior_robustness,
                swath_scale_nondetect=args.swath_scale_nondetect,
                conserve_kernel_mass=args.conserve_kernel_mass,
            )

    else:
        assimilate_fn = None  # run_adaptive_loop 默认启发式 (A/B 对照)
    if args.targeter == "eig":

        def target_fn(d, k):
            return select_eig_targets(
                d, top_k=k, p_detect=spec.p_detect, p_false_alarm=fa_model
            )

    else:
        target_fn = None
    # 探索机制 (BC): 零检出轮 → 源假设探索, 真值在先验支撑外时脱离失明.
    # 与预测同物理 (同流场/windage/风场). 仅生产默认配置 (bayes+eig) 启用 —
    # heuristic A/B 对照臂保持旧行为, 与历史波次可比; 回放模式只跑 1 轮无需.
    explore_fn = None
    if (
        not args.observations
        and args.assimilator == "bayes"
        and args.targeter == "eig"
    ):
        from .exploration import make_source_hypothesis_explorer

        explore_fn = make_source_hypothesis_explorer(
            field,
            sources,
            duration_h=args.duration,
            bbox=bbox,
            grid_res_deg=0.1,
            windage=0.02,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )
    # 巡航执行器: 默认仿真闭环; --observations 给定则回放真实观测 (RFC 0002 模式 3)
    replay_mode = bool(args.observations)
    if replay_mode:
        from .drone_simulator import ReplayExecutor
        from .observation_io import observations_from_json

        uploaded = observations_from_json(Path(args.observations))
        executor = ReplayExecutor(uploaded)
        print(
            f"[2-4] 人工机组模式: 回放 {len(uploaded)} 条上传观测 "
            f"({args.observations}), 跳过仿真"
        )
    else:
        # ground truth 从概率场采样 (仿真闭环; 真实场景替换为 SurveyExecutor 硬件实现)
        gt = GroundTruthField.from_probability_field(pf, n_particles=8000, seed=7)
        executor = DroneSimulator(
            gt, spec, sample_interval_s=30.0, wind_uv_fn=wind_uv_fn, seed=11
        )

    # 回放模式只跑 1 轮: 上传观测是一次性批次, 无后续观测可重规划
    print(
        f"[2-4] 闭环配置: 同化器={args.assimilator} 目标选择={args.targeter}"
        + (f" 仿真虚警注入 p_fa={args.sim_false_alarm}" if args.sim_false_alarm > 0 else "")
    )
    result = run_adaptive_loop(
        pf,
        spec,
        executor=executor,
        t_start=start_unix,
        max_rounds=1 if replay_mode else args.rounds,
        conf_target=0.7,
        mass_target=0.95,
        top_k=30,
        cluster_radius_km=15.0,
        round_interval_h=3.0,
        wind_uv_fn=wind_uv_fn,
        assimilate_fn=assimilate_fn,
        target_fn=target_fn,
        explore_fn=explore_fn,
        # BM: 虚警鲁棒探索触发 (仅 explore_fn 给定 = 生产 bayes+eig 时生效).
        # 修复 BL 假阳性 — 虚警使每轮非零观测、零检出探索触发永不成立, 蜂群困死
        # 错误先验; dominance 判据 (已确认格无优势簇 → 探索) 对虚警免疫. 无虚警/
        # 先验正确情形行为不变 (真羽流 dominance 高, 不触发多余探索).
        explore_false_alarm_robust=True,
    )
    dist = result.dist
    for r in result.rounds:
        status = " → 收敛" if r.converged else (" → 平台期, 停止" if r.plateau else "")
        print(
            f"[轮 {r.round}] {r.n_sorties} 架次 / {r.distance_km:.1f} km, "
            f"{r.n_observations} 次观测 (检出 {r.n_detected}), "
            f"已确认质量 {r.mass_covered * 100:.1f}%{status}"
        )

    # ---- 2b. 决策轨迹归档 (flotsam.decision-trace/v1) ----
    # 循环为何停止 (收敛/平台期/轮数上限) + 逐轮统计, 供编排器复盘.
    from .decision_trace import trace_from_result, trace_to_json

    # 闭环配置随产物归档 (AX): 归档运行必须能自证"跑的是什么配置" —
    # 虚警率/同化器不记录, 事后审计只能靠观测流指纹重建 (见 Wave AX)
    loop_config = {
        "assimilator": args.assimilator,
        "targeter": args.targeter,
        "sim_false_alarm": args.sim_false_alarm,
        "exploration": "source_hypothesis" if explore_fn is not None else "none",
        "prior_robustness": args.prior_robustness,
        "swath_scale_nondetect": args.swath_scale_nondetect,
        "conserve_kernel_mass": args.conserve_kernel_mass,
    }
    trace = trace_from_result(result, mode="replay" if replay_mode else "simulation")
    trace.meta["loop_config"] = loop_config
    trace_path = out_dir / "decision_trace.json"
    trace_to_json(trace, trace_path, region_name=region.name)
    print(
        f"[2b] 决策轨迹: {trace.n_rounds} 轮, 停止原因 {trace.termination} "
        f"→ {trace_path}"
    )
    # 汇总计划供报告使用 (drone_id 已在循环内全局唯一)
    plan = MissionPlan(
        sorties=[s for p in result.plans for s in p.sorties],
        wind_windows=result.plans[0].wind_windows if result.plans else [],
        meta={
            "n_rounds": result.n_rounds,
            "wind_source": wind_source,
            "current_source": current_source,
            "stokes_source": stokes_source,
            "river_source": river_source,
            "region": region.key,
        },
    )
    observations = result.observations
    total_detected = sum(o.count for o in observations)
    print(
        f"[2-4] 自适应闭环: {result.n_rounds} 轮, {plan.n_sorties} 架次, "
        f"总航程 {result.total_distance_km:.1f} km, "
        f"{len(observations)} 次观测, 累计检出 {total_detected} 处聚集"
    )

    # ---- 5. 报告 ----
    report = generate_report(
        dist,
        plan,
        observations,
        out_dir,
        region_name=region.name,
        sources=sources,
        bbox=bbox,
        region_key=region.key,
        loop_config=loop_config,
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

    # ---- 6. 任务计划 JSON 导出 (任务文件 / 观测回放, RFC 0002 模式 3) ----
    plan_path = out_dir / "mission_plan.json"
    plan_to_json(plan, plan_path, region_name=region.name)
    print(f"[6] 任务计划 JSON: {plan_path}")

    # ---- 6b. 被动回收规划: 已确认分布场 → 回收区 → 下游拦截点 ----
    from .recovery import plan_recovery, recovery_to_json

    recovery = plan_recovery(
        dist,
        current_field=field,
        # 决策时刻起平流 (BA): dist 是 t0+duration 的分布 (先验为终点分布),
        # 拦截点须回答"现在位于回收区的漂浮物未来 horizon 漂到哪" —
        # 旧实现从 t0 起平流, 时间窗整体偏移 duration (时变流场下错位)
        t_start=start_unix + args.duration * 3600,
        horizon_h=min(24.0, args.duration / 2),
        conf_threshold=0.7,
        top_k=5,
        cluster_radius_km=15.0,
        # BT 证据质量标注: 仅在仿真建模了虚警 (sim_false_alarm>0) 时附每区
        # 证据强度 (相对虚警地板) — 无虚警则无地板, 不附 (逐位不变). 标注非
        # 过滤, 供专业用户人工降权贴在地板上的弱区 (BS 负结果: 稀疏真区也贴).
        evidence_observations=(
            observations if spec.p_false_alarm > 0 else None
        ),
        evidence_plans=list(result.plans) if spec.p_false_alarm > 0 else None,
        evidence_p_fa=spec.p_false_alarm if spec.p_false_alarm > 0 else None,
        evidence_sample_interval_s=30.0,
        evidence_cruise_speed_ms=spec.cruise_speed_ms,
    )
    recovery_path = out_dir / "recovery_plan.json"
    recovery_to_json(recovery, recovery_path, region_name=region.name)
    print(
        f"[6b] 被动回收规划: {recovery.n_zones} 个回收区 "
        f"(已确认质量 {recovery.confirmed_mass_fraction * 100:.1f}%), "
        f"拦截点沿流场前向平流 {recovery.meta.get('horizon_h', 0):.0f}h → {recovery_path}"
    )
    for z in recovery.zones[:3]:
        print(
            f"      区#{z.zone_id} ({z.lon:.2f}E, {z.lat:.2f}N) "
            f"质量份额 {z.mass_fraction * 100:.1f}% → 拦截点 "
            f"({z.intercept_lon:.2f}E, {z.intercept_lat:.2f}N) 漂移 {z.drift_km:.1f}km"
        )

    # ---- 6c. 源溯源 (BQ): 已确认污染反向平流逆推 → 质量加权源归因 ----
    # 默认关 (--attribute-source): 生产口径 (ERA5 风 / Stokes / 动态河流释放) 与
    # 孪生标定口径尚有差异, 未验证前不默认. 开启时用与正向预测同物理
    # (windage=0.02 + 本次风场 + Stokes) 反向积分 duration, 回溯终点在 25km 半径内
    # 对区域源清单做质量加权归因; 清单无法解释的部分如实记为 unattributed
    # (清单错误/缺源信号, 不硬归因). 诚实边界同 backtrack 模块: 无扩散项 (不可逆),
    # 可靠窗口 24-48h, 动态释放 (release_times 展布) 下 duration 回溯是近似.
    source_attribution = None
    if args.attribute_source:
        from .backtrack import attribute_confirmed_plume, attribution_to_dict

        t_decision = start_unix + args.duration * 3600
        _attr = attribute_confirmed_plume(
            dist,
            field,
            sources,
            t_end=t_decision,
            duration_h=args.duration,
            conf_threshold=0.7,
            radius_km=25.0,
            windage=0.02,
            wind_uv_fn=wind_uv_fn,
            stokes_uv_fn=stokes_uv_fn,
        )
        source_attribution = attribution_to_dict(
            _attr,
            duration_h=args.duration,
            t_end=t_decision,
            transport=(
                f"windage=0.02 + wind({wind_source}) + Stokes({stokes_source}), "
                "与正向预测同物理"
            ),
        )
        if source_attribution is not None:
            sa_path = out_dir / "source_attribution.json"
            sa_path.write_text(
                json.dumps(source_attribution, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"[6c] 源溯源: 主导 {source_attribution['dominant_source']}, "
                f"未归因 {source_attribution['unattributed'] * 100:.0f}% "
                f"({source_attribution['n_backtracked_cells']} 确认格反推) → {sa_path}"
            )
        else:
            print("[6c] 源溯源: 无已确认格 (conf≥0.7), 不落盘 source_attribution.json")

    # ---- 7. 归档本次运行 → pipeline_output/runs/<region>_<ts>/ (任务控制台) ----
    run_key = archive_run(out_dir, region.key, runs_dir=root_dir / "runs")
    print(f"[7] 运行归档: pipeline_output/runs/{run_key}/ (任务控制台可回放)")

    # ---- 7b. 提升到根 "latest" 布局 (全程成功才执行, 根目录永远自洽) ----
    promote_run_to_root(out_dir, root_dir)
    shutil.rmtree(out_dir, ignore_errors=True)  # 清理 staging
    print(f"[7b] 根 latest 布局已更新: {root_dir}")

    print("=" * 60)
    print(f"✅ 全流程闭环完成 ({region.name}), 耗时 {time.time() - t0:.1f}s")
    print("=" * 60)

    if args.json:
        run_dir = f"pipeline_output/runs/{run_key}"
        artifacts = {
            "run_dir": run_dir,
            "manifest": f"{run_dir}/run_manifest.json",
            "report_md": f"{run_dir}/pollution_report.md",
            "field_nc": f"{run_dir}/distribution_field.nc",
            "evolution_nc": f"{run_dir}/evolution.nc",
            "mission_plan": f"{run_dir}/mission_plan.json",
            "recovery_plan": f"{run_dir}/recovery_plan.json",
            "decision_trace": f"{run_dir}/decision_trace.json",
            "prior": f"{run_dir}/prior.nc",
        }
        if args.ensemble >= 2:  # 集合产物仅在启用集合时存在 (N2)
            artifacts["ensemble"] = f"{run_dir}/ensemble.nc"
        if args.attribute_source and source_attribution is not None:
            artifacts["source_attribution"] = f"{run_dir}/source_attribution.json"
        payload = {
            "status": "ok",
            "mode": "replay" if replay_mode else "simulation",
            "region": region.key,
            "run_key": run_key,
            "duration_s": round(time.time() - t0, 1),
            "artifacts": artifacts,
            "summary": {
                "n_rounds": result.n_rounds,
                "n_sorties": plan.n_sorties,
                "n_observations": len(observations),
                "total_detected": int(total_detected),
                "total_distance_km": round(result.total_distance_km, 1),
                "total_estimated": float(report.total_estimated),
                "coverage_percent": float(report.coverage_percent),
                "termination": trace.termination,
                "assimilator": args.assimilator,
                "targeter": args.targeter,
            },
            "recovery": {
                "n_zones": recovery.n_zones,
                "confirmed_mass_fraction": float(recovery.confirmed_mass_fraction),
            },
        }
        if args.attribute_source:
            # BQ: 溯源结果进 --json 摘要 (无确认格时 None, 如实)
            payload["source_attribution"] = source_attribution
        _emit_run_json(payload)


if __name__ == "__main__":
    main()
