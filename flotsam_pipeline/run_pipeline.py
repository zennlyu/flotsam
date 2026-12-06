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

# --json 运行摘要契约 (stdout 末行单行 JSON) 定义在 run_replay (E-49):
# 产出它的 _emit_run_json 也在那里, 一个 schema 值只允许一处定义.

from .adaptive_loop import run_adaptive_loop  # noqa: E402
from .drone_simulator import DroneSimulator, GroundTruthField  # noqa: E402
from .forcing_cache import default_cache_dir as forcing_cache_dir  # noqa: E402
from .hycom_currents import load_current_field  # noqa: E402
from .models import DroneSpec, MissionPlan, ReleaseSource  # noqa: E402
from .plan_io import plan_to_json  # noqa: E402
from .probability_field import build_probability_field  # noqa: E402
from .regions import get_region, list_regions  # noqa: E402
from .report import generate_report  # noqa: E402
from .run_cli import build_parser  # noqa: E402
from .run_replay import (  # noqa: E402
    _dry_run_preview,
    _emit_run_json,
    _run_offline_replay,
)
from .run_store import (  # noqa: E402
    LATEST_ARTIFACTS,
    _cleanup_stale_staging,
    archive_run,
    promote_run_to_root,
)
from .wind import get_wind_uv_fn  # noqa: E402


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
        parser.error(f"--sim-false-alarm 须 ∈ [0,1), 得到 {args.sim_false_alarm}")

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
    if not args.observations and args.assimilator == "bayes" and args.targeter == "eig":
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
        + (
            f" 仿真虚警注入 p_fa={args.sim_false_alarm}"
            if args.sim_false_alarm > 0
            else ""
        )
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
        evidence_observations=(observations if spec.p_false_alarm > 0 else None),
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
