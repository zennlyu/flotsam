"""
recovery_validation — 回收拦截有效性科学验证 (Wave BA + BB)
========================================================

回收层此前只有几何测试 (拦截点在质心下游、JSON 往返), 从未回答核心
有效性问题: **"建议的拦截点真的能比平凡基线拦截到更多漂移物吗?"**
BA 建立两条证据链:

① 孪生实验 (离线合成流场, 全确定性): 跑生产闭环 (bayes+eig) → 回收规划
   → 真值粒子从**决策时刻**前向平流 → 拦截命中率 vs 基线:
   - 随机点 (零分布, 仅水域采样, n_random 次重抽)
   - 回收区质心 (不平流 → 平流步骤的价值)
   - 先验 top-k 格平流 (不巡航 → agentic 闭环的价值)
② 真实 run 重评分: 对带 currents.nc 的归档 run, 用陆地掩码 + 决策时刻
   平流重算回收规划, 量化 BA 两个修复的幅度 (修复前 43 区中 14 个落
   陆地格; 拦截平流时间窗曾整体偏移 duration).

BB 补上 BA 预注册的公正性缺口: BA 孪生真值 = 先验采样, "先验 top-k 不
巡航"基线天然拥有真值起点的上帝视角, 对闭环不公平. BB 增加**扰动源真值
模式**: 真值从"源清单整体位移 Δ"的先验采样 (模拟源定位误差 — 模型认为
源在 A, 真实源在 A+Δ), 先验基线不再享有特权, 巡航闭环的增量价值可被
公正检验. 先验-真值错位程度用质量盒重叠诊断自证.

诚实边界:
- 孪生真值与预测仍共享同一输运物理 (同流场 + 同 windage 平流) — BB 打破
  的是**释放位置**一致性, 不是输运模型一致性; AV 式跨源输运真值
  (GLORYS vs HYCOM) 需要在线数据, 仍是后续工作.
- 命中率依赖捕获半径 R (拦截装置有效宽度) — 报告 R 扫描而非单点值.
- 随机基线只在水域采样: 陆地上的随机点无物理意义 (拦截器不能上岸).

用法:
    python -m flotsam_pipeline.recovery_validation            # 双模式 + 重评分
    python -m flotsam_pipeline.recovery_validation --twin-only
    python -m flotsam_pipeline.recovery_validation --rescore-only
    python -m flotsam_pipeline.recovery_validation --mode prior|offset|both
    python -m flotsam_pipeline.recovery_validation --truth-offset 0.3 -0.2
    python -m flotsam_pipeline.recovery_validation --out report.md
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from . import stats
from .recovery import capture_fraction
from .report import fmt_opt
from .transport import advect_particles

REPO_ROOT = Path(__file__).parent.parent


# ============================================================
# ① 拦截命中率 (核心度量)
# ============================================================

# 拦截命中率: 权威实现是 recovery.capture_fraction (同一个平面近似口径).
# 本模块只做验证消费 — 不再持有第二份公式.


def perturb_transport_field(field, amplitude_ms: float, seed: int):
    """BJ: 名义流场 + 无散度合成涡扰动 (打破孪生'同流场'循环验证).

    用途: 跨输运鲁棒性检验 — 真值用"名义+扰动"场平流, 预测/同化/拦截点
    仍用名义场, 模拟真实海洋中预报流场的系统性误差 (涡位置错/流速偏差).

    构造 (流函数法, 保证不可压缩):
        ψ_j = sin(kx_j x + φ_j)·cos(ky_j y + θ_j)
        u = −∂ψ/∂y, v = ∂ψ/∂x  →  ∇·(u,v) ≡ 0 (不人为制造汇聚/辐散)
    3 个模态, 波长 U(40,120) km (中尺度带), 随机方向/相位; 整体归一到目标
    RMS 幅值 amplitude_ms. 扰动冻结全时段 (= 系统性预报误差情景; 时变误差
    是另一情景). 陆地 NaN 位置保持不变.

    Args:
        field: CurrentField2D (名义流场)
        amplitude_ms: 扰动 RMS 速度幅值 (m/s); ≤0 返回原场 (不加扰动)
        seed: 随机相位/波长种子 (确定性复现)

    Returns:
        CurrentField2D: 扰动后的新场 (U/V 拷贝, 原场不被修改)
    """
    if amplitude_ms <= 0:
        return field
    import copy as _copy

    rng = np.random.default_rng(seed)
    pf = _copy.copy(field)
    pf.U = field.U.copy()
    pf.V = field.V.copy()
    lat0 = float(np.nanmean(field.lat))
    kmx = 111.32 * np.cos(np.deg2rad(lat0))
    X = (field.lon - field.lon[0]) * kmx
    Y = (field.lat - field.lat[0]) * 111.32
    XX, YY = np.meshgrid(X, Y)
    du = np.zeros_like(XX)
    dv = np.zeros_like(XX)
    for _ in range(3):
        L = rng.uniform(40.0, 120.0)
        k = 2 * np.pi / L
        ang = rng.uniform(0.0, 2 * np.pi)
        kx, ky = k * np.cos(ang), k * np.sin(ang)
        p1, p2 = rng.uniform(0.0, 2 * np.pi, 2)
        du += ky * np.sin(kx * XX + p1) * np.sin(ky * YY + p2)
        dv += kx * np.cos(kx * XX + p1) * np.cos(ky * YY + p2)
    rms = float(np.sqrt(np.mean(du**2 + dv**2)))
    du *= amplitude_ms / rms
    dv *= amplitude_ms / rms
    pf.U += du[None, :, :]
    pf.V += dv[None, :, :]
    return pf


# ============================================================
# ①b BB 纯函数工具: 扰动源构造 + 先验-真值错位诊断
# ============================================================
def perturb_sources(
    sources: list,
    dlon: float,
    dlat: float,
    bbox: tuple[float, float, float, float] | None = None,
) -> list:
    """名义源清单整体位移 — BB 真值构造 (源定位误差情景).

    模拟"源清单系统性错位": 模型以为释放源在 A, 真实源在 A+Δ.
    各源的 strength / n_particles 保持不变, label 加 "*" 后缀区分.

    Args:
        sources: 名义 ReleaseSource 列表
        dlon, dlat: 位移 (度)
        bbox: (lon_min, lon_max, lat_min, lat_max); 给定时校验扰动源不越界,
            越界 → ValueError (显式失败优于静默裁剪出域外真值).
    """
    from .models import ReleaseSource

    out = []
    for s in sources:
        if bbox is not None:
            lon_min, lon_max, lat_min, lat_max = bbox
            if not (
                lon_min <= s.lon + dlon <= lon_max
                and lat_min <= s.lat + dlat <= lat_max
            ):
                raise ValueError(
                    f"扰动源 {s.label!r} 移出区域 bbox: "
                    f"({s.lon + dlon:.2f}, {s.lat + dlat:.2f}) "
                    f"不在 [{lon_min}, {lon_max}]x[{lat_min}, {lat_max}]"
                )
        out.append(
            ReleaseSource(
                lon=s.lon + dlon,
                lat=s.lat + dlat,
                strength=s.strength,
                n_particles=s.n_particles,
                label=s.label + "*",
            )
        )
    return out


def prior_truth_overlap(
    pf,
    lons: np.ndarray,
    lats: np.ndarray,
    mass_qs: tuple[float, ...] = (0.70, 0.90),
) -> dict:
    """先验-真值错位诊断: 真值粒子落入先验质量盒的份额.

    公正性自证: 份额高 → 先验基线仍部分享有上帝视角 (真值本就在先验
    高概率区); 份额低 → 先验真的错了, 闭环与基线的比较是公正的.

    Returns:
        {"mass_box_70": float, "mass_box_90": float}
    """
    from .crosssource_loop import assign_cells, hit_rate_in_mass_box

    tc = assign_cells(pf.lon, pf.lat, np.asarray(lons), np.asarray(lats))
    return {
        f"mass_box_{int(q * 100)}": hit_rate_in_mass_box(pf.prob, tc, q)
        for q in mass_qs
    }


# ============================================================
# ② 孪生实验 (离线合成场, 生产闭环 + 真值前向平流评分)
# ============================================================
def run_twin_experiment(
    region_key: str = "yangtze",
    duration_h: float = 24.0,
    rounds: int = 3,
    horizon_h: float = 12.0,
    radii_km: tuple[float, ...] = (2.5, 5.0, 10.0, 15.0),
    n_truth: int = 8000,
    seed: int = 7,
    n_random: int = 200,
    truth_source_offset_deg: tuple[float, float] | None = None,
    exploration: bool = True,
    mass_coverage: float = 1.0,
    prior_robustness: float = 0.1,
    swath_scale_nondetect: bool = True,
    conserve_kernel_mass: bool = True,
    n_drones: int = 2,
    expected_interception: bool = False,
    value_cost_ratio: float | None = None,
    attribute_source: bool = False,
    truth_transport_error_ms: float = 0.0,
    truth_transport_error_seed: int = 101,
    truth_transport_error_prediction: bool = False,
    sensor_false_alarm: float = 0.0,
    false_alarm_robust_explore: bool = False,
    return_artifacts: bool = False,
    verbose: bool = True,
) -> dict:
    """生产闭环 (bayes+eig) → 回收规划 → 真值平流 → 命中率 vs 基线.

    全确定性 (固定种子, 离线合成流场): 同输入逐位复现.

    Args:
        truth_source_offset_deg: None = BA 口径, 真值从名义先验采样
            (验证回收链条; 先验基线享有上帝视角, 比较对闭环不公平).
            (dlon, dlat) = BB 口径, 真值从"源清单整体位移"的扰动先验采样
            (源定位误差情景; 先验基线不再享有特权, 公正检验闭环增量价值).
        exploration: True (默认, BC) = 零检出轮触发源假设探索 — 真值在
            先验支撑之外时脱离失明; False = BB 口径的纯开发闭环 (A/B 对照).
        mass_coverage: 回收区累计质量覆盖目标 (BD 截断策略); 1.0 = 旧行为
            (取满 top_k, 含近零质量填充区). 截断幅度自证于回收 meta.
        prior_robustness: 同化 ε-污染系数 (BD, 默认 0.1 = 生产口径);
            0 = 纯模型先验 (旧行为). >0 时与先验矛盾的稀疏检出不被当
            虚警丢弃 — 先验模型误差下的定位稳健化.
        swath_scale_nondetect: 幅宽尺度负证据 (BE, 默认 True = 生产口径);
            False = 旧行为 (整格负证据). True = 未检出似然按航迹实际覆盖
            份额稀释 — 检出格不再被后续无关航次压低, 虚警证伪变为密扫
            几何问题.
        conserve_kernel_mass: 检出核证据守恒 (BE, 默认 True = 生产口径);
            True = 检出高斯核窗口内归一, 修复窄核对粗网格的证据蒸发
            (检出点偏离格中心时). False = 旧行为.
        n_drones: 蜂群规模 (BF, 默认 2 = 生产口径). 每轮并行架次数;
            总架次预算 = n_drones × rounds. 蜂群规模剂量-响应用: 匹配
            总架次下比较 2×6 vs 4×3 vs 6×2 (并行搜索 vs 序贯确认的权衡).
        expected_interception: BH 开关 (默认 False, 测试保持快速). True =
            plan_recovery 额外从同化后验采样粒子前向平流, 产出"前 k 个拦截
            点 × 捕获半径"的期望捕获份额 (无需真值). 孪生中与真值命中率
            对照 → 标定该生产代理的相关性/偏差 (成本-拦截权衡曲线自证).
        value_cost_ratio: BP 成本模型 (默认 None = 不计算, 逐位不变). 给定
            rho = V/c (>0, 无量纲) 且 expected_interception=True 时, 对每个捕获
            半径把 BH 曲线转成最优部署数 k*, 记入 recovery.meta["asset_recommendation"].
            报告 BH 节另对 rho 扫描展示部署规则 (无需本参数).
        attribute_source: BQ 源溯源开关 (默认 False = 不计算, 逐位不变). True =
            闭环定位后, 把已确认污染格沿流场**反向平流逆推** duration_h (与正向
            预测同物理 windage=0.02+气候风), 对区域源清单做质量加权归因, 记入
            out["source_attribution"] 与 meta — 即用户目标"自动溯源". 预验证:
            错位源孪生真羽流格反推到真源中位 ≈18km. 注意: 它**不**用作残留假区
            过滤器 (多源 + 反向 ~30km 不确定度 → 真区也会远离某源, 一致性判据
            会误删真区, 见 BQ 诚实边界).
        truth_transport_error_ms: BJ 跨输运鲁棒性开关 (默认 0 = 名义流场,
            与历史波次逐位一致). >0 = 真值从决策时刻的前向平流改用"名义流场
            + 无散度合成涡扰动 (RMS 幅值 = 本参数, m/s)" — 预测/同化/拦截点
            仍用名义场, 只打破回收阶段的输运一致性, 模拟预报流场系统性误差.
            巡航观测不受影响 (真值在决策时刻冻结) — 隔离的是 mobility 预测.
        truth_transport_error_seed: BJ 扰动实现的随机种子 (波长/方向/相位);
            同种子逐位复现, 不同种子 = 不同误差实现 (剂量-响应的重抽样).
        truth_transport_error_prediction: BK 开关 (默认 False = BJ 口径, 只打破
            回收阶段输运一致性). True = 扰动同时作用于**真值生成**(源→决策时刻
            的预测窗口平流) — 即"现实海洋全程用扰动输运, 预报用名义场"的更现实
            情景: 先验对决策时刻分布的预测本身就是错的, 检验 agentic 巡航+同化
            能否在错误先验下仍完成定位 (比 BJ 更根本的失效模式). 两窗口用同一
            扰动实现 (同参数确定性). 仅在 offset 口径 (truth_source_offset_deg
            非 None) 下生效 — BA 口径真值直接从名义先验采样, 无独立真值输运.
        sensor_false_alarm: BL 虚警鲁棒性开关 (默认 0.0 = 与历史波次逐位一致,
            不注入虚警). >0 = 无人机仿真器按此概率注入与真检出不可区分的虚警
            (白浪/阴影/藻类误判), 同时把同化层与 EIG 规划层的 p_false_alarm 都
            校准到该值 (三层匹配) — 检验"贝叶斯虚警模型在真实虚警下是否仍正确
            定位与回收". 历史孪生 (BA-BK) 均 p_false_alarm=0.0, 虚警鲁棒性只建模
            未测试; 本参数填补该缺口 (用户假阳性关切的核心).
        false_alarm_robust_explore: BM 修复开关 (默认 False = BL 失效行为). True =
            探索触发改为虚警鲁棒判据 (零检出 **或** 已确认格无优势簇 → 探索), 修复
            BL 发现的'虚警致盲探索'假阳性. 与 sensor_false_alarm 正交: 前者注入虚警,
            后者修复探索触发. BM 验证须开启本参数并重跑 BL 剂量-响应.
        return_artifacts: 诊断钩子 (默认 False, 不影响任何既有返回字段). True =
            在返回 dict 附加 `_artifacts` = {dist (后验场), zones_raw (每区
            n_cells/mass_fraction/confidence/cells), truth_lon/truth_lat (决策时刻
            真值粒子)} — 供 BN 假区形态诊断, 不参与生产/报告路径.

    Returns:
        dict: region / duration_h / horizon_h / n_zones / beached /
              convergence / hit_rates[R] = {plan, centroid, prior_top,
              random_mean, random_p95} / meta (含 truth_mode /
              prior_truth_overlap 错位诊断 / exploration 自证)
    """
    from .bayes_assimilation import assimilate_bayesian
    from .drone_simulator import DroneSimulator, GroundTruthField
    from .eig_planner import select_eig_targets
    from .adaptive_loop import run_adaptive_loop
    from .hycom_currents import load_current_field
    from .models import DroneSpec
    from .probability_field import build_probability_field
    from .recovery import advect_endpoints, _water_mask_from_field, plan_recovery
    from .regions import get_region
    from .wind_climate import climate_wind_u_v

    if n_drones < 1:
        raise ValueError(f"n_drones 须 ≥1, 得到 {n_drones}")

    region = get_region(region_key)
    field, src_used = load_current_field(source="ecco", bbox=region.bbox)
    t0 = float(field.time[0])
    if verbose:
        print(f"[twin] 流场: {src_used} {field.U.shape}, t0={t0:.0f}")

    # BJ/BK: 真值输运误差场 (确定性, 同参数逐位复现). A<=0 → 原场.
    # BJ (prediction=False): 仅回收平流用; BK (prediction=True): 真值生成
    # (预测窗口) 与回收平流都用同一实现 — "现实全程扰动输运, 预报名义场".
    truth_transport_field = (
        perturb_transport_field(
            field, truth_transport_error_ms, truth_transport_error_seed
        )
        if truth_transport_error_ms > 0
        else field
    )

    # ---- 先验 (与生产同物理: windage 2% + 气候态风) ----
    pf = build_probability_field(
        field,
        region.sources,
        duration_h=duration_h,
        grid_res_deg=0.1,
        bbox=region.bbox,
        windage=0.02,
        wind_uv_fn=climate_wind_u_v,
    )
    if verbose:
        print(f"[twin] 先验: {pf.nlat}x{pf.nlon}, 非零格 {(pf.prob > 0).sum()}")

    # ---- 真值 ----
    # BA 口径 (offset=None): 从名义先验采样 — 验证回收链条, 但先验 top-k
    #   基线拥有真值起点的上帝视角, 对闭环不公平 (BA 报告已如实记录).
    # BB 口径 (offset=(dlon, dlat)): 真值从"源清单整体位移 Δ"的扰动先验
    #   采样 — 模拟源定位误差. 输运物理与名义先验完全相同 (同流场/同
    #   windage), 只有释放位置不同; 先验基线不再享有特权.
    if truth_source_offset_deg is None:
        truth_mode = "prior_sample"
        offset_km = None
        gt = GroundTruthField.from_probability_field(pf, n_particles=n_truth, seed=seed)
    else:
        dlon, dlat = (
            float(truth_source_offset_deg[0]),
            float(truth_source_offset_deg[1]),
        )
        lat0 = float(np.mean(region.bbox[2:]))
        offset_km = float(
            np.hypot(dlon * 111.32 * np.cos(np.deg2rad(lat0)), dlat * 111.32)
        )
        perturbed = perturb_sources(region.sources, dlon, dlat, bbox=region.bbox)
        # BK: truth_transport_error_prediction=True 时真值生成也用扰动输运场 —
        #     先验对决策时刻分布的预测本身就是错的 (比 BJ 更根本的失效模式).
        pf_truth = build_probability_field(
            truth_transport_field if truth_transport_error_prediction else field,
            perturbed,
            duration_h=duration_h,
            grid_res_deg=0.1,
            bbox=region.bbox,
            windage=0.02,
            wind_uv_fn=climate_wind_u_v,
        )
        truth_mode = "offset_source"
        gt = GroundTruthField.from_probability_field(
            pf_truth, n_particles=n_truth, seed=seed
        )
        if verbose:
            print(
                f"[twin] BB 扰动源 (Δ={dlon:+.2f}°, {dlat:+.2f}°): "
                f"扰动先验非零格 {(pf_truth.prob > 0).sum()}"
            )

    # 先验-真值错位诊断 (公正性自证: 真值落在名义先验质量盒内的份额)
    overlap = prior_truth_overlap(pf, gt.lons, gt.lats)
    if verbose:
        print(
            f"[twin] 先验-真值错位: 70% 质量盒覆盖真值 "
            f"{overlap['mass_box_70'] * 100:.1f}%, "
            f"90% 盒 {overlap['mass_box_90'] * 100:.1f}%"
        )

    # ---- 生产闭环 (bayes + eig, 与 run_pipeline 默认一致) ----
    spec = DroneSpec(
        n_drones=n_drones,
        p_detect=0.75,
        p_false_alarm=sensor_false_alarm,
        range_km=360.0,
        cruise_speed_ms=20.0,
        max_wind_ms=12.0,
        endurance_h=3.0,
        swath_width_m=500.0,
        base_lon=region.base_lon,
        base_lat=region.base_lat,
    )

    def assimilate_fn(prior, obs, all_plans, drone_spec):
        return assimilate_bayesian(
            prior,
            obs,
            plan=all_plans,
            swath_width_m=drone_spec.swath_width_m,
            p_detect=drone_spec.p_detect,
            p_false_alarm=drone_spec.p_false_alarm or 0.05,
            prior_robustness=prior_robustness,
            swath_scale_nondetect=swath_scale_nondetect,
            conserve_kernel_mass=conserve_kernel_mass,
        )

    def target_fn(d, k):
        # BL: EIG 的 p_false_alarm 与注入率匹配 (0 → 生产默认 0.05, 保持
        # 历史波次逐位一致); 正剂量下规划层校准到真实虚警率, 三层一致.
        return select_eig_targets(
            d, top_k=k, p_detect=0.75, p_false_alarm=sensor_false_alarm or 0.05
        )

    # ---- 探索机制 (BC): 零检出轮 → 源假设探索; 与预测同物理 ----
    explore_fn = None
    if exploration:
        from .exploration import make_source_hypothesis_explorer

        explore_fn = make_source_hypothesis_explorer(
            field,
            region.sources,
            duration_h=duration_h,
            bbox=region.bbox,
            grid_res_deg=0.1,
            windage=0.02,
            wind_uv_fn=climate_wind_u_v,
        )

    sim = DroneSimulator(gt, spec, wind_uv_fn=climate_wind_u_v)
    result = run_adaptive_loop(
        pf,
        spec,
        executor=sim,
        t_start=t0,
        max_rounds=rounds,
        conf_target=0.7,
        mass_target=0.95,
        top_k=30,
        cluster_radius_km=15.0,
        round_interval_h=3.0,
        assimilate_fn=assimilate_fn,
        target_fn=target_fn,
        explore_fn=explore_fn,
        explore_false_alarm_robust=false_alarm_robust_explore,
    )
    converged = bool(result.rounds[-1].converged) if result.rounds else False
    n_explored_rounds = sum(1 for r in result.rounds if r.explored)
    # BF 成本自证: 总架次与总航程 (蜂群规模剂量-响应的成本口径)
    total_sorties = sum(r.n_sorties for r in result.rounds)
    total_flight_km = float(sum(r.distance_km for r in result.rounds))
    # BL 自证: 仿真器实际注入的虚警条数 (与真检出同契约, 下游不可区分)
    n_false_alarms = int(sim.n_false_alarms)
    if verbose:
        print(
            f"[twin] 闭环: {result.n_rounds} 轮, "
            f"{len(result.observations)} 观测, 收敛 {converged}"
            + (f", 探索轮 {n_explored_rounds}" if exploration else "")
        )

    # ---- 回收规划 (BA 语义: 决策时刻起平流 + 陆地掩码) ----
    t_decision = t0 + duration_h * 3600
    recovery = plan_recovery(
        result.dist,
        current_field=field,
        t_start=t_decision,
        horizon_h=horizon_h,
        conf_threshold=0.7,
        top_k=5,
        cluster_radius_km=15.0,
        mass_coverage=mass_coverage,
        expected_interception=expected_interception,
        value_cost_ratio=value_cost_ratio,
        # BT 证据质量标注: 仅在有虚警 (sensor_false_alarm>0) 时附证据强度 —
        # 无虚警则无"地板", 标注无意义 (不附, 逐位不变).
        evidence_observations=result.observations if sensor_false_alarm > 0 else None,
        evidence_plans=list(result.plans) if sensor_false_alarm > 0 else None,
        evidence_p_fa=sensor_false_alarm if sensor_false_alarm > 0 else None,
        evidence_sample_interval_s=30.0,
        evidence_cruise_speed_ms=spec.cruise_speed_ms,
    )
    zones = recovery.zones
    if verbose:
        print(
            f"[twin] 回收: {len(zones)} 区, 搁浅质量 "
            f"{recovery.meta.get('beached_mass_fraction', 0) * 100:.1f}%"
        )

    # ---- BQ: 源溯源 (反向平流逆推, 默认关闭逐位不变) ----
    # 已确认污染格 → 反向积分 duration_h (与正向预测同物理) → 质量加权归因.
    # 只在 attribute_source=True 时计算并注入键; False 时不产生任何字段.
    source_attribution = None
    if attribute_source:
        from .backtrack import attribute_confirmed_plume

        _attr = attribute_confirmed_plume(
            result.dist,
            field,
            region.sources,
            t_decision,
            duration_h,
            conf_threshold=0.7,
            radius_km=25.0,
            windage=0.02,
            wind_uv_fn=climate_wind_u_v,
        )
        if _attr is not None:
            source_attribution = {
                "source_labels": list(_attr.source_labels),
                "fractions": [float(f) for f in _attr.fractions],
                "unattributed": float(_attr.unattributed),
                "dominant_source": _attr.dominant_source,
                "radius_km": float(_attr.radius_km),
                "n_backtracked_cells": int(_attr.n_points),
                "duration_h": float(duration_h),
                "transport": "windage=0.02 + climate wind (与正向预测同物理)",
            }
        if verbose:
            if source_attribution is not None:
                print(
                    f"[twin] 溯源: 主导 {source_attribution['dominant_source']}, "
                    f"未归因 {source_attribution['unattributed'] * 100:.0f}% "
                    f"({source_attribution['n_backtracked_cells']} 确认格反推)"
                )
            else:
                print("[twin] 溯源: 无已确认格, 跳过")

    # ---- 真值从决策时刻前向平流 ----
    # BJ/BK: truth_transport_error_ms>0 时真值用扰动输运场平流 (预测/同化/拦截
    #     点仍用名义场). BJ 只打破回收阶段; BK 另在真值生成处打破预测窗口.
    traj_lon, traj_lat = advect_particles(
        truth_transport_field,
        gt.lons,
        gt.lats,
        t_decision,
        horizon_h,
        windage=0.02,
        wind_uv_fn=climate_wind_u_v,
        trajectories=True,
    )

    # ---- 基线点集 ----
    pts_plan = [(z.intercept_lon, z.intercept_lat) for z in zones]
    pts_cent = [(z.lon, z.lat) for z in zones]

    # 先验 top-k (不巡航基线): 贪心选 5 个相隔 ≥15km 的先验峰, 决策时刻平流
    from .mission_planner import haversine_km

    order = np.argsort(-pf.prob.ravel())
    peaks: list[tuple[float, float]] = []
    for idx in order:
        if len(peaks) >= 5:
            break
        yi, xi = divmod(int(idx), pf.nlon)
        if pf.prob[yi, xi] <= 0:
            break
        cand = (float(pf.lon[xi]), float(pf.lat[yi]))
        if all(haversine_km(cand[0], cand[1], p[0], p[1]) > 15.0 for p in peaks):
            peaks.append(cand)
    pts_prior = advect_endpoints(field, peaks, t_decision, horizon_h) if peaks else []

    # 随机零分布: 仅水域 (dist 网格的水域格中心), n_random 次重抽 k 点
    k = max(len(zones), 1)
    water_mask = _water_mask_from_field(field, pf.lon, pf.lat)
    wy, wx = np.where(water_mask)
    rng = np.random.default_rng(seed + 100)
    null_rates = {r: [] for r in radii_km}
    if len(wy) > 0:
        for _ in range(n_random):
            pick = rng.integers(0, len(wy), size=k)
            pts = [(float(pf.lon[wx[i]]), float(pf.lat[wy[i]])) for i in pick]
            for r in radii_km:
                null_rates[r].append(capture_fraction(traj_lon, traj_lat, pts, r))

    hit_rates = {}
    for r in radii_km:
        nr = np.array(null_rates[r]) if null_rates[r] else np.array([0.0])
        hit_rates[f"R={r}km"] = {
            "plan": capture_fraction(traj_lon, traj_lat, pts_plan, r),
            "centroid": capture_fraction(traj_lon, traj_lat, pts_cent, r),
            "prior_top": capture_fraction(traj_lon, traj_lat, pts_prior, r),
            "random_mean": float(nr.mean()),
            "random_p95": float(np.percentile(nr, 95)),
        }

    # BH 标定: 后验期望拦截的真值对照 (同 k、同 R 的真值捕获份额) —
    # 与 expected_interception_tradeoff 逐格对齐, 报告里算相关性/偏差
    ei_tradeoff = recovery.meta.get("expected_interception_tradeoff", [])
    ei_truth = []
    if expected_interception and ei_tradeoff:
        for entry in ei_tradeoff:
            k = int(entry["k"])
            pts_k = pts_plan[:k]
            ei_truth.append(
                {
                    "k": k,
                    "capture": {
                        key: capture_fraction(
                            traj_lon, traj_lat, pts_k, float(key[:-2])
                        )
                        for key in entry["capture"]
                    },
                }
            )

    # BE 自证: 逐检出格的后验存在概率 (预注册判据: 检出格 p≥0.5 —
    # BD 诚实边界是检出格被后续未检出压低到 ~0.1, 修复须在此可查)
    p_post = result.dist.meta.get("posterior_presence_prob")
    detection_cell_presence = []
    if p_post is not None:
        seen: set[tuple[int, int]] = set()
        for o in result.observations:
            if o.count <= 0:
                continue
            xi = int(np.clip(np.argmin(np.abs(pf.lon - o.lon)), 0, pf.nlon - 1))
            yi = int(np.clip(np.argmin(np.abs(pf.lat - o.lat)), 0, pf.nlat - 1))
            if (yi, xi) in seen:
                continue
            seen.add((yi, xi))
            detection_cell_presence.append(
                {
                    "lon": float(o.lon),
                    "lat": float(o.lat),
                    "count": int(o.count),
                    "p_presence": float(p_post[yi, xi]),
                }
            )

    out = {
        "region": region_key,
        "duration_h": duration_h,
        "horizon_h": horizon_h,
        "max_rounds": rounds,
        "n_rounds": result.n_rounds,
        "converged": converged,
        "n_observations": len(result.observations),
        "n_explored_rounds": n_explored_rounds,
        "total_sorties": total_sorties,
        "total_flight_km": total_flight_km,
        "n_false_alarms": n_false_alarms,
        "n_zones": len(zones),
        "beached_mass_fraction": recovery.meta.get("beached_mass_fraction", 0.0),
        "n_land_cells_excluded": recovery.meta.get("n_land_cells_excluded", 0),
        "zones": [
            {
                "zone_id": z.zone_id,
                "lon": z.lon,
                "lat": z.lat,
                "intercept_lon": z.intercept_lon,
                "intercept_lat": z.intercept_lat,
                "drift_km": z.drift_km,
                "mass_fraction": z.mass_fraction,
            }
            for z in zones
        ],
        "hit_rates": hit_rates,
        "expected_interception_tradeoff": ei_tradeoff,
        "expected_interception_truth": ei_truth,
        "detection_cell_presence": detection_cell_presence,
        "meta": {
            "n_truth": n_truth,
            "seed": seed,
            "n_random": n_random,
            "assimilator": "bayes",
            "targeter": "eig",
            "truth_mode": truth_mode,
            "truth_source_offset_deg": (
                [float(truth_source_offset_deg[0]), float(truth_source_offset_deg[1])]
                if truth_source_offset_deg is not None
                else None
            ),
            "truth_source_offset_km": offset_km,
            "prior_truth_overlap": overlap,
            "truth_transport": "windage=0.02 + climate wind, eddy=0 (确定性路径)",
            "truth_transport_error_ms": truth_transport_error_ms,
            "truth_transport_error_seed": (
                truth_transport_error_seed if truth_transport_error_ms > 0 else None
            ),
            "truth_transport_error_prediction": (
                truth_transport_error_prediction
                if truth_transport_error_ms > 0
                else False
            ),
            "sensor_p_detect": 0.75,
            "sensor_false_alarm": sensor_false_alarm,
            "sensor_false_alarm_assimilated": sensor_false_alarm or 0.05,
            "n_false_alarms_injected": n_false_alarms,
            "false_alarm_robust_explore": false_alarm_robust_explore,
            "exploration": "source_hypothesis" if exploration else "none",
            "mass_coverage": mass_coverage,
            "prior_robustness": prior_robustness,
            "swath_scale_nondetect": swath_scale_nondetect,
            "conserve_kernel_mass": conserve_kernel_mass,
            "n_drones": n_drones,
            "expected_interception": expected_interception,
            "expected_interception_particles": recovery.meta.get(
                "expected_interception_particles", 0
            ),
            "expected_interception_transport": (
                "后验采样 windage=0 + eddy=0 (与拦截点同口径)"
                if expected_interception
                else "off"
            ),
            "value_cost_ratio": value_cost_ratio,
            "asset_recommendation": recovery.meta.get("asset_recommendation"),
            "explorer": (
                explore_fn.explorer_meta() if explore_fn is not None else None
            ),
        },
    }
    # BT 证据质量标注: 仅在虚警口径 (sensor_false_alarm>0) 下由 plan_recovery
    # 产出; 无虚警则无该键 (逐位不变). 供报告展示每区证据强度 (相对虚警地板).
    if "zone_evidence" in recovery.meta:
        out["zone_evidence"] = recovery.meta["zone_evidence"]
    if return_artifacts:
        # BN 诊断钩子 (默认关闭): 附加后验场/每区形态/决策时刻真值粒子,
        # 供假区形态分析. 不改变任何既有返回字段.
        out["_artifacts"] = {
            "dist": result.dist,
            "zones_raw": [
                {
                    "zone_id": z.zone_id,
                    "lon": z.lon,
                    "lat": z.lat,
                    "mass_fraction": z.mass_fraction,
                    "confidence": z.confidence,
                    "n_cells": z.n_cells,
                }
                for z in zones
            ],
            "truth_lon": np.asarray(gt.lons),
            "truth_lat": np.asarray(gt.lats),
            "observations": result.observations,
            # BS 诊断: 各轮任务计划 (含架次航点), 供"逐格巡航努力"计算 —
            # 检出率 = 检出事件 / 采样努力, 检验真假区努力是否不同.
            "plans": list(result.plans),
            "t0": t0,
            "round_interval_h": 3.0,
        }
    if attribute_source:
        # BQ: 仅在开关打开时注入键 (关闭时与历史波次逐位一致, 无该键)
        out["source_attribution"] = source_attribution
        out["meta"]["source_attribution"] = source_attribution
    return out


# ============================================================
# ③ 真实 run 重评分 (陆地掩码 + 决策时刻平流的修复幅度)
# ============================================================
def rescore_archived_runs(runs_dir: str | Path | None = None) -> list[dict]:
    """对带 currents.nc 的归档 run 重算回收规划, 量化 BA 修复幅度.

    每个 run 报告: 旧计划陆地格区数 / 新计划陆地格区数 (应为 0) /
    搁浅质量份额 / 存活区拦截点位移 (旧 t0 平流 vs 新决策时刻平流).
    """
    import xarray as xr

    from .hycom_currents import load_current_field_nc
    from .models import DistributionField
    from .mission_planner import haversine_km
    from .recovery import plan_recovery

    if runs_dir is None:
        runs_dir = REPO_ROOT / "pipeline_output" / "runs"
    runs_dir = Path(runs_dir)

    rows = []
    for run in sorted(runs_dir.iterdir()):
        needed = ["recovery_plan.json", "currents.nc", "distribution_field.nc"]
        if not all((run / f).exists() for f in needed):
            continue
        field = load_current_field_nc(run / "currents.nc")
        t0 = float(field.time[0])

        # duration 从 evolution.nc 推断 (time 坐标 = 预测起点起的小时数)
        duration_h = 48.0
        evo_path = run / "evolution.nc"
        if evo_path.exists():
            evo = xr.open_dataset(evo_path)
            if "time" in evo.coords and evo["time"].size > 0:
                duration_h = float(evo["time"].values[-1])

        ds = xr.open_dataset(run / "distribution_field.nc")
        dist = DistributionField(
            lon=np.asarray(ds["lon"].values),
            lat=np.asarray(ds["lat"].values),
            density=np.asarray(ds["plastic_density"].values),
            confidence=np.asarray(ds["confidence"].values),
        )

        old = json.loads((run / "recovery_plan.json").read_text())
        old_zones = old.get("zones", [])
        horizon = float(old.get("meta", {}).get("horizon_h", 12.0))

        # 旧计划的陆地格区 (最近邻 NaN 判定)
        cf = xr.open_dataset(run / "currents.nc")
        n_land_old = 0
        for z in old_zones:
            yi = int(np.argmin(np.abs(cf["lat"].values - z["lat"])))
            xi = int(np.argmin(np.abs(cf["lon"].values - z["lon"])))
            if np.isnan(float(cf["U"].isel(time=0, lat=yi, lon=xi).values)):
                n_land_old += 1

        # 新计划: 决策时刻平流 + 陆地掩码
        new = plan_recovery(
            dist,
            current_field=field,
            t_start=t0 + duration_h * 3600,
            horizon_h=horizon,
            conf_threshold=0.7,
            top_k=5,
            cluster_radius_km=15.0,
        )

        # 存活区 (新旧都有的, 按质心匹配 ≤5km) 拦截点位移
        shifts = []
        for nz in new.zones:
            for oz in old_zones:
                if haversine_km(nz.lon, nz.lat, oz["lon"], oz["lat"]) <= 5.0:
                    shifts.append(
                        haversine_km(
                            nz.intercept_lon,
                            nz.intercept_lat,
                            oz["intercept_lon"],
                            oz["intercept_lat"],
                        )
                    )
                    break

        rows.append(
            {
                "run": run.name,
                "duration_h": duration_h,
                "horizon_h": horizon,
                "n_zones_old": len(old_zones),
                "n_land_zones_old": n_land_old,
                "n_zones_new": new.n_zones,
                "beached_mass_fraction": new.meta.get("beached_mass_fraction", 0.0),
                "n_land_cells_excluded": new.meta.get("n_land_cells_excluded", 0),
                "intercept_shift_km_max": max(shifts) if shifts else 0.0,
                "intercept_shift_km_mean": (float(np.mean(shifts)) if shifts else 0.0),
            }
        )
    return rows


# ============================================================
# ④ 报告 + CLI
# ============================================================


def _pin_validation_field() -> str:
    """BV: 报告孪生固定用**确定性合成样例场** (与测试同口径, 逐位可复现).

    背景 (BV 查明的可复现性缺口): run_twin_experiment → load_current_field
    (source="ecco") 在本地存在 aligned_currents_2d.nc (真实 ECCO 气候态,
    gitignore, 非入库) 时会静默改读它 — 同一份代码在"有/无真实 ECCO 场"的
    机器上生成出**数字不同**的报告 (本地真实场口径 vs 测试合成场口径), 报告
    不可复现. 孪生的文档承诺本就是"离线合成场, 同输入逐位复现", 此函数把该
    承诺落实为报告的默认行为.

    规则: 显式 FLOTSAM_ECCO_NC 优先 (不覆盖, 需要真实 ECCO 口径者可手动指向
    它); 否则生成(若缺)并指向确定性合成样例场 sample_data.generate_sample_data
    (无随机, 逐位可复现, 与 test_wave_* 同口径).

    Returns: 最终生效的流场 NetCDF 路径.
    """
    if os.environ.get("FLOTSAM_ECCO_NC") is not None:
        return os.environ["FLOTSAM_ECCO_NC"]
    from .sample_data import generate_sample_data

    sample_nc = REPO_ROOT / "simulation_output" / "validation_sample_field.nc"
    if not sample_nc.exists():
        generate_sample_data(sample_nc, verbose=False)
    os.environ["FLOTSAM_ECCO_NC"] = str(sample_nc)
    return str(sample_nc)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="回收拦截有效性验证 (BA+BB+BC+BD+BE+BF+BH+BJ+BK+BL+BM): 孪生实验 (双真值口径 + 源假设探索 + 观测几何诚实化 + 蜂群规模剂量-响应 + 后验期望拦截 + 跨输运鲁棒性 + 虚警×错误先验及其修复) + 真实 run 重评分"
    )
    parser.add_argument("--twin-only", action="store_true", help="只跑孪生实验")
    parser.add_argument(
        "--rescore-only", action="store_true", help="只跑真实 run 重评分"
    )
    parser.add_argument(
        "--mode",
        choices=["prior", "offset", "both"],
        default="both",
        help="孪生真值口径: prior=先验采样(BA), offset=扰动源(BB), both=两者",
    )
    parser.add_argument(
        "--truth-offset",
        nargs=2,
        type=float,
        action="append",
        metavar=("DLON", "DLAT"),
        help="offset 口径的源清单位移 (度), 可重复指定多个情景; "
        "默认三个情景: 0.1 -0.07 (~12km, 3 轮), 0.3 -0.2 (~36km, 3 轮), "
        "0.3 -0.2 (~36km, 6 轮 — BC 盲区预算, 剂量-响应见 CHANGELOG)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="自定义 --truth-offset 情景的闭环轮数预算 (默认情景用预注册预算)",
    )
    parser.add_argument(
        "--no-exploration",
        action="store_true",
        help="关闭源假设探索 (BB 纯开发对照口径; 默认启用, BC)",
    )
    parser.add_argument(
        "--no-swarm-dose-response",
        action="store_true",
        help="关闭 BF 蜂群规模剂量-响应节 (默认在 offset 口径下跑 2×6/4×3/6×2)",
    )
    parser.add_argument(
        "--no-bh",
        action="store_true",
        help="关闭 BH 后验期望拦截节 (默认在 Δ36km 口径下跑一次成本-拦截权衡标定)",
    )
    parser.add_argument(
        "--no-bj",
        action="store_true",
        help="关闭 BJ 跨输运鲁棒性节 (默认跑 A=0/0.10/0.20 m/s 剂量-响应)",
    )
    parser.add_argument(
        "--no-bk",
        action="store_true",
        help="关闭 BK 预测窗口输运误差节 (默认跑 A=0.10/0.20 m/s, 与 BJ 同节)",
    )
    parser.add_argument(
        "--no-bl",
        action="store_true",
        help="关闭 BL 虚警×错误先验节 (默认跑 p_fa=0/0.05/0.10/0.20 剂量-响应)",
    )
    parser.add_argument(
        "--no-bm",
        action="store_true",
        help="关闭 BM 虚警鲁棒探索触发节 (默认跑修复后 p_fa 剂量-响应, 与 BL 对照)",
    )
    parser.add_argument(
        "--no-bq",
        action="store_true",
        help="关闭 BQ 反向平流逆推源溯源节 (默认跑 清单正确/错位 两口径 attribute_source)",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "pipeline_output" / "recovery_validation_report.md"),
        help="报告输出路径",
    )
    parser.add_argument("--region", default="yangtze")
    parser.add_argument("--duration", type=float, default=24.0)
    parser.add_argument("--horizon", type=float, default=12.0)
    args = parser.parse_args()

    # BV: 报告孪生固定用确定性合成样例场 (见 _pin_validation_field).
    _pin_validation_field()

    twin = None
    twin_offsets = None
    twin_swarms = None
    twin_bh = None
    twin_bj = None
    twin_bk = None
    twin_bl = None
    twin_bm = None
    twin_bq = None
    rescore = None
    if not args.rescore_only:
        common = dict(
            region_key=args.region,
            duration_h=args.duration,
            horizon_h=args.horizon,
        )
        if args.mode in ("prior", "both"):
            twin = run_twin_experiment(**common, exploration=not args.no_exploration)
        if args.mode in ("offset", "both"):
            if args.truth_offset:
                scenarios = [(o[0], o[1], args.rounds) for o in args.truth_offset]
            else:
                # 预注册情景 (offset, 轮数预算): Δ12km 沿用 BB 预算保持可比;
                # Δ36km 双预算展示剂量-响应 (3 轮失明 → 6 轮脱离, BC 证据)
                scenarios = [
                    (0.1, -0.07, 3),
                    (0.3, -0.2, 3),
                    (0.3, -0.2, 6),
                ]
            twin_offsets = [
                run_twin_experiment(
                    **common,
                    rounds=sc_rounds,
                    truth_source_offset_deg=(dlon, dlat),
                    exploration=not args.no_exploration,
                )
                for dlon, dlat, sc_rounds in scenarios
            ]
            if not args.no_swarm_dose_response:
                # BF 预注册: Δ36km 错位源, 匹配 ~12 架次, 只改蜂群形态
                # (机数×轮数). H_parallel vs H_sequential 的公正对照.
                swarm_shapes = [(2, 6), (4, 3), (6, 2)]
                twin_swarms = [
                    run_twin_experiment(
                        **common,
                        rounds=rd,
                        n_drones=nd,
                        truth_source_offset_deg=(0.3, -0.2),
                        exploration=not args.no_exploration,
                    )
                    for nd, rd in swarm_shapes
                ]
            if not args.no_bh:
                # BH: Δ36km 错位源 + 4×3 蜂群 (BF 最优形态), 开后验期望拦截,
                # 孪生中同时记录真值捕获 → 标定"无需真值的成本-拦截权衡"代理.
                twin_bh = run_twin_experiment(
                    **common,
                    rounds=3,
                    n_drones=4,
                    truth_source_offset_deg=(0.3, -0.2),
                    exploration=not args.no_exploration,
                    expected_interception=True,
                )
            if not args.no_bj:
                # BJ 预注册: Δ36km 错位源 + 4×3, 只改真值输运误差幅值 A
                # (名义场 + 无散度合成涡). 隔离回收阶段 mobility 预测对
                # 预报流场系统性误差的鲁棒性. 紧凑矩阵 (报告默认):
                # A=0/0.10/0.20 m/s × 种子 1/4/7, 单扰动实现 (seed 101).
                # 全剂量曲线 (A 至 0.40, 双实现) 见 CHANGELOG BJ.
                twin_bj = []
                for A in (0.0, 0.10, 0.20):
                    for ts in (1, 4, 7):
                        twin_bj.append(
                            run_twin_experiment(
                                **common,
                                rounds=3,
                                n_drones=4,
                                truth_source_offset_deg=(0.3, -0.2),
                                exploration=not args.no_exploration,
                                seed=ts,
                                truth_transport_error_ms=A,
                                truth_transport_error_seed=101,
                                verbose=False,
                            )
                        )
                if not args.no_bk:
                    # BK 预注册: 同一扰动同时作用于预测窗口 (真值从源到决策
                    # 时刻) 与回收窗口 — 先验本身变错, 检验 agentic 探索能否
                    # 在错误先验下完成定位. 与 BJ 同种子/同实现保持可比.
                    twin_bk = []
                    for A in (0.10, 0.20):
                        for ts in (1, 4, 7):
                            twin_bk.append(
                                run_twin_experiment(
                                    **common,
                                    rounds=3,
                                    n_drones=4,
                                    truth_source_offset_deg=(0.3, -0.2),
                                    exploration=not args.no_exploration,
                                    seed=ts,
                                    truth_transport_error_ms=A,
                                    truth_transport_error_seed=101,
                                    truth_transport_error_prediction=True,
                                    verbose=False,
                                )
                            )
                if not args.no_bl:
                    # BL 预注册: 虚警 × 错误先验交集. Δ36km 错位源 (先验错) +
                    # sensor_false_alarm 剂量 (注入/同化/EIG 三层匹配). 检验
                    # AW/AX (先验正确下的虚警鲁棒) 与 BB/BC (无虚警的错误先验
                    # 鲁棒) 从未叠加测过的交集. 与 BJ/BK 同种子保持可比.
                    twin_bl = []
                    for pfa in (0.0, 0.05, 0.10, 0.20):
                        for ts in (1, 4, 7):
                            twin_bl.append(
                                run_twin_experiment(
                                    **common,
                                    rounds=3,
                                    n_drones=4,
                                    truth_source_offset_deg=(0.3, -0.2),
                                    exploration=not args.no_exploration,
                                    seed=ts,
                                    sensor_false_alarm=pfa,
                                    verbose=False,
                                )
                            )
                if not args.no_bm:
                    # BM 预注册: 与 BL 完全相同的剂量-响应, 但开启虚警鲁棒探索
                    # 触发 (false_alarm_robust_explore=True) — 前后对照验证修复.
                    # 判据: p_fa=0.05 下 R10 恢复到 ≥70% 基线 且 高于随机零分布.
                    twin_bm = []
                    for pfa in (0.0, 0.05, 0.10, 0.20):
                        for ts in (1, 4, 7):
                            twin_bm.append(
                                run_twin_experiment(
                                    **common,
                                    rounds=3,
                                    n_drones=4,
                                    truth_source_offset_deg=(0.3, -0.2),
                                    exploration=not args.no_exploration,
                                    seed=ts,
                                    sensor_false_alarm=pfa,
                                    false_alarm_robust_explore=True,
                                    verbose=False,
                                )
                            )
                if not args.no_bq:
                    # BQ 预注册: 反向平流逆推源溯源. 两口径对照 —
                    #   A 清单正确 (无错位, p_fa=0): 归因应正确指向清单源 (低未归因);
                    #   B 清单错位 (Δ36km + p_fa=0.05, 虚警鲁棒探索开): 反推定位真(错位)源,
                    #     名义清单 25km 半径够不着 → 高未归因 (清单错误信号, 不硬归因).
                    # 只交付溯源能力; 不用作残留假区过滤 (多源+反向不确定度会误删真区).
                    twin_bq = []
                    for ts in (1, 4, 7):
                        twin_bq.append(
                            run_twin_experiment(
                                **common,
                                rounds=3,
                                n_drones=4,
                                truth_source_offset_deg=None,
                                exploration=not args.no_exploration,
                                seed=ts,
                                sensor_false_alarm=0.0,
                                attribute_source=True,
                                verbose=False,
                            )
                        )
                    for ts in (1, 4, 7):
                        twin_bq.append(
                            run_twin_experiment(
                                **common,
                                rounds=3,
                                n_drones=4,
                                truth_source_offset_deg=(0.3, -0.2),
                                exploration=not args.no_exploration,
                                seed=ts,
                                sensor_false_alarm=0.05,
                                false_alarm_robust_explore=True,
                                attribute_source=True,
                                verbose=False,
                            )
                        )
    if not args.twin_only:
        rescore = rescore_archived_runs()

    # 渲染在 recovery_validation_report (同一语义只有一处实现); 这里只消费
    from .recovery_validation_report import render_report

    report = render_report(
        twin,
        rescore,
        twin_offsets=twin_offsets,
        twin_swarms=twin_swarms,
        twin_bh=twin_bh,
        twin_bj=twin_bj,
        twin_bk=twin_bk,
        twin_bl=twin_bl,
        twin_bm=twin_bm,
        twin_bq=twin_bq,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n报告已写入: {out}")


if __name__ == "__main__":
    main()
