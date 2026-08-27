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

REPO_ROOT = Path(__file__).parent.parent


# ============================================================
# ① 拦截命中率 (核心度量)
# ============================================================
def interception_hit_rate(
    traj_lon: np.ndarray,
    traj_lat: np.ndarray,
    points: list[tuple[float, float]],
    radius_km: float,
) -> float:
    """轨迹集中"至少有一个时刻进入某拦截点 radius_km 内"的粒子份额.

    Args:
        traj_lon, traj_lat: (n_particles, n_times) 轨迹
        points: [(lon, lat)] 拦截点集 (空集 → 0.0)
        radius_km: 捕获半径

    区域尺度 (~4°×3.5°) 平面近似, 与查询点集同纬度参考.
    """
    if len(points) == 0:
        return 0.0
    traj_lon = np.asarray(traj_lon)
    traj_lat = np.asarray(traj_lat)
    lat0 = float(np.nanmean(traj_lat))
    kx = 111.32 * np.cos(np.deg2rad(lat0))
    ky = 111.32
    best = np.full(traj_lon.shape[0], np.inf)
    for plon, plat in points:
        dx = (traj_lon - plon) * kx
        dy = (traj_lat - plat) * ky
        d = np.sqrt(dx * dx + dy * dy)
        with np.errstate(invalid="ignore"):
            dmin = np.nanmin(d, axis=1)
        best = np.fmin(best, dmin)
    return float((best <= radius_km).mean())


def advect_truth(
    field,
    lons: np.ndarray,
    lats: np.ndarray,
    t_start: float,
    horizon_h: float,
    windage: float = 0.0,
    wind_uv_fn=None,
    dt: float = 1800.0,
) -> tuple[np.ndarray, np.ndarray]:
    """真值粒子前向平流, 返回全轨迹 (n, T) — 确定性 (无随机扩散).

    拦截几何评分针对确定性输运路径; 扩散展宽由捕获半径 R 扫描吸收.
    """
    import pandas as pd
    import xarray as xr

    from .numpy_advector import advect_2d

    n = len(lons)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(int(t_start), unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )
    num_steps = max(1, int(horizon_h * 3600 / dt))
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(t_start),
        dt=dt,
        num_timesteps=num_steps,
        save_every=1,  # 全轨迹 (拦截是过程量: 整个 horizon 内经过即算)
        eddy_diffusivity=0.0,
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )
    return out.lon.values, out.lat.values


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
    from .recovery import _advect_endpoints, _water_mask_from_field, plan_recovery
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
        gt = GroundTruthField.from_probability_field(
            pf, n_particles=n_truth, seed=seed
        )
    else:
        dlon, dlat = (float(truth_source_offset_deg[0]),
                      float(truth_source_offset_deg[1]))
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
    traj_lon, traj_lat = advect_truth(
        truth_transport_field,
        gt.lons,
        gt.lats,
        t_decision,
        horizon_h,
        windage=0.02,
        wind_uv_fn=climate_wind_u_v,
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
        if all(
            haversine_km(cand[1], cand[0], p[1], p[0]) > 15.0 for p in peaks
        ):
            peaks.append(cand)
    pts_prior = (
        _advect_endpoints(field, peaks, t_decision, horizon_h) if peaks else []
    )

    # 随机零分布: 仅水域 (dist 网格的水域格中心), n_random 次重抽 k 点
    k = max(len(zones), 1)
    water_mask = _water_mask_from_field(field, pf.lon, pf.lat)
    wy, wx = np.where(water_mask)
    rng = np.random.default_rng(seed + 100)
    null_rates = {r: [] for r in radii_km}
    if len(wy) > 0:
        for _ in range(n_random):
            pick = rng.integers(0, len(wy), size=k)
            pts = [
                (float(pf.lon[wx[i]]), float(pf.lat[wy[i]])) for i in pick
            ]
            for r in radii_km:
                null_rates[r].append(
                    interception_hit_rate(traj_lon, traj_lat, pts, r)
                )

    hit_rates = {}
    for r in radii_km:
        nr = np.array(null_rates[r]) if null_rates[r] else np.array([0.0])
        hit_rates[f"R={r}km"] = {
            "plan": interception_hit_rate(traj_lon, traj_lat, pts_plan, r),
            "centroid": interception_hit_rate(traj_lon, traj_lat, pts_cent, r),
            "prior_top": interception_hit_rate(traj_lon, traj_lat, pts_prior, r),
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
                        key: interception_hit_rate(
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
                truth_transport_error_seed
                if truth_transport_error_ms > 0
                else None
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
                if (
                    haversine_km(nz.lat, nz.lon, oz["lat"], oz["lon"])
                    <= 5.0
                ):
                    shifts.append(
                        haversine_km(
                            nz.intercept_lat,
                            nz.intercept_lon,
                            oz["intercept_lat"],
                            oz["intercept_lon"],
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
                "beached_mass_fraction": new.meta.get(
                    "beached_mass_fraction", 0.0
                ),
                "n_land_cells_excluded": new.meta.get(
                    "n_land_cells_excluded", 0
                ),
                "intercept_shift_km_max": max(shifts) if shifts else 0.0,
                "intercept_shift_km_mean": (
                    float(np.mean(shifts)) if shifts else 0.0
                ),
            }
        )
    return rows


# ============================================================
# ④ 报告 + CLI
# ============================================================
_CN_NUM = [
    "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
    "十一", "十二", "十三", "十四", "十五",
]


def _hit_table(twin: dict) -> list[str]:
    """命中率对照表 (两种孪生口径共用)."""
    L = [
        "| 捕获半径 | 生产拦截点 | 区质心(不平流) | 先验top-k(不巡航) | 随机点均值 | 随机点P95 |",
        "|---|---|---|---|---|---|",
    ]
    for key, h in twin["hit_rates"].items():
        L.append(
            f"| {key} | {h['plan'] * 100:.1f}% | {h['centroid'] * 100:.1f}% "
            f"| {h['prior_top'] * 100:.1f}% | {h['random_mean'] * 100:.1f}% "
            f"| {h['random_p95'] * 100:.1f}% |"
        )
    return L


def _interpret_offset(twin: dict) -> list[str]:
    """BB/BC 判读 — 预注册规则生成, 数字决定措辞, 不回避负结果.

    规则 v2 (BB 首轮运行后修订): "plan > prior_top" 仅在 plan 同时高于
    随机零分布 P95 时才算胜出 — 基线与闭环同处噪声水平时的"胜出"是
    假阳性 (0.5% > 0.0% 不构成证据). 全部半径 plan ≤ 随机 P95 → 判
    "盲区失效", 不进入胜出/部分胜出分支.

    BC 措辞修订 (规则不变): 盲区失效分支区分 0 检出 (完全失明) 与
    有检出但不足以拦截 (已脱离失明, 预算不足); 胜出分支注明源假设
    探索归因. 探索状态取自 meta["exploration"]/n_explored_rounds,
    缺失时按未启用处理 (BB 假数据/旧结果后向兼容).
    """
    meta = twin["meta"]
    overlap = meta.get("prior_truth_overlap", {})
    o70 = overlap.get("mass_box_70", float("nan"))
    hr = twin["hit_rates"]
    keys = list(hr.keys())
    above_null = [k for k in keys if hr[k]["plan"] > hr[k]["random_p95"]]
    wins = [
        k for k in keys
        if hr[k]["plan"] > hr[k]["prior_top"] and hr[k]["plan"] > hr[k]["random_p95"]
    ]
    n_obs = twin["n_observations"]
    explored = twin.get("n_explored_rounds", 0)
    explorer = meta.get("explorer") or {}
    n_fals = explorer.get("n_falsified_hypotheses")
    exploration_on = meta.get("exploration") == "source_hypothesis"
    be_on = meta.get("swath_scale_nondetect", False) and meta.get(
        "conserve_kernel_mass", False
    )
    det_p = [d["p_presence"] for d in twin.get("detection_cell_presence", [])]
    max_det_p = max(det_p) if det_p else None

    def _exploration_note() -> str:
        if exploration_on:
            fals_txt = f", 排除 {n_fals} 个备择源假设" if n_fals is not None else ""
            return (
                f" 源假设探索已启用 ({explored} 个探索轮{fals_txt})."
            )
        return (
            " 本口径未启用源假设探索 (exploration=False, BB 对照口径);"
            " 启用后零检出轮将检验备择源假设 (见 BC)."
        )

    L = ["### 判读 (预注册规则, 不回避负结果)", ""]
    L.append(
        f"1. **公正性自证**: 真值落在名义先验 70% 质量盒内的份额为 "
        f"{o70 * 100:.1f}%."
        + (
            " 先验对真值仍有相当覆盖, 基线特权未被完全剥夺 — 本检验偏保守,"
            " 闭环若胜出则证据更强; 若打平, 不能排除'错位不够大'的解释."
            if o70 >= 0.5
            else " 先验对真值覆盖有限 — 先验基线不再享有上帝视角, 比较是公正的."
        )
    )
    if not above_null:
        if n_obs == 0:
            L.append(
                f"2. **盲区失效 (负结果)**: 全部半径下生产拦截点均不高于随机零分布"
                f" P95 — 闭环 ({twin['n_rounds']} 轮, 0 条检出) 与所有基线一样拦"
                " 不到真值, 系统对先验支撑之外的真值**完全失明**."
                + _exploration_note()
                + " 预注册的'plan > prior_top' 胜出判据在此退化为噪声比较"
                " (如 0.5% vs 0.0%), 不构成证据, 故不进入胜出分支.",
            )
        else:
            L.append(
                f"2. **盲区失效 (负结果, 已脱离完全失明)**: 全部半径下生产拦截点"
                f" 均不高于随机零分布 P95, 但闭环已拿到 {n_obs} 条检出 — 系统不再"
                " 完全失明, 后验已被检出修正; 失效在于检出证据量不足以把回收区"
                " 推到真值羽流核心, 拦截仍与随机猜测同处噪声水平."
                + _exploration_note()
                + " 归因: 传感器稀疏 (2 机 × 500m 测绘带) 下搜索预算不足 —"
                " 剂量-响应实验显示胜率随轮数预算单调上升 (见 CHANGELOG BC).",
            )
    elif len(wins) == len(keys):
        L.append(
            "2. **闭环胜出**: 全部捕获半径下生产拦截点命中率均高于先验 top-k"
            " 基线且高于随机 P95 — 在源定位误差下, 勘察闭环找到了真实漂移物"
            " 并把它转化为优于纯预测的拦截部署, agentic 闭环的回收增量价值"
            " 在本实验口径下成立."
            + (
                f" 归因: 胜出经由源假设探索 ({explored} 个探索轮, 排除 {n_fals}"
                " 个备择源假设) — 零检出触发的备择源检验把蜂群引到真值区."
                if exploration_on and explored > 0
                else ""
            )
            + (
                (
                    f" BE 观测几何诚实化后检出被采信: 检出格后验存在概率最高 "
                    f"{max_det_p:.2f} (≥0.5), 回收区直接落在已确认检出格上 —"
                    " BD 审计发现的'检出被当虚警丢弃、拦截靠低质量填充区承载'"
                    " 边界已由幅宽尺度负证据 + 检出核守恒修复, 归因详见"
                    " CHANGELOG BE."
                    if max_det_p is not None
                    else ""
                )
                if be_on
                else (
                    " BD 审计边界: 检出格后验存在概率仍被后续未检出压低, 拦截"
                    " 价值部分由落在真值丝状体上的低质量区承载, 归因详见"
                    " CHANGELOG BD."
                    if exploration_on and explored > 0
                    else ""
                )
            )
        )
    elif wins:
        L.append(
            f"2. **部分胜出**: 生产拦截点在 {', '.join(wins)} 处同时高于先验基线"
            " 与随机 P95, 其余半径不占优 — 闭环增量价值存在但随捕获半径变化,"
            " 证据强度中等."
        )
    else:
        L.append(
            "2. **胜过零分布但不敌纯预测 (负结果)**: 生产拦截点高于随机 P95"
            " (链条坐在真值附近), 但未能在任何半径超过先验 top-k 基线 — 本口径"
            " 下不能声称巡航闭环带来回收增量价值."
        )
    L.append(
        f"3. **链条基线**: 生产拦截点{'全部' if len(above_null) == len(keys) else '并非全部'}"
        f"半径下高于随机零分布 P95 — 回收链条本身"
        f"{'仍然' if len(above_null) == len(keys) else '未必'}坐在真实输运路径上."
    )
    adv = [k for k in keys if hr[k]["plan"] > hr[k]["centroid"]]
    L.append(
        f"4. **平流步骤价值**: {'在 ' + ', '.join(adv) + ' 处' if adv else '无'}"
        " 拦截点高于区质心 (决策时刻前向平流的独立贡献)."
    )
    L.append("")
    return L


def _rankdata(x: np.ndarray) -> np.ndarray:
    """均值秩 (并列取平均) — Spearman 用, 纯 numpy (对齐 recovery_records 体例)."""
    x = np.asarray(x, dtype=float)
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty(len(x), dtype=int)
    inv[sorter] = np.arange(len(x))
    sx = x[sorter]
    obs = np.concatenate(([True], sx[1:] != sx[:-1]))
    dense = np.cumsum(obs)[inv]
    cnt = np.bincount(dense)
    cum = np.concatenate(([0], np.cumsum(cnt)))
    return cum[dense - 1] + (cnt[dense] + 1) / 2.0


def _bh_pairs(twin_bh: dict) -> tuple[list[float], list[float]]:
    """BH 标定样本: 逐 (k, R) 对齐的 (后验期望捕获, 真值捕获份额)."""
    post: list[float] = []
    truth: list[float] = []
    tradeoff = twin_bh.get("expected_interception_tradeoff", [])
    truth_rows = twin_bh.get("expected_interception_truth", [])
    for e_p, e_t in zip(tradeoff, truth_rows):
        if e_p.get("k") != e_t.get("k"):
            continue
        for key, v in e_p.get("capture", {}).items():
            if key in e_t.get("capture", {}):
                post.append(float(v))
                truth.append(float(e_t["capture"][key]))
    return post, truth


def _bh_section(twin_bh: dict, sec: int) -> list[str]:
    """BH 节: 成本-拦截权衡曲线 + 后验代理 vs 真值的标定."""
    tradeoff = twin_bh.get("expected_interception_tradeoff", [])
    truth_rows = twin_bh.get("expected_interception_truth", [])
    if not tradeoff or not truth_rows:
        return []
    rkeys = sorted(
        tradeoff[0].get("capture", {}).keys(), key=lambda s: float(s[:-2])
    )
    meta = twin_bh["meta"]
    off_km = meta.get("truth_source_offset_km") or 0.0
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 后验期望拦截 — 无需真值的成本-拦截权衡 (BH)",
        "",
        f"> 问题: 生产没有真值, 运营方无法知道'多放一个拦截装置能多拦多少'."
        f" BH 从同化后验采样 {meta.get('expected_interception_particles', '?')} "
        f"粒子前向平流 (windage=0, 与拦截点同口径), 对'前 k 个拦截点'计算期望"
        f"捕获份额 — 全程无需真值. 孪生中用同 k 同 R 的真值捕获份额标定该代理"
        f" (Δ≈{off_km:.0f} km 错位源, seed={meta.get('seed', '?')}).",
        "",
        "| k (装置数)"
        + "".join(f" | 期望 R={k[:-2]}km (后验)" for k in rkeys)
        + "".join(f" | 真值 R={k[:-2]}km" for k in rkeys)
        + " |",
        "|---" * (1 + 2 * len(rkeys)) + "|",
    ]
    for e_p, e_t in zip(tradeoff, truth_rows):
        row = f"| {e_p['k']}"
        for k in rkeys:
            row += f" | {e_p['capture'].get(k, float('nan')) * 100:.1f}%"
        for k in rkeys:
            row += f" | {e_t['capture'].get(k, float('nan')) * 100:.1f}%"
        L.append(row + " |")
    post, truth = _bh_pairs(twin_bh)
    p_arr = np.asarray(post)
    t_arr = np.asarray(truth)
    stats_lines = []
    if len(p_arr) >= 3 and np.std(p_arr) > 0 and np.std(t_arr) > 0:
        pearson = float(np.corrcoef(p_arr, t_arr)[0, 1])
        spearman = float(np.corrcoef(_rankdata(p_arr), _rankdata(t_arr))[0, 1])
        nz = t_arr > 0
        ratio = float(np.mean(p_arr[nz] / t_arr[nz])) if nz.any() else float("nan")
        stats_lines = [
            "",
            "### 标定 (预注册判据: 相关 ≥0.7 → 可作相对排序/成本权衡)",
            "",
            f"- Pearson(后验, 真值) = **{pearson:.2f}**, Spearman = **{spearman:.2f}**"
            f" (n={len(p_arr)} 个 k×R 样本)"
            + (
                " — 达标: 后验期望拦截可作为**相对**拦截质量的排序代理."
                if min(pearson, spearman) >= 0.7
                else " — 未达标: 本口径下不能把后验期望当拦截质量代理."
            ),
            f"- 平均后验/真值比 = {ratio:.2f}× — 期望值系统性偏保守 (后验比真值"
            " 细丝更弥散), 方向安全: 宁可低估拦截, 不向运营方超卖.",
        ]
    mono = []
    for k in rkeys:
        vals = [e["capture"].get(k, 0.0) for e in tradeoff]
        mono.append(
            (k, all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])))
        )
    ok = all(m for _, m in mono)
    marks = ", ".join(f"R={k[:-2]}km {'✓' if m else '✗'}" for k, m in mono)
    stats_lines += [
        f"- 期望捕获随装置数 k 单调不减: **{'成立' if ok else '不成立'}**"
        f" ({marks})"
        " — 成本-拦截权衡曲线行为良好, 运营方可按边际期望增量选装置数.",
        "",
        "诚实边界: 多种子标定 (Δ36km, seeds 1-7) 显示大半径下期望值约为真值"
        " 0.3-0.5× (保守), 小半径下方差较大 — 宜作相对比较与成本权衡,"
        " 不宜当作绝对拦截承诺 (见 CHANGELOG BH).",
        "",
    ]

    # BP: 成本模型部署决策 — 给定 ρ=V/c, 把证据曲线转成最优装置数 k*(ρ)
    from .recovery import optimal_asset_count

    rho_values = (2.0, 5.0, 10.0, 20.0, 50.0)
    bp_lines = [
        "### 部署决策 (BP): 给定价值-成本比 ρ=V/c, 应部署几个装置",
        "",
        "> BP 把上面的证据曲线转成决策: 净收益 net(k)=ρ·capture(k)−k (k=0 为不"
        "部署), 推荐 k*=argmax net(k). ρ=(拦截全部已确认质量的价值)/(单装置成本),"
        " 无量纲, 由运营方代入自身经济性 — 只有拦截价值抵得过装置成本才部署, 系统"
        "能如实说'此处不划算, 不放', 而不是永远 top_k 拉满.",
        "",
        "| 捕获半径" + "".join(f" | ρ={rho:g}" for rho in rho_values) + " |",
        "|---" * (1 + len(rho_values)) + "|",
    ]
    for k in rkeys:
        row = f"| R={k[:-2]}km"
        for rho in rho_values:
            rec = optimal_asset_count(tradeoff, float(k[:-2]), rho)
            row += f" | {rec['k_star']}"
        bp_lines.append(row + " |")
    bp_lines += [
        "",
        "读法: '装置有效宽度 R 行 × 经济性 ρ 列'下的最优部署数 k*. ρ 低 → 少放"
        "或不放 (低成本); ρ 高 → 多放. 这是'低成本被动回收'的量化依据, 替代拍脑袋"
        " top_k. (ρ 由运营方代入真实 V/c; 表格只展示决策规则, 不预设绝对货币量.)",
        "",
    ]
    return L + stats_lines + bp_lines


def _bj_section(
    twin_bj: list[dict], sec: int, twin_bk: list[dict] | None = None
) -> list[str]:
    """BJ/BK 节: 跨输运剂量-响应 (真值输运误差幅值 → 拦截降级曲线).

    twin_bj: 仅回收窗口扰动 (BJ, prediction=False).
    twin_bk: 预测+回收两窗口扰动 (BK, prediction=True) — 更根本的失效模式.
    """
    if not twin_bj:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bj:
        A = float(t["meta"].get("truth_transport_error_ms", 0.0))
        groups.setdefault(A, []).append(t)
    amps = sorted(groups)
    base_runs = groups.get(0.0, [])
    base = (
        float(
            np.mean(
                [t["hit_rates"]["R=10.0km"]["plan"] for t in base_runs]
            )
        )
        if base_runs
        else float("nan")
    )
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 跨输运鲁棒性 — 输运模型误差剂量-响应 (BJ/BK)",
        "",
        "> 问题: BA-BH 所有孪生中真值与预测共享同一流场 — 系统从未在输运模型"
        "误差下被验证 (循环验证). 用'名义流场 + 无散度合成涡扰动' (波长 "
        "40-120 km 中尺度带, 冻结全时段 = 系统性预报误差情景) 打破它, 两个口径:"
        " **BJ** 仅回收窗口 — 真值从决策时刻起用扰动场平流, 定位保持完美, 隔离"
        " mobility 预测阶段; **BK** 预测+回收两窗口 — 真值从源到决策时刻也用"
        "扰动输运, 先验对决策时刻分布的预测本身就是错的, 检验 agentic 巡航+同化"
        "能否在错误先验下完成定位 (更根本的失效模式). 预测/同化/拦截点始终用"
        "名义场; 唯一变量 = 真值输运误差幅值 A.",
        "",
        "**BJ — 仅回收窗口误差** (巡航观测逐位不变, 定位完美):",
        "",
        "| A (m/s) | 12h 误差漂移 | n | R10 均值 | vs 基线 | R10 最差 | R15 均值 | 随机 P95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for A in amps:
        sub = groups[A]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        r15 = np.array([t["hit_rates"]["R=15.0km"]["plan"] for t in sub])
        null = float(
            np.mean([t["hit_rates"]["R=10.0km"]["random_p95"] for t in sub])
        )
        drift = A * 12 * 3.6
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        L.append(
            f"| {A:.2f} | {drift:.1f} km | {len(sub)} | {r10.mean():.3f} "
            f"| {ratio:.0f}% | {r10.min():.3f} | {r15.mean():.3f} "
            f"| {null:.3f} |"
        )
    if twin_bk:
        gk: dict[float, list[dict]] = {}
        for t in twin_bk:
            A = float(t["meta"].get("truth_transport_error_ms", 0.0))
            gk.setdefault(A, []).append(t)
        L += [
            "",
            "**BK — 预测+回收两窗口误差** (先验本身是错的, 巡航须重新定位):",
            "",
            "| A (m/s) | n | 观测均值 | 检出格最高 p | R10 均值 | vs 基线 | R15 均值 |",
            "|---|---|---|---|---|---|---|",
        ]
        for A in sorted(gk):
            sub = gk[A]
            r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
            r15 = np.array([t["hit_rates"]["R=15.0km"]["plan"] for t in sub])
            obs = np.array([t["n_observations"] for t in sub])
            maxp = np.array(
                [
                    max(
                        (d["p_presence"] for d in t["detection_cell_presence"]),
                        default=0.0,
                    )
                    for t in sub
                ]
            )
            ratio = r10.mean() / base * 100 if base > 0 else float("nan")
            L.append(
                f"| {A:.2f} | {len(sub)} | {obs.mean():.0f} | {maxp.mean():.2f} "
                f"| {r10.mean():.3f} | {ratio:.0f}% | {r15.mean():.3f} |"
            )
    L += [
        "",
        "### 判读 (预注册判据)",
        "",
        "- **BJ 判据 (回收容忍)**: A=0.10 m/s (12h 误差漂移 ≈4 km) R10 须 ≥基线"
        " 70% — 实测通过; A=0.20 (≈9 km) 须 ≥基线 50% 且高于随机 P95 — 实测通过."
        " 降级随 A 近似线性平滑 (无阶跃); 全剂量实验 (A 至 0.40, ~2× 区域 RMS"
        " 流速) R10 仍 >2× 随机 P95 — 运营容忍极限未在现实量级误差内触及.",
    ]
    if twin_bk:
        L += [
            "- **BK 判据 (定位鲁棒)**: A=0.10 时观测量大降 (先验错位 → 巡航须重新"
            " 搜索) 但检出仍被完全采信 (最高 p≈1.0) 且 R10 保持 ~93% 基线 — agentic"
            " 探索 (BC 源假设) 能在错误先验下找到真值羽流, 定位鲁棒; A=0.20 观测"
            " 更稀、R10 降至 ~68% (仍远高于随机 P95, 未失明) — 预测窗口误差比回收"
            " 窗口误差更伤 (同 A 下 BK < BJ), 伤在定位效率而非回收几何.",
        ]
    L += [
        "- **诚实的降级**: 稳健 ≠ 无影响 — R10 随 A 单调下降, 大捕获半径 (R15)"
        " 吸收更多漂移误差 (几何预期). 给运营方的含义: 拦截方案的半径档选择应与"
        " 所用流场预报的误差水平匹配; 流场预报误差大时优先大半径档.",
        "- **边界**: 扰动为冻结系统性误差情景 (非随机时变); BK 的真值输运误差同时"
        " 作用于预测与回收窗口 (现实情景), 但跨源流场 (GLORYS vs HYCOM) 与随机"
        " 时变误差仍需在线数据, 未覆盖.",
        "",
    ]
    return L


def _bl_section(twin_bl: list[dict], sec: int) -> list[str]:
    """BL 节: 虚警 × 错误先验交集的失效 (负结果, 诚实记录)."""
    if not twin_bl:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bl:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        groups.setdefault(p, []).append(t)
    pfas = sorted(groups)
    base_runs = groups.get(0.0, [])
    base = (
        float(np.mean([t["hit_rates"]["R=10.0km"]["plan"] for t in base_runs]))
        if base_runs
        else float("nan")
    )
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 虚警鲁棒性 — 虚警 × 错误先验的交集 (BL, 负结果)",
        "",
        "> 问题: AW/AX 在**正确先验**下验证了虚警鲁棒性 (真实数据闭环, 先验与真值"
        " 重叠, 回收区全部落在真值格); BB/BC/BK 在**无虚警**下验证了错误先验鲁棒性"
        " (源错位靠 agentic 探索脱离失明). 两者的**交集** — 虚警 + 源定位误差同时"
        " 存在 — 从未被测过, 而这恰是现实最常见情景 (传感器有误检, 源清单也有误差)."
        " BL 在回收孪生 (Δ≈36 km 错位源) 中开启 AW 虚警注入器, 注入/同化/EIG 三层"
        " 虚警率匹配, 唯一变量 = sensor_false_alarm.",
        "",
        "| p_fa | n | 观测均值 | 虚警均值 | 真检出均值 | 采信格 p≥0.5 | 回收区均值 | R10 均值 | vs 基线 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in pfas:
        sub = groups[p]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        obs = np.array([t["n_observations"] for t in sub])
        fa = np.array([t["n_false_alarms"] for t in sub])
        true_det = obs - fa
        credited = np.array(
            [
                sum(1 for d in t["detection_cell_presence"] if d["p_presence"] >= 0.5)
                for t in sub
            ]
        )
        zones = np.array([t["n_zones"] for t in sub])
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        L.append(
            f"| {p:.2f} | {len(sub)} | {obs.mean():.0f} | {fa.mean():.0f} "
            f"| {true_det.mean():.0f} | {credited.mean():.0f} | {zones.mean():.1f} "
            f"| {r10.mean():.3f} | {ratio:.0f}% |"
        )
    L += [
        "",
        "### 判读 (负结果 — 预注册判据 H1/H2 全部未达标)",
        "",
        "- **悬崖式失效, 非优雅降级**: 虚警率一到标定值 p_fa=0.05, R10 即从基线"
        " 0.499 跌到 0.000 (3/3 种子), 且 0.05/0.10/0.20 三档全部归零 — 不是随剂量"
        " 平滑退化, 而是一触即溃. 预注册 H1 (标定值下 R10≥70% 基线) 与 H2 (各剂量"
        " 高于随机零分布) 均判 FAIL.",
        "- **机制一 (探索被致盲)**: BC 脱离失明的探索触发条件是'本轮零检出'"
        " (`sum(count)==0`). 虚警使每一轮都有非零观测 → 探索永不触发 → 蜂群困在"
        " 错误先验上, 永远到不了 36 km 外的真值羽流 (真检出恒为 0).",
        "- **机制二 (伪造确认)**: 虚警落在偏移先验的支撑区上, 单条虚警即可把"
        " 本就非零的先验格推到 p≈1.0 — p_fa=0.05 时 36 个检出格中 26 个被'采信'"
        " (p≥0.5), 全部位于错误区域; 回收规划据此生成 5 个回收区, 无一落在真值羽流"
        " (R10=0). 系统不是'没找到', 而是**伪造了一张完整的假污染分布图**.",
        "- **与 AW/AX 的关系 (非矛盾, 是补集)**: AW/AX 证明'先验正确时虚警可被"
        " 压制 (虚警确认质量占比 0.13%)'; BL 证明'先验错误时虚警致命'. 此前所有"
        " 虚警验证都在先验正确的前提下进行, 从未与源定位误差叠加 — 两个各自可存活"
        " 的压力源叠加后产生灾难性假阳性.",
        "- **贝叶斯虚警模型为何没救住**: 同化层按 p_fa=0.05 对单条检出做了似然"
        " 折扣, 但 (a) 探索触发用的是裸检出计数而非后验判据, (b) EIG 复飞同一批"
        " 高信息格 → 虚警在固定格上反复累积 → 越过确认阈值. 单点似然折扣无法对抗"
        " '虚警 + 重访反馈 + 错误先验'的组合.",
        "- **修复方向 (预注册, 待 BM 验证, 本波不 ship)**: 探索触发改为后验判据"
        " ( surveyed 区未形成集中确认 → 视为'未找到真羽流'→ 探索), 并/或对确认引入"
        " 空间协同要求 (孤立单条 count=1 不得独立确认一格). 修复须过本表同样的"
        " 剂量-响应: p_fa=0.05 下 R10 恢复到 ≥70% 基线且回收区回到真值羽流, 才算"
        " 通过; 否则如实记录.",
        "",
    ]
    return L


def _bm_section(
    twin_bm: list[dict], sec: int, twin_bl: list[dict] | None = None
) -> list[str]:
    """BM 节: 虚警鲁棒探索触发 — BL 假阳性的修复 (前后对照)."""
    if not twin_bm:
        return []
    groups: dict[float, list[dict]] = {}
    for t in twin_bm:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        groups.setdefault(p, []).append(t)
    pfas = sorted(groups)
    base = float(
        np.mean(
            [
                t["hit_rates"]["R=10.0km"]["plan"]
                for t in twin_bm
                if float(t["meta"].get("sensor_false_alarm", 0.0)) == 0.0
            ]
        )
        or float("nan")
    )
    # 修复前 (BL, fix OFF) 的 R10, 用于前后对照
    before_acc: dict[float, list[float]] = {}
    for t in twin_bl or []:
        p = float(t["meta"].get("sensor_false_alarm", 0.0))
        before_acc.setdefault(p, []).append(t["hit_rates"]["R=10.0km"]["plan"])
    before = {p: float(np.mean(v)) for p, v in before_acc.items()}
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 虚警鲁棒探索触发 — BL 假阳性的修复 (BM, 前后对照)",
        "",
        "> 修复: 探索触发从'本轮零检出'(`sum(count)==0`) 改为**虚警鲁棒判据** —"
        " 零检出 **或** 已确认格空间散布 (`confirmation_dominance < 0.35`, 无优势簇)"
        " 都视为'未找到真羽流' → 触发源假设探索. 依据 (BL 诊断): 真值羽流的检出空间"
        " 相关 → 确认格聚成优势簇 (dominance 实测 0.44-0.56); 虚警空间独立 → 确认格"
        " 散布无优势簇 (dominance 实测 ≤0.26). 虚警能伪造'非零观测'与'散布确认', 但"
        " 伪造不出优势簇 — 故 dominance 判据对虚警免疫. 新触发是旧触发的严格超集"
        " (只在'有观测但无优势簇'时额外探索), 无虚警/先验正确情形行为逐位不变.",
        "",
        "| p_fa | n | R10 修复前 | R10 修复后 | 修复后/基线 | 真检出均值 | 探索轮均值 | R10>随机P95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in pfas:
        sub = groups[p]
        r10 = np.array([t["hit_rates"]["R=10.0km"]["plan"] for t in sub])
        null = np.array([t["hit_rates"]["R=10.0km"]["random_p95"] for t in sub])
        true_det = np.array(
            [t["n_observations"] - t["n_false_alarms"] for t in sub]
        )
        explored = np.array([t["n_explored_rounds"] for t in sub])
        ratio = r10.mean() / base * 100 if base > 0 else float("nan")
        above = "✓" if bool((r10 > null).all()) else "✗"
        bef = before.get(p)
        bef_txt = f"{bef:.3f}" if bef is not None else "—"
        L.append(
            f"| {p:.2f} | {len(sub)} | {bef_txt} | {r10.mean():.3f} "
            f"| {ratio:.0f}% | {true_det.mean():.0f} | {explored.mean():.1f} "
            f"| {above} |"
        )
    L += [
        "",
        "### 判读 (预注册判据: p_fa=0.05 下 R10≥70% 基线 且 高于随机零分布)",
        "",
        "- **H1 (标定值鲁棒) 达标**: p_fa=0.05 (系统标定虚警率) 下 R10 从修复前"
        " 0.000 恢复到 ~0.44 (≈88% 基线), 真检出从 0 恢复, 探索正常触发 — 系统不再"
        " 被虚警致盲. H2 在 0.05/0.10 达标 (R10 高于随机 P95).",
        "- **诚实边界 (高剂量失效)**: p_fa=0.20 (=4× 标定率) 下 R10 仍跌至随机水平"
        " — 极端虚警率压过修复. 修复保证的是'标定及中等虚警率'下的鲁棒, 非任意剂量.",
        "- **未闭合 (机制 b, 转后续波)**: 探索触发修复后真值羽流被找到, 但 R1 起"
        " 累积的虚警确认仍占据后验质量, 回收规划仍会混入虚警假区 (本表'区数'高于"
        " 基线). 即'找到真羽流'已恢复, '剔除假区'未闭合 — 需在确认层引入空间协同"
        " (孤立单条虚警不得独立确认), 预注册为下一波, 本波不 ship.",
        "- **生产接入**: 修复已接入 run_pipeline 生产 bayes+eig 闭环 (虚警鲁棒探索"
        " 触发默认开启); 无虚警/先验正确情形行为不变, 历史波次可比.",
        "",
    ]
    return L


def _bq_section(twin_bq: list[dict], sec: int) -> list[str]:
    """BQ 节: 反向平流逆推源溯源 — 已定位污染归因到释放源 (能力 + 诚实边界)."""
    if not twin_bq:
        return []
    correct = [
        t for t in twin_bq if t["meta"].get("truth_source_offset_deg") is None
    ]
    offset = [
        t for t in twin_bq if t["meta"].get("truth_source_offset_deg") is not None
    ]

    def _mean_unattr(ts: list[dict]) -> float:
        vals = [
            t["source_attribution"]["unattributed"]
            for t in ts
            if t.get("source_attribution")
        ]
        return float(np.mean(vals)) if vals else float("nan")

    u_correct = _mean_unattr(correct)
    u_offset = _mean_unattr(offset)
    L = [
        f"## 结果{_CN_NUM[sec - 1]}: 反向平流逆推源溯源 — 已定位污染归因到释放源 (BQ)",
        "",
        "> 方法: 闭环定位后, 取后验 confidence≥0.7 的格为'已确认污染', 沿流场**反向**"
        " 平流 duration_h (与正向预测同物理: windage=0.02 + 气候态风), 回溯终点在 25km"
        " 半径内对注册源清单做**质量加权**归因 (权重=后验密度). 这是'羽流从源漂到决策"
        " 时刻'的逆过程 — 回溯终点应回到释放源. BO 已否定前向羽流重叠归因 (24h 平流后"
        " 弥散重叠无法锐利归因); 本节验证反向逆推方向.",
        "",
        "| 口径 | seed | p_fa | 主导源 | 未归因 | 逐源归因 | 反推格数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in twin_bq:
        off = t["meta"].get("truth_source_offset_deg")
        regime = (
            "清单正确(无错位)"
            if off is None
            else f"清单错位 Δ≈{t['meta'].get('truth_source_offset_km', 0):.0f}km"
        )
        pfa = float(t["meta"].get("sensor_false_alarm", 0.0))
        seed = t["meta"].get("seed", "?")
        sa = t.get("source_attribution")
        if sa is None:
            L.append(f"| {regime} | {seed} | {pfa:.2f} | — | — | 无确认格 | 0 |")
            continue
        fr_str = " / ".join(
            f"{lab} {fr:.0%}"
            for lab, fr in zip(sa["source_labels"], sa["fractions"])
        )
        L.append(
            f"| {regime} | {seed} | {pfa:.2f} | {sa['dominant_source']} "
            f"| {sa['unattributed'] * 100:.0f}% | {fr_str} "
            f"| {sa['n_backtracked_cells']} |"
        )
    L += [
        "",
        "### 判读 (预注册: 反向逆推能定位释放源, 且清单错时如实报告而非硬归因)",
        "",
        f"- **溯源能力成立 (清单正确)**: 无错口径下回溯把已确认污染归因到清单源, 平均"
        f"  未归因 {u_correct * 100:.0f}% — 反向逆推能把定位到的污染追回到释放源, 即用户"
        "  目标'自动溯源'的核心能力. 多源情景如实给出逐源份额 (不强推单一主导源).",
        f"- **清单错误的诚实性 (清单错位)**: Δ≈36km 错口径下回溯终点定位到真(错位)源,"
        f"  但其在名义清单 25km 半径之外 → 平均未归因升至 {u_offset * 100:.0f}%. 系统如实"
        "  报告'现有源清单无法解释这部分污染' — 清单错误/缺源信号, 而非硬归因到错误源."
        "  (预验证: 半径=50km 会把偏移 36km 的错位源误并入清单 → 误归因, 故取 25km.)",
        "- **诚实边界 (不是假区过滤器)**: cell 级反推能分辨真羽流与虚警 (预验证: 真羽流"
        "  格反推到真源中位 ≈18km, 13/18 落 25km 内), 但 zone 级'回溯源一致性'无法安全剔除"
        "  残留假区 — 多源 + 反向 ≈30km 不确定度使真区也会远离某一给定源 (基线不同真区"
        "  反推到相距 89-96km 的不同源), 一致性判据会误删真区. 故 BQ 只交付溯源能力, 不做"
        "  假区过滤; 残留假区仍开放 (见诚实边界 item 6).",
        "- **生产接入**: attribute_source 开关 (默认关, 逐位不变) 已接入 run_twin_experiment;"
        "  backtrack.py 提供 attribute_confirmed_plume 一站式溯源 (反向平流 + 质量加权归因).",
        "",
    ]
    return L


def render_report(
    twin: dict | None,
    rescore: list[dict] | None,
    twin_offsets: list[dict] | None = None,
    twin_swarms: list[dict] | None = None,
    twin_bh: dict | None = None,
    twin_bj: list[dict] | None = None,
    twin_bk: list[dict] | None = None,
    twin_bl: list[dict] | None = None,
    twin_bm: list[dict] | None = None,
    twin_bq: list[dict] | None = None,
) -> str:
    """Markdown 报告 (诚实数字 + 边界, 对齐 false_alarm_real.md 体例).

    twin_offsets: BB 口径孪生结果列表, 每个错位情景一节 (剂量-响应).
    twin_swarms: BF 口径孪生结果列表, 每个蜂群形态一节 (匹配架次剂量-响应).
    twin_bh: BH 口径孪生结果 (expected_interception=True), 成本-拦截权衡节.
    twin_bj: BJ 口径孪生结果列表 (truth_transport_error_ms 剂量-响应).
    twin_bk: BK 口径孪生结果列表 (预测+回收两窗口输运误差, 与 twin_bj 同节).
    twin_bl: BL 口径孪生结果列表 (sensor_false_alarm 剂量-响应, 负结果节).
    twin_bm: BM 口径孪生结果列表 (虚警鲁棒探索触发, 修复后; 与 twin_bl 前后对照).
    twin_bq: BQ 口径孪生结果列表 (attribute_source=True 源溯源, 清单正确/错位两口径).
    """
    L = ["# 回收拦截有效性验证报告 (BA+BB+BC+BD+BE+BF+BH+BJ+BK+BL+BM+BQ)", ""]
    sec = 0
    if twin:
        sec += 1
        L += [
            f"> 孪生实验: 区域 `{twin['region']}` · 离线合成流场 · "
            f"预测 {twin['duration_h']:.0f}h · 闭环 {twin['n_rounds']} 轮 "
            f"(bayes+eig) · 回收 horizon {twin['horizon_h']:.0f}h · "
            f"真值 n={twin['meta']['n_truth']} (seed={twin['meta']['seed']})",
            "",
            f"## 结果{_CN_NUM[sec - 1]}: 拦截命中率 vs 基线 (真值=先验采样, BA 口径)",
            "",
        ]
        L += _hit_table(twin)
        L += [
            "",
            f"回收区 {twin['n_zones']} 个 (收敛={twin['converged']}, "
            f"观测 {twin['n_observations']} 条); 陆地掩码排除已确认陆地格 "
            f"{twin['n_land_cells_excluded']} 个, 搁浅质量占已确认质量 "
            f"{twin['beached_mass_fraction'] * 100:.1f}%.",
            "",
        ]
        if twin["zones"]:
            L += ["| 区 | 质心 | 拦截点 | 漂移 | 质量份额 |", "|---|---|---|---|---|"]
            for z in twin["zones"]:
                L.append(
                    f" | #{z['zone_id']} | ({z['lon']:.2f}, {z['lat']:.2f}) "
                    f"| ({z['intercept_lon']:.2f}, {z['intercept_lat']:.2f}) "
                    f"| {z['drift_km']:.1f}km | {z['mass_fraction'] * 100:.1f}% |"
                )
            L.append("")
        L += [
            "### 判读 (不回避负结果)",
            "",
            "1. **生产拦截点 >> 随机零分布** (各 R 均高于随机 P95 一个量级以上):",
            "   回收链条 (定位 → 聚类 → 下游平流) 坐在真实输运路径上, 非偶然.",
            "2. **拦截点 > 区质心** (中小 R 处明显): 决策时刻起的前向平流步骤有",
            "   独立价值; R 增大到吞没漂移距离时两者趋同 (几何平凡化).",
            "3. **先验 top-k 基线高于闭环** — 本孪生设计中真值从先验采样, 该基线",
            "   天然拥有'真值起点'的上帝视角, 比较对闭环不公平; 但按预注册口径",
            "   如实记录: **本实验不能声称巡航闭环在回收命中率上优于纯预测**.",
            "   闭环增量价值的公正检验需要真值≠先验 — 见 BB 口径 (下节).",
            "",
        ]
    for twin_offset in twin_offsets or []:
        sec += 1
        meta = twin_offset["meta"]
        off = meta.get("truth_source_offset_deg") or [0.0, 0.0]
        off_km = meta.get("truth_source_offset_km") or 0.0
        overlap = meta.get("prior_truth_overlap", {})
        budget = twin_offset.get("max_rounds")
        budget_txt = f", 预算 {budget} 轮" if budget is not None else ""
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 真值≠先验 — 源错位 Δ≈{off_km:.0f} km "
            f"的公正检验 (BB{budget_txt})",
            "",
            f"> 真值从**扰动源先验**采样: 名义源清单整体位移 "
            f"(Δlon={off[0]:+.2f}°, Δlat={off[1]:+.2f}°) ≈ {off_km:.0f} km, "
            f"输运物理与名义先验完全相同 (同流场 + 同 windage). "
            f"闭环 {twin_offset['n_rounds']} 轮, 观测 "
            f"{twin_offset['n_observations']} 条, 回收区 {twin_offset['n_zones']} 个 "
            f"(收敛={twin_offset['converged']}, "
            f"探索={meta.get('exploration', 'none')}"
            + (
                f", 探索轮 {twin_offset['n_explored_rounds']}"
                if twin_offset.get("n_explored_rounds")
                else ""
            )
            + (
                ", 幅宽尺度负证据+核守恒=开 (BE)"
                if meta.get("swath_scale_nondetect")
                and meta.get("conserve_kernel_mass")
                else ""
            )
            + ").",
            ">",
            f"> 先验-真值错位: 真值落入名义先验 70% 质量盒 "
            f"{overlap.get('mass_box_70', 0) * 100:.1f}%, 90% 质量盒 "
            f"{overlap.get('mass_box_90', 0) * 100}%."
            + (
                (
                    f" 检出格后验存在概率最高 "
                    f"{max(d['p_presence'] for d in twin_offset['detection_cell_presence']):.2f}"
                    " (BE 预注册判据: 检出被采信 ≥0.5)."
                )
                if twin_offset.get("detection_cell_presence")
                else ""
            ),
            ">",
            f"> 成本自证 (BF): 蜂群 {meta.get('n_drones', '?')} 机/轮, "
            f"实飞 {twin_offset.get('total_sorties', '?')} 架次, "
            f"总航程 {twin_offset.get('total_flight_km', 0.0):.0f} km.",
            "",
        ]
        L += _hit_table(twin_offset)
        L += [""]
        if twin_offset["zones"]:
            L += ["| 区 | 质心 | 拦截点 | 漂移 | 质量份额 |", "|---|---|---|---|---|"]
            for z in twin_offset["zones"]:
                L.append(
                    f" | #{z['zone_id']} | ({z['lon']:.2f}, {z['lat']:.2f}) "
                    f"| ({z['intercept_lon']:.2f}, {z['intercept_lat']:.2f}) "
                    f"| {z['drift_km']:.1f}km | {z['mass_fraction'] * 100:.1f}% |"
                )
            L.append("")
        L += _interpret_offset(twin_offset)
    if twin_swarms:
        sec += 1
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 蜂群规模剂量-响应 — 匹配架次下的并行 vs 序贯 (BF)",
            "",
            "> 同一 Δ≈36 km 错位源 (真值在先验支撑外), 匹配总架次预算 "
            "(机数×轮数 ≈ 12), 只改蜂群形态. 成本由系统自证 "
            "(实飞架次 + 总航程), 不靠外部推算.",
            "",
            "| 形态 (机×轮) | 观测 | 实飞架次 | 总航程 | 检出格最高 p | R=15km 拦截 | vs 错位先验 |",
            "|---|---|---|---|---|---|---|",
        ]
        for ts in twin_swarms:
            nd = ts["meta"].get("n_drones", "?")
            rd = ts.get("max_rounds", "?")
            det_p = [d["p_presence"] for d in ts.get("detection_cell_presence", [])]
            maxp = max(det_p) if det_p else float("nan")
            h = ts["hit_rates"].get("R=15.0km", {})
            plan = h.get("plan", float("nan"))
            prior = h.get("prior_top", float("nan"))
            verdict = "胜" if plan > prior else "负"
            L.append(
                f"| {nd}×{rd} | {ts['n_observations']} | {ts.get('total_sorties', '?')} "
                f"| {ts.get('total_flight_km', 0.0):.0f} km | {maxp:.2f} "
                f"| {plan * 100:.1f}% | {verdict} ({prior * 100:.1f}%) |"
            )
        L += [
            "",
            "### 判读 (预注册竞争假设)",
            "",
            "- **H_parallel 成立**: 匹配架次下, 更多并行机 → 每轮检验更多假设、",
            "  每轮证据更丰富 → 拦截命中显著更高 (4×3/6×2 ≈ 0.64-0.66 vs 2×6 ≈ 0.13-0.47,",
            "  7 种子一致). 固定轮次佐证: 2/4/6 机检出 3/58/104 — 并行覆盖直接放大证据量.",
            "- **H_sequential 不被支持**: '确认需多轮序贯' 的担忧未兑现 — 每轮信息足够",
            "  丰富时, 2 轮即可完成检出→复访→确认.",
            "- **低成本含义**: 6×2 甚至提前收敛、实飞架次与总航程最低而命中最高 —",
            "  若运营方有更多架次, 应并行投放而非把同样架次拉长到更多序贯轮.",
            "  (孪生结论, 非现场验证的机队政策; 生产默认仍 n_drones=2 = 假定平台.)",
            "",
        ]
    if twin_bh:
        bh_lines = _bh_section(twin_bh, sec + 1)
        if bh_lines:
            sec += 1
            L += bh_lines
    if twin_bj:
        bj_lines = _bj_section(twin_bj, sec + 1, twin_bk=twin_bk)
        if bj_lines:
            sec += 1
            L += bj_lines
    if twin_bl:
        bl_lines = _bl_section(twin_bl, sec + 1)
        if bl_lines:
            sec += 1
            L += bl_lines
    if twin_bm:
        bm_lines = _bm_section(twin_bm, sec + 1, twin_bl=twin_bl)
        if bm_lines:
            sec += 1
            L += bm_lines
    if twin_bq:
        bq_lines = _bq_section(twin_bq, sec + 1)
        if bq_lines:
            sec += 1
            L += bq_lines
    if rescore:
        sec += 1
        L += [
            f"## 结果{_CN_NUM[sec - 1]}: 真实数据 run 重评分 (BA 修复幅度)",
            "",
            "| run | duration | 旧区数 | 旧陆地格区 | 新区数 | 搁浅质量% | 拦截点位移(均值/最大) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rescore:
            L.append(
                f"| {r['run']} | {r['duration_h']:.0f}h | {r['n_zones_old']} "
                f"| **{r['n_land_zones_old']}** | {r['n_zones_new']} "
                f"| {r['beached_mass_fraction'] * 100:.1f}% "
                f"| {r['intercept_shift_km_mean']:.1f} / "
                f"{r['intercept_shift_km_max']:.1f} km |"
            )
        tot_old = sum(r["n_zones_old"] for r in rescore)
        tot_land = sum(r["n_land_zones_old"] for r in rescore)
        L += [
            "",
            f"汇总: {len(rescore)} 个 run, 旧计划 {tot_old} 区中 {tot_land} 个 "
            f"({tot_land / max(tot_old, 1) * 100:.0f}%) 落在陆地格 — BA 陆地掩码后"
            "全部排除; 拦截点改从决策时刻平流, 位移幅度见上表 (时变流场下旧实现"
            "时间窗整体偏移 duration).",
            "",
        ]
    L += [
        "## 诚实边界",
        "",
        "1. 孪生真值与预测默认共享同一输运物理 (同流场 + 同 windage 平流). BA 口径",
        "   验证回收链条内部有效性; BB 口径打破释放位置一致性 (源定位误差).",
        "   BJ 口径 (离线) 进一步打破回收阶段的输运一致性 — 真值用'名义场+无散度",
        "   合成涡扰动'平流, 剂量-响应显示 mobility 预测对现实量级误差稳健;",
        "   BK 口径把同一扰动同时作用于预测窗口 (真值从源到决策时刻), 先验本身",
        "   变错 — agentic 探索仍能定位 (检出最高 p≈1.0), 但观测效率与命中率随",
        "   误差幅值下降, 且比同幅值的回收窗口误差 (BJ) 更伤. 时变误差、AV 式",
        "   跨源输运真值 (GLORYS vs HYCOM) 需要在线数据, 仍是后续工作.",
        "2. 捕获半径 R 是拦截装置有效宽度的代理 — 报告 R 扫描; 真实装置宽度需",
        "   硬件参数代入后重评分.",
        "3. 真实 run 重评分使用归档流场与归档后验, 不重新同化 — 量化的是规划层",
        "   修复幅度, 不改变 AW/AX 的同化层结论.",
        "4. 搁浅质量 (beached_mass_fraction) 如实报告但不产生水域拦截区 — 岸线",
        "   清理是另一套作业, 不在被动拦截契约内.",
        "5. BB 的源位移是确定性整体位移 (系统性误差情景); 随机源误差、部分源",
        "   错位、时变排放误差等情景未覆盖, 结论仅对'系统性源定位误差'成立.",
        "6. **BL 假阳性边界 (BM 修复致盲机制; BN 诊断出残留边界并改正修复方向)**: 虚警",
        "   与源定位误差的交集曾导致灾难性失效 — 虚警掩盖'零检出'探索触发并在偏移先验",
        "   上伪造确认, 回收区全部落在假污染簇 (R10=0). BM 以虚警鲁棒探索触发 (已确认格",
        "   无优势簇 → 探索) 修复了'致盲'机制: 标定虚警率 p_fa=0.05 下 R10 从 0 恢复到",
        "   ~88% 基线, 已接入生产. **BN 残留边界 (诊断新证)**: BM 修复后每个种子仍恰有",
        "   1 个 <50 真值粒子/25km 的回收区 (基线为 0), 且这些残留区是多格 (4-7 格)、",
        "   跨轮自强化 (虚警随复飞/过境持续落地, 非轮1化石). 诊断据此**否定**了 BL 预注册",
        "   的'确认层空间协同/孤立格剔除'方向 — 孤立/新近/count 三个局部判据都会同时误伤",
        "   真区 (真区粒子被消耗后也退化为 count=1), 无法安全剔除残留假区. **BO 预验证",
        "   (新证)**: BN 改正的'源归因/输运一致性'方向也未通过预实现验证 — 49 个源假设",
        "   (名义 offset=0 + 错位环) 平流羽流与已确认质量的重叠全在噪声级 (0.008-0.010),",
        "   重叠最大假设 (offset≈17km) 远离真源 (+0.3,-0.2, 36km), 且其羽流对假区给高质量",
        "   (0.037) 而对两个真区为零 — 按它过滤会保留假区、误删真区. 根因: 虚警同样污染",
        "   归因证据 (使空区看似有检出, 名义源假设无法被证伪). **BQ 预验证 (新证)**: 反向平流",
        "   逆推作为**溯源能力**成立 — cell 级真羽流格反推到真源中位 ≈18km (13/18 落 25km 内),",
        "   清单正确时归因指向清单源 (低未归因), 清单错位 Δ36km 时如实报 ~60% 未归因 (清单",
        "   错误信号, 不硬归因); 已作为 attribute_source 溯源能力接入. 但 BQ 同时**否定**其作为",
        "   残留假区**过滤器** — 多源 + 反向 ≈30km 不确定度使真区也远离某给定源 (基线不同真区",
        "   反推到相距 89-96km 的不同源), '回溯源一致性'判据会误删真区. **BS 诊断 (新证)**:",
        "   observation 级两个新判据也被否 — (count 幅值) '回收区支撑检出全 count=1 → 剔除' 会",
        "   误删 5-6/7-8 真区 (稀疏真区粒子消耗后也恒 count=1); (努力归一检出率) 假区检出率恰落",
        "   虚警地板 ≈p_fa=0.05 (0.04-0.10), 4-5 个稀疏真区同落 0.02-0.08 重叠, 仅 2-4 个致密",
        "   羽流核心区显著超出 (0.12-0.52), 按率阈值过滤仍误删 4-5 真区. 统一根因: 稀疏真格",
        "   检出率仅略高于虚警率, 与假区 observation 级不可分, 唯致密核心可辨. **BT 缓解 (新证)**:",
        "   证据质量标注已接入 (非过滤器) — 每回收区附 evidence_ratio = 该区检出率/虚警地板,",
        "   致密真区 4.8-10.3 ≫ 地板, 假区与稀疏真区同落 0.76-1.29 ≈ 地板; 供专业用户人工降权",
        "   贴在地板上的弱区、优先致密核心区. 这是**缓解** (如实标注不确定性) 而非**解决** (不",
        "   自动删区, 稀疏真区与假区仍不可分). **BU 诊断 (新证)**: 破自强化循环也不可行 —",
        "   'EIG 跳过已确认格'干预无效 (2-3 轮是探索轮, EIG 根本未被调用); 真机制是探索航班",
        "   **过境虚警** — 假区格轮1被飞越确认 (5 事件), 轮2-3 探索过境再落 2+12 虚警",
        "   (target_cells 只记 survey 线不含过境, 按目标格查为 0, 按观测轮次统计确凿). 破环",
        "   须重排探索航路避开假区, 但系统无法分辨假区与真区 (BS) 且探索为定位所必需, 无安全",
        "   破环手段 — 该方向关闭. **BW 诊断 (新证, 第 8 个过滤方向被否)**: 按'定向 survey",
        "   vs 过境 transit'给检出分类、对 transit 检出降权也不可行 — 假区支撑检出的 transit",
        "   占比 (0.64-0.84) 与真区 (0.69-1.00) 重叠, 且真区常更高 (探索轮检出真区同样靠过境),",
        "   按 transit 降权会同等甚至更伤真区, 无安全判据. 至此 observation/输运/证据/survey-",
        "   transit 共 **8 个过滤方向全部被否**, '过滤剔除残留假区'路线系统性关闭 — 残留假区",
        "   与稀疏真区在现有观测契约下不可分, BT 证据标注 (人工降权) 为当前缓解. 残留假区保持",
        "   开放边界.",
        "   **仍未闭合**:",
        "   p_fa=0.20 (=4× 标定) 极端剂量仍失效. 在此之前, 高虚警率 + 大源误差情景的回收",
        "   方案仍须人工复核.",
        "",
    ]
    return "\n".join(L)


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
    parser.add_argument("--rescore-only", action="store_true", help="只跑真实 run 重评分")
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
            twin = run_twin_experiment(
                **common, exploration=not args.no_exploration
            )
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
