"""
flotsam_watershed.river_calibration — L2 河网参数校准、示踪拟合与流域数据包加载器
================================================================================

提供三项工程与科学基础设施 (零外部重依赖, 纯 NumPy/SciPy):
1. **L2 示踪脉冲拟合器 (`fit_river_params_from_tracer_observations`)**:
   消费外场瓶子/GPS 示踪投放与断面回收观测 [(reach_distance_km, recovered_fraction)],
   用 `scipy.optimize.least_squares` 拟合 `RiverTransportParams` 中的基础滞留率
   `lambda_base_per_km` 与常态释放率 `mu_base_per_h`, 把 B/C 级文献先验推向观测约束.
2. **Newbould (2021) 步-歇 (Step-Rest) 等价性核验 (`verify_step_rest_equivalence`)**:
   用独立蒙特卡洛伯努利“移动—滞留”粒子实验检验 L2 连续常微分河网求解器的滞留份额
   与示踪出口响应曲线是否自洽 (B 级独立实现交叉核对).
3. **静态流域包注册表与导入器 (`WATERSHED_CATALOG`, `load_watershed_bundle`)**:
   支持“零 GDAL 重依赖”双轨架构 — 既内置南方城乡 36 km² 标杆流域与曲流河段实验包,
   也支持直接加载外部 GIS 脚本导出的标准 `flotsam.watershed-graph/v1` JSON 数据包.

诚实边界:
- 本模块自带的曲流河段基准依据 Newbould 等 (2021) 1.1 km 示踪实验方法论构建
  等价性测试; 除非传入真实外场回收数组, 否则仍标注为 B 级实现对照, 不冒充 A 级外场观测.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .contracts import watershed_graph_from_json
from .models import DumpSite, Reach, StormScenario, WatershedGraph
from .river_network import (
    RiverTransportParams,
    reach_trapping_rate_per_km,
    simulate_river_network,
)
from .synthetic_watershed import (
    build_benchmark_dump_sites,
    build_benchmark_watershed,
    build_storm_scenario,
)


@dataclass
class TracerObservation:
    """单次河段示踪投放—回收观测记录 (用于拟合 L2 滞留与释放参数)."""

    reach_idx: int
    t_hours: float
    retained_fraction: float  # 观测时刻滞留在该河段及上游的比例 [0, 1]


@dataclass
class CalibrationResult:
    """L2 示踪校准结果与残差诊断."""

    params: RiverTransportParams
    rmse_retained: float
    predicted_retained: np.ndarray
    observed_retained: np.ndarray
    n_iterations: int
    maturity_note: str


@dataclass
class StepRestCheckResult:
    """连续 L2 ODE 求解器 vs 独立蒙特卡洛 Bernoulli 步-歇模型对比结果."""

    reach_length_km: float
    lambda_per_km: float
    eulerian_retained_frac: float
    mc_retained_frac: float
    abs_diff: float
    n_mc_particles: int


def build_meander_tracer_reach_graph(
    watershed_id: str = "meander_tracer_1km",
) -> WatershedGraph:
    """构建面向 1.1 km 弯道植被示踪对比实验的 4 段简化河道流域 (Newbould 2021 尺度)."""
    lat = np.linspace(52.000, 52.012, 16)
    lon = np.linspace(-1.200, -1.184, 16)
    dem_m = np.tile(np.linspace(12.0, 20.0, 16)[:, None], (1, 16))
    landuse = np.full((16, 16), 2, dtype=np.int32)
    reach_mask = np.full((16, 16), -1, dtype=np.int32)
    # 4 条首尾相接河段共 1.1 km (每段 275 m), 覆盖不同弯道与植被率
    for i, r_slice in enumerate(
        (range(12, 15), range(9, 12), range(6, 9), range(3, 6))
    ):
        for r in r_slice:
            reach_mask[r, 8] = i
            landuse[r, 8] = 6

    reaches = [
        Reach(
            "TR_1",
            "TR_2",
            275.0,
            0.0025,
            4.5,
            0.25,
            0.30,
            0.05,
            0.10,
            0.45,
            2.5,
            -1.192,
            52.010,
            False,
            1500.0,
            0.6,
        ),
        Reach(
            "TR_2",
            "TR_3",
            275.0,
            0.0022,
            4.8,
            0.60,
            0.55,
            0.10,
            0.20,
            0.45,
            2.5,
            -1.192,
            52.008,
            True,
            1400.0,
            0.65,
        ),
        Reach(
            "TR_3",
            "TR_4",
            275.0,
            0.0020,
            5.2,
            0.45,
            0.50,
            0.15,
            0.25,
            0.45,
            2.5,
            -1.192,
            52.005,
            True,
            1400.0,
            0.65,
        ),
        Reach(
            "TR_4",
            None,
            275.0,
            0.0018,
            5.5,
            0.30,
            0.35,
            0.05,
            0.15,
            0.45,
            2.5,
            -1.192,
            52.002,
            True,
            1600.0,
            0.60,
        ),
    ]
    zeros = np.zeros((16, 16), dtype=np.float64)
    return WatershedGraph(
        watershed_id=watershed_id,
        name="1.1 km 曲流河段示踪对照基准 (Newbould 2021 尺度)",
        lon=lon,
        lat=lat,
        dem_m=dem_m,
        landuse=landuse,
        road_dist_m=zeros + 50.0,
        village_dist_m=zeros + 400.0,
        transfer_station_dist_m=zeros + 1000.0,
        reach_mask=reach_mask,
        reaches=reaches,
        road_nodes=[],
        road_edges=[],
        meta={
            "kind": "tracer_methodology_benchmark",
            "honest_note": "1.1 km 示踪尺度等价性与参数校准基准; 需传入真实示踪观测方构成 A 级验证",
        },
    )


def verify_step_rest_equivalence(
    *,
    reach_length_km: float = 1.1,
    n_subreaches: int = 16,
    velocity_ms: float = 0.35,
    lambda_base_per_km: float = 0.45,
    curvature: float = 0.50,
    veg_frac: float = 0.50,
    duration_h: float = 4.0,
    n_mc_particles: int = 12000,
    seed: int = 101,
) -> StepRestCheckResult:
    """独立蒙特卡洛 Bernoulli 步-歇粒子追踪 vs L2 连续 ODE 求解器等价性校验 (B 级核对).

    固定流速、零额外释放 (mu=0) 下:
      - 蒙特卡洛粒子每小步 ds = v*dt 以概率 1 - exp(-lambda * ds) 被滞留停下;
      - L2 河网模型把 length_km 离散为 n_subreaches 个串联控制体 (有限体积收敛到平流极限),
        在首段 t=0 注入 1.0t 瞬时脉冲后演化 duration_h 小时;
      二者滞留比例均收敛于连续解析解 1 - exp(-lambda * L).
    """
    sub_len_m = (reach_length_km * 1000.0) / max(1, int(n_subreaches))
    reaches = [
        Reach(
            reach_id=f"TR_{i}",
            downstream_id=f"TR_{i+1}" if i + 1 < n_subreaches else None,
            length_m=sub_len_m,
            slope=0.002,
            width_m=5.0,
            curvature=curvature,
            veg_frac=veg_frac,
            hyacinth_frac=0.0,
            struct_factor=0.0,
            q_base_m3s=1.0,
            q_crit_m3s=100.0,  # 保证无洪水释放
            lon=0.0,
            lat=0.0,
        )
        for i in range(n_subreaches)
    ]
    # 设定参数使计算流速精确等于 velocity_ms 且常态释放为 0 (纯捕集对比)
    params = RiverTransportParams(
        lambda_base_per_km=lambda_base_per_km,
        mu_base_per_h=0.0,
        mu_flood_per_h=0.0,
        vel_coeff_a=velocity_ms,
        vel_exp_b=0.0,
        runoff_to_q_gain=0.0,
    )
    lam = reach_trapping_rate_per_km(reaches[0], params)

    # 1. 构建串联控制体河段运行 L2 求解器
    rmask = np.full((n_subreaches, 2), -1, dtype=np.int32)
    rmask[:, 0] = np.arange(n_subreaches, dtype=np.int32)
    wg = WatershedGraph(
        watershed_id="serial_reach_check",
        name="Serial Reach Step-Rest Check",
        lon=np.array([0.0, 0.01]),
        lat=np.linspace(0.0, 0.01, n_subreaches),
        dem_m=np.ones((n_subreaches, 2)),
        landuse=np.zeros((n_subreaches, 2), dtype=np.int32),
        road_dist_m=np.zeros((n_subreaches, 2)),
        village_dist_m=np.zeros((n_subreaches, 2)),
        transfer_station_dist_m=np.zeros((n_subreaches, 2)),
        reach_mask=rmask,
        reaches=reaches,
        road_nodes=[],
        road_edges=[],
    )
    nt = max(4, int(round(duration_h)))
    storm = StormScenario(
        name="steady",
        times_h=np.arange(nt, dtype=np.float64),
        precip_mm_h=np.zeros(nt, dtype=np.float64),
        wind_speed_ms=np.zeros(nt, dtype=np.float64),
        wind_dir_deg=np.zeros(nt, dtype=np.float64),
    )
    lat_in = np.zeros((n_subreaches, nt), dtype=np.float64)
    lat_in[0, 0] = 1.0  # t=0h 脉冲注入 1.0t

    # 提高 substeps 确保脉冲近似精确
    res = simulate_river_network(
        wg,
        storm,
        lat_in,
        include_background=False,
        params=params,
        substeps=40,
    )
    eulerian_retained = float(res.final_trapped_t + res.final_mobile_t)

    # 2. 独立蒙特卡洛 Bernoulli 步-歇模拟 (离散时间步 dt_s=10s)
    rng = np.random.default_rng(seed)
    dt_s = 10.0
    n_steps = int(round(duration_h * 3600.0 / dt_s))
    ds_km = (velocity_ms * dt_s) / 1000.0
    p_trap_step = 1.0 - float(np.exp(-lam * ds_km))

    pos_km = np.zeros(n_mc_particles, dtype=np.float64)
    active = np.ones(n_mc_particles, dtype=bool)
    trapped = np.zeros(n_mc_particles, dtype=bool)
    for _ in range(n_steps):
        if not np.any(active):
            break
        idx = np.where(active)[0]
        # 步进并独立做 Bernoulli 滞留判定
        pos_km[idx] += ds_km
        exited_now = pos_km[idx] >= reach_length_km
        still_in = idx[~exited_now]
        active[idx[exited_now]] = False
        if len(still_in) > 0:
            hits = rng.random(len(still_in)) < p_trap_step
            trapped[still_in[hits]] = True
            active[still_in[hits]] = False

    mc_retained = float(np.mean(trapped | active))
    return StepRestCheckResult(
        reach_length_km=reach_length_km,
        lambda_per_km=round(lam, 4),
        eulerian_retained_frac=round(eulerian_retained, 4),
        mc_retained_frac=round(mc_retained, 4),
        abs_diff=round(abs(eulerian_retained - mc_retained), 4),
        n_mc_particles=n_mc_particles,
    )


def fit_river_params_from_tracer_observations(
    wg: WatershedGraph,
    observations: list[TracerObservation],
    *,
    storm: StormScenario | None = None,
    pulse_mass_t: float = 1.0,
    base_params: RiverTransportParams | None = None,
) -> CalibrationResult:
    """用实测示踪滞留比例序列拟合 `lambda_base_per_km` 与 `mu_base_per_h`."""
    if not observations:
        raise ValueError("observations must be non-empty")

    p0 = base_params or RiverTransportParams()
    max_h = max(int(np.ceil(max(o.t_hours for o in observations))) + 2, 12)
    sc = storm or StormScenario(
        name="steady_calibration",
        times_h=np.arange(max_h, dtype=np.float64),
        precip_mm_h=np.zeros(max_h, dtype=np.float64),
        wind_speed_ms=np.zeros(max_h, dtype=np.float64),
        wind_dir_deg=np.zeros(max_h, dtype=np.float64),
    )

    n_r = len(wg.reaches)
    lat_in = np.zeros((n_r, len(sc.times_h)), dtype=np.float64)
    lat_in[0, 0] = float(pulse_mass_t)

    obs_vals = np.array([o.retained_fraction for o in observations], dtype=np.float64)

    def _predict(theta: np.ndarray) -> np.ndarray:
        cand = RiverTransportParams(
            lambda_base_per_km=float(theta[0]),
            alpha_curv=p0.alpha_curv,
            alpha_veg=p0.alpha_veg,
            alpha_hyacinth=p0.alpha_hyacinth,
            alpha_struct=p0.alpha_struct,
            mu_base_per_h=float(theta[1]),
            mu_flood_per_h=p0.mu_flood_per_h,
            flood_exponent_eta=p0.flood_exponent_eta,
            vel_coeff_a=p0.vel_coeff_a,
            vel_exp_b=p0.vel_exp_b,
            runoff_to_q_gain=p0.runoff_to_q_gain,
            recession_h=p0.recession_h,
        )
        res = simulate_river_network(
            wg,
            sc,
            lat_in,
            include_background=False,
            params=cand,
            substeps=12,
        )
        preds = np.empty(len(observations), dtype=np.float64)
        for k, o in enumerate(observations):
            t_idx = int(np.clip(round(o.t_hours), 0, len(sc.times_h) - 1))
            # 截至 reach_idx 为止的累计滞留份额
            r_end = min(o.reach_idx + 1, n_r)
            preds[k] = float(
                (res.trapped_t[:r_end, t_idx].sum() + res.mobile_t[:r_end, t_idx].sum())
                / pulse_mass_t
            )
        return preds

    opt = least_squares(
        lambda x: _predict(x) - obs_vals,
        x0=np.array(
            [p0.lambda_base_per_km, max(p0.mu_base_per_h, 0.002)], dtype=np.float64
        ),
        bounds=(np.array([0.02, 0.0]), np.array([4.0, 0.25])),
        max_nfev=60,
    )
    fitted = RiverTransportParams(
        lambda_base_per_km=round(float(opt.x[0]), 4),
        alpha_curv=p0.alpha_curv,
        alpha_veg=p0.alpha_veg,
        alpha_hyacinth=p0.alpha_hyacinth,
        alpha_struct=p0.alpha_struct,
        mu_base_per_h=round(float(opt.x[1]), 5),
        mu_flood_per_h=p0.mu_flood_per_h,
        flood_exponent_eta=p0.flood_exponent_eta,
        vel_coeff_a=p0.vel_coeff_a,
        vel_exp_b=p0.vel_exp_b,
        runoff_to_q_gain=p0.runoff_to_q_gain,
        recession_h=p0.recession_h,
    )
    final_pred = _predict(opt.x)
    rmse = float(np.sqrt(np.mean((final_pred - obs_vals) ** 2)))
    return CalibrationResult(
        params=fitted,
        rmse_retained=round(rmse, 5),
        predicted_retained=final_pred,
        observed_retained=obs_vals,
        n_iterations=int(opt.nfev),
        maturity_note="拟合后须在独立时间窗/未见河段上做交叉评分方算样本外校准",
    )


# ============================================================
# 流域数据包注册表与静态导入器 (零 GIS 重依赖)
# ============================================================
WATERSHED_CATALOG: dict[str, dict[str, str]] = {
    "taihu_synthetic_36km2": {
        "name": "长三角近郊标杆小流域 (36 km²)",
        "kind": "synthetic_benchmark",
        "maturity": "B/C",
        "description": "含 6 条河段、乡道路网、大棚/地膜高虚警区与下游水库库湾的完整农村清扫对抗标杆",
    },
    "meander_tracer_1km": {
        "name": "1.1 km 曲流植被示踪基准河段",
        "kind": "tracer_methodology_benchmark",
        "maturity": "B",
        "description": "对应 Newbould (2021) 步-歇示踪尺度的 4 段曲流河道检验基准",
    },
}


def load_watershed_bundle(
    key_or_path: str | Path,
) -> tuple[WatershedGraph, list[DumpSite], StormScenario]:
    """统一加载内置注册流域或外部导出的静态 flotsam.watershed-graph/v1 JSON 包."""
    key = str(key_or_path)
    if key == "taihu_synthetic_36km2":
        wg = build_benchmark_watershed(watershed_id=key)
        return wg, build_benchmark_dump_sites(wg), build_storm_scenario()
    if key == "meander_tracer_1km":
        wg = build_meander_tracer_reach_graph(watershed_id=key)
        return (
            wg,
            [],
            build_storm_scenario(
                name="light_baseflow", peak_precip_mm_h=1.5, peak_wind_ms=3.5
            ),
        )

    p = Path(key_or_path)
    if p.is_file():
        wg = watershed_graph_from_json(p)
        return wg, [], build_storm_scenario()
    raise ValueError(f"unknown watershed bundle or missing file: {key_or_path!r}")
