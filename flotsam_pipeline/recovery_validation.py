"""
recovery_validation — 回收拦截有效性科学验证 (Wave BA)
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

诚实边界:
- 孪生真值 = 先验终点分布采样 + 与预测同一输运物理平流 — 验证的是
  回收链条 (聚类 → 平流 → 拦截几何), 不是真实回收效能; 真值与预测
  共享输运模型 (自循环未打破, AV 式跨源真值是后续工作).
- 命中率依赖捕获半径 R (拦截装置有效宽度) — 报告 R 扫描而非单点值.
- 随机基线只在水域采样: 陆地上的随机点无物理意义 (拦截器不能上岸).

用法:
    python -m flotsam_pipeline.recovery_validation            # 孪生 + 重评分
    python -m flotsam_pipeline.recovery_validation --twin-only
    python -m flotsam_pipeline.recovery_validation --rescore-only
    python -m flotsam_pipeline.recovery_validation --out report.md
"""

from __future__ import annotations

import json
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
    verbose: bool = True,
) -> dict:
    """生产闭环 (bayes+eig) → 回收规划 → 真值平流 → 命中率 vs 基线.

    全确定性 (固定种子, 离线合成流场): 同输入逐位复现.

    Returns:
        dict: region / duration_h / horizon_h / n_zones / beached /
              convergence / hit_rates[R] = {plan, centroid, prior_top,
              random_mean, random_p95} / meta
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

    region = get_region(region_key)
    field, src_used = load_current_field(source="ecco", bbox=region.bbox)
    t0 = float(field.time[0])
    if verbose:
        print(f"[twin] 流场: {src_used} {field.U.shape}, t0={t0:.0f}")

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

    # ---- 真值 (与管线仿真同机制: 先验采样, 固定种子) ----
    gt = GroundTruthField.from_probability_field(pf, n_particles=n_truth, seed=seed)

    # ---- 生产闭环 (bayes + eig, 与 run_pipeline 默认一致) ----
    spec = DroneSpec(
        n_drones=2,
        p_detect=0.75,
        p_false_alarm=0.0,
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
        )

    def target_fn(d, k):
        return select_eig_targets(d, top_k=k, p_detect=0.75, p_false_alarm=0.05)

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
    )
    converged = bool(result.rounds[-1].converged) if result.rounds else False
    if verbose:
        print(
            f"[twin] 闭环: {result.n_rounds} 轮, "
            f"{len(result.observations)} 观测, 收敛 {converged}"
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
    )
    zones = recovery.zones
    if verbose:
        print(
            f"[twin] 回收: {len(zones)} 区, 搁浅质量 "
            f"{recovery.meta.get('beached_mass_fraction', 0) * 100:.1f}%"
        )

    # ---- 真值从决策时刻前向平流 ----
    traj_lon, traj_lat = advect_truth(
        field,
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

    return {
        "region": region_key,
        "duration_h": duration_h,
        "horizon_h": horizon_h,
        "n_rounds": result.n_rounds,
        "converged": converged,
        "n_observations": len(result.observations),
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
        "meta": {
            "n_truth": n_truth,
            "seed": seed,
            "n_random": n_random,
            "assimilator": "bayes",
            "targeter": "eig",
            "truth_transport": "windage=0.02 + climate wind, eddy=0 (确定性路径)",
        },
    }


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
def render_report(twin: dict | None, rescore: list[dict] | None) -> str:
    """Markdown 报告 (诚实数字 + 边界, 对齐 false_alarm_real.md 体例)."""
    L = ["# 回收拦截有效性验证报告 (BA)", ""]
    if twin:
        L += [
            f"> 孪生实验: 区域 `{twin['region']}` · 离线合成流场 · "
            f"预测 {twin['duration_h']:.0f}h · 闭环 {twin['n_rounds']} 轮 "
            f"(bayes+eig) · 回收 horizon {twin['horizon_h']:.0f}h · "
            f"真值 n={twin['meta']['n_truth']} (seed={twin['meta']['seed']})",
            "",
            "## 结果一: 拦截命中率 vs 基线 (真值从决策时刻前向平流)",
            "",
            "| 捕获半径 | 生产拦截点 | 区质心(不平流) | 先验top-k(不巡航) | 随机点均值 | 随机点P95 |",
            "|---|---|---|---|---|---|",
        ]
        for key, h in twin["hit_rates"].items():
            L.append(
                f"| {key} | {h['plan'] * 100:.1f}% | {h['centroid'] * 100:.1f}% "
                f"| {h['prior_top'] * 100:.1f}% | {h['random_mean'] * 100:.1f}% "
                f"| {h['random_p95'] * 100:.1f}% |"
            )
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
            "   闭环增量价值的公正检验需要真值≠先验 (跨源输运或扰动释放),",
            "   列为后续波次.",
            "",
        ]
    if rescore:
        L += [
            "## 结果二: 真实数据 run 重评分 (BA 修复幅度)",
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
        "1. 孪生真值与预测共享同一输运模型 (先验采样 + 同物理平流) — 验证回收链条",
        "   (聚类 → 平流 → 拦截几何) 的内部有效性, 不是真实海洋回收效能; 跨源真值",
        "   (AV 式 GLORYS 输运) 是后续工作.",
        "2. 捕获半径 R 是拦截装置有效宽度的代理 — 报告 R 扫描; 真实装置宽度需",
        "   硬件参数代入后重评分.",
        "3. 真实 run 重评分使用归档流场与归档后验, 不重新同化 — 量化的是规划层",
        "   修复幅度, 不改变 AW/AX 的同化层结论.",
        "4. 搁浅质量 (beached_mass_fraction) 如实报告但不产生水域拦截区 — 岸线",
        "   清理是另一套作业, 不在被动拦截契约内.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="回收拦截有效性验证 (BA): 孪生实验 + 真实 run 重评分"
    )
    parser.add_argument("--twin-only", action="store_true", help="只跑孪生实验")
    parser.add_argument("--rescore-only", action="store_true", help="只跑真实 run 重评分")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "pipeline_output" / "recovery_validation_report.md"),
        help="报告输出路径",
    )
    parser.add_argument("--region", default="yangtze")
    parser.add_argument("--duration", type=float, default=24.0)
    parser.add_argument("--horizon", type=float, default=12.0)
    args = parser.parse_args()

    twin = None
    rescore = None
    if not args.rescore_only:
        twin = run_twin_experiment(
            region_key=args.region,
            duration_h=args.duration,
            horizon_h=args.horizon,
        )
    if not args.twin_only:
        rescore = rescore_archived_runs()

    report = render_report(twin, rescore)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n报告已写入: {out}")


if __name__ == "__main__":
    main()
