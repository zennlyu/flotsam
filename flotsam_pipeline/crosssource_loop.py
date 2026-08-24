"""
crosssource_loop — 跨源闭环实验 (AV): GLORYS 当真相, HYCOM 当预测
==================================================================

背景 (诚实动机): 原 agentic 闭环的仿真演示里, ground truth 从预测概率场
自身采样 (`GroundTruthField.from_probability_field`), 因此"同化提升置信度"
是**同义反复** — 只证明管道通, 不证明系统有用。

本模块打破该循环: 用两家独立业务系统之间的分歧作为"真实不确定性"的代理:

    预测侧: HYCOM (美国) 流场 → 先验概率场 → 任务规划
    真相侧: GLORYS (欧洲) 流场输运同批释放粒子 → 真相粒子群
    勘察:   无人机按先验去飞, 对真相粒子群检测 (p_detect 抽样)
    同化:   观测回流更新先验 → 后验
    指标:   真相落入先验/后验 top-Z% 高概率区的比例 (命中率)
            覆盖 80% 真相所需搜索面积 (先验 vs 后验)

核心非循环断言: 若同化有效, 后验命中率先于验提升。

诚实边界 (禁止过度解读):
- GLORYS 是独立**模型**, 不是现实 — 本实验回答的是"当真相与预测的分歧
  达到两家业务系统间分歧量级时, 闭环能否收敛", 不是真实海况验证;
- 真实闭合仍以投放-追踪实验为准 (FIELD_EXPERIMENT_PROPOSAL);
- 单窗口单区域结果不外推。
"""

from __future__ import annotations

import numpy as np

DEFAULT_BBOX = (122.0, 126.0, 29.5, 33.0)  # 长江口域 (HYCOM 存档覆盖)
DEFAULT_START = None  # 默认 2024-06-01 (双存档交集)

HONEST_BOUNDARY = (
    "GLORYS is an INDEPENDENT MODEL, not reality — this experiment answers "
    "'when truth disagrees with prediction by the amount two operational "
    "systems disagree, does survey+assimilation converge?', NOT real-ocean "
    "validation; definitive closure requires the deploy-track-recover field "
    "experiment; single-window single-region result, do not extrapolate."
)


# ============================================================
# 指标 (纯函数)
# ============================================================
def assign_cells(
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    """真相点 → 最近格的扁平索引 (row-major, 与密度网格一致)."""
    glon = np.asarray(grid_lon, dtype=np.float64)
    glat = np.asarray(grid_lat, dtype=np.float64)
    ii = np.abs(np.asarray(lats)[:, None] - glat[None, :]).argmin(axis=1)
    jj = np.abs(np.asarray(lons)[:, None] - glon[None, :]).argmin(axis=1)
    return (ii * len(glon) + jj).astype(np.int64)


def hit_rate_top_fraction(
    density: np.ndarray,
    truth_cells: np.ndarray,
    top_fraction: float = 0.10,
) -> float:
    """真相粒子落入密度 top-Z% 格的比例 (面积口径的命中率)."""
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction 须在 (0,1], 得到 {top_fraction}")
    flat = np.asarray(density, dtype=np.float64).ravel()
    n_top = max(1, int(round(len(flat) * top_fraction)))
    top = np.argsort(flat)[::-1][:n_top]
    top_set = np.zeros(len(flat), dtype=bool)
    top_set[top] = True
    return float(top_set[np.asarray(truth_cells)].mean())


def mass_box_mask(density: np.ndarray, mass_q: float = 0.90) -> np.ndarray:
    """覆盖 density 总质量 mass_q 的最小格集 (扁平 bool 掩码).

    搜索论口径 (Koopman 概率盒): 按密度降序累积质量直到 ≥ mass_q。
    紧致分布下大量零密度格并列, 面积口径的 top-Z% 会退化为任意选零格;
    质量盒在触及零格前即停止, 无此退化。
    """
    if not (0.0 < mass_q <= 1.0):
        raise ValueError(f"mass_q 须在 (0,1], 得到 {mass_q}")
    flat = np.asarray(density, dtype=np.float64).ravel()
    total = flat.sum()
    if total <= 0:
        return np.zeros(len(flat), dtype=bool)
    order = np.argsort(flat)[::-1]
    cum = np.cumsum(flat[order]) / total
    stop = int(np.searchsorted(cum, min(mass_q, 1.0)) + 1)
    mask = np.zeros(len(flat), dtype=bool)
    mask[order[:stop]] = True
    return mask


def hit_rate_in_mass_box(
    density: np.ndarray,
    truth_cells: np.ndarray,
    mass_q: float = 0.90,
) -> float:
    """真相粒子落入"预测质量盒"(覆盖 mass_q 预测质量的最小格集) 的比例."""
    mask = mass_box_mask(density, mass_q)
    return float(mask[np.asarray(truth_cells)].mean())


def cells_to_cover(
    density: np.ndarray,
    truth_cells: np.ndarray,
    q: float = 0.80,
) -> int:
    """按密度降序累积, 覆盖 q 比例真相所需的最少格数."""
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q 须在 (0,1], 得到 {q}")
    flat = np.asarray(density, dtype=np.float64).ravel()
    order = np.argsort(flat)[::-1]
    counts = np.bincount(np.asarray(truth_cells), minlength=len(flat))
    cum = np.cumsum(counts[order]) / max(counts.sum(), 1)
    idx = int(np.searchsorted(cum, q))
    return min(idx + 1, len(flat))


# ============================================================
# 场加载 (注入点: 测试替换为合成场)
# ============================================================
def _load_pair_fields(bbox, start_unix: float, duration_h: float):
    """真实数据路径: A=HYCOM 历史 (预测), B=GLORYS my (真相).

    域外扩 0.5° 保证概率场网格边缘的插值不触界.
    """
    from .cmems_currents import fetch_glorys_currents
    from .hycom_currents import fetch_hycom_historical
    from .numpy_advector import CurrentField2D

    lon_min, lon_max, lat_min, lat_max = bbox
    m = 0.5
    ds_a = fetch_hycom_historical(
        lon_min - m,
        lon_max + m,
        lat_min - m,
        lat_max + m,
        start_unix=start_unix,
        duration_h=duration_h + 6,
    )
    ds_b = fetch_glorys_currents(
        lon_min - m,
        lon_max + m,
        lat_min - m,
        lat_max + m,
        start_unix=start_unix,
        duration_h=duration_h + 6,
    )
    return CurrentField2D(ds_a), CurrentField2D(ds_b)


# ============================================================
# 主实验
# ============================================================
def run_crosssource_experiment(
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    start_unix: float | None = None,
    duration_h: float = 48.0,
    n_truth: int = 1500,
    n_release_particles: int = 3000,
    grid_res_deg: float = 0.05,
    p_detect: float = 0.85,
    n_drones: int = 3,
    seed: int = 42,
    load_pair_fn=None,
    verbose: bool = True,
) -> dict:
    """跨源闭环: 预测(HYCOM) → 规划 → 对真相(GLORYS)勘察 → 同化 → 指标.

    Returns:
        dict: error / region / prior / posterior / metrics /
              n_observations / meta / honest_boundary
              prior/posterior 各含 hit_10/hit_20/cells_to_cover_80
    """
    import pandas as pd

    from .bayes_assimilation import assimilate_bayesian
    from .drone_simulator import DroneSimulator, GroundTruthField
    from .mission_planner import plan_mission
    from .models import DroneSpec, ReleaseSource
    from .probability_field import build_probability_field

    if start_unix is None:
        start_unix = pd.Timestamp("2024-06-01", tz="UTC").timestamp()
    load_pair_fn = load_pair_fn or _load_pair_fields

    out: dict = {"error": None, "region": f"bbox={bbox}", "n_observations": 0}
    try:
        fa, fb = load_pair_fn(bbox, start_unix, duration_h)
    except Exception as e:  # noqa: BLE001 - 统一降级
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    # ---- 释放源: 域中心单源 (配对设计: 两侧完全相同的释放) ----
    lon_c = (bbox[0] + bbox[1]) / 2
    lat_c = (bbox[2] + bbox[3]) / 2
    label = "crosssource-release"
    src = ReleaseSource(
        lon=lon_c,
        lat=lat_c,
        strength=1.0,
        n_particles=n_release_particles,
        label=label,
    )

    kw = dict(
        sources=[src],
        duration_h=duration_h,
        bbox=bbox,
        grid_res_deg=grid_res_deg,
        seed=seed,
    )
    p_a = build_probability_field(field=fa, **kw)  # 预测 (HYCOM)
    p_b = build_probability_field(field=fb, **kw)  # 真相分布 (GLORYS)

    # ---- 真相粒子群 (独立场输运的同批释放) ----
    gt = GroundTruthField.from_probability_field(
        p_b, n_particles=n_truth, seed=seed + 1
    )

    # ---- 任务规划 (基于先验) + 仿真勘察 (对真相) ----
    spec = DroneSpec(
        n_drones=n_drones,
        p_detect=p_detect,
        range_km=400.0,
        endurance_h=6.0,
        swath_width_m=400.0,
        base_lon=lon_c,
        base_lat=lat_c,
    )
    t_survey = start_unix + duration_h * 3600.0
    plan = plan_mission(p_a, spec, t_start=t_survey, planning_horizon_h=6.0)
    sim = DroneSimulator(gt, spec)
    obs = sim.execute_plan(plan)

    # ---- 同化 ----
    post = assimilate_bayesian(p_a, obs, plan=plan, p_detect=p_detect)

    # ---- 指标 ----
    truth_cells = assign_cells(p_a.lon, p_a.lat, gt.lons, gt.lats)
    in_domain = (
        (gt.lons >= p_a.lon[0])
        & (gt.lons <= p_a.lon[-1])
        & (gt.lats >= p_a.lat[0])
        & (gt.lats <= p_a.lat[-1])
    )
    tc = truth_cells[in_domain]
    n_out = int((~in_domain).sum())
    prior_d, post_d = p_a.prob, post.density
    metrics = {
        "prior_hit_box70": hit_rate_in_mass_box(prior_d, tc, 0.70),
        "post_hit_box70": hit_rate_in_mass_box(post_d, tc, 0.70),
        "prior_hit_box90": hit_rate_in_mass_box(prior_d, tc, 0.90),
        "post_hit_box90": hit_rate_in_mass_box(post_d, tc, 0.90),
        "prior_cells_to_cover_80": cells_to_cover(prior_d, tc, 0.80),
        "post_cells_to_cover_80": cells_to_cover(post_d, tc, 0.80),
        "n_truth": int(len(tc)),
        "n_truth_out_of_grid": n_out,
        "n_observations": int(sum(o.count for o in obs)),
    }
    out.update(
        {
            "metrics": metrics,
            "n_observations": metrics["n_observations"],
            "meta": {
                "bbox": list(bbox),
                "start_unix": start_unix,
                "duration_h": duration_h,
                "n_truth_requested": n_truth,
                "grid_res_deg": grid_res_deg,
                "p_detect": p_detect,
                "n_drones": n_drones,
                "seed": seed,
                "release_label": label,
            },
            "honest_boundary": HONEST_BOUNDARY,
        }
    )
    if verbose:
        print(
            f"[crosssource] 观测 {metrics['n_observations']} 条 | "
            f"box90 命中: 先验 {metrics['prior_hit_box90']:.3f} → "
            f"后验 {metrics['post_hit_box90']:.3f} | "
            f"cover80: {metrics['prior_cells_to_cover_80']} → "
            f"{metrics['post_cells_to_cover_80']} 格"
        )
    return out


# ============================================================
# 报告 + CLI
# ============================================================
def render_crosssource_report(res: dict) -> str:
    """跨源闭环实验 → markdown 报告."""
    lines = [
        "# 跨源闭环实验报告 (AV): GLORYS 当真相, HYCOM 当预测",
        "",
        f"> 区域: {res.get('region', '—')}",
        "",
    ]
    if res.get("error"):
        lines += [f"**实验失败**: {res['error']}", ""]
        return "\n".join(lines)

    m = res["metrics"]
    lines += [
        "同一批释放粒子分别由两家独立业务系统输运: 预测侧用 HYCOM 建",
        "先验并规划无人机; 真相侧用 GLORYS 输运生成真相粒子群。",
        "无人机对真相勘察的观测回流同化后, 度量定位能力的变化。"
        "'质量盒' = 覆盖对应分布 X% 质量的最小格集 (搜索论口径)。",
        "",
        "| 指标 | 先验 | 后验 | 变化 |",
        "|---|---|---|---|",
        f"| 真相落入预测质量盒 70% | {m['prior_hit_box70']:.3f} "
        f"| {m['post_hit_box70']:.3f} "
        f"| {m['post_hit_box70'] - m['prior_hit_box70']:+.3f} |",
        f"| 真相落入预测质量盒 90% | {m['prior_hit_box90']:.3f} "
        f"| {m['post_hit_box90']:.3f} "
        f"| {m['post_hit_box90'] - m['prior_hit_box90']:+.3f} |",
        f"| 覆盖 80% 真相所需格数 | {m['prior_cells_to_cover_80']} "
        f"| {m['post_cells_to_cover_80']} "
        f"| {m['post_cells_to_cover_80'] - m['prior_cells_to_cover_80']:+d} |",
        "",
        f"- 观测条数: {m['n_observations']} (p_detect={res['meta']['p_detect']})",
        f"- 真相粒子: {m['n_truth']} 在域内"
        + (
            f", {m['n_truth_out_of_grid']} 出域 (不计入)"
            if m["n_truth_out_of_grid"]
            else ""
        ),
        "",
        "**判读**: 质量盒命中率提升 > 0 即闭环在该分歧量级下收敛; ≤ 0 说明",
        "当前勘察/同化配置在该分歧下无增益 (诚实记录, 不调参粉饰)。",
        "",
        "---",
        "**诚实边界**: " + res.get("honest_boundary", ""),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m flotsam_pipeline.crosssource_loop [options]."""
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.crosssource_loop",
        description=(
            "跨源闭环实验 (需网络: HYCOM 存档 + CMEMS 登录); "
            "GLORYS 当真相, HYCOM 当预测"
        ),
    )
    ap.add_argument(
        "--bbox", default="122,126,29.5,33", help="lon_min,lon_max,lat_min,lat_max"
    )
    ap.add_argument("--start", default="2024-06-01", help="YYYY-MM-DD (须在双存档内)")
    ap.add_argument("--duration-h", type=float, default=48.0)
    ap.add_argument("--n-truth", type=int, default=1500)
    ap.add_argument("--p-detect", type=float, default=0.85)
    ap.add_argument("--n-drones", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import pandas as pd

    bbox = tuple(float(x) for x in args.bbox.split(","))
    start = float(pd.Timestamp(args.start, tz="UTC").timestamp())

    res = run_crosssource_experiment(
        bbox=bbox,
        start_unix=start,
        duration_h=args.duration_h,
        n_truth=args.n_truth,
        p_detect=args.p_detect,
        n_drones=args.n_drones,
    )
    report = render_crosssource_report(res)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    return 0 if res.get("error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
