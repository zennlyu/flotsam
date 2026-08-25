"""Wave AX 评分 — 真实海况虚警注入 run 的假阳性稳健性度量.

对归档 run 产物 (prior.nc + run_manifest.json + mission_plan.json +
distribution_field.nc + recovery_plan.json) 做离线评分:

1. 重建 ground truth (prior.nc + 固定种子 7, 与 run_pipeline 逐位一致);
2. 虚警格 = 有观测但无任何真值粒子的格 (格子级语义, 决策相关);
3. 后验中虚警格质量 / 已确认质量 (conf≥0.7, 回收规划输入) 中虚警占比;
4. 回收区质心是否落在虚警格;
5. 同一观测流离线 A/B: 贝叶斯 vs 启发式重同化 (复算管线末轮语义).

用法: python scripts/score_false_alarm_real.py [run_key ...]
不带参数时评分 AX 战役的三个真实数据 run.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "web_demo"))
sys.path.insert(0, str(REPO_ROOT))

from flotsam_pipeline.assimilation import assimilate  # noqa: E402
from flotsam_pipeline.bayes_assimilation import assimilate_bayesian  # noqa: E402
from flotsam_pipeline.drone_simulator import GroundTruthField  # noqa: E402
from flotsam_pipeline.models import MissionPlan, Observation  # noqa: E402
from flotsam_pipeline.plan_io import plan_from_dict  # noqa: E402
from flotsam_pipeline.probability_field import (  # noqa: E402
    load_probability_field_nc,
)

CONF_THRESHOLD = 0.7  # 与 run_adaptive_loop conf_target / 回收区聚类一致


def _cell(lon_grid, lat_grid, lon, lat):
    xi = int(np.argmin(np.abs(lon_grid - lon)))
    yi = int(np.argmin(np.abs(lat_grid - lat)))
    return (yi, xi)


def load_run(run_dir: Path) -> dict:
    pf = load_probability_field_nc(run_dir / "prior.nc")
    gt = GroundTruthField.from_probability_field(pf, n_particles=8000, seed=7)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    plan = plan_from_dict(json.loads((run_dir / "mission_plan.json").read_text()))
    obs = [
        Observation(
            t=o["t"],
            lon=o["lon"],
            lat=o["lat"],
            count=o["count"],
            confidence=o["confidence"],
            drone_id=o["drone_id"],
        )
        for o in manifest["observations"]
    ]
    ds = xr.open_dataset(run_dir / "distribution_field.nc")
    recovery = json.loads((run_dir / "recovery_plan.json").read_text())
    return {
        "pf": pf,
        "gt": gt,
        "manifest": manifest,
        "plan": plan,
        "obs": obs,
        "density": np.asarray(ds["plastic_density"].values),
        "confidence": np.asarray(ds["confidence"].values),
        "recovery": recovery,
    }


def false_alarm_cells(run: dict) -> set:
    """有观测但无任何真值粒子的格 (AW 战役口径)."""
    pf, gt, obs = run["pf"], run["gt"], run["obs"]
    obs_cells = {_cell(pf.lon, pf.lat, o.lon, o.lat) for o in obs}
    truth_cells = {_cell(pf.lon, pf.lat, lo, la) for lo, la in zip(gt.lons, gt.lats)}
    return obs_cells - truth_cells


def confirmed_fa_share(density, confidence, fa_cells) -> tuple[float, float, float]:
    """已确认质量 (conf≥0.7) 中虚警格占比. 返回 (占比, 已确认总质量, 虚警质量)."""
    confirmed = confidence >= CONF_THRESHOLD
    tot = float(density[confirmed].sum())
    fa_m = sum(float(density[y, x]) for y, x in fa_cells if confirmed[y, x])
    return (fa_m / tot if tot > 0 else 0.0), tot, fa_m


def split_round_plans(plan: MissionPlan, n_drones: int) -> list[MissionPlan]:
    """按跨轮全局唯一 drone_id 把汇总计划切回逐轮计划."""
    rounds: dict[int, list] = {}
    for s in plan.sorties:
        r = s.drone_id // n_drones
        rounds.setdefault(r, []).append(s)
    return [
        MissionPlan(sorties=rounds[r], wind_windows=plan.wind_windows)
        for r in sorted(rounds)
    ]


def score_run(run_dir: Path) -> dict:
    run = load_run(run_dir)
    fa = false_alarm_cells(run)
    density, confidence = run["density"], run["confidence"]
    share, conf_tot, fa_mass = confirmed_fa_share(density, confidence, fa)
    n_fa_obs = sum(
        1 for o in run["obs"] if _cell(run["pf"].lon, run["pf"].lat, o.lon, o.lat) in fa
    )
    zones = run["recovery"]["zones"]
    fa_zones = [
        z["zone_id"]
        for z in zones
        if _cell(run["pf"].lon, run["pf"].lat, z["lon"], z["lat"]) in fa
    ]
    return {
        "run": run_dir.name,
        "loop_config": run["manifest"].get("loop_config"),
        "n_obs": len(run["obs"]),
        "n_fa_obs": n_fa_obs,
        "n_fa_cells": len(fa),
        "posterior_fa_mass": float(sum(density[y, x] for y, x in fa)),
        "confirmed_mass": conf_tot,
        "confirmed_fa_share": share,
        "confirmed_fa_mass": fa_mass,
        "n_zones": len(zones),
        "fa_zones": fa_zones,
        "_run": run,
        "_fa": fa,
    }


def offline_ab(run: dict, p_false_alarm: float) -> dict:
    """同一观测流, 贝叶斯 vs 启发式重同化 (管线末轮语义: 全观测+全计划)."""
    pf, obs, plan, manifest = run["pf"], run["obs"], run["plan"], run["manifest"]
    # drone_id 跨轮全局唯一 (0,1 | 2,3 | 4,5...) → 每轮机数 = 总数/轮数
    n_ids = len({s.drone_id for s in plan.sorties})
    n_rounds = max(1, int(manifest["summary"].get("n_rounds") or 1))
    per_round = max(1, n_ids // n_rounds)
    plans = split_round_plans(plan, per_round)
    d_bayes = assimilate_bayesian(
        pf,
        obs,
        plan=plans,
        swath_width_m=500.0,
        p_detect=0.75,
        p_false_alarm=p_false_alarm,
    )
    d_heur = assimilate(pf, obs, alpha=2.0, swath_width_m=500.0)
    return {"bayes": d_bayes, "heuristic": d_heur, "plans": plans}


def recovery_zone_fa(d, fa_cells) -> list[int]:
    """回收区质心落在虚警格上的区 id (管线同参数: conf≥0.7, top5, 15km 聚类).

    拦截点平流只移动 intercept 坐标, 区质心由已确认格聚类决定, 与
    current_field 无关 → 离线评分可省略流场.
    """
    from flotsam_pipeline.recovery import plan_recovery

    rec = plan_recovery(
        d,
        current_field=None,
        t_start=None,
        horizon_h=0.0,
        conf_threshold=CONF_THRESHOLD,
        top_k=5,
        cluster_radius_km=15.0,
    )
    return [
        z.zone_id
        for z in rec.zones
        if _cell(d.lon, d.lat, z.lon, z.lat) in fa_cells
    ]


def main():
    root = REPO_ROOT / "pipeline_output" / "runs"
    keys = sys.argv[1:] or [
        "yangtze_20260825T010429Z",  # 基线: bayes+eig, p_fa=0
        "yangtze_20260825T010452Z",  # 注入: bayes+eig, p_fa=0.15
    ]
    results = {}
    for k in keys:
        r = score_run(root / k)
        results[k] = r
        print(
            f"== {k} | config={r['loop_config']}\n"
            f"   obs={r['n_obs']} (虚警观测 {r['n_fa_obs']}) 虚警格={r['n_fa_cells']}\n"
            f"   后验虚警质量={r['posterior_fa_mass']:.4f} "
            f"已确认质量={r['confirmed_mass']:.4f} "
            f"已确认中虚警占比={r['confirmed_fa_share'] * 100:.2f}%\n"
            f"   回收区 {r['n_zones']} 个, 质心落虚警格: {r['fa_zones'] or '无'}"
        )

    # 同一观测流 (bayes+FA run) 离线 A/B
    fa_run = results["yangtze_20260825T010452Z"]["_run"]
    fa = results["yangtze_20260825T010452Z"]["_fa"]
    ab = offline_ab(fa_run, p_false_alarm=0.15)
    print("\n== 同一 482 条观测流离线 A/B (真实 HYCOM 先验, 同先验同观测) ==")
    for name in ("bayes", "heuristic"):
        d = ab[name]
        share, tot, fa_m = confirmed_fa_share(d.density, d.confidence, fa)
        zones_fa = recovery_zone_fa(d, fa)
        print(
            f"   {name}: 已确认质量={tot:.4f}, 其中虚警={fa_m:.4f} "
            f"({share * 100:.2f}%), 回收区质心落虚警格: {zones_fa or '无'}"
        )
    # sanity: 离线贝叶斯应复现管线后验
    pipe = fa_run["density"]
    diff = float(np.abs(ab["bayes"].density - pipe).max())
    print(f"   [sanity] 离线贝叶斯 vs 管线后验 max|Δdensity| = {diff:.2e}")
    # 先验同一性 (三个 run 应共享同一 HYCOM 缓存场)
    h = {
        k: hashlib.md5(
            (root / k / "prior.nc").read_bytes()
        ).hexdigest()[:8]
        for k in keys
    }
    print(f"   [sanity] prior.nc 指纹: {h}")


if __name__ == "__main__":
    main()
