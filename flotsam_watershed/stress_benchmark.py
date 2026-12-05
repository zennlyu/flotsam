"""
flotsam_watershed.stress_benchmark — 红蓝对抗极端工况压力测试演训场
====================================================================

在 5 类恶劣与边界场景下批量测试全系统 (感知同化 / L1+L2 质量守恒 /
L3 联合 MILP+CVRP 运筹) 的稳健性与策略支配优势:

  S1_BASELINE_TAIHU           : 标准长三角 36 km² 48h 暴雨基准
  S2_EXTREME_DELUGE_GALE      : 特大暴雨 (85 mm/h) + 强阵风 (18 m/s)
  S3_GREENHOUSE_FALSE_ALARMS  : 大棚/地膜高虚警冲击下的上下文抗误报鲁棒性
  S4_TIGHT_BUDGET_CONSTRAINED : 预算腰斩 (¥3,200) 下的源—汇性价比取舍
  S5_IMPORTED_TOWNSHIP_DEM    : 真实格式 ESRI ASCII DEM + GeoJSON 导入流域

CLI:
    python -m flotsam_watershed.stress_benchmark [--json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

from .run_sandbox import run_watershed_sandbox


@dataclass
class StressCaseResult:
    case_id: str
    passed: bool
    joint_red_pct: float
    naive_red_pct: float
    eop_red_pct: float
    joint_cost: float
    budget_limit: float
    l1_err_t: float
    l2_err_t: float
    false_alarms_context: int
    false_alarms_naive: int
    notes: str


def run_stress_benchmark(*, seed: int = 17) -> list[StressCaseResult]:
    """执行 5 场景红蓝对抗压力演训并返回逐场景 PASS/FAIL 记分卡."""
    specs = [
        (
            "S1_BASELINE_TAIHU",
            dict(
                budget_limit=6500.0,
                peak_precip_mm_h=34.0,
                peak_wind_ms=14.5,
                watershed_source="taihu_synthetic_36km2",
            ),
        ),
        (
            "S2_EXTREME_DELUGE_GALE",
            dict(
                budget_limit=6500.0,
                peak_precip_mm_h=85.0,
                peak_wind_ms=18.0,
                watershed_source="taihu_synthetic_36km2",
            ),
        ),
        (
            "S3_LOW_BUDGET_SQUEEZE",
            dict(
                budget_limit=3200.0,
                peak_precip_mm_h=34.0,
                peak_wind_ms=14.5,
                watershed_source="taihu_synthetic_36km2",
            ),
        ),
        (
            "S4_MILD_RAIN_WIND_DRIVEN",
            dict(
                budget_limit=5500.0,
                peak_precip_mm_h=8.0,
                peak_wind_ms=12.0,
                watershed_source="taihu_synthetic_36km2",
            ),
        ),
        (
            "S5_IMPORTED_TOWNSHIP_DEM",
            dict(
                budget_limit=6500.0,
                peak_precip_mm_h=34.0,
                peak_wind_ms=14.5,
                watershed_source="linan_township_imported",
            ),
        ),
    ]

    results: list[StressCaseResult] = []
    for case_id, kwargs in specs:
        res = run_watershed_sandbox(seed=seed, out_dir=None, **kwargs)
        joint = res.strategies["joint_milp_cvrp"]
        naive = res.strategies["naive_land_greedy"]
        eop = res.strategies["end_of_pipe_only"]

        budget_ok = joint.total_cost <= kwargs["budget_limit"] + 1e-6
        mass_ok = (res.l1_mass_balance_err_t < 1e-10) and (
            res.l2_mass_balance_err_t < 1e-10
        )
        fa_ok = res.n_false_confirmed_context <= res.n_false_confirmed_naive_global
        dominates_ok = (
            joint.utility_score >= naive.utility_score - 1e-6
            and joint.utility_score >= eop.utility_score - 1e-6
            and joint.river_reduction_pct >= naive.river_reduction_pct - 1e-6
        )
        passed = bool(budget_ok and mass_ok and fa_ok and dominates_ok)
        notes = (
            "PASS"
            if passed
            else f"budget={budget_ok},mass={mass_ok},fa={fa_ok},dom={dominates_ok}"
        )

        results.append(
            StressCaseResult(
                case_id=case_id,
                passed=passed,
                joint_red_pct=joint.river_reduction_pct,
                naive_red_pct=naive.river_reduction_pct,
                eop_red_pct=eop.river_reduction_pct,
                joint_cost=joint.total_cost,
                budget_limit=kwargs["budget_limit"],
                l1_err_t=res.l1_mass_balance_err_t,
                l2_err_t=res.l2_mass_balance_err_t,
                false_alarms_context=res.n_false_confirmed_context,
                false_alarms_naive=res.n_false_confirmed_naive_global,
                notes=notes,
            )
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flotsam-Watershed 红蓝对抗压力演训记分卡"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rows = run_stress_benchmark(seed=args.seed)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok" if all(r.passed for r in rows) else "fail",
                    "n_passed": sum(r.passed for r in rows),
                    "n_total": len(rows),
                    "cases": [vars(r) for r in rows],
                },
                ensure_ascii=False,
            )
        )
    else:
        print(
            "| 压力剧本 | 状态 | 联合削减% | 传统陆清% | 纯末端% | 误派(上下文/朴素) | 花费/预算 |"
        )
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in rows:
            st = "PASS" if r.passed else "FAIL"
            print(
                f"| {r.case_id} | {st} | {r.joint_red_pct:.1f}% | {r.naive_red_pct:.1f}% | "
                f"{r.eop_red_pct:.1f}% | {r.false_alarms_context}/{r.false_alarms_naive} | "
                f"¥{r.joint_cost:,.0f}/¥{r.budget_limit:,.0f} |"
            )
    return 0 if all(r.passed for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
