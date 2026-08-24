"""
②b flight_briefing — 人工机组飞行简报 (mission_plan.json → 可读 Markdown)
==========================================================================

RFC 0002 模式 3 的机组侧文档: mission_plan.json 是机器可读契约 (给飞控/
回放器), 但**人工机组**需要一份能直接照着飞的简报 — 风窗口、逐架次航点
坐标与预计到达时刻、飞行后观测上传步骤.

渲染为简洁的 Markdown (等宽友好, 与控制台蓝图风格一致的克制排版):

    # 飞行简报 — <区域>
    ## 风窗口 (可飞行时段)
    ## 架次 #N (航点表: 序号/纬度/经度/预计到达)
    ## 飞行后: 观测上传

诚实边界 (写入简报): 航点时刻按恒定巡航速度估算, 不含盘旋/转弯/电量
曲线 — 是巡航规划, 不是飞控指令; 观测上传后系统才更新分布场.

用法:
    # CLI: 从 mission_plan.json 生成简报 (stdout 或 --out)
    python -m flotsam_pipeline.flight_briefing pipeline_output/mission_plan.json

    # 控制台: GET /api/run/{key}/briefing (按需渲染, 无需缓存)

设计参考: docs/rfcs/0002-drone-task-planner-api.md "模式 3"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .models import MissionPlan
from .plan_io import plan_from_json


def _iso(t_unix: float) -> str:
    return pd.Timestamp(t_unix, unit="s").isoformat() + "Z"


def _fmt_lat(lat: float) -> str:
    return f"{abs(lat):.4f}{'N' if lat >= 0 else 'S'}"


def _fmt_lon(lon: float) -> str:
    return f"{abs(lon):.4f}{'E' if lon >= 0 else 'W'}"


def _is_no_wind_sentinel(plan: MissionPlan) -> bool:
    """无风场时规划器生成单个全 horizon 哨兵窗口 (最大风速 0).

    见 mission_planner.find_wind_windows: wind_uv_fn=None →
    [WindWindow(t_start, t_end, max_wind_ms=0.0)]. 简报应把它还原为
    "无风约束", 而不是列出一个假窗口.
    """
    if len(plan.wind_windows) != 1 or not plan.sorties:
        return False
    w = plan.wind_windows[0]
    if w.max_wind_ms != 0.0:
        return False
    t0 = min(s.t_start for s in plan.sorties)
    t1 = max(s.t_end for s in plan.sorties)
    return w.t_start <= t0 and w.t_end >= t1


def render_briefing(
    plan: MissionPlan,
    region_name: str = "",
    run_key: str = "",
    prior_relpath: str = "",
) -> str:
    """MissionPlan → 人工机组飞行简报 (Markdown).

    Args:
        plan: 任务计划
        region_name: 区域名称 (标题)
        run_key: 运行键 (写入上传命令, 便于机组回放)
        prior_relpath: 该运行的 prior.nc 相对路径 (写入离线回放命令;
            空 = 不提示 --prior, 退回在线回放)
    """
    lines: list[str] = []
    title = f"飞行简报 — {region_name}" if region_name else "飞行简报"
    lines += [
        f"# {title}",
        "",
        f"- 生成时刻: {_iso(pd.Timestamp.now(tz='UTC').timestamp())}",
        f"- 架次: {plan.n_sorties}",
        f"- 总航程: {plan.total_distance_km:.1f} km",
        "",
    ]

    # ---- 风窗口 ----
    lines += ["## 风窗口 (可飞行时段)", ""]
    if plan.wind_windows and not _is_no_wind_sentinel(plan):
        for i, w in enumerate(plan.wind_windows, start=1):
            lines.append(
                f"{i}. {_iso(w.t_start)} → {_iso(w.t_end)} "
                f"(窗口内最大风速 {w.max_wind_ms:.1f} m/s)"
            )
    else:
        lines.append("- 无风约束 (未提供风场) — 全时段可飞")
    lines.append("")

    # ---- 逐架次航点 ----
    if plan.sorties:
        lines += ["## 架次", ""]
        for s in plan.sorties:
            lines += [
                f"### 无人机 #{s.drone_id}",
                "",
                f"- 起飞 {_iso(s.t_start)} → 返回 {_iso(s.t_end)} "
                f"(时长 {s.duration_h:.2f} h)",
                f"- 航程 {s.distance_km:.1f} km, 航点 {len(s.waypoints)} 个",
                "",
                "| # | 纬度 | 经度 | 预计到达 (UTC) |",
                "|---|------|------|----------------|",
            ]
            n = len(s.waypoints)
            for i, w in enumerate(s.waypoints):
                tag = ""
                if i == 0:
                    tag = " (起飞/基地)"
                elif i == n - 1:
                    tag = " (返回基地)"
                lines.append(
                    f"| {i + 1}{tag} | {_fmt_lat(w.lat)} | {_fmt_lon(w.lon)} "
                    f"| {_iso(w.t_arrive)} |"
                )
            lines.append("")
    else:
        lines += [
            "## 架次",
            "",
            "- 本运行无仿真架次 (离线回放模式: 观测来自真实飞行).",
            "",
        ]

    # ---- 飞行后: 观测上传 ----
    lines += [
        "## 飞行后: 观测上传",
        "",
        "1. 生成上传模板并填写观测:",
        "   ```",
        "   python -m flotsam_pipeline.observation_io --template --out obs.json",
        "   ```",
        "2. 校验上传文件:",
        "   ```",
        "   python -m flotsam_pipeline.observation_io --check obs.json",
        "   ```",
        "3. 回放进管线 (更新分布场/报告/回收规划):",
        "   ```",
    ]
    region_arg = run_key.split("_")[0] if run_key else "<区域键>"
    if prior_relpath:
        lines.append(
            f"   python -m flotsam_pipeline.run_pipeline --region {region_arg} "
            f"--prior {prior_relpath} --observations obs.json"
        )
    else:
        lines.append(
            f"   python -m flotsam_pipeline.run_pipeline --region {region_arg} "
            "--observations obs.json"
        )
    lines += [
        "   ```",
        "",
        "## 说明 (诚实边界)",
        "",
        "- 航点时刻按恒定巡航速度估算, 不含盘旋/转弯/电量曲线 — "
        "这是巡航规划, 不是飞控指令.",
        "- 分布场在观测上传并同化后才更新; 本简报是规划建议.",
        "- 预测精度继承预测子系统 (区域尺度 ~15-25 km, 可靠窗口 24-48 h).",
        "",
    ]
    return "\n".join(lines)


def briefing_from_plan_json(
    plan_path: str | Path,
    region_name: str = "",
    run_key: str = "",
    prior_relpath: str = "",
) -> str:
    """mission_plan.json 路径 → 飞行简报 Markdown."""
    plan = plan_from_json(plan_path)
    if not region_name:
        # plan_to_dict 把区域名写在顶层 region 字段
        import json

        d = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        region_name = d.get("region", "")
    return render_briefing(
        plan,
        region_name=region_name,
        run_key=run_key,
        prior_relpath=prior_relpath,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flotsam_pipeline.flight_briefing",
        description="从 mission_plan.json 生成人工机组飞行简报 (Markdown)",
    )
    ap.add_argument("plan", help="mission_plan.json 路径")
    ap.add_argument(
        "--out", type=str, default=None, help="输出路径 (缺省打印到 stdout)"
    )
    ap.add_argument(
        "--region", type=str, default="", help="区域名 (缺省读 plan 内字段)"
    )
    ap.add_argument("--run-key", type=str, default="", help="运行键 (写入上传命令)")
    ap.add_argument(
        "--prior", type=str, default="", help="prior.nc 相对路径 (写入离线回放命令)"
    )
    args = ap.parse_args(argv)

    plan_path = Path(args.plan)
    if not plan_path.exists():
        print(f"✗ 计划文件不存在: {plan_path}", file=sys.stderr)
        return 1
    try:
        text = briefing_from_plan_json(
            plan_path,
            region_name=args.region,
            run_key=args.run_key,
            prior_relpath=args.prior,
        )
    except ValueError as e:
        print(f"✗ 计划解析失败: {e}", file=sys.stderr)
        return 1

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"✓ 飞行简报已生成: {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
