"""
drogue_windage — 拖伞状态天然风滑实验 (AL1)
=============================================

GDP 浮标自带拖伞丢失日期 (drogue_lost_date): 同一只浮标, 丢失前是
"近零风滑的水团示踪" (15 m 拖伞), 丢失后变成 "有风滑暴露的漂浮物"
(只有水面浮标体). 这构成一组**真实海况下的天然对照实验**:

    拖伞在位段 vs 脱落段 的预测技巧随 windage 档位的变化差异
    → 直接约束"漂浮物风滑系数"的真实量级

这正是 AA 波 windage 扫描留下的缺口: "浮标拟合最优 0–0.5% 是拖伞
口径, 塑料文献 0.5–5%, 方向与幅度需专门实验闭合". 本实验用公开数据
免费获得该偏差的方向性证据 — 不需要海上投放.

方法:
    1. split_tracks_by_drogue: 把每条轨迹按拖伞状态切成连续段
    2. 对每组 × 每个 windage 档跑 validate_against_drifters
    3. 组间判别: Mann-Whitney U (技巧分布是否系统性不同)
       + 各组最优 windage 档对比

预期 (可证伪): 若 Leeway 物理成立, 脱落段在高 windage 档的技巧衰减
应显著慢于在位段 (脱落浮标确实被风推).

诚实边界:
- 脱落段的"有效 windage"是浮标体 (~0.4 m 球形) 而非塑料片 — 给出
  的量级是**下界方向性约束**, 不能直接当作塑料参数;
- 拖伞丢失时刻有观测误差 (DrogueDetectSensor); 分段边界 ±6h;
- 样本按区域/窗口变化大 — 报告必须带 n.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .external_validation import DrifterTrack, validate_against_drifters


def split_tracks_by_drogue(
    tracks: list[DrifterTrack],
    min_points: int = 12,
) -> dict:
    """把带拖伞信息的轨迹切成连续同状态段.

    Returns:
        {"drogued": [DrifterTrack], "undrogued": [...],
         "n_skipped_no_info": int}
        子轨迹 id 后缀 `_d{start}` / `_u{start}` (起点索引).
    """
    groups: dict[str, list[DrifterTrack]] = {
        "drogued": [],
        "undrogued": [],
        "n_skipped_no_info": 0,
    }
    for trk in tracks:
        if trk.drogue is None or len(trk.drogue) != len(trk.time):
            groups["n_skipped_no_info"] += 1
            continue
        flag = np.asarray(trk.drogue, dtype=bool)
        # 连续同状态段边界
        change = np.where(np.diff(flag.astype(int)) != 0)[0] + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(flag)]])
        was_split = len(starts) > 1
        for s, e in zip(starts, ends):
            if e - s < min_points:
                continue
            state = "drogued" if flag[s] else "undrogued"
            # 全程单状态 → 保留原 id; 真正被切开才加后缀
            suffix = (f"_{'d' if flag[s] else 'u'}{s}") if was_split else ""
            groups[state].append(
                DrifterTrack(
                    drifter_id=f"{trk.drifter_id}{suffix}",
                    time=trk.time[s:e].copy(),
                    lon=trk.lon[s:e].copy(),
                    lat=trk.lat[s:e].copy(),
                    meta=dict(trk.meta),
                )
            )
    return groups


def _median_skill(results) -> float:
    if not results:
        return float("nan")
    return float(np.median([r.skill for r in results]))


def mannwhitney_p(skills_a: list[float], skills_b: list[float]):
    """组间技巧分布差异的 MW-U 显著性; 样本不足/全常数返回 None."""
    from scipy.stats import mannwhitneyu

    a = np.asarray(skills_a, dtype=np.float64)
    b = np.asarray(skills_b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0
    try:
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except ValueError:
        return None


def run_drogue_windage_experiment(
    field,
    tracks: list[DrifterTrack],
    wind_uv_fn=None,
    windage_levels: tuple[float, ...] = (0.0, 0.005),
    forecast_h: float = 24.0,
    stokes_uv_fn=None,
    min_points: int = 12,
) -> dict:
    """主实验: 分组 × 档位评分 + 组间判别统计.

    Returns:
        {"drogued": {w: [ValidationResult]}, "undrogued": {...},
         "summary": {group: {w: {"n", "median_skill"}}},
         "comparison": {"median_skill": {w: {"drogued", "undrogued", "p"}},
                        "optimal_windage": {group: w}},
         "honest_boundary": str}
    """
    groups = split_tracks_by_drogue(tracks, min_points=min_points)
    out: dict = {"drogued": {}, "undrogued": {}}
    for group in ("drogued", "undrogued"):
        for w in windage_levels:
            out[group][w] = validate_against_drifters(
                field,
                groups[group],
                forecast_h=forecast_h,
                windage=float(w),
                wind_uv_fn=wind_uv_fn,
                stokes_uv_fn=stokes_uv_fn,
            )

    summary = {
        g: {
            w: {
                "n": len(out[g][w]),
                "median_skill": _median_skill(out[g][w]),
            }
            for w in windage_levels
        }
        for g in ("drogued", "undrogued")
    }

    comparison: dict = {"median_skill": {}, "optimal_windage": {}}
    for w in windage_levels:
        comparison["median_skill"][float(w)] = {
            "drogued": summary["drogued"][w]["median_skill"],
            "undrogued": summary["undrogued"][w]["median_skill"],
            "p": mannwhitney_p(
                [r.skill for r in out["drogued"][w]],
                [r.skill for r in out["undrogued"][w]],
            ),
        }
    for g in ("drogued", "undrogued"):
        meds = {
            w: summary[g][w]["median_skill"]
            for w in windage_levels
            if not np.isnan(summary[g][w]["median_skill"])
        }
        comparison["optimal_windage"][g] = max(meds, key=meds.get) if meds else None

    return {
        **out,
        "summary": summary,
        "comparison": comparison,
        "honest_boundary": (
            "undrogued segments carry the buoy hull's effective windage "
            "(~0.4 m sphere), NOT plastic — this experiment constrains "
            "the DIRECTION and lower bound of the drifter-vs-plastic "
            "bias, not plastic parameters; drogue-loss timing has ~6 h "
            "sensor uncertainty; report n alongside every median"
        ),
    }


def render_drogue_report(res: dict, region: str = "") -> str:
    """实验结果 → markdown 报告."""
    lines = [
        "# 拖伞状态天然风滑实验报告 (drogue_windage)",
        "",
        f"> 区域: {region or '—'}",
        "",
        "| 组 | windage | n | 中位技巧 |",
        "|---|---|---|---|",
    ]
    for g in ("drogued", "undrogued"):
        for w, s in res["summary"][g].items():
            lines.append(
                f"| {g} | {w*100:.1f}% | {s['n']} | {s['median_skill']:+.3f} |"
            )
    comp = res["comparison"]
    lines += ["", "## 组间判别", ""]
    for w, m in comp["median_skill"].items():
        p_str = f"{m['p']:.3f}" if m["p"] is not None else "n/a"
        lines.append(
            f"- windage={w*100:.1f}%: 在位 {m['drogued']:+.3f} vs "
            f"脱落 {m['undrogued']:+.3f} (MW-U p={p_str})"
        )
    lines.append(f"- 最优 windage: {comp['optimal_windage']}")
    lines += ["", "## 诚实边界", "", "- " + res["honest_boundary"], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI: 拉取 GDP 浮标 + HYCOM + ERA5 风 → 实验报告."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.drogue_windage",
        description="拖伞状态天然风滑实验 (公开数据, 零成本)",
    )
    ap.add_argument(
        "--bbox",
        default="140,165,30,42",
        help="lon_min,lon_max,lat_min,lat_max (黑潮延续体默认)",
    )
    ap.add_argument(
        "--start", type=float, default=None, help="起始 unix 秒 (默认 2024-06 全月)"
    )
    ap.add_argument("--end", type=float, default=None, help="结束 unix 秒")
    ap.add_argument("--levels", default="0,0.005,0.01,0.02")
    ap.add_argument("--forecast-h", type=float, default=24.0)
    ap.add_argument("--min-points", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import pandas as pd

    if args.start is None:
        args.start = pd.Timestamp("2024-06-01").timestamp()
    if args.end is None:
        args.end = pd.Timestamp("2024-07-01").timestamp()
    bbox = tuple(float(x) for x in args.bbox.split(","))
    levels = tuple(float(x) for x in args.levels.split(","))

    # 历史窗口 → 用 HYCOM 存档 (与 validation_campaign 同口径),
    # 近实时滚动窗装不下历史时刻
    from .hycom_currents import fetch_hycom_historical
    from .numpy_advector import CurrentField2D

    tracks = __import__(
        "flotsam_pipeline.external_validation", fromlist=["fetch_gdp_drifters"]
    ).fetch_gdp_drifters(
        *bbox,
        args.start,
        args.end,
        include_drogue=True,
    )
    if not tracks:
        print("无浮标轨迹 (窗口/区域内无数据或网络不可达)")
        return 1

    all_lon = np.concatenate([t.lon for t in tracks])
    all_lat = np.concatenate([t.lat for t in tracks])
    margin = 1.5
    f_t0 = min(t.t_start for t in tracks)
    f_t1 = max(t.t_start for t in tracks) + (args.forecast_h + 6) * 3600
    ds = fetch_hycom_historical(
        float(all_lon.min()) - margin,
        float(all_lon.max()) + margin,
        float(all_lat.min()) - margin,
        float(all_lat.max()) + margin,
        f_t0,
        (f_t1 - f_t0) / 3600.0,
    )
    field = CurrentField2D(ds)

    from .wind import get_wind_uv_fn

    region_lat = (bbox[2] + bbox[3]) / 2.0
    region_lon = (bbox[0] + bbox[1]) / 2.0
    wind_uv_fn, _wind_src = get_wind_uv_fn(
        region_lat,
        region_lon,
        args.start,
        args.end,
        source="era5",
        verbose=True,
    )
    res = run_drogue_windage_experiment(
        field,
        tracks,
        wind_uv_fn=wind_uv_fn,
        windage_levels=levels,
        forecast_h=args.forecast_h,
        min_points=args.min_points,
    )
    report = render_drogue_report(res, region=str(args.bbox))
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    print(f"[meta] 浮标轨迹: {len(tracks)} 条 (含拖伞信息)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
