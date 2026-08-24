"""
experiment_analysis — 真实投放实验一键分析编排器 (Wave AG)
==========================================================

把 Wave AE/AF 的分散工具串成合作方"一条命令跑完"的入口
(提案 §7 的最后一块本地拼图):

    python -m flotsam_pipeline.experiment_analysis \\
        --package experiment_package.json \\
        [--field-nc currents.nc] [--out report.md]

输入契约 (`flotsam.experiment-package/v1`, 见 make_package_template):
- tracks: 追踪轨迹列表 (windage_field_experiment.fit_windage_campaign 契约)
- recovery_records: 回收记录 (flotsam.recovery-records/v1 内嵌)
- probability_field: 可选 — 释放时刻概率场 {lon, lat, prob} (命中率用;
  缺失则跳过命中率并诚实标注)
- beaching_observations: 可选 — 观测搁浅落点列表 (需 --field-nc 才能评分)
- meta: 实验元数据 (experiment_id/region/notes)

输出: markdown 分析报告 (windage 实测 vs 先验 / 回收率 / 命中率 /
搁浅对照 / 诚实边界), 与 pipeline_output/ 其他报告同风格。

诚实边界:
- 本模块只做编排与渲染, 统计口径全部继承 AE/AF 模块 (各自的
  honest_boundary 原样透传到报告)
- 命中率需要与实验同海域同口径的释放时刻概率场; 包内未提供时跳过,
  不用其他场冒充
- 搁浅对照需要流场 NetCDF (--field-nc); 未提供时跳过并标注
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .particle_classes import DEFAULT_CLASSES
from .recovery_records import (
    SCHEMA as RECOVERY_SCHEMA,
    RecoveryRecord,
    prediction_hit_rate,
    recovery_rate_by_class,
    windage_prior_comparison,
)
from .windage_field_experiment import fit_windage_campaign

SCHEMA = "flotsam.experiment-package/v1"


def make_package_template(experiment_id: str = "exp-001") -> dict:
    """空实验包模板 (供合作方按字段填写)."""
    return {
        "schema": SCHEMA,
        "meta": {"experiment_id": experiment_id, "region": "", "notes": ""},
        "tracks": [],
        "recovery_records": {"schema": RECOVERY_SCHEMA, "records": []},
        "probability_field": None,
        "beaching_observations": [],
    }


def load_experiment_package(path: str | Path) -> dict:
    """读取并校验实验包 (schema + 必填键)."""
    d = json.loads(Path(path).read_text("utf-8"))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"schema 须为 {SCHEMA}, 得到 {d.get('schema')!r}")
    for key in ("tracks", "recovery_records"):
        if key not in d:
            raise ValueError(f"实验包缺少必填键 {key!r}")
    return d


def _load_prob_field(pkg: dict) -> tuple | None:
    """包内概率场 → (prob, lon, lat); 缺失/非法 → None."""
    pf = pkg.get("probability_field")
    if not pf:
        return None
    try:
        lon = np.asarray(pf["lon"], dtype=np.float64)
        lat = np.asarray(pf["lat"], dtype=np.float64)
        prob = np.asarray(pf["prob"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if prob.shape != (len(lat), len(lon)):
        return None
    return prob, lon, lat


def analyze_experiment(
    pkg: dict, field_nc: str | Path | None = None, top_pct: float = 20.0
) -> dict:
    """实验包 → 全部分析结果 (缺失输入的部分诚实跳过).

    Args:
        pkg: load_experiment_package 的返回
        field_nc: 流场 NetCDF (搁浅对照用; None → 跳过搁浅评分)
        top_pct: 命中率的高概率区定义

    Returns:
        dict: meta / windage / recovery / hit_rate / beaching / skipped
    """
    out: dict = {"meta": pkg.get("meta") or {}, "skipped": []}

    # ---- windage 差分拟合 ----
    tracks = pkg.get("tracks") or []
    if tracks:
        camp = fit_windage_campaign(tracks)
        priors = {k: c.windage for k, c in DEFAULT_CLASSES.items()}
        out["windage"] = {
            "campaign": camp,
            "comparison": windage_prior_comparison(camp["by_class"], priors),
        }
    else:
        out["windage"] = None
        out["skipped"].append("windage: 实验包无 tracks")

    # ---- 回收记录 ----
    rr_raw = (pkg.get("recovery_records") or {}).get("records") or []
    records = [RecoveryRecord(**r) for r in rr_raw]
    out["recovery"] = {
        "records": records,
        "rates": recovery_rate_by_class(records) if records else None,
    }
    if not records:
        out["skipped"].append("recovery: 实验包无回收记录")

    # ---- 命中率 (需概率场) ----
    pf = _load_prob_field(pkg)
    if pf is not None and records:
        prob, lon, lat = pf
        out["hit_rate"] = prediction_hit_rate(records, prob, lon, lat, top_pct=top_pct)
    else:
        out["hit_rate"] = None
        if pf is None:
            out["skipped"].append(
                "hit_rate: 实验包未提供释放时刻概率场 (不用其他场冒充)"
            )
        elif not records:
            out["skipped"].append("hit_rate: 无回收记录")

    # ---- 搁浅对照 (需流场) ----
    beach_obs = pkg.get("beaching_observations") or []
    if beach_obs and field_nc is not None:
        from .beaching_trajectory_validation import (
            beaching_footprint,
            score_observed_beaching,
        )
        from .hycom_currents import load_current_field_nc

        field = load_current_field_nc(field_nc)
        scores = []
        for obs in beach_obs:
            fp = beaching_footprint(
                field,
                float(obs["release_lon"]),
                float(obs["release_lat"]),
                float(obs["release_t"]),
                duration_h=float(obs.get("duration_h", 96.0)),
                n_particles=int(obs.get("n_particles", 500)),
                p_beach=float(obs.get("p_beach", 1.0)),
                seed=int(obs.get("seed", 42)),
            )
            s = score_observed_beaching(
                fp, float(obs["obs_lon"]), float(obs["obs_lat"]), obs_t=obs.get("obs_t")
            )
            scores.append({"object_id": obs.get("object_id", ""), **s})
        out["beaching"] = scores
    else:
        out["beaching"] = None
        if beach_obs and field_nc is None:
            out["skipped"].append("beaching: 有观测搁浅但缺 --field-nc")
        elif not beach_obs:
            out["skipped"].append("beaching: 实验包无观测搁浅落点")

    return out


def render_experiment_report(res: dict) -> str:
    """分析结果 → markdown 报告 (与 pipeline_output/ 报告同风格)."""
    meta = res.get("meta") or {}
    lines = [
        "# 真实投放实验分析报告",
        "",
        f"> 实验：{meta.get('experiment_id', '—')}"
        f" ｜ 海域：{meta.get('region', '—')}"
        f" ｜ schema：{SCHEMA}",
        "",
    ]

    # ---- windage ----
    w = res.get("windage")
    if w:
        lines += [
            "## windage 实测 vs 文献先验",
            "",
            "| 类别 | 先验 | 实测中位 | q25–q75 | 件数 | 偏差 |",
            "|---|---|---|---|---|---|",
        ]
        for cls, c in w["comparison"].items():
            prior = f"{c['prior'] * 100:g}%" if c["prior"] is not None else "—"
            med = (
                f"{c['measured_median'] * 100:.2f}%"
                if c["measured_median"] is not None
                else "—"
            )
            iqr = (
                f"{c['q25'] * 100:.2f}–{c['q75'] * 100:.2f}%"
                if c["q25"] is not None
                else "—"
            )
            dev = f"{c['deviation'] * 100:+.2f}%" if c["deviation"] is not None else "—"
            lines.append(
                f"| {cls} | {prior} | {med} | {iqr} | {c['n_objects']} | {dev} |"
            )
        camp = w["campaign"]
        gm = camp.get("global_median")
        lines += [
            "",
            f"全局中位 windage: " f"{gm * 100:.2f}%" if gm is not None else "",
            "",
            f"*{camp['honest_boundary']}*",
            "",
        ]

    # ---- 回收率 ----
    rec = res.get("recovery")
    if rec and rec.get("rates"):
        lines += [
            "## 回收率（分类别）",
            "",
            "| 类别 | 投放 | 回收 | 丢失 | 回收率 |",
            "|---|---|---|---|---|",
        ]
        for cls, v in rec["rates"].items():
            if cls == "_overall":
                continue
            lines.append(
                f"| {cls} | {v['n_deployed']} | {v['n_recovered']} | "
                f"{v['n_lost']} | {v['rate'] * 100:.0f}% |"
            )
        ov = rec["rates"]["_overall"]
        lines += [
            f"| **总计** | {ov['n_deployed']} | {ov['n_recovered']} | "
            f"{ov['n_lost']} | {ov['rate'] * 100:.0f}% |",
            "",
        ]

    # ---- 命中率 ----
    hr = res.get("hit_rate")
    if hr:
        sig = "显著" if (hr["binom_p_value"] or 1.0) < 0.05 else "不显著"
        lines += [
            "## 预测命中率（回收件 vs 模型 top-" f"{hr['top_pct']:g}% 概率区）",
            "",
            f"- 命中 {hr['n_hits']}/{hr['n_recovered']} 件"
            f"（命中率 {hr['hit_rate'] * 100:.0f}%，随机基线 "
            f"{hr['random_baseline'] * 100:.0f}%）",
            f"- 二项精确双尾 p = {hr['binom_p_value']:.4f}（{sig}）",
            "",
            f"*{hr['honest_boundary']}*",
            "",
        ]

    # ---- 搁浅对照 ----
    b = res.get("beaching")
    if b:
        lines += [
            "## 搁浅对照（观测落点 vs 模型搁浅足迹）",
            "",
            "| 物体 | 足迹内 | 落点概率 | 分位 | 最近足迹距离 |",
            "|---|---|---|---|---|",
        ]
        for s in b:
            in_fp = "是" if s["in_footprint"] else "否"
            p = f"{s['prob_at_obs']:.3f}"
            pct = f"{s['percentile']:.0f}" if s["percentile"] is not None else "—"
            sep = (
                f"{s['separation_km']:.1f} km"
                if s["separation_km"] is not None
                else "—"
            )
            lines.append(f"| {s['object_id']} | {in_fp} | {p} | {pct} | {sep} |")
        lines += ["", f"*{b[0]['honest_boundary']}*", ""]

    # ---- 跳过项 + 诚实边界 ----
    if res.get("skipped"):
        lines += ["## 跳过的分析（输入缺失，诚实标注）", ""]
        lines += [f"- {s}" for s in res["skipped"]]
        lines.append("")
    lines += [
        "---",
        "**诚实边界**：本报告全部统计口径继承自 AE/AF 模块（windage 差分"
        "拟合 / 回收记录 schema / 命中率二项检验 / 搁浅足迹评分），各自"
        "honest_boundary 已在对应章节透传；缺失输入的分析如实跳过，不用"
        "代理数据冒充。实测 windage 回填 `particle_classes.py` 前须先过"
        "测试与 Evidence 记录（项目铁律）。",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flotsam_pipeline.experiment_analysis",
        description="真实投放实验一键分析 (windage/回收/命中率/搁浅对照)",
    )
    ap.add_argument(
        "--package",
        default=None,
        help="实验包 JSON (flotsam.experiment-package/v1); " "--template 模式可省略",
    )
    ap.add_argument(
        "--field-nc", default=None, help="流场 NetCDF (搁浅对照用; 缺省跳过搁浅评分)"
    )
    ap.add_argument(
        "--top-pct", type=float, default=20.0, help="命中率高概率区定义 (默认 top-20%%)"
    )
    ap.add_argument("--out", default=None, help="报告输出路径 (默认打印)")
    ap.add_argument("--template", action="store_true", help="打印空实验包模板后退出")
    args = ap.parse_args(argv)

    if args.template:
        print(json.dumps(make_package_template(), ensure_ascii=False, indent=2))
        return 0

    if not args.package:
        ap.error("需要 --package <实验包.json> (或 --template 查看模板)")

    try:
        pkg = load_experiment_package(args.package)
    except (ValueError, json.JSONDecodeError, OSError) as e:
        print(f"实验包读取失败: {e}", file=sys.stderr)
        return 1

    res = analyze_experiment(pkg, field_nc=args.field_nc, top_pct=args.top_pct)
    report = render_experiment_report(res)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
