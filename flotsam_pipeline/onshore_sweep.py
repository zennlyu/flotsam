"""
onshore_sweep — AL3 向岸输运参数化扫描 vs 真实海滩垃圾 (OSPAR)
==============================================================

AB 波的搁浅验证得到诚实负结果 (均匀离岸源 ρ=−0.11 不显著; 源解析河流源
两季显著为负), 诊断确认模型缺"波浪向岸输运"过程是能力缺口之一。AL2 在
advect_with_beaching 里加了常数速度向岸参数化, 本模块把该参数与 OSPAR
真实观测做**网格扫描**:

    speed × band 网格 → 每格一次搁浅验证 → ρ(p 值)矩阵
    → "是否存在使 ρ 显著改善的参数组合?"

结论口径 (预先注册, 防止事后挑选):
- 扫描是对**同一份观测**的多重比较: 从 K 个配置里挑最大 ρ, 即使模型
  无效也大概率挑出"看似改善"的格子。因此 best 格的 ρ 只能作为
  **假设生成**证据, 必须在独立窗口/独立海域复验后才能作为确认结论;
- 若全格 ρ 都不显著为正, 结论是"常数速度向岸参数化不足以解释该海域
  的海滩垃圾空间排序" — 这是可辩护的负结果 (与 AB/AC 口径一致),
  不通过调参伪造正技巧。

诚实边界:
- 向岸速度为常数粗参数化, 不解析波浪破碎/潮汐泵吸时空变化 (AL2);
- 均匀离岸代理源、存量非增量、只比相对排序 (继承 beaching_validation);
- n≈12 海滩时 Spearman 置信区间宽, p 值仅作参考量级。
"""

from __future__ import annotations

import numpy as np

DEFAULT_SPEEDS = (0.0, 0.01, 0.02, 0.03, 0.05)
DEFAULT_BANDS = (10.0, 25.0, 50.0)

HONEST_BOUNDARY = (
    "Constant-speed onshore transport is a crude wave-setup proxy "
    "(no breaking/tidal-pumping variability); uniform offshore proxy "
    "source, stock-vs-increment mismatch, rank-order only (inherited "
    "from Wave AB). Sweep = MULTIPLE COMPARISONS on one observation "
    "set: the best cell's rho is hypothesis-generating ONLY and must "
    "be confirmed on an independent window/region before any claim; "
    "all-negative grid = defensible negative result (parameterization "
    "insufficient), not a bug to be tuned away."
)


def _fmt_rho(rho) -> str:
    return "—" if rho is None or not np.isfinite(rho) else f"{rho:+.3f}"


def _fmt_p(p) -> str:
    return "—" if p is None or not np.isfinite(p) else f"{p:.3f}"


def run_onshore_sweep(
    field,
    beaches: list[dict],
    observed_items: dict[str, float],
    release_bbox: tuple[float, float, float, float],
    duration_h: float = 336.0,
    n_particles: int = 1200,
    p_beach: float = 1.0,
    seed: int = 42,
    speeds: tuple[float, ...] | None = None,
    bands: tuple[float, ...] | None = None,
    verbose: bool = True,
) -> dict:
    """speed × band 全积网格扫描: 每格一次完整搁浅验证.

    固定 seed → 各格释放位置逐位一致 (配对比较, 差异只来自向岸参数化).
    speed=0 的所有 band 格是对照格 (band 无速度即无效, 结果必须一致).

    Args:
        field: 流场 (CurrentField2D)
        beaches / observed_items / release_bbox / duration_h /
        n_particles / p_beach / seed: 同 run_beaching_validation
        speeds: 向岸速度档 (m/s); 必须含 0.0 作为基线锚点
        bands: 海岸带宽度档 (km)

    Returns:
        dict: cells [{speed_ms, band_km, counts, n_beached, frac_beached,
                      rho, p_value, n_common, ledger_ok}],
              baseline (speed=0 首格), best (_pick_best 结果, 可 None),
              meta, honest_boundary
    """
    from .beaching_validation import run_beaching_validation

    speeds = tuple(DEFAULT_SPEEDS) if speeds is None else tuple(speeds)
    bands = tuple(DEFAULT_BANDS) if bands is None else tuple(bands)
    if 0.0 not in speeds:
        raise ValueError("speeds 必须含 0.0 (基线锚点)")
    if any(s < 0 for s in speeds) or any(b <= 0 for b in bands):
        raise ValueError("speeds 须非负, bands 须正")

    cells: list[dict] = []
    for s in speeds:
        for b in bands:
            res = run_beaching_validation(
                field,
                beaches=beaches,
                observed_items=observed_items,
                release_bbox=release_bbox,
                duration_h=duration_h,
                n_particles=n_particles,
                p_beach=p_beach,
                seed=seed,
                onshore_speed_ms=s,
                onshore_band_km=b,
            )
            score = res["score"]
            cell = {
                "speed_ms": s,
                "band_km": b,
                "counts": res["counts"],
                "n_beached": res["n_beached"],
                "n_floating": res["n_floating"],
                "frac_beached": res["n_beached"] / max(res["n_released"], 1),
                "rho": score["spearman_rho"],
                "p_value": score["p_value"],
                "n_common": score["n_common"],
                "ledger_ok": res["ledger_ok"],
            }
            cells.append(cell)
            if verbose:
                print(
                    f"  [sweep] speed={s * 100:.1f}cm/s band={b:g}km → "
                    f"beached {cell['n_beached']}/{res['n_released']}"
                    f" ({cell['frac_beached'] * 100:.0f}%), "
                    f"rho={_fmt_rho(cell['rho'])}, p={_fmt_p(cell['p_value'])}"
                )

    baseline = next(c for c in cells if c["speed_ms"] == 0.0)
    best = _pick_best(cells)

    return {
        "cells": cells,
        "baseline": baseline,
        "best": best,
        "meta": {
            "release_bbox": release_bbox,
            "duration_h": duration_h,
            "n_particles": n_particles,
            "seed": seed,
            "p_beach": p_beach,
            "speeds": list(speeds),
            "bands": list(bands),
        },
        "honest_boundary": HONEST_BOUNDARY,
    }


def _pick_best(cells: list[dict]) -> dict | None:
    """有限 rho 最大者; 平手取更低速度、再更低带宽 (简约原则, 确定).

    rho=None (样本不足) 或 NaN 的格不参与。全负网格同样返回最大者 —
    调用方须结合 baseline 与 p 值解读, 不能把"最不差"当"有效".
    """
    valid = [c for c in cells if c.get("rho") is not None and np.isfinite(c["rho"])]
    if not valid:
        return None
    return min(valid, key=lambda c: (-c["rho"], c["speed_ms"], c["band_km"]))


# ============================================================
# OSPAR 战役编排 (复用 beaching_validation 注入点, 可离线测试)
# ============================================================
def run_ospar_onshore_sweep(
    region: str = "3. Southern North Sea",
    release_bbox: tuple[float, float, float, float] = (3.5, 8.5, 51.2, 55.3),
    field_bbox: tuple[float, float, float, float] | None = None,
    start: str = "2024-06-01",
    duration_h: float = 336.0,
    n_particles: int = 1200,
    p_beach: float = 1.0,
    seed: int = 42,
    speeds: tuple[float, ...] | None = None,
    bands: tuple[float, ...] | None = None,
    layer_name: str | None = None,
    cache_dir=None,
    verbose: bool = True,
) -> dict:
    """拉一次 OSPAR 观测 + 一次 HYCOM 流场 → speed×band 全格扫描.

    数据获取逻辑与 run_ospar_beaching_campaign 同构 (注入点共用,
    测试 monkeypatch bv._fetch_ospar / bv._load_field 即可离线跑).

    Returns:
        dict: error / region / n_beaches / beaches / observed /
              cells / baseline / best / n_released / meta / honest_boundary
    """
    from .beach_litter_io import aggregate_by_beach
    from .beaching_validation import _fetch_ospar, _load_field

    out: dict = {"error": None, "region": region, "n_beaches": 0}

    # ---- 1. OSPAR 观测 ----
    try:
        kw = {"region": region, "timeout": 90.0}
        if layer_name is not None:
            kw["layer_name"] = layer_name
        surveys = _fetch_ospar(**kw)
    except (RuntimeError, OSError) as e:
        out["error"] = f"OSPAR 拉取失败: {e}"
        return out
    agg = aggregate_by_beach(surveys)
    if not agg:
        out["error"] = f"region {region!r} 无 OSPAR 观测"
        return out

    # ---- 2. 流场域 = 释放区 ∪ 海滩, 外扩 0.5° ----
    lon_min, lon_max, lat_min, lat_max = release_bbox
    all_lon = [a["lon"] for a in agg.values()] + [lon_min, lon_max]
    all_lat = [a["lat"] for a in agg.values()] + [lat_min, lat_max]
    if field_bbox is None:
        m = 0.5
        field_bbox = (
            min(all_lon) - m,
            max(all_lon) + m,
            min(all_lat) - m,
            max(all_lat) + m,
        )
    beaches: list[dict] = []
    observed: dict[str, float] = {}
    for bid, a in agg.items():
        if (
            field_bbox[0] <= a["lon"] <= field_bbox[1]
            and field_bbox[2] <= a["lat"] <= field_bbox[3]
        ):
            beaches.append({"id": bid, "lon": a["lon"], "lat": a["lat"]})
            observed[bid] = a["mean_items_per_100m"]
    if len(beaches) < 3:
        out["error"] = f"流场域内海滩不足 3 个 (仅 {len(beaches)})"
        return out
    out["n_beaches"] = len(beaches)
    if verbose:
        print(f"  [ospar] {region}: {len(beaches)} 海滩")

    # ---- 3. HYCOM 历史流场 (整轮扫描只拉一次) ----
    import pandas as pd

    t0 = pd.Timestamp(start, tz="UTC").timestamp()
    try:
        field = _load_field(
            lon_min=field_bbox[0],
            lon_max=field_bbox[1],
            lat_min=field_bbox[2],
            lat_max=field_bbox[3],
            start_unix=t0,
            duration_h=duration_h,
            cache_dir=cache_dir,
            verbose=verbose,
        )
    except RuntimeError as e:
        out["error"] = f"HYCOM 流场拉取失败: {e}"
        return out

    # ---- 4. 扫描 ----
    sweep = run_onshore_sweep(
        field,
        beaches=beaches,
        observed_items=observed,
        release_bbox=release_bbox,
        duration_h=duration_h,
        n_particles=n_particles,
        p_beach=p_beach,
        seed=seed,
        speeds=speeds,
        bands=bands,
        verbose=verbose,
    )
    out.update(
        {
            "beaches": beaches,
            "observed": observed,
            "cells": sweep["cells"],
            "baseline": sweep["baseline"],
            "best": sweep["best"],
            "n_released": sweep["meta"]["n_particles"],
            "meta": {
                **sweep["meta"],
                "start": start,
                "field_bbox": field_bbox,
                "region": region,
            },
            "honest_boundary": sweep["honest_boundary"],
        }
    )
    return out


# ============================================================
# 报告与图
# ============================================================
def render_onshore_sweep_report(res: dict) -> str:
    """扫描结果 → markdown 报告 (ρ 矩阵 + 多重比较警告 + 诚实边界)."""
    lines = [
        "# 向岸输运参数化扫描 vs 真实海滩垃圾报告 (AL3)",
        "",
        f"> 海域：{res.get('region', '—')}"
        f" ｜ 数据源：OSPAR ODIMS Marine Litter Beach Monitoring"
        f" ｜ 流场：HYCOM GLBy0.08 1/12° 历史分析",
        "",
    ]
    if res.get("error"):
        lines += [f"**战役失败**: {res['error']}", ""]
        return "\n".join(lines)

    base = res["baseline"]
    best = res.get("best")
    meta = res.get("meta", {})
    lines += [
        f"均匀离岸释放 {res.get('n_released', 0)} 粒子"
        f"（{meta.get('duration_h', 0):.0f} h, seed={meta.get('seed')}）,"
        f" speed×band 全积网格扫描（固定种子配对比较），"
        f"逐海滩最近邻分配 vs OSPAR items/100m Spearman 秩相关。",
        "",
        f"**基线**（speed=0, 复现 AB 口径）: "
        f"ρ={_fmt_rho(base['rho'])}, p={_fmt_p(base['p_value'])}, "
        f"搁浅率 {base['frac_beached'] * 100:.0f}%",
    ]
    if best is not None:
        lines.append(
            f"**best 格**（多重比较下仅作假设生成）: "
            f"speed={best['speed_ms'] * 100:.1f} cm/s, "
            f"band={best['band_km']:g} km → "
            f"ρ={_fmt_rho(best['rho'])}, p={_fmt_p(best['p_value'])}, "
            f"搁浅率 {best['frac_beached'] * 100:.0f}%"
        )
    else:
        lines.append("**best 格**: 无（无任何格产出有限 ρ）")
    lines += [
        "",
        "## ρ 矩阵 (speed × band)",
        "",
        "| speed (m/s) | band (km) | 搁浅粒数 | 搁浅率 | Spearman ρ | p | n |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in res["cells"]:
        mark = " ←基线" if c is base else (" ←best" if c is best else "")
        lines.append(
            f"| {c['speed_ms']:g} | {c['band_km']:g} | {c['n_beached']} "
            f"| {c['frac_beached'] * 100:.0f}% "
            f"| {_fmt_rho(c['rho'])}{mark} "
            f"| {_fmt_p(c['p_value'])} | {c['n_common']} |"
        )
    lines += [
        "",
        "## 多重比较警告（预先注册口径）",
        "",
        "- 对同一份观测扫 K 个配置后取最大 ρ，即使模型无效也会系统性"
        '高报"最佳"表现 — best 格的 ρ **只是假设生成**，须在独立窗口/'
        "独立海域复验后方可作为确认结论；",
        '- 若全格 ρ 均不显著为正，结论 = "常数速度向岸参数化不足以'
        '解释该海域海滩垃圾空间排序"（可辩护负结果，与 AB/AC 口径一致）；',
        "- speed=0 各 band 对照格结果应逐位一致（band 无速度即无效），"
        "作为扫描管线自检。",
        "",
        "---",
        "**诚实边界**: " + res.get("honest_boundary", ""),
    ]
    return "\n".join(lines)


def render_onshore_sweep_figure(res: dict, path):
    """ρ vs speed 曲线（每条 band 一色）+ 基线虚线参考."""
    import matplotlib

    matplotlib.use("Agg")
    try:
        from .report import _setup_cjk_font

        _setup_cjk_font()
    except Exception:  # noqa: BLE001 - 字体缺失不阻塞
        pass
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.tick_params(colors="#8b949e", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    by_band: dict[float, list[tuple[float, float]]] = {}
    for c in res.get("cells", []):
        if c["rho"] is None or not np.isfinite(c["rho"]):
            continue
        by_band.setdefault(c["band_km"], []).append((c["speed_ms"], c["rho"]))
    colors = ["#58a6ff", "#ffb454", "#5eead4", "#c792ea", "#ff5c6c"]
    for i, band in enumerate(sorted(by_band)):
        pts = sorted(by_band[band])
        ax.plot(
            [p[0] * 100 for p in pts],
            [p[1] for p in pts],
            marker="o",
            color=colors[i % len(colors)],
            linewidth=1.4,
            markersize=5,
            label=f"band {band:g} km",
        )

    base = res.get("baseline")
    if base and base["rho"] is not None and np.isfinite(base["rho"]):
        ax.axhline(
            base["rho"], color="#8b949e", linewidth=1.0, linestyle="--", alpha=0.7
        )
        ax.annotate(
            f"基线 ρ={base['rho']:+.3f}",
            xy=(0.99, base["rho"]),
            xycoords=("axes fraction", "data"),
            textcoords="offset points",
            xytext=(0, 4),
            ha="right",
            color="#8b949e",
            fontsize=8,
        )
    ax.axhline(0.0, color="#30363d", linewidth=0.8, alpha=0.8)

    best = res.get("best")
    sub = "（best 仅假设生成，须独立复验）" if best else ""
    ax.set_xlabel("向岸速度 (cm/s)", color="#8b949e", fontsize=10)
    ax.set_ylabel("Spearman ρ", color="#8b949e", fontsize=10)
    ax.set_title(
        f"向岸输运参数化扫描 — {res.get('region', '')} {sub}",
        color="#e6edf3",
        fontsize=11,
    )
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color("#8b949e")
    ax.grid(True, color="#21262d", linewidth=0.5, alpha=0.5)
    fig.text(
        0.99,
        0.01,
        "多重比较: best 格不作确认结论",
        ha="right",
        color="#8b949e",
        fontsize=7,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ============================================================
# CLI
# ============================================================
def main(argv: list[str] | None = None) -> int:
    """CLI: python -m flotsam_pipeline.onshore_sweep [options]."""
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.onshore_sweep",
        description=(
            "AL3 向岸输运参数化扫描 vs OSPAR 海滩垃圾 "
            "(需网络: OSPAR + HYCOM; HYCOM 有缓存时秒级)"
        ),
    )
    ap.add_argument("--region", default="3. Southern North Sea")
    ap.add_argument(
        "--release-bbox",
        default="3.5,8.5,51.2,55.3",
        help="lon_min,lon_max,lat_min,lat_max",
    )
    ap.add_argument(
        "--field-bbox",
        default=None,
        help="流场拉取域 (默认自动 = 释放区∪海滩外扩0.5°; "
        "跨 0° 经线的区域须显式给定以过滤远岸海滩)",
    )
    ap.add_argument("--start", default="2024-06-01", help="流场窗口起始日 (YYYY-MM-DD)")
    ap.add_argument("--duration-h", type=float, default=336.0)
    ap.add_argument("--n-particles", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--speeds",
        default="0,0.01,0.02,0.03,0.05",
        help="逗号分隔向岸速度档 (m/s), 须含 0",
    )
    ap.add_argument("--bands", default="10,25,50", help="逗号分隔海岸带宽档 (km)")
    ap.add_argument("--out", default=None, help="markdown 报告输出路径")
    ap.add_argument("--figure", default=None, help="ρ-scan 图输出路径")
    args = ap.parse_args(argv)

    bbox = tuple(float(x) for x in args.release_bbox.split(","))
    f_bbox = (
        tuple(float(x) for x in args.field_bbox.split(",")) if args.field_bbox else None
    )
    speeds = tuple(float(x) for x in args.speeds.split(","))
    bands = tuple(float(x) for x in args.bands.split(","))

    res = run_ospar_onshore_sweep(
        region=args.region,
        release_bbox=bbox,
        field_bbox=f_bbox,
        start=args.start,
        duration_h=args.duration_h,
        n_particles=args.n_particles,
        seed=args.seed,
        speeds=speeds,
        bands=bands,
    )
    if res.get("error"):
        print(f"战役失败: {res['error']}")
        return 1

    report = render_onshore_sweep_report(res)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    if args.figure:
        render_onshore_sweep_figure(res, args.figure)
        print(f"图已写入 {args.figure}")

    best = res.get("best")
    base = res["baseline"]
    summary = {
        "status": "ok",
        "region": res.get("region", "—"),
        "n_cells": len(res["cells"]),
        "baseline_rho": base["rho"],
        "best": (
            None
            if best is None
            else {
                "speed_ms": best["speed_ms"],
                "band_km": best["band_km"],
                "rho": best["rho"],
                "p_value": best["p_value"],
            }
        ),
    }
    print(f"[summary] {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
