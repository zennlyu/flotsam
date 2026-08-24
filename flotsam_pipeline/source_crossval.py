"""
source_crossval — 双源流场交叉对照 (AK2)
==========================================

HYCOM 与 CMEMS GLORYS12 是两套完全独立的全球流场分析系统
(不同机构、不同同化方案)。业务化预报的基本要求是**双源交叉验证**:
同域同窗拉取两个源, 回答两个问题:

1. **场级**: 速度场差多大? (bias / RMSE / 相关系数, 逐分量)
2. **轨迹级**: 同一组释放点在两个场里漂到哪差多少? (终点分离 km)

轨迹级才是产品视角的真指标 — 场差 0.05 m/s 在急流边缘可能放大成
数十公里的轨迹分离。

用法:
    python -m flotsam_pipeline.source_crossval \
        --bbox 121,123,30,32 --start <unix> --duration-h 48

诚实边界:
- 两源网格/时刻不完全对齐 — 在 A 源网格点上采样 B 源 (双线性),
  统计口径是"A 网格视角下的差异";
- 轨迹对照用本内核积分两个场 (同一积分器), 度量的是**流场输入
  差异**的下游影响, 不含积分器差异 (那是 oracle_crossval 的问题);
- 真实拉取需网络 + GLORYS 登录; 任一源失败时输出诚实标注的部分结果.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_EARTH_RADIUS_KM = 6371.0088


def load_pair(bbox, start_unix: float, duration_h: float):
    """拉取 HYCOM + GLORYS12 同域同窗 → (field_a, field_b, err_a, err_b).

    任一源失败返回 None + 错误消息 (诚实部分结果, 不抛异常).

    时间路由: start_unix 落在 GLBy0.08 存档期 (≤2024-09-30) 时 HYCOM 侧
    走**历史存档**拉取器 — 近实时拉取器只有滚动数日窗, 对历史时刻会静默
    返回当前窗, 与 GLORYS my 时间轴不相交 (真实凭据首跑抓出的 bug:
    两场被钳到各自边界帧 → 场统计恒定、corr=nan).
    """
    from .hycom_currents import fetch_hycom_historical, load_current_field
    from .numpy_advector import CurrentField2D

    fa = fb = None
    err_a = err_b = None
    hycom_hist_end = pd.Timestamp("2024-09-30", tz="UTC").timestamp()
    lon_min, lon_max, lat_min, lat_max = bbox
    try:
        if start_unix is not None and start_unix <= hycom_hist_end:
            ds = fetch_hycom_historical(
                lon_min,
                lon_max,
                lat_min,
                lat_max,
                start_unix=start_unix,
                duration_h=duration_h,
            )
            fa = CurrentField2D(ds)
        else:
            fa, _ = load_current_field(
                source="hycom",
                bbox=bbox,
                start_unix=start_unix,
                duration_h=duration_h,
            )
    except Exception as e:  # noqa: BLE001
        err_a = f"{type(e).__name__}: {e}"
    try:
        from .cmems_currents import load_glorys_field

        fb, _ = load_glorys_field(bbox, start_unix=start_unix, duration_h=duration_h)
    except Exception as e:  # noqa: BLE001
        err_b = f"{type(e).__name__}: {e}"
    return fa, fb, err_a, err_b


def compare_fields_stats(fa, fb, n_samples: int = 500, seed: int = 1) -> dict:
    """场级统计: 在 A 的海格点上采样 B (双线性) → bias/RMSE/corr.

    只用两侧均有限的样本; 陆地格自动排除.
    """
    rng = np.random.default_rng(seed)
    t_idx = [0, len(fa.time) // 2, len(fa.time) - 1]
    us_a, vs_a, us_b, vs_b = [], [], [], []
    for ti in t_idx:
        mask = fa._ocean_mask
        ii, jj = np.where(mask)
        if len(ii) == 0:
            continue
        sel = rng.choice(len(ii), size=min(n_samples, len(ii)), replace=False)
        lat_q = fa.lat[ii[sel]]
        lon_q = fa.lon[jj[sel]]
        t_q = np.full(len(sel), float(fa.time[ti]))
        # sample_uv(x=经度, y=纬度) — 与内核/回溯调用约定一致
        uq_a, vq_a = fa.sample_uv(lon_q, lat_q, t_q)
        uq_b, vq_b = fb.sample_uv(lon_q, lat_q, t_q)
        ok = (
            np.isfinite(uq_a)
            & np.isfinite(vq_a)
            & np.isfinite(uq_b)
            & np.isfinite(vq_b)
        )
        us_a.append(uq_a[ok])
        vs_a.append(vq_a[ok])
        us_b.append(uq_b[ok])
        vs_b.append(vq_b[ok])

    ua, va = np.concatenate(us_a), np.concatenate(vs_a)
    ub, vb = np.concatenate(us_b), np.concatenate(vs_b)

    def _corr(a, b):
        sa, sb = np.std(a), np.std(b)
        if sa <= 0 or sb <= 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "n_samples": int(len(ua)),
        "u_bias_ms": float(np.mean(ub - ua)),
        "v_bias_ms": float(np.mean(vb - va)),
        "u_rmse_ms": float(np.sqrt(np.mean((ub - ua) ** 2))),
        "v_rmse_ms": float(np.sqrt(np.mean((vb - va) ** 2))),
        "u_corr": _corr(ua, ub),
        "v_corr": _corr(va, vb),
    }


def compare_trajectories(
    field_a,
    field_b,
    release: tuple[float, float],
    t0: float,
    duration_h: float,
    dt_s: float = 600.0,
    n_particles: int = 50,
    seed: int = 42,
) -> dict:
    """轨迹级对照: 同抖动起点在两个场里各积分一次 → 终点分离统计.

    复用 oracle_crossval.integrate_endpoints (无扩散确定论).
    """
    from .oracle_crossval import integrate_endpoints, separation_km

    lon_a, lat_a = integrate_endpoints(
        field_a,
        release,
        t0,
        duration_h,
        dt_s,
        n_particles=n_particles,
        seed=seed,
    )
    lon_b, lat_b = integrate_endpoints(
        field_b,
        release,
        t0,
        duration_h,
        dt_s,
        n_particles=n_particles,
        seed=seed,
    )
    ok = (
        np.isfinite(lon_a)
        & np.isfinite(lat_a)
        & np.isfinite(lon_b)
        & np.isfinite(lat_b)
    )
    sep = separation_km(lon_a[ok], lat_a[ok], lon_b[ok], lat_b[ok])
    finite = sep[np.isfinite(sep)]
    return {
        "n_compared": int(ok.sum()),
        "n_total": int(n_particles),
        "separation_km_median": (
            float(np.median(finite)) if len(finite) else float("nan")
        ),
        "separation_km_max": (float(np.max(finite)) if len(finite) else float("nan")),
        "endpoint_mean_a": (
            (float(np.nanmean(lon_a)), float(np.nanmean(lat_a))) if len(lon_a) else None
        ),
        "endpoint_mean_b": (
            (float(np.nanmean(lon_b)), float(np.nanmean(lat_b))) if len(lon_b) else None
        ),
    }


def render_source_crossval_report(res: dict) -> str:
    """结果 → markdown 报告 (含诚实边界)."""
    lines = [
        "# HYCOM × GLORYS12 双源流场交叉对照报告",
        "",
    ]
    if res.get("hycom_error") or res.get("glorys_error"):
        lines += [
            f"- ⚠️ 部分源不可用: HYCOM={res.get('hycom_error') or 'ok'}, "
            f"GLORYS={res.get('glorys_error') or 'ok'}",
            "",
        ]
    f = res.get("fields")
    if f is not None:
        lines += [
            "## 场级 (A=HYCOM 视角网格点)",
            "",
            f"- 样本数 {f['n_samples']}",
            f"- U 分量: bias {f['u_bias_ms']:+.4f} m/s, "
            f"RMSE {f['u_rmse_ms']:.4f} m/s, corr {f['u_corr']:.3f}",
            f"- V 分量: bias {f['v_bias_ms']:+.4f} m/s, "
            f"RMSE {f['v_rmse_ms']:.4f} m/s, corr {f['v_corr']:.3f}",
            "",
        ]
    t = res.get("trajectories")
    if t is not None and t["n_compared"] > 0:
        ea = t.get("endpoint_mean_a")
        eb = t.get("endpoint_mean_b")
        lines += [
            "## 轨迹级 (同内核积分两场, 同抖动起点)",
            "",
            f"- 配对 {t['n_compared']}/{t['n_total']} 粒子",
            f"- 终点分离: 中位 **{t['separation_km_median']:.2f} km**, "
            f"最大 {t['separation_km_max']:.2f} km",
            (
                f"- 平均终点: A ({ea[0]:.3f}, {ea[1]:.3f}) → "
                f"B ({eb[0]:.3f}, {eb[1]:.3f})"
                if ea and eb
                else ""
            ),
            "",
        ]
    lines += [
        "## 诚实边界",
        "",
        "- 统计口径为 'HYCOM 网格视角下采样 GLORYS' (双线性插值);",
        "- 轨迹对照度量**流场输入差异**的下游影响 (同一积分器),",
        "  积分器实现差异见 oracle_crossval 报告;",
        "- 单窗口单区域的结果不外推全球; 业务化建议按月滚动监控。",
        "",
        "## 独立对照源的意义",
        "",
        "cross-validation across independent analysis systems "
        "(different agencies, different assimilation schemes) 是业务化"
        "预报可信度的基本要求 — 单源预报无法区分'流场误差'与'模型误差'.",
        "",
    ]
    return "\n".join(x for x in lines if x != "")


def main(argv: list[str] | None = None) -> int:
    """CLI 入口."""
    import argparse
    import json as _json

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.source_crossval",
        description="HYCOM × GLORYS12 双源流场交叉对照",
    )
    ap.add_argument(
        "--bbox", default="121,123,30,32", help="lon_min,lon_max,lat_min,lat_max (度)"
    )
    ap.add_argument(
        "--start", type=float, default=None, help="起始 unix 秒 (默认 = 现在 − 48h)"
    )
    ap.add_argument("--duration-h", type=float, default=48.0)
    ap.add_argument("--particles", type=int, default=50)
    ap.add_argument("--out", default=None, help="markdown 报告输出路径")
    args = ap.parse_args(argv)

    bbox = tuple(float(x) for x in args.bbox.split(","))
    start_unix = args.start or (pd.Timestamp.now(tz="UTC").timestamp() - 48 * 3600)

    fa, fb, err_a, err_b = load_pair(bbox, start_unix, args.duration_h)
    if fa is None or fb is None:
        print(
            _json.dumps(
                {
                    "status": "partial",
                    "hycom_error": err_a,
                    "glorys_error": err_b,
                },
                ensure_ascii=False,
            )
        )
        if fa is None and fb is None:
            return 1

    res = {
        "hycom_error": err_a,
        "glorys_error": err_b,
        "meta": {"duration_h": args.duration_h},
        "fields": compare_fields_stats(fa, fb) if (fa and fb) else None,
        "trajectories": (
            compare_trajectories(
                fa,
                fb,
                release=(bbox[0] + 0.5, bbox[2] + 0.5),
                t0=float(fa.time[0]),
                duration_h=min(args.duration_h, 24.0),
                n_particles=args.particles,
            )
            if (fa and fb)
            else None
        ),
    }
    report = render_source_crossval_report(res)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
