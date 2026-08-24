"""
drogue_campaign — 拖伞天然风滑实验的多窗口战役 (AM)
=====================================================

AL1 (`drogue_windage.py`) 证明了实验设计可行, 但单窗口 (黑潮 2024-06)
样本只有 n=5 在位 / n=12 脱落, 报告明确标注"不可引用直到样本扩大".
本模块把 AL1 升级为**多窗口 × 多区域战役**:

    多个 (区域, 时间窗) 各自独立跑 run_drogue_windage_experiment,
    再把各窗口的分段池化 (pooled) 成组间判别统计, 并给出
    **预注册的可引用性判据** (citable / hypothesis-generating).

样本扩大的三条路径:
    1. 同区域多时间窗 (黑潮 3 窗) — 同一环流体系内增加独立段;
    2. 多区域 (湾流/阿古拉斯/北大西洋/美东陆架) — 检验方向性结论
       是否跨环流体系成立 (泛化性);
    3. 逐段 Δskill = skill(w) − skill(0) — 每段自己做自己的对照,
       剥离"该段所在流场本身技巧"的混杂, 只留 windage 的边际效应.

数据约束 (与 validation_campaign 同):
    GDP 数据集截止 2025-06; GLBy0.08 历史存档 2018-12 ~ 2024-09,
    故窗口取 2024 年内. 每窗 14 天控制单次 HYCOM 下载量.

预注册可引用性判据 (在跑战役之前定死, 防止事后调参):
    - **citable**: 池化后 windage=0 档两组各 n ≥ 20. 显著与否都可
      引用 — p < 0.05 引用为方向性证据, p ≥ 0.05 引用为有统计力的
      负结果 (null result).
    - **hypothesis-generating**: 任一组 n < 20 — 只能生成假设,
      不可引用 (与 AL1 报告口径一致).

诚实边界 (继承 AL1 + 战役新增):
- 脱落段有效 windage 是浮标体 (~0.4 m 球) 而非塑料 → 方向性下界约束;
- 拖伞丢失时刻 ±6h 传感器误差;
- 同一浮标切出的多段不独立 (战役按"段"计 n, 会略高估有效样本量;
  配对诊断 paired 分析给出同浮标内的对照);
- 多窗口/多档位构成多重比较, 显著性解读需带该前提;
- 各窗口风源 (era5/climate) 记录在 meta, 气候态降级窗口的 windage
  档位解读需谨慎.

AR 补充 (可检测效应量): 预注册判据的"有统计力"只是 n≥20 的样本量口径;
`min_detectable_shift` 用 bootstrap-MW-U 把它落成**效应量口径** — 给定
样本量与经验分布, 给出 80% 统计力下可检测的最小 Δskill (MDE)。负结果
因此可表述为"排除 |Δ|≥MDE 的效应", 而非笼统的"无效应"。MDE 是事后
(基于观测分布) 估计, 用于解读而非改变预注册判据本身。

用法:
    python -m flotsam_pipeline.drogue_campaign                 # 全部窗口
    python -m flotsam_pipeline.drogue_campaign --only kuroshio_jun
    python -m flotsam_pipeline.drogue_campaign --out pipeline_output/drogue_windage_report.md
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .drogue_windage import mannwhitney_p, run_drogue_windage_experiment
from .external_validation import ValidationResult

# 池化后两组各自的最小段数 — 预注册可引用性判据 (见模块 docstring).
CITABLE_MIN_N = 20


# ============================================================
# 可检测效应量 (最小可检测 Δskill, MDE) — AR
# ============================================================
def min_detectable_shift(
    skills_a: list[float],
    skills_b: list[float],
    alpha: float = 0.05,
    power: float = 0.80,
    n_boot: int = 400,
    n_grid: int = 41,
    seed: int = 42,
) -> dict:
    """两组技巧样本的最小可检测位移 (minimum detectable shift, MDE).

    预注册可引用性判据只看 n≥20, "有统计力"只是样本量口径; 本函数把它
    落成**效应量口径**: 给定两组观测样本 (n_a, n_b) 与其经验分布, 估计
    在目标统计力 (power) 与显著性水平 (alpha) 下, Mann-Whitney U 检验能
    检测到的**最小平移 δ** (加在 b 组上)。

    方法 (bootstrap-MW-U, 离线确定性):
        1. 池化两组经验分布;
        2. 对候选 δ 网格 (0 ~ δ_max): 重复 n_boot 次 — 各按 n_a/n_b 有放回
           重抽两组, 给 b 组加 δ, MW-U 检验, 记 p<alpha 的比例 = 经验统计力;
        3. MDE = 经验统计力首次 ≥ power 的 δ。

    解读 (诚实): |观测 Δ| < MDE 时, 负结果只能排除 "≥ MDE 的效应",
    不能断言"无效应"; |观测 Δ| ≥ MDE 而 p 仍不显著则提示分布形态
    (非平移) 差异。δ_max 内未达 power → MDE=NaN (样本对该尺度效应欠力)。

    Args:
        skills_a, skills_b: 两组技巧值 (可含 NaN/inf, 自动剔除)
        alpha, power: 显著性水平与目标统计力
        n_boot: 每个 δ 的 bootstrap 重复数
        n_grid: δ 网格点数 (0 ~ δ_max 等距)
        seed: RNG 种子 (确定性)

    Returns:
        dict: {"mde", "observed_delta", "delta_max", "power_curve"
               (δ→经验统计力), "n_a", "n_b", "alpha", "power", "n_boot"}
    """
    a = np.asarray(skills_a, dtype=np.float64)
    b = np.asarray(skills_b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n_a, n_b = len(a), len(b)
    out = {
        "mde": float("nan"),
        "observed_delta": float("nan"),
        "delta_max": float("nan"),
        "power_curve": {},
        "n_a": n_a,
        "n_b": n_b,
        "alpha": alpha,
        "power": power,
        "n_boot": n_boot,
    }
    if n_a < 3 or n_b < 3:
        return out

    observed_delta = float(np.median(b) - np.median(a))
    out["observed_delta"] = observed_delta

    pooled = np.concatenate([a, b])
    pooled_std = float(np.std(pooled))
    # δ 上界: 覆盖 ~3 个池化标准差, 且不小于 0.5 (技巧量纲) 与观测差 2 倍
    delta_max = max(3.0 * pooled_std, 0.5, 2.0 * abs(observed_delta))
    out["delta_max"] = delta_max
    grid = np.linspace(0.0, delta_max, n_grid)

    rng = np.random.default_rng(seed)
    mde = float("nan")
    for delta in grid:
        detected = 0
        for _ in range(n_boot):
            ra = pooled[rng.integers(0, len(pooled), n_a)]
            rb = pooled[rng.integers(0, len(pooled), n_b)] + delta
            p = mannwhitney_p(ra.tolist(), rb.tolist())
            if p is not None and p < alpha:
                detected += 1
        emp_power = detected / n_boot
        out["power_curve"][float(delta)] = emp_power
        if emp_power >= power and np.isnan(mde):
            mde = float(delta)
    out["mde"] = mde
    return out


# ============================================================
# 稳健性 / 异质性分析 (AT) — 近阈效应是真实还是离群/单区域驱动?
# ============================================================
def robustness_analysis(
    pooled: dict,
    base_w: float = 0.0,
    outlier_thresh: float = 3.0,
) -> dict:
    """主判别档 (windage=base_w) 组间差异的稳健性 + 区域异质性诊断.

    AS 把观测 Δ 推到接近检测阈 (p=0.146)。近阈效应必须回答: 它是稳健的
    组间差异, 还是被少数极端段或单一区域驱动? 本函数给两个诊断:

    1. **离群稳健**: 剔除 |skill| > outlier_thresh 的极端段后重算中位 +
       MW-U。若结论 (方向/显著性) 不变 → 稳健; 翻转 → 受离群段驱动。
    2. **区域异质性**: 按窗口 (段 id 前缀) 分组, 逐窗口给在位/脱落中位 +
       Δ。若多数区域同方向 → 一致; 仅 1-2 个区域贡献 → 异质/单区域驱动。

    Args:
        pooled: pool_campaign_results 内部的 {group: {w: [ValidationResult]}}
        base_w: 主判别档 windage
        outlier_thresh: 离群阈值 (|skill| 绝对值)

    Returns:
        {"outlier": {...}, "by_region": {window_key: {...}},
         "n_regions_consistent": int, "n_regions_total": int}
    """
    base_w = float(base_w)
    d_all = pooled.get("drogued", {}).get(base_w, [])
    u_all = pooled.get("undrogued", {}).get(base_w, [])

    def _win_key(r) -> str:
        return r.drifter_id.split(":", 1)[0]

    # ---- 1. 离群稳健 ----
    d_keep = _skills([r for r in d_all if abs(r.skill) <= outlier_thresh])
    u_keep = _skills([r for r in u_all if abs(r.skill) <= outlier_thresh])
    outlier = {
        "thresh": outlier_thresh,
        "n_excluded_drogued": len(_skills(d_all)) - len(d_keep),
        "n_excluded_undrogued": len(_skills(u_all)) - len(u_keep),
        "median_drogued": float(np.median(d_keep)) if d_keep else float("nan"),
        "median_undrogued": float(np.median(u_keep)) if u_keep else float("nan"),
        "p": mannwhitney_p(d_keep, u_keep),
    }
    outlier["observed_delta"] = (
        outlier["median_undrogued"] - outlier["median_drogued"]
        if np.isfinite(outlier["median_drogued"])
        and np.isfinite(outlier["median_undrogued"])
        else float("nan")
    )

    # ---- 2. 区域异质性 (按窗口前缀分组) ----
    by_region: dict[str, dict] = {}
    for r in d_all:
        by_region.setdefault(_win_key(r), {"d": [], "u": []})["d"].append(r.skill)
    for r in u_all:
        by_region.setdefault(_win_key(r), {"d": [], "u": []})["u"].append(r.skill)

    region_out = {}
    n_consistent = 0
    n_total = 0
    # 全池化方向 (脱落 − 在位) 作为"一致方向"参照
    d_med_all = float(np.median(_skills(d_all))) if _skills(d_all) else float("nan")
    u_med_all = float(np.median(_skills(u_all))) if _skills(u_all) else float("nan")
    pool_delta = u_med_all - d_med_all
    for wk, grp in sorted(by_region.items()):
        d = [s for s in grp["d"] if np.isfinite(s)]
        u = [s for s in grp["u"] if np.isfinite(s)]
        if not d or not u:
            continue
        md, mu = float(np.median(d)), float(np.median(u))
        delta = mu - md
        n_total += 1
        # 与全池化方向一致 (同号) 记为一致
        if np.isfinite(delta) and np.isfinite(pool_delta) and delta * pool_delta > 0:
            n_consistent += 1
        region_out[wk] = {
            "n_drogued": len(d),
            "n_undrogued": len(u),
            "median_drogued": md,
            "median_undrogued": mu,
            "delta": delta,
        }

    return {
        "outlier": outlier,
        "by_region": region_out,
        "pool_delta": pool_delta,
        "n_regions_consistent": n_consistent,
        "n_regions_total": n_total,
    }


@dataclass
class DrogueWindow:
    """一个拖伞实验窗口: 区域 + 时间窗 (与 validation_campaign.Campaign 同构)."""

    key: str
    name: str
    bbox: tuple[float, float, float, float]  # lon_min, lon_max, lat_min, lat_max
    start: str  # YYYY-MM-DD (UTC)
    days: int = 14


# 默认战役窗口 — 全部落在 GLBy0.08 存档窗口 (2018-12 ~ 2024-09) 内.
# 黑潮 3 窗 (AL1 同区域扩样) + 4 个跨区域窗口 (泛化性).
DROGUE_WINDOWS: dict[str, DrogueWindow] = {
    "kuroshio_jun": DrogueWindow(
        key="kuroshio_jun",
        name="黑潮延续体 2024-06 上",
        bbox=(140.0, 165.0, 30.0, 42.0),
        start="2024-06-01",
        days=14,
    ),
    "kuroshio_jul": DrogueWindow(
        key="kuroshio_jul",
        name="黑潮延续体 2024-06 下",
        bbox=(140.0, 165.0, 30.0, 42.0),
        start="2024-06-15",
        days=14,
    ),
    "kuroshio_aug": DrogueWindow(
        key="kuroshio_aug",
        name="黑潮延续体 2024-07",
        bbox=(140.0, 165.0, 30.0, 42.0),
        start="2024-07-01",
        days=14,
    ),
    "gulf_stream": DrogueWindow(
        key="gulf_stream",
        name="湾流 (西北大西洋)",
        bbox=(-75.0, -55.0, 32.0, 42.0),
        start="2024-06-01",
        days=14,
    ),
    "agulhas": DrogueWindow(
        key="agulhas",
        name="阿古拉斯流 (西南印度洋)",
        bbox=(15.0, 35.0, -40.0, -28.0),
        start="2024-06-01",
        days=14,
    ),
    "north_atlantic": DrogueWindow(
        key="north_atlantic",
        name="北大西洋漂流",
        bbox=(-40.0, -15.0, 45.0, 55.0),
        start="2024-07-01",
        days=14,
    ),
    "us_east_shelf": DrogueWindow(
        key="us_east_shelf",
        name="美国东岸陆架 (近岸)",
        bbox=(-76.0, -68.0, 35.0, 42.0),
        start="2024-05-01",
        days=14,
    ),
    # ---- AS 扩样窗口 (2024-07~09, 探针确认浮标产出高; 全部落在 GLBy0.08
    # 存档 2018-12~2024-09 内) ----
    "kuroshio_aug2": DrogueWindow(
        key="kuroshio_aug2",
        name="黑潮延续体 2024-08",
        bbox=(140.0, 165.0, 30.0, 42.0),
        start="2024-08-01",
        days=14,
    ),
    "kuroshio_sep": DrogueWindow(
        key="kuroshio_sep",
        name="黑潮延续体 2024-09",
        bbox=(140.0, 165.0, 30.0, 42.0),
        start="2024-09-01",
        days=14,
    ),
    "gulf_stream_jul": DrogueWindow(
        key="gulf_stream_jul",
        name="湾流 2024-07",
        bbox=(-75.0, -55.0, 32.0, 42.0),
        start="2024-07-01",
        days=14,
    ),
    "gulf_stream_aug": DrogueWindow(
        key="gulf_stream_aug",
        name="湾流 2024-08",
        bbox=(-75.0, -55.0, 32.0, 42.0),
        start="2024-08-01",
        days=14,
    ),
    "gulf_stream_sep": DrogueWindow(
        key="gulf_stream_sep",
        name="湾流 2024-09",
        bbox=(-75.0, -55.0, 32.0, 42.0),
        start="2024-09-01",
        days=14,
    ),
    "north_atlantic_aug": DrogueWindow(
        key="north_atlantic_aug",
        name="北大西洋漂流 2024-08",
        bbox=(-40.0, -15.0, 45.0, 55.0),
        start="2024-08-01",
        days=14,
    ),
}


@dataclass
class WindowResult:
    """单窗口实验结果 (AL1 实验输出 + 窗口元数据)."""

    window: DrogueWindow
    n_tracks: int = 0
    wind_source: str = ""  # "era5" | "climate" | ""
    result: dict = field(default_factory=dict)  # run_drogue_windage_experiment 输出
    error: str | None = None


# ============================================================
# 单窗口执行
# ============================================================
def run_drogue_window(
    window: DrogueWindow,
    windage_levels: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02),
    forecast_h: float = 24.0,
    min_points: int = 12,
    verbose: bool = True,
    fetch_tracks_fn=None,
    fetch_field_fn=None,
    wind_uv_fn=None,
) -> WindowResult:
    """跑一个窗口: GDP 浮标 (含拖伞) + HYCOM 历史流场 + ERA5 风 → AL1 实验.

    fetch_tracks_fn / fetch_field_fn / wind_uv_fn 为注入点 (测试用);
    默认走真实数据源 (与 drogue_windage.main 同口径).
    """
    wr = WindowResult(window=window)
    lon_min, lon_max, lat_min, lat_max = window.bbox
    t_start = pd.Timestamp(window.start, tz="UTC").timestamp()
    t_end = t_start + window.days * 86400

    # ---- 1. 浮标 (含拖伞信息) ----
    if fetch_tracks_fn is None:
        from .external_validation import fetch_gdp_drifters

        fetch_tracks_fn = lambda *a, **k: fetch_gdp_drifters(  # noqa: E731
            *a, include_drogue=True, **k
        )
    try:
        tracks = fetch_tracks_fn(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            t_start,
            t_end,
        )
    except RuntimeError as e:
        wr.error = f"浮标拉取失败: {e}"
        return wr
    if not tracks:
        wr.error = "该窗口/区域无浮标"
        return wr
    wr.n_tracks = len(tracks)
    if verbose:
        print(f"  [{window.key}] 浮标 {len(tracks)} 条 (含拖伞信息)")

    # ---- 2. 历史流场 (覆盖所有浮标起点 + forecast_h) ----
    if fetch_field_fn is None:
        fetch_field_fn = _default_fetch_field
    try:
        field_obj = fetch_field_fn(tracks, forecast_h)
    except RuntimeError as e:
        wr.error = f"历史流场拉取失败: {e}"
        return wr

    # ---- 3. 风 (ERA5, 失败降级气候态并如实记录) ----
    if wind_uv_fn is None:
        from .wind import get_wind_uv_fn

        clon = (lon_min + lon_max) / 2.0
        clat = (lat_min + lat_max) / 2.0
        f_t0 = min(t.t_start for t in tracks)
        f_t1 = max(t.t_start for t in tracks) + (forecast_h + 6) * 3600
        try:
            wind_uv_fn, wsrc = get_wind_uv_fn(
                clat, clon, f_t0, f_t1, source="era5", verbose=False
            )
            wr.wind_source = wsrc
        except Exception:  # noqa: BLE001 - 无风时 windage 档退化为纯流
            wind_uv_fn = None
            wr.wind_source = "none"
        if verbose and wr.wind_source:
            print(f"  [{window.key}] 风源: {wr.wind_source}")

    # ---- 4. AL1 实验 ----
    wr.result = run_drogue_windage_experiment(
        field_obj,
        tracks,
        wind_uv_fn=wind_uv_fn,
        windage_levels=windage_levels,
        forecast_h=forecast_h,
        min_points=min_points,
    )
    return wr


def _default_fetch_field(tracks, forecast_h: float):
    """真实 HYCOM 历史流场 (与 drogue_windage.main 同口径 + 本地缓存)."""
    from .hycom_currents import fetch_hycom_historical
    from .numpy_advector import CurrentField2D

    all_lon = np.concatenate([t.lon for t in tracks])
    all_lat = np.concatenate([t.lat for t in tracks])
    margin = 1.5
    f_t0 = min(t.t_start for t in tracks)
    f_t1 = max(t.t_start for t in tracks) + (forecast_h + 6) * 3600
    cache_dir = Path(__file__).parent.parent / "simulation_output" / "hycom_cache"
    ds = fetch_hycom_historical(
        float(all_lon.min()) - margin,
        float(all_lon.max()) + margin,
        float(all_lat.min()) - margin,
        float(all_lat.max()) + margin,
        f_t0,
        (f_t1 - f_t0) / 3600.0,
        cache_dir=cache_dir,
    )
    return CurrentField2D(ds)


# ============================================================
# 池化与判别统计
# ============================================================
def _skills(results: list[ValidationResult]) -> list[float]:
    return [r.skill for r in results if np.isfinite(r.skill)]


def pool_campaign_results(
    window_results: list[WindowResult],
) -> dict:
    """把各窗口实验池化成组间判别统计.

    Returns:
        {"pooled": {group: {w: {"n", "median_skill", "skills"}}},
         "comparison": {w: {"drogued", "undrogued", "n_drogued",
                            "n_undrogued", "p"}},
         "delta_skill": {w: {group: {"n", "median_delta"}}},
         "delta_comparison": {w: {"median_delta": {group: v}, "p", "n"}},
         "paired": {"n_pairs", "pairs": [...]},
         "windows": [{key, name, error, n_tracks, wind_source,
                      "n_drogued", "n_undrogued"}]}
    """
    levels: list[float] = []
    pooled: dict[str, dict[float, list[ValidationResult]]] = {
        "drogued": {},
        "undrogued": {},
    }
    windows_meta = []
    for wr in window_results:
        wmeta = {
            "key": wr.window.key,
            "name": wr.window.name,
            "error": wr.error,
            "n_tracks": wr.n_tracks,
            "wind_source": wr.wind_source,
            "n_drogued": 0,
            "n_undrogued": 0,
        }
        if wr.error is None and wr.result:
            for g in ("drogued", "undrogued"):
                for w, res_list in wr.result[g].items():
                    levels.append(float(w))
                    pooled[g].setdefault(float(w), []).extend(res_list)
                    # 段 id 加窗口前缀防跨窗口同浮标撞 id (幂等: 已带前缀不重复加)
                    pfx = f"{wr.window.key}:"
                    for r in res_list:
                        if not r.drifter_id.startswith(pfx):
                            r.drifter_id = pfx + r.drifter_id
            wmeta["n_drogued"] = len(
                wr.result["drogued"].get(0.0, [])
                or next(iter(wr.result["drogued"].values()), [])
            )
            wmeta["n_undrogued"] = len(
                wr.result["undrogued"].get(0.0, [])
                or next(iter(wr.result["undrogued"].values()), [])
            )
        windows_meta.append(wmeta)

    levels = sorted(set(levels))
    pooled_summary = {
        g: {
            w: {
                "n": len(_skills(pooled[g].get(w, []))),
                "median_skill": (
                    float(np.median(_skills(pooled[g][w])))
                    if pooled[g].get(w)
                    else float("nan")
                ),
            }
            for w in levels
        }
        for g in ("drogued", "undrogued")
    }

    comparison = {}
    for w in levels:
        ds = _skills(pooled["drogued"].get(w, []))
        us = _skills(pooled["undrogued"].get(w, []))
        comparison[float(w)] = {
            "drogued": float(np.median(ds)) if ds else float("nan"),
            "undrogued": float(np.median(us)) if us else float("nan"),
            "n_drogued": len(ds),
            "n_undrogued": len(us),
            "p": mannwhitney_p(ds, us),
        }

    # ---- 主判别档 (windage=0) 的可检测效应量 (AR): 把"有统计力"落成效应量口径 ----
    base_w = 0.0 if 0.0 in levels else (min(levels, key=abs) if levels else None)
    if base_w is not None and float(base_w) in comparison:
        ds0 = _skills(pooled["drogued"].get(base_w, []))
        us0 = _skills(pooled["undrogued"].get(base_w, []))
        comparison[float(base_w)]["mde"] = min_detectable_shift(ds0, us0)

    # ---- 逐段 Δskill = skill(w) − skill(0): 每段自己做自己的对照 ----
    delta_skill: dict[float, dict[str, dict]] = {}
    delta_comparison: dict[float, dict] = {}
    if 0.0 in levels or any(abs(w) < 1e-12 for w in levels):
        base_w = 0.0 if 0.0 in levels else min(levels, key=abs)
        base = {
            g: {
                r.drifter_id: r.skill
                for r in pooled[g].get(base_w, [])
                if np.isfinite(r.skill)
            }
            for g in ("drogued", "undrogued")
        }
        for w in levels:
            if abs(w - base_w) < 1e-12:
                continue
            deltas = {}
            for g in ("drogued", "undrogued"):
                arr = []
                for r in pooled[g].get(w, []):
                    b = base[g].get(r.drifter_id)
                    if b is not None and np.isfinite(r.skill):
                        arr.append(r.skill - b)
                deltas[g] = arr
                delta_skill.setdefault(float(w), {})[g] = {
                    "n": len(arr),
                    "median_delta": (float(np.median(arr)) if arr else float("nan")),
                }
            delta_comparison[float(w)] = {
                "median_delta": {
                    g: delta_skill[float(w)][g]["median_delta"]
                    for g in ("drogued", "undrogued")
                },
                "n": {g: len(deltas[g]) for g in ("drogued", "undrogued")},
                "p": mannwhitney_p(deltas["drogued"], deltas["undrogued"]),
            }

    # ---- 同浮标配对诊断 (窗口内既有在位段又有脱落段的浮标) ----
    paired = _paired_diagnostic(window_results)

    return {
        "pooled": pooled_summary,
        "pooled_results": pooled,  # 原始逐段结果 (AT 稳健性诊断输入)
        "comparison": comparison,
        "delta_skill": delta_skill,
        "delta_comparison": delta_comparison,
        "paired": paired,
        "windows": windows_meta,
        "levels": levels,
    }


def _paired_diagnostic(window_results: list[WindowResult]) -> dict:
    """同一浮标丢失拖伞前后各有一段 → 最强对照 (同浮标同海况).

    段 id 形如 `<id>_d{s}` / `<id>_u{s}` (被切开的浮标) — 按基础 id 配对,
    比较同 windage 档下的技巧差 (undrogued − drogued).
    """
    pairs = []
    for wr in window_results:
        if wr.error is not None or not wr.result:
            continue
        for w in wr.result["drogued"]:
            d_by_base: dict[str, ValidationResult] = {}
            for r in wr.result["drogued"][w]:
                base_id = r.drifter_id.rsplit("_d", 1)[0]
                d_by_base[base_id] = r
            for r in wr.result["undrogued"].get(w, []):
                if "_u" not in r.drifter_id:
                    continue
                base_id = r.drifter_id.rsplit("_u", 1)[0]
                if base_id in d_by_base:
                    pairs.append(
                        {
                            "window": wr.window.key,
                            "drifter": base_id,
                            "windage": float(w),
                            "skill_drogued": d_by_base[base_id].skill,
                            "skill_undrogued": r.skill,
                            "delta": r.skill - d_by_base[base_id].skill,
                        }
                    )
    return {"n_pairs": len(pairs), "pairs": pairs}


def assess_citability(pooled_result: dict, min_n: int = CITABLE_MIN_N) -> dict:
    """预注册可引用性判据 → citable / hypothesis-generating.

    判据 (跑战役之前定死): windage=0 档 (主判别档) 池化后两组各 n ≥ min_n.
    显著与否不影响可引用性 — 足够样本下的负结果同样可引用.
    """
    comp = pooled_result.get("comparison", {})
    levels = pooled_result.get("levels", [])
    base_w = 0.0 if 0.0 in levels else (min(levels, key=abs) if levels else None)
    if base_w is None or base_w not in comp:
        return {
            "citable": False,
            "verdict": "inconclusive",
            "n_drogued": 0,
            "n_undrogued": 0,
            "min_n_required": min_n,
            "reason": "无有效窗口 (池化样本为空)",
        }
    n_d = comp[base_w]["n_drogued"]
    n_u = comp[base_w]["n_undrogued"]
    mde = comp[base_w].get("mde", {})
    mde_val = mde.get("mde", float("nan")) if isinstance(mde, dict) else float("nan")
    obs_delta = (
        mde.get("observed_delta", float("nan"))
        if isinstance(mde, dict)
        else float("nan")
    )
    citable = n_d >= min_n and n_u >= min_n
    if citable:
        p = comp[base_w]["p"]
        if p is not None and p < 0.05:
            verdict = "citable_directional_evidence"
            reason = (
                f"两组池化 n={n_d}/{n_u} ≥ {min_n}, MW-U p={p:.3f} "
                f"< 0.05 → 方向性证据可引用 (带多重比较前提)"
            )
        else:
            p_str = f"{p:.3f}" if p is not None else "n/a"
            verdict = "citable_null_result"
            reason = (
                f"两组池化 n={n_d}/{n_u} ≥ {min_n}, MW-U p={p_str} "
                f"≥ 0.05 → 有统计力的负结果 (null result), 可引用"
            )
            # AR: 效应量口径 — 该样本能排除的最小效应
            if np.isfinite(mde_val):
                reason += (
                    f"; 最小可检测 Δskill={mde_val:.3f} (80% 统计力), "
                    f"观测 Δ={obs_delta:+.3f} — 本负结果仅能排除 "
                    f"|Δ|≥{mde_val:.3f} 的效应, 不能断言无效应"
                )
    else:
        verdict = "hypothesis_generating"
        reason = (
            f"池化 n={n_d}/{n_u}, 未达两组各 ≥ {min_n} 的预注册判据 "
            f"→ 仅可生成假设, 不可引用 (与 AL1 口径一致)"
        )
    return {
        "citable": citable,
        "verdict": verdict,
        "n_drogued": n_d,
        "n_undrogued": n_u,
        "min_n_required": min_n,
        "reason": reason,
        "mde": mde_val,
        "observed_delta": obs_delta,
    }


# ============================================================
# 战役编排 + 报告
# ============================================================
def run_drogue_campaign(
    windows: list[DrogueWindow] | None = None,
    windage_levels: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02),
    forecast_h: float = 24.0,
    min_points: int = 12,
    verbose: bool = True,
    run_window_fn=None,
) -> dict:
    """跑全部窗口 → 池化 → 可引用性判定.

    run_window_fn 为注入点 (测试用); 默认 run_drogue_window (真实数据).
    """
    if windows is None:
        windows = list(DROGUE_WINDOWS.values())
    if run_window_fn is None:
        run_window_fn = run_drogue_window

    window_results = []
    for w in windows:
        if verbose:
            print(f"[drogue-campaign] 窗口 {w.key} ({w.name}) ...")
        wr = run_window_fn(
            w,
            windage_levels=windage_levels,
            forecast_h=forecast_h,
            min_points=min_points,
            verbose=verbose,
        )
        if verbose and wr.error:
            print(f"  [{w.key}] 跳过: {wr.error}")
        window_results.append(wr)

    pooled = pool_campaign_results(window_results)
    citability = assess_citability(pooled)
    robustness = robustness_analysis(pooled["pooled_results"])
    return {
        "window_results": window_results,
        **pooled,
        "citability": citability,
        "robustness": robustness,
        "honest_boundary": (
            "undrogued segments carry the buoy hull's effective windage "
            "(~0.4 m sphere), NOT plastic — direction/lower-bound "
            "constraint only; drogue-loss timing ±6 h; segments from the "
            "same drifter are not independent (pooled n slightly "
            "overstates effective sample size — see paired diagnostic); "
            "multiple windows × levels = multiple comparisons; per-window "
            "wind source recorded (climate-fallback windows degrade the "
            "windage interpretation)"
        ),
    }


def render_drogue_campaign_report(campaign: dict) -> str:
    """战役结果 → markdown 报告 (含逐窗口明细 + 池化判别 + 可引用性判定)."""
    lines = [
        "# 拖伞状态天然风滑实验 — 多窗口战役报告 (AM)",
        "",
        f"> 生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        f" ｜ 窗口数: {len(campaign['windows'])}",
        "",
        "## 逐窗口明细",
        "",
        "| 窗口 | 浮标数 | 在位段 | 脱落段 | 风源 | 状态 |",
        "|---|---|---|---|---|---|",
    ]
    for wm in campaign["windows"]:
        status = wm["error"] or "ok"
        lines.append(
            f"| {wm['key']} | {wm['n_tracks']} | {wm['n_drogued']} "
            f"| {wm['n_undrogued']} | {wm['wind_source'] or '—'} | {status} |"
        )

    lines += [
        "",
        "## 池化组间判别 (跨窗口)",
        "",
        "| windage | 在位 n | 在位中位技巧 | 脱落 n | 脱落中位技巧 | MW-U p |",
        "|---|---|---|---|---|---|",
    ]
    for w, m in campaign["comparison"].items():
        p_str = f"{m['p']:.3f}" if m["p"] is not None else "n/a"
        lines.append(
            f"| {w*100:.1f}% | {m['n_drogued']} | {m['drogued']:+.3f} "
            f"| {m['n_undrogued']} | {m['undrogued']:+.3f} | {p_str} |"
        )

    if campaign["delta_comparison"]:
        lines += [
            "",
            "## 逐段 Δskill = skill(w) − skill(0)",
            "",
            "每段自己做对照, 剥离流场本身技巧的混杂, 只留 windage 边际效应.",
            "",
            "| windage | 在位 Δ中位 (n) | 脱落 Δ中位 (n) | MW-U p |",
            "|---|---|---|---|",
        ]
        for w, m in campaign["delta_comparison"].items():
            p_str = f"{m['p']:.3f}" if m["p"] is not None else "n/a"
            nd = campaign["delta_skill"][w]["drogued"]
            nu = campaign["delta_skill"][w]["undrogued"]
            lines.append(
                f"| {w*100:.1f}% | {nd['median_delta']:+.3f} ({nd['n']}) "
                f"| {nu['median_delta']:+.3f} ({nu['n']}) | {p_str} |"
            )

    paired = campaign["paired"]
    lines += ["", "## 同浮标配对诊断", ""]
    if paired["n_pairs"]:
        lines.append(
            f"同一浮标丢失拖伞前后各有一段 (最强对照): " f"**{paired['n_pairs']}** 对"
        )
        lines += [
            "",
            "| 窗口 | 浮标 | windage | 在位技巧 | 脱落技巧 | Δ |",
            "|---|---|---|---|---|---|",
        ]
        for p in paired["pairs"]:
            lines.append(
                f"| {p['window']} | {p['drifter']} | {p['windage']*100:.1f}% "
                f"| {p['skill_drogued']:+.3f} | {p['skill_undrogued']:+.3f} "
                f"| {p['delta']:+.3f} |"
            )
    else:
        lines.append(
            "无同浮标配对段 (窗口内没有浮标恰好在本窗口丢失拖伞且"
            "两段都够长) — 如实记录, 不构造配对."
        )

    cit = campaign["citability"]
    mde_val = cit.get("mde", float("nan"))
    obs_delta = cit.get("observed_delta", float("nan"))
    mde_line = (
        f"- 可检测效应量 (AR): 最小可检测 Δskill={mde_val:.3f} (80% 统计力), "
        f"观测 Δ={obs_delta:+.3f}"
        if np.isfinite(mde_val)
        else "- 可检测效应量 (AR): 样本对该尺度效应欠力 (MDE 未达 80% 统计力)"
    )
    lines += [
        "",
        "## 可引用性判定 (预注册判据)",
        "",
        f"- 判据: windage=0 档池化后两组各 n ≥ {cit['min_n_required']}",
        f"- 实际: 在位 n={cit['n_drogued']}, 脱落 n={cit['n_undrogued']}",
        mde_line,
        f"- **判定: {cit['verdict']}**",
        f"- {cit['reason']}",
    ]

    # ---- AT 稳健性 / 异质性诊断 ----
    rb = campaign.get("robustness")
    if rb:
        o = rb["outlier"]
        p_str = f"{o['p']:.3f}" if o["p"] is not None else "n/a"
        flip = (
            np.isfinite(o["observed_delta"])
            and np.isfinite(rb["pool_delta"])
            and o["observed_delta"] * rb["pool_delta"] < 0
        )
        dir_note = (
            "**剔除后翻转** — 近阈差异由离群段驱动, 不可信"
            if flip
            else "剔除离群后方向不变 — 差异非单点驱动"
        )
        consistent = bool(
            rb["n_regions_total"]
            and rb["n_regions_consistent"] >= max(2, rb["n_regions_total"] // 2)
        )
        region_note = (
            " — 一致性尚可" if consistent else " — 异质/疑似单区域驱动, 谨慎解读"
        )
        lines += [
            "",
            "## 稳健性 / 异质性诊断 (AT)",
            "",
            f"- 离群稳健 (剔除 |skill|>{o['thresh']:g}): "
            f"剔 在位 {o['n_excluded_drogued']} / 脱落 {o['n_excluded_undrogued']} 段 → "
            f"在位中位 {o['median_drogued']:+.3f} vs 脱落中位 "
            f"{o['median_undrogued']:+.3f}, Δ={o['observed_delta']:+.3f} "
            f"(MW-U p={p_str})",
            f"- 方向: {dir_note}",
            f"- 区域一致性: {rb['n_regions_consistent']}/{rb['n_regions_total']} "
            f"窗口与全池化方向同号{region_note}",
        ]
        if rb["by_region"]:
            lines += [
                "",
                "| 窗口 | n在位 | n脱落 | 中位在位 | 中位脱落 | Δ |",
                "|---|---|---|---|---|---|",
            ]
            for wk, r in rb["by_region"].items():
                lines.append(
                    f"| {wk} | {r['n_drogued']} | {r['n_undrogued']} "
                    f"| {r['median_drogued']:+.3f} "
                    f"| {r['median_undrogued']:+.3f} | {r['delta']:+.3f} |"
                )

    lines += [
        "",
        "## 诚实边界",
        "",
        "- " + campaign["honest_boundary"],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI: 多窗口拖伞战役 → 池化报告."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m flotsam_pipeline.drogue_campaign",
        description="拖伞天然风滑实验多窗口战役 (公开数据, 零成本)",
    )
    ap.add_argument("--only", default=None, help="只跑指定窗口 key (逗号分隔)")
    ap.add_argument("--levels", default="0,0.005,0.01,0.02")
    ap.add_argument("--forecast-h", type=float, default=24.0)
    ap.add_argument("--min-points", type=int, default=12)
    ap.add_argument("--out", default=None, help="报告输出路径 (markdown)")
    args = ap.parse_args(argv)

    if args.only:
        keys = [k.strip() for k in args.only.split(",")]
        unknown = [k for k in keys if k not in DROGUE_WINDOWS]
        if unknown:
            print(f"未知窗口: {unknown}; 可选: {sorted(DROGUE_WINDOWS)}")
            return 2
        windows = [DROGUE_WINDOWS[k] for k in keys]
    else:
        windows = list(DROGUE_WINDOWS.values())
    levels = tuple(float(x) for x in args.levels.split(","))

    campaign = run_drogue_campaign(
        windows=windows,
        windage_levels=levels,
        forecast_h=args.forecast_h,
        min_points=args.min_points,
    )
    report = render_drogue_campaign_report(campaign)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)
    cit = campaign["citability"]
    print(
        f"[meta] 可引用性: {cit['verdict']} "
        f"(在位 n={cit['n_drogued']}, 脱落 n={cit['n_undrogued']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
