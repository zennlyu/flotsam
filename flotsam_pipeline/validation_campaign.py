"""
validation_campaign — 统计上站得住的漂移预测验证战役
=====================================================

把单点冒烟验证 (4 条浮标) 升级为**多区域 × 多时段 × 批量浮标**的系统验证,
并对比两种强迫配置的技巧差异:

    - currents-only  : 纯洋流 (windage=0)
    - currents+wind  : 洋流 + 2% 风漂 (ERA5 历史风)

回答两个核心问题:
    1. 预测技巧在不同海域/时段是否稳定 (泛化性)?
    2. 风漂强迫项到底是提升还是拖累技巧 (强迫项有效性)?

数据约束 (决定战役设计):
    - GDP 浮标数据集截止 2025-06; GLBy0.08 历史流场存档 2018-12 ~ 2024-09.
      故验证窗口必须落在两者交集内 (取 2024 年内).
    - 每个战役拉一个 2 周窗口的浮标 + 覆盖其起点的历史流场, 控制单次下载量.

用法:
    python -m flotsam_pipeline.validation_campaign            # 跑全部战役
    python -m flotsam_pipeline.validation_campaign --only gulf_stream
    python -m flotsam_pipeline.validation_campaign --no-wind  # 只跑纯洋流
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .external_validation import (
    ValidationResult,
    fetch_gdp_drifters,
    validate_against_drifters,
)
from .hycom_currents import fetch_hycom_historical
from .wind import get_wind_uv_fn

REPO_ROOT = Path(__file__).parent.parent
CACHE_DIR = REPO_ROOT / "simulation_output" / "hycom_cache"

# Wave AA: windage 敏感性扫描默认档位 (任务书规格 0/0.5%/1%/2%/3%/5%).
# 覆盖塑料风漂系数文献范围 (0.5%-5%) + 纯洋流锚点 (0).
DEFAULT_WINDAGES = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]


@dataclass
class Campaign:
    """一个验证战役: 区域 + 时间窗."""

    key: str
    name: str
    bbox: tuple[float, float, float, float]  # lon_min, lon_max, lat_min, lat_max
    start: str  # YYYY-MM-DD
    days: int = 14
    min_track_points: int = 10


# 全球主要强流区 — 都落在 GLBy0.08 存档窗口内, 且浮标覆盖好
CAMPAIGNS: dict[str, Campaign] = {
    "kuroshio": Campaign(
        key="kuroshio",
        name="黑潮延续体 (西北太平洋)",
        bbox=(128.0, 140.0, 28.0, 36.0),
        start="2024-06-01",
        days=14,
    ),
    "gulf_stream": Campaign(
        key="gulf_stream",
        name="湾流 (西北大西洋)",
        bbox=(-75.0, -55.0, 32.0, 42.0),
        start="2024-06-01",
        days=14,
    ),
    "north_atlantic": Campaign(
        key="north_atlantic",
        name="北大西洋漂流",
        bbox=(-40.0, -15.0, 45.0, 55.0),
        start="2024-07-01",
        days=14,
    ),
    "agulhas": Campaign(
        key="agulhas",
        name="阿古拉斯流 (西南印度洋)",
        bbox=(15.0, 35.0, -40.0, -28.0),
        start="2024-06-01",
        days=14,
    ),
    "california": Campaign(
        key="california",
        name="加利福尼亚流 (东北太平洋)",
        bbox=(-135.0, -118.0, 28.0, 42.0),
        start="2024-07-01",
        days=14,
    ),
    "us_east_shelf": Campaign(
        key="us_east_shelf",
        name="美国东岸陆架 (近岸)",
        bbox=(-76.0, -68.0, 35.0, 42.0),
        start="2024-05-01",
        days=30,
    ),
}


@dataclass
class CampaignResult:
    """单个战役的验证结果 (两种强迫配置)."""

    campaign: Campaign
    n_drifters: int
    currents_only: list[ValidationResult] = field(default_factory=list)
    with_wind: list[ValidationResult] = field(default_factory=list)
    error: str | None = None

    def _stats(self, results: list[ValidationResult]) -> tuple[float, float, float]:
        if not results:
            return float("nan"), float("nan"), float("nan")
        seps = np.array([r.separation_km for r in results])
        skills = np.array([r.skill for r in results])
        return float(seps.mean()), float(skills.mean()), float((skills > 0).mean())

    @property
    def co_stats(self):
        return self._stats(self.currents_only)

    @property
    def wind_stats(self):
        return self._stats(self.with_wind)

    @property
    def co_median_skill(self) -> float:
        """中位技巧 — 对'实际漂移极小'的浮标 (分母→0, skill→−∞) 稳健."""
        if not self.currents_only:
            return float("nan")
        return float(np.median([r.skill for r in self.currents_only]))

    @property
    def wind_median_skill(self) -> float:
        if not self.with_wind:
            return float("nan")
        return float(np.median([r.skill for r in self.with_wind]))


def run_campaign(
    campaign: Campaign,
    forecast_h: float = 24.0,
    with_wind: bool = True,
    windage: float = 0.02,
    verbose: bool = True,
) -> CampaignResult:
    """跑一个战役: 拉浮标 + 历史流场 (+历史风), 两种配置各验证一次."""
    lon_min, lon_max, lat_min, lat_max = campaign.bbox
    t_start = pd.Timestamp(campaign.start, tz="UTC").timestamp()
    t_end = t_start + campaign.days * 86400

    result = CampaignResult(campaign=campaign, n_drifters=0)

    # ---- 1. 浮标 ----
    try:
        tracks = fetch_gdp_drifters(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            t_start,
            t_end,
            min_track_points=campaign.min_track_points,
        )
    except RuntimeError as e:
        result.error = f"浮标拉取失败: {e}"
        return result
    if not tracks:
        result.error = "该窗口/区域无浮标"
        return result
    result.n_drifters = len(tracks)
    if verbose:
        print(f"  [{campaign.key}] 浮标 {len(tracks)} 条")

    # ---- 2. 历史流场 (覆盖所有浮标起点 + forecast_h) ----
    all_lon = np.concatenate([t.lon for t in tracks])
    all_lat = np.concatenate([t.lat for t in tracks])
    margin = 1.5
    f_lon_min = float(all_lon.min()) - margin
    f_lon_max = float(all_lon.max()) + margin
    f_lat_min = float(all_lat.min()) - margin
    f_lat_max = float(all_lat.max()) + margin
    f_t0 = min(t.t_start for t in tracks)
    f_t1 = max(t.t_start for t in tracks) + (forecast_h + 6) * 3600
    try:
        ds = fetch_hycom_historical(
            f_lon_min,
            f_lon_max,
            f_lat_min,
            f_lat_max,
            f_t0,
            (f_t1 - f_t0) / 3600,
            cache_dir=CACHE_DIR,
            verbose=verbose,
        )
    except RuntimeError as e:
        result.error = f"历史流场拉取失败: {e}"
        return result

    from .numpy_advector import CurrentField2D  # noqa: E402

    field_obj = CurrentField2D(ds)

    # ---- 3. 纯洋流验证 ----
    result.currents_only = validate_against_drifters(
        field_obj, tracks, forecast_h=forecast_h, windage=0.0
    )

    # ---- 4. 洋流 + 风验证 ----
    if with_wind:
        wind_uv_fn = None
        try:
            from .wind import get_wind_uv_fn

            clon = (f_lon_min + f_lon_max) / 2
            clat = (f_lat_min + f_lat_max) / 2
            # 历史风: ERA5 Archive (窗口远早于 5 天延迟, 走 Archive API)
            wind_uv_fn, wsrc = get_wind_uv_fn(
                clat, clon, f_t0, f_t1, source="era5", verbose=False
            )
            if wsrc != "era5":
                wind_uv_fn = None  # 降级到气候态就不做"加风"对比 (非真实风)
        except Exception:  # noqa: BLE001
            wind_uv_fn = None
        if wind_uv_fn is not None:
            result.with_wind = validate_against_drifters(
                field_obj,
                tracks,
                forecast_h=forecast_h,
                windage=windage,
                wind_uv_fn=wind_uv_fn,
            )

    return result


def run_leadtime_study(
    campaign: Campaign,
    lead_times_h: list[float] | None = None,
    verbose: bool = True,
) -> dict[float, list[ValidationResult]]:
    """预报时长 (lead time) 敏感性研究: 同一批浮标在多个预报时长上的技巧.

    回答运营关键问题: 技巧随预报时长如何衰减 → 能提前多久可靠地规划巡航.
    产品 demo 默认预报 48h (72h 技巧实测衰减到接近零), 但默认战役只验证 24h;
    本研究补齐 24/48/72h.

    实现: 拉一次覆盖最长 lead time 的历史流场, 对每个 lead time 分别跑
    validate_against_drifters (纯洋流). 短于某 lead time 的浮标轨迹会被
    validate 自动跳过, 故各 lead time 的样本数可能不同.

    Args:
        campaign: 验证战役 (区域 + 时间窗)
        lead_times_h: 预报时长列表 (默认 [24, 48, 72])

    Returns:
        {lead_h: [ValidationResult]}
    """
    if lead_times_h is None:
        lead_times_h = [24.0, 48.0, 72.0]
    max_lead = max(lead_times_h)

    lon_min, lon_max, lat_min, lat_max = campaign.bbox
    t_start = pd.Timestamp(campaign.start, tz="UTC").timestamp()
    t_end = t_start + campaign.days * 86400

    try:
        tracks = fetch_gdp_drifters(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            t_start,
            t_end,
            min_track_points=campaign.min_track_points,
        )
    except RuntimeError:
        return {}
    if not tracks:
        return {}
    if verbose:
        print(f"  [{campaign.key}] 浮标 {len(tracks)} 条")

    # 流场覆盖最长 lead time
    all_lon = np.concatenate([t.lon for t in tracks])
    all_lat = np.concatenate([t.lat for t in tracks])
    margin = 1.5
    f_lon_min = float(all_lon.min()) - margin
    f_lon_max = float(all_lon.max()) + margin
    f_lat_min = float(all_lat.min()) - margin
    f_lat_max = float(all_lat.max()) + margin
    f_t0 = min(t.t_start for t in tracks)
    f_t1 = max(t.t_start for t in tracks) + (max_lead + 6) * 3600
    try:
        ds = fetch_hycom_historical(
            f_lon_min,
            f_lon_max,
            f_lat_min,
            f_lat_max,
            f_t0,
            (f_t1 - f_t0) / 3600,
            cache_dir=CACHE_DIR,
            verbose=verbose,
        )
    except RuntimeError:
        return {}

    from .numpy_advector import CurrentField2D  # noqa: E402

    field_obj = CurrentField2D(ds)

    out: dict[float, list[ValidationResult]] = {}
    for lead in lead_times_h:
        results = validate_against_drifters(
            field_obj, tracks, forecast_h=lead, windage=0.0
        )
        out[lead] = results
        if verbose and results:
            seps = np.array([r.separation_km for r in results])
            skills = np.array([r.skill for r in results])
            print(
                f"  lead {lead:.0f}h: n={len(results)} 分离中位 {np.median(seps):.1f}km "
                f"技巧中位 {np.median(skills):.3f} (>0 {(skills > 0).mean() * 100:.0f}%)"
            )
    return out


# ============================================================
# Wave AA — windage 敏感性扫描
# ============================================================
def sweep_windage(
    field,
    tracks,
    windages: list[float] | None = None,
    forecast_h: float = 24.0,
    wind_uv_fn=None,
) -> dict[float, list[ValidationResult]]:
    """同一批浮标在多个 windage 档位上的验证扫描.

    每档独立跑 validate_against_drifters (确定性平流, 无扩散). windage=0
    档即纯洋流 (wind_uv_fn 不参与), 与现有 currents_only 语义一致.

    诚实边界: 扫描找的是"对给定浮标轨迹的技巧最优 windage". GDP 浮标带
    15m 拖伞, 有效 windage 远低于表层塑料 — 该最优值是浮标拟合值, 不是
    塑料的真实风漂系数 (浮标→塑料系统偏差需另行物理论证).

    Args:
        field: 历史流场 (CurrentField2D)
        tracks: 浮标轨迹列表
        windages: 扫描档位 (默认 DEFAULT_WINDAGES)
        forecast_h: 预报时长
        wind_uv_fn: 风函数 fn(lat, lon, t) -> (u, v); None 时风漂项未激活,
            各档结果退化为纯洋流

    Returns:
        {windage: [ValidationResult]}
    """
    if windages is None:
        windages = DEFAULT_WINDAGES
    out: dict[float, list[ValidationResult]] = {}
    for w in windages:
        out[w] = validate_against_drifters(
            field,
            tracks,
            forecast_h=forecast_h,
            windage=w,
            wind_uv_fn=wind_uv_fn,
        )
    return out


@dataclass
class WindageSweepResult:
    """单个战役的 windage 扫描结果."""

    campaign: Campaign
    n_drifters: int
    results: dict[float, list[ValidationResult]] = field(default_factory=dict)
    best_windage: float | None = None  # 中位技巧最大的档位
    wind_source: str | None = None  # "era5" | None (风不可用/降级)
    error: str | None = None

    @property
    def median_skills(self) -> dict[float, float]:
        """逐档中位技巧 (对近静止浮标 skill→−∞ 稳健)."""
        return {
            w: float(np.median([r.skill for r in rs])) if rs else float("nan")
            for w, rs in self.results.items()
        }


def run_windage_sweep(
    campaign: Campaign,
    windages: list[float] | None = None,
    forecast_h: float = 24.0,
    verbose: bool = True,
) -> WindageSweepResult:
    """跑一个战役的 windage 扫描: 拉一次浮标 + 历史流场 + ERA5 风, 逐档验证.

    风获取失败 (网络不可用) 时降级: wind_source=None, 扫描仍完成 — 各档
    退化为纯洋流 (如实记录, 不虚构加风结果).

    Args:
        campaign: 验证战役 (区域 + 时间窗)
        windages: 扫描档位 (默认 DEFAULT_WINDAGES)
        forecast_h: 预报时长

    Returns:
        WindageSweepResult (含逐档结果 + best_windage + wind_source)
    """
    if windages is None:
        windages = DEFAULT_WINDAGES
    lon_min, lon_max, lat_min, lat_max = campaign.bbox
    t_start = pd.Timestamp(campaign.start, tz="UTC").timestamp()
    t_end = t_start + campaign.days * 86400

    result = WindageSweepResult(campaign=campaign, n_drifters=0)

    # ---- 1. 浮标 ----
    try:
        tracks = fetch_gdp_drifters(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            t_start,
            t_end,
            min_track_points=campaign.min_track_points,
        )
    except RuntimeError as e:
        result.error = f"浮标拉取失败: {e}"
        return result
    if not tracks:
        result.error = "该窗口/区域无浮标"
        return result
    result.n_drifters = len(tracks)
    if verbose:
        print(f"  [{campaign.key}] 浮标 {len(tracks)} 条")

    # ---- 2. 历史流场 (覆盖所有浮标起点 + forecast_h) ----
    all_lon = np.concatenate([t.lon for t in tracks])
    all_lat = np.concatenate([t.lat for t in tracks])
    margin = 1.5
    f_lon_min = float(all_lon.min()) - margin
    f_lon_max = float(all_lon.max()) + margin
    f_lat_min = float(all_lat.min()) - margin
    f_lat_max = float(all_lat.max()) + margin
    f_t0 = min(t.t_start for t in tracks)
    f_t1 = max(t.t_start for t in tracks) + (forecast_h + 6) * 3600
    try:
        ds = fetch_hycom_historical(
            f_lon_min,
            f_lon_max,
            f_lat_min,
            f_lat_max,
            f_t0,
            (f_t1 - f_t0) / 3600,
            cache_dir=CACHE_DIR,
            verbose=verbose,
        )
    except RuntimeError as e:
        result.error = f"历史流场拉取失败: {e}"
        return result

    from .numpy_advector import CurrentField2D  # noqa: E402

    field_obj = CurrentField2D(ds)

    # ---- 3. ERA5 历史风 (失败降级: 各档退化为纯洋流) ----
    wind_uv_fn = None
    try:
        clon = (f_lon_min + f_lon_max) / 2
        clat = (f_lat_min + f_lat_max) / 2
        wind_uv_fn, wsrc = get_wind_uv_fn(
            clat, clon, f_t0, f_t1, source="era5", verbose=False
        )
        if wsrc == "era5":
            result.wind_source = "era5"
        else:
            wind_uv_fn = None  # 降级到气候态就不做"加风"扫描 (非真实风)
    except Exception:  # noqa: BLE001
        wind_uv_fn = None
    if result.wind_source is None and verbose:
        print(f"  [{campaign.key}] ERA5 风不可用, 各档退化为纯洋流")

    # ---- 4. 逐档扫描 ----
    result.results = sweep_windage(
        field_obj,
        tracks,
        windages,
        forecast_h=forecast_h,
        wind_uv_fn=wind_uv_fn,
    )
    med = result.median_skills
    valid = {w: s for w, s in med.items() if np.isfinite(s)}
    if valid:
        result.best_windage = max(valid, key=valid.get)
    if verbose and result.best_windage is not None:
        print(
            f"  [{campaign.key}] 最优 windage {result.best_windage * 100:.1f}% "
            f"(中位技巧 {med[result.best_windage]:.3f})"
        )
    return result


def render_windage_report(
    sweeps: list[WindageSweepResult], forecast_h: float = 24.0
) -> str:
    """windage 扫描汇总 → markdown 报告 (逐海域矩阵 + 最优 windage)."""
    lines = [
        "# Windage 敏感性验证战役报告",
        "",
        f"> 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        f" ｜ 预报时长：{forecast_h:.0f} h ｜ 流场：HYCOM GLBy0.08 1/12° 历史分析",
        "",
        "同一批 GDP 浮标在多个 windage 档位上的技巧扫描, 找逐海域"
        "**技巧最优 windage**, 量化浮标轨迹对风漂强迫的敏感性.",
        "",
        "## 逐海域 × windage 中位技巧矩阵",
        "",
    ]
    # 收集所有出现过的档位 (并集, 升序)
    all_w = sorted({w for s in sweeps for w in s.results})
    header = (
        "| 战役 | 浮标数 | 风源 | "
        + " | ".join(f"{w * 100:g}%" for w in all_w)
        + " | 最优 windage |"
    )
    sep = "|---" * (len(all_w) + 4) + "|"
    lines += [header, sep]
    for s in sweeps:
        if s.error:
            lines.append(
                f"| {s.campaign.name} | {s.n_drifters or '—'} | — | "
                + " | ".join("—" for _ in all_w)
                + f" | {s.error} |"
            )
            continue
        med = s.median_skills
        cells = []
        for w in all_w:
            if w in med and np.isfinite(med[w]):
                mark = " **" if w == s.best_windage else ""
                cells.append(f"{med[w]:.3f}{mark}")
            else:
                cells.append("—")
        best = f"{s.best_windage * 100:g}%" if s.best_windage is not None else "—"
        lines.append(
            f"| {s.campaign.name} | {s.n_drifters} | {s.wind_source or '—'} | "
            + " | ".join(cells)
            + f" | {best} |"
        )

    # 全局汇总: 逐档合并所有海域浮标
    lines += ["", "## 全局汇总 (逐档合并所有海域)", ""]
    pooled: dict[float, list[float]] = {}
    for s in sweeps:
        for w, rs in s.results.items():
            pooled.setdefault(w, []).extend(r.skill for r in rs)
    if pooled:
        lines += [
            "| windage | 浮标数 | 中位技巧 | 技巧>0 |",
            "|---|---|---|---|",
        ]
        for w in sorted(pooled):
            skills = np.array(pooled[w])
            lines.append(
                f"| {w * 100:g}% | {len(skills)} | {np.median(skills):.3f} "
                f"| {(skills > 0).mean() * 100:.0f}% |"
            )
        global_best = max(pooled, key=lambda w: float(np.median(pooled[w])))
        lines += [
            "",
            f"**全局技巧最优 windage**: {global_best * 100:g}% "
            f"(合并中位技巧 {np.median(pooled[global_best]):.3f}).",
        ]

    lines += [
        "",
        "---",
        "*技巧评分 = 1 − 分离距离/实际漂移距离; 0 = 与'预测原地不动'相当, "
        "1 = 完美. 中位技巧对近静止浮标 (分母→0, skill→−∞) 稳健.*",
        "",
        "**诚实边界**: ① GDP 浮标带 15m 拖伞, 有效 windage 远低于表层塑料 — "
        "上表'最优 windage'是**对浮标轨迹的最优拟合值**, 不是塑料的真实"
        "风漂系数; 浮标→塑料系统偏差需结合拖伞深度/塑料表层特性另行"
        "物理论证. ② ERA5 为 10m 风, 风漂项不含 Stokes 漂移. "
        "③ 24h 开阔洋面技巧, 不含搁浅/近岸过程.",
    ]
    return "\n".join(lines)


def render_windage_figure(
    sweeps: list[WindageSweepResult], path: Path, forecast_h: float = 24.0
) -> Path:
    """windage 扫描 → 验证案例图 (逐海域中位技巧 vs windage 曲线).

    沿用 report.py 暗色主题 (#0d1117 底 + CJK 字体). 每条曲线一个海域,
    横轴 windage (%), 纵轴中位技巧; 技巧=0 参考线 = "预测原地不动"基线.
    图的核心信息: 曲线普遍随 windage 单调下降 → GDP 浮标 (带 15m 拖伞)
    行为接近纯洋流, 加风漂反而拖累技巧.

    Args:
        sweeps: run_windage_sweep 结果列表
        path: 输出 PNG 路径
        forecast_h: 预报时长 (仅用于标题)

    Returns:
        写入的 PNG 路径
    """
    import matplotlib

    matplotlib.use("Agg")
    from .report import _setup_cjk_font

    _setup_cjk_font()
    import matplotlib.pyplot as plt

    ok = [s for s in sweeps if not s.error and s.results]
    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.tick_params(colors="#8b949e", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(ok):
        ws = sorted(s.results.keys())
        med = s.median_skills
        xs = [w * 100 for w in ws]
        ys = [med[w] for w in ws]
        color = cmap(i / max(len(ok) - 1, 1))
        best = s.best_windage
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=color,
            label=s.campaign.name,
        )
        if best is not None and best in med:
            ax.scatter(
                [best * 100],
                [med[best]],
                s=70,
                color=color,
                edgecolors="#e6edf3",
                linewidths=1.2,
                zorder=5,
            )

    ax.axhline(0.0, color="#8b949e", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Windage (%)", color="#8b949e", fontsize=10)
    ax.set_ylabel("中位技巧评分", color="#8b949e", fontsize=10)
    ax.set_title(
        f"Windage 敏感性验证 — {len(ok)} 海域 × GDP 浮标 "
        f"({forecast_h:.0f}h, HYCOM 1/12° + ERA5 风)",
        color="#e6edf3",
        fontsize=11,
    )
    ax.legend(
        loc="best",
        fontsize=8,
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
    )
    ax.grid(True, color="#21262d", linewidth=0.5, alpha=0.5)
    fig.text(
        0.99,
        0.01,
        "技巧=0 为'预测原地不动'基线; 圆环=逐海域最优 windage",
        ha="right",
        color="#8b949e",
        fontsize=7,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def render_campaign_report(
    results: list[CampaignResult], forecast_h: float = 24.0
) -> str:
    """战役汇总 → markdown 报告."""
    lines = [
        "# 漂移预测验证战役报告",
        "",
        f"> 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        f" ｜ 预报时长：{forecast_h:.0f} h ｜ 流场：HYCOM GLBy0.08 1/12° 历史分析",
        "",
        "对比 **纯洋流** vs **洋流+2%风漂** 两种配置, 验证预测技巧的区域/时段稳定性.",
        "",
        "## 逐战役汇总",
        "",
        "| 战役 | 浮标数 | 纯洋流 分离(km) | 纯洋流 技巧(均值) | 纯洋流 技巧(中位) | 加风 技巧(均值) | 加风 技巧(中位) | 技巧>0 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    all_co, all_wind = [], []
    for r in results:
        if r.error:
            lines.append(
                f"| {r.campaign.name} | {r.n_drifters or '—'} | — | — | — | — | — | {r.error} |"
            )
            continue
        co_sep, co_skill, co_pos = r.co_stats
        w_sep, w_skill, w_pos = r.wind_stats
        all_co.extend(r.currents_only)
        all_wind.extend(r.with_wind)
        wind_mean = f"{w_skill:.3f}" if r.with_wind else "—"
        wind_med = f"{r.wind_median_skill:.3f}" if r.with_wind else "—"
        lines.append(
            f"| {r.campaign.name} | {r.n_drifters} | {co_sep:.1f} | {co_skill:.3f} "
            f"| {r.co_median_skill:.3f} | {wind_mean} | {wind_med} | {co_pos * 100:.0f}% |"
        )

    # 全局汇总
    lines += ["", "## 全局汇总", ""]
    if all_co:
        seps = np.array([x.separation_km for x in all_co])
        skills = np.array([x.skill for x in all_co])
        lines += [
            f"- **纯洋流** (n={len(all_co)}): 平均分离 {seps.mean():.1f} km "
            f"(中位 {np.median(seps):.1f}), 平均技巧 {skills.mean():.3f}, "
            f"**中位技巧 {np.median(skills):.3f}**, "
            f"技巧>0 比例 {(skills > 0).mean() * 100:.0f}%",
        ]
    if all_wind:
        seps = np.array([x.separation_km for x in all_wind])
        skills = np.array([x.skill for x in all_wind])
        lines += [
            f"- **洋流+风** (n={len(all_wind)}): 平均分离 {seps.mean():.1f} km "
            f"(中位 {np.median(seps):.1f}), 平均技巧 {skills.mean():.3f}, "
            f"**中位技巧 {np.median(skills):.3f}**, "
            f"技巧>0 比例 {(skills > 0).mean() * 100:.0f}%",
        ]
    if all_co and all_wind:
        co_mean = np.mean([x.skill for x in all_co])
        w_mean = np.mean([x.skill for x in all_wind])
        delta = w_mean - co_mean
        verdict = (
            "提升" if delta > 0.01 else ("拖累" if delta < -0.01 else "基本无影响")
        )
        lines += [
            "",
            f"**风漂强迫项结论**: 加风后平均技巧 {co_mean:.3f} → {w_mean:.3f} "
            f"(Δ={delta:+.3f}), 判定为 **{verdict}**.",
        ]

    # 逐浮标明细 (纯洋流)
    lines += [
        "",
        "## 逐浮标明细 (纯洋流)",
        "",
        "| 战役 | 浮标 | 实际漂移(km) | 分离(km) | 技巧 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        if r.error:
            continue
        for x in sorted(r.currents_only, key=lambda v: -v.skill):
            lines.append(
                f"| {r.campaign.key} | {x.drifter_id} | {x.baseline_km:.1f} "
                f"| {x.separation_km:.1f} | {x.skill:.3f} |"
            )

    lines += [
        "",
        "---",
        "*技巧评分 = 1 − 分离距离/实际漂移距离; 0 = 与'预测原地不动'相当, 1 = 完美.*",
        "*注意: 实际漂移极小的浮标 (分母→0) 会把技巧拉到极负, 均值技巧对此敏感; "
        "中位技巧更稳健.*",
    ]
    return "\n".join(lines)


def run_estuary_selfcheck(
    region_keys: list[str] | None = None,
    forecast_h: float = 24.0,
    n_drifters: int = 15,
    verbose: bool = True,
) -> dict[str, list[ValidationResult]]:
    """目标河口合成孪生**自洽性检查** (非真实世界验证).

    重要定位: 本检查用合成孪生 — "真值"由同一平流内核以独立种子 + 扩散
    生成 — 验证的是**管线在目标几何下自洽运行** (平流/落格/评分链路无
    bug), 而**不是**对真实塑料的预测技巧. 分离距离的下界即扩散散布, 故
    数值偏小, 不可与真实浮标技巧直接比较.

    珠江口注册框的真实 GDP 技巧分不在这里, 见
    pipeline_output/pearl_gdp_skill_2026-10-20.md. 长江口那 1 条浮标的
    个例见 pipeline_output/yangtze_gdp_skill_2026-10-20.md.

    Args:
        region_keys: 要检查的区域键名 (None = yangtze + pearl)
        forecast_h: 预报时长
        n_drifters: 每区域合成浮标数

    Returns:
        {region_key: [ValidationResult]}
    """
    from .external_validation import make_synthetic_drifters
    from .hycom_currents import load_current_field
    from .regions import get_region

    keys = region_keys or ["yangtze", "pearl"]
    out: dict[str, list[ValidationResult]] = {}
    for key in keys:
        region = get_region(key)
        try:
            field, _ = load_current_field(
                source="hycom",
                bbox=region.bbox,
                duration_h=96.0,
                cache_dir=CACHE_DIR,
                verbose=False,
            )
        except RuntimeError:
            field, _ = load_current_field(source="ecco", bbox=region.bbox)
        lon_min, lon_max, lat_min, lat_max = region.bbox
        tracks = make_synthetic_drifters(
            field,
            n_drifters=n_drifters,
            duration_h=forecast_h * 2,
            lon_range=(lon_min + 0.5, lon_max - 0.5),
            lat_range=(lat_min + 0.5, lat_max - 0.5),
            seed=42,
        )
        results = validate_against_drifters(
            field, tracks, forecast_h=forecast_h, windage=0.0
        )
        out[key] = results
        if verbose and results:
            seps = np.array([r.separation_km for r in results])
            skills = np.array([r.skill for r in results])
            print(
                f"  [{key}] 自洽性: n={len(results)} 分离中位 {np.median(seps):.1f}km "
                f"技巧中位 {np.median(skills):.3f} (>0 {(skills > 0).mean() * 100:.0f}%)"
            )
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(description="漂移预测验证战役")
    parser.add_argument(
        "--only",
        default=None,
        help=f"只跑指定战役 (可选: {', '.join(CAMPAIGNS)})",
    )
    parser.add_argument(
        "--no-wind", action="store_true", help="跳过洋流+风对比 (只跑纯洋流)"
    )
    parser.add_argument("--forecast-h", type=float, default=24.0)
    parser.add_argument(
        "--estuary-selfcheck",
        action="store_true",
        help="额外跑目标河口合成孪生自洽性检查 (非真实世界验证)",
    )
    parser.add_argument(
        "--leadtime-study",
        action="store_true",
        help="额外跑预报时长敏感性研究 (24/48/72h 技巧衰减)",
    )
    parser.add_argument(
        "--windage-sweep",
        action="store_true",
        help="跑 Wave AA windage 敏感性扫描 (0/0.5/1/2/3/5% × 各海域), "
        "输出 windage_sweep_report.md",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Flotsam 漂移预测验证战役")
    print("=" * 60)

    # Wave AA: windage 敏感性扫描 (独立模式, 不重复跑默认战役循环)
    if args.windage_sweep:
        keys = [args.only] if args.only else list(CAMPAIGNS)
        sweeps = []
        for key in keys:
            if key not in CAMPAIGNS:
                print(f"[warn] 未知战役 {key!r}, 跳过")
                continue
            camp = CAMPAIGNS[key]
            print(f"\n▶ {camp.name} ({camp.start} +{camp.days}d)")
            t0 = time.time()
            res = run_windage_sweep(camp, forecast_h=args.forecast_h)
            if res.error:
                print(f"  [skip] {res.error}")
            else:
                print(f"  完成 ({time.time() - t0:.0f}s)")
            sweeps.append(res)
        out_dir = REPO_ROOT / "pipeline_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        md = render_windage_report(sweeps, forecast_h=args.forecast_h)
        (out_dir / "windage_sweep_report.md").write_text(md, encoding="utf-8")
        print(f"\n报告: {out_dir / 'windage_sweep_report.md'}")
        try:
            fig_path = render_windage_figure(
                sweeps,
                out_dir / "windage_sweep_figure.png",
                forecast_h=args.forecast_h,
            )
            print(f"案例图: {fig_path}")
        except Exception as e:  # noqa: BLE001 - 图失败不阻塞报告
            print(f"[warn] 案例图渲染失败: {e}")
        print("=" * 60)
        return

    keys = [args.only] if args.only else list(CAMPAIGNS)
    results = []
    for key in keys:
        if key not in CAMPAIGNS:
            print(f"[warn] 未知战役 {key!r}, 跳过")
            continue
        camp = CAMPAIGNS[key]
        print(f"\n▶ {camp.name} ({camp.start} +{camp.days}d)")
        t0 = time.time()
        res = run_campaign(camp, forecast_h=args.forecast_h, with_wind=not args.no_wind)
        if res.error:
            print(f"  [skip] {res.error}")
        else:
            co_sep, co_skill, _ = res.co_stats
            print(
                f"  纯洋流: n={len(res.currents_only)} 分离 {co_sep:.1f}km "
                f"技巧 {co_skill:.3f}  ({time.time() - t0:.0f}s)"
            )
            if res.with_wind:
                w_sep, w_skill, _ = res.wind_stats
                print(
                    f"  加风:   n={len(res.with_wind)} 分离 {w_sep:.1f}km 技巧 {w_skill:.3f}"
                )
        results.append(res)

    out_dir = REPO_ROOT / "pipeline_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_campaign_report(results, forecast_h=args.forecast_h)

    # 目标河口合成孪生自洽性检查 (可选; 非真实世界验证)
    if args.estuary_selfcheck:
        print("\n▶ 目标河口合成孪生自洽性检查 (非真实世界验证)")
        selfcheck = run_estuary_selfcheck(forecast_h=args.forecast_h)
        md += "\n\n## 目标河口合成孪生自洽性检查\n\n"
        md += (
            "> 以下为合成孪生结果 — 验证管线在目标几何下自洽运行, "
            "**不是**对真实塑料或真实浮标的预测技巧. "
            "珠江口注册框的真实浮标技巧分见 "
            "`pipeline_output/pearl_gdp_skill_2026-10-20.md`, "
            "长江口那 1 条见 "
            "`pipeline_output/yangtze_gdp_skill_2026-10-20.md`.\n\n"
        )
        md += "| 区域 | 浮标数 | 分离中位(km) | 技巧中位 | 技巧>0 |\n|---|---|---|---|---|\n"
        for key, res_list in selfcheck.items():
            if not res_list:
                md += f"| {key} | 0 | — | — | — |\n"
                continue
            seps = np.array([r.separation_km for r in res_list])
            skills = np.array([r.skill for r in res_list])
            md += (
                f"| {key} | {len(res_list)} | {np.median(seps):.1f} "
                f"| {np.median(skills):.3f} | {(skills > 0).mean() * 100:.0f}% |\n"
            )

    (out_dir / "validation_campaign_report.md").write_text(md, encoding="utf-8")
    print(f"\n报告: {out_dir / 'validation_campaign_report.md'}")

    # 预报时长敏感性研究 (可选)
    if args.leadtime_study:
        print("\n▶ 预报时长敏感性研究 (24/48/72h)")
        lt_lines = [
            "\n\n## 预报时长敏感性 (纯洋流)",
            "",
            "| 战役 | lead (h) | 浮标数 | 分离中位(km) | 技巧中位 | 技巧>0 |",
            "|---|---|---|---|---|---|",
        ]
        for key in keys:
            if key not in CAMPAIGNS:
                continue
            camp = CAMPAIGNS[key]
            study = run_leadtime_study(camp)
            for lead, res_list in study.items():
                if not res_list:
                    lt_lines.append(f"| {camp.name} | {lead:.0f} | 0 | — | — | — |")
                    continue
                seps = np.array([r.separation_km for r in res_list])
                skills = np.array([r.skill for r in res_list])
                lt_lines.append(
                    f"| {camp.name} | {lead:.0f} | {len(res_list)} "
                    f"| {np.median(seps):.1f} | {np.median(skills):.3f} "
                    f"| {(skills > 0).mean() * 100:.0f}% |"
                )
        with open(
            out_dir / "validation_campaign_report.md", "a", encoding="utf-8"
        ) as f:
            f.write("\n".join(lt_lines) + "\n")
        print(f"已追加到: {out_dir / 'validation_campaign_report.md'}")

    print("=" * 60)


if __name__ == "__main__":
    main()
