"""
⑤ report — 后验分布场 → 区域污染分布场报告 (markdown + NetCDF)
==============================================================

生成人类可读的汇报文档 + 机器可读的 CF-约定 NetCDF +
运行清单 run_manifest.json (web 任务控制台的数据契约).

设计参考: docs/agentic_pipeline_architecture.md §2.⑤
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .external_validation import SCORED_HORIZON_H
from .models import (
    DistributionField,
    MissionPlan,
    Observation,
    ReleaseSource,
    SurveyReport,
)


def fmt_opt(
    value,
    spec: str = ".2f",
    *,
    missing: str = "—",
    scale: float = 1.0,
    suffix: str = "",
) -> str:
    """可选数值 → 报告单元格文本: None / NaN / 非有限值一律渲染为 missing.

    报告里的"缺值"曾有三种写法 (—, nan, 空字符串), 取决于哪段代码先到;
    有的地方还会把 NaN 直接格式化出来 ("nan%" / "nan km"). 现在只有一种:
    缺值就是 —, 数值就是按 spec 格式化.

    Args:
        value: 数值 / None
        spec: Python format spec (".2f", "+.3f", "g", ...)
        missing: 缺值时返回的文本 (默认 "—")
        scale: 先乘的系数 (百分比报告传 100)
        suffix: 追加的单位 ("%"; 空串表示无)
    """
    if value is None:
        return missing
    try:
        v = float(value) * scale
    except (TypeError, ValueError):
        return missing
    if not math.isfinite(v):
        return missing
    return format(v, spec) + suffix


def generate_report(
    dist: DistributionField,
    plan: MissionPlan,
    observations: list[Observation],
    out_dir: str | Path,
    region_name: str = "目标海域",
    top_n_hotspots: int = 5,
    sources: list[ReleaseSource] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    region_key: str | None = None,
    loop_config: dict | None = None,
) -> SurveyReport:
    """生成区域污染分布场报告.

    Args:
        dist: 后验分布场
        plan: 任务计划 (用于执行摘要)
        observations: 观测列表
        out_dir: 输出目录
        region_name: 区域名称 (报告标题)
        top_n_hotspots: 热点数量
        sources: 释放源列表 (写入 run_manifest.json, 供控制台标注河口)
        bbox: 区域 bbox (lon_min, lon_max, lat_min, lat_max), 写入 manifest
        region_key: 区域注册键 (如 "yangtze"), 用于查文献塑料通量
            (river_flux.py) 写入 manifest 与报告的物理上下文; None = 不查
        loop_config: 闭环配置 (assimilator/targeter/sim_false_alarm 等),
            写入 manifest 供归档运行自证配置 (AX); None = 不记录
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 热点提取 ----
    hotspots = _extract_hotspots(dist, top_n_hotspots)

    # ---- 覆盖率: 高概率区被观测覆盖的比例 ----
    coverage = _coverage(dist, observations)

    # ---- 总量估计 (相对单位) ----
    total_detected = sum(o.count for o in observations)
    cell_area = _cell_area_km2(dist)
    # 用观测密度外推总量 (简化: 观测格平均密度 × 高概率区总面积)
    total_estimated = _estimate_total(dist, observations, cell_area)

    # ---- NetCDF 输出 ----
    nc_path = out_dir / "distribution_field.nc"
    _write_netcdf(dist, nc_path, region_name)

    # ---- 可视化地图 ----
    map_path = out_dir / "distribution_map.png"
    _render_map(dist, plan, observations, hotspots, map_path, region_name)

    # ---- Markdown 报告 ----
    md = _render_markdown(
        dist,
        plan,
        observations,
        hotspots,
        coverage,
        total_estimated,
        region_name,
        region_key=region_key,
    )
    md_path = out_dir / "pollution_report.md"
    md_path.write_text(md, encoding="utf-8")

    # ---- 运行清单 (web 任务控制台数据契约) ----
    manifest_path = out_dir / "run_manifest.json"
    _write_manifest(
        dist,
        plan,
        observations,
        hotspots,
        coverage,
        total_estimated,
        region_name,
        sources,
        bbox,
        manifest_path,
        region_key=region_key,
        loop_config=loop_config,
    )

    return SurveyReport(
        markdown=md,
        netcdf_path=str(nc_path),
        total_estimated=total_estimated,
        hotspots=hotspots,
        coverage_percent=coverage,
        meta={
            "report_path": str(md_path),
            "map_path": str(map_path),
            "manifest_path": str(manifest_path),
            "region": region_name,
        },
    )


def _cell_area_km2(dist: DistributionField) -> np.ndarray:
    dlon = np.abs(np.diff(dist.lon)).mean() if len(dist.lon) > 1 else 0.0
    dlat = np.abs(np.diff(dist.lat)).mean() if len(dist.lat) > 1 else 0.0
    lat_km = dlat * 111.32
    lon_km = dlon * 111.32 * np.cos(np.deg2rad(dist.lat))
    return np.outer(lon_km, lat_km)


def _extract_hotspots(dist: DistributionField, n: int) -> list[dict]:
    order = np.argsort(dist.density.ravel())[::-1]
    hotspots = []
    for rank, idx in enumerate(order[:n], start=1):
        yi, xi = divmod(int(idx), len(dist.lon))
        if dist.density[yi, xi] <= 0:
            break
        hotspots.append(
            {
                "rank": rank,
                "lon": float(dist.lon[xi]),
                "lat": float(dist.lat[yi]),
                "density": float(dist.density[yi, xi]),
                "confidence": float(dist.confidence[yi, xi]),
            }
        )
    return hotspots


def _coverage(dist: DistributionField, observations: list[Observation]) -> float:
    """高概率格中被观测覆盖的比例 (%)."""
    if dist.density.sum() <= 0:
        return 0.0
    thresh = np.percentile(dist.density[dist.density > 0], 75)
    high = dist.density >= thresh
    n_high = int(high.sum())
    if n_high == 0:
        return 0.0
    covered = 0
    for obs in observations:
        xi = int(np.clip(np.argmin(np.abs(dist.lon - obs.lon)), 0, len(dist.lon) - 1))
        yi = int(np.clip(np.argmin(np.abs(dist.lat - obs.lat)), 0, len(dist.lat) - 1))
        if high[yi, xi]:
            covered += 1
    return min(100.0, covered / n_high * 100.0)


def _estimate_total(
    dist: DistributionField, observations: list[Observation], cell_area: np.ndarray
) -> float:
    """总量估计 (相对单位): 观测密度外推到整个高概率区."""
    if not observations:
        return 0.0
    total_detected = sum(o.count for o in observations)
    # 观测覆盖的总面积 (幅宽 × 航程近似) — 这里用检测数 / 覆盖格面积做密度
    # 简化: 假设观测均匀代表了高概率区, 总量 = 检测数 / 覆盖率
    cov = _coverage(dist, observations) / 100.0
    if cov <= 0:
        return float(total_detected)
    return float(total_detected / max(cov, 0.05))


def _write_netcdf(dist: DistributionField, path: Path, region_name: str):
    import xarray as xr

    ds = xr.Dataset(
        {
            "plastic_density": (
                ["lat", "lon"],
                dist.density,
                {
                    "long_name": "Relative plastic debris surface density",
                    "units": "normalized (sum=1)",
                },
            ),
            "confidence": (
                ["lat", "lon"],
                dist.confidence,
                {"long_name": "Observation confidence", "units": "0-1"},
            ),
        },
        coords={"lon": dist.lon, "lat": dist.lat},
        attrs={
            "title": f"Flotsam plastic distribution field — {region_name}",
            "Conventions": "CF-1.6",
            "source": "Flotsam agentic pipeline (assimilated drone survey)",
            "n_observations": dist.meta.get("n_observations", 0),
        },
    )
    ds.to_netcdf(path)


def _write_manifest(
    dist: DistributionField,
    plan: MissionPlan,
    observations: list[Observation],
    hotspots: list[dict],
    coverage: float,
    total_estimated: float,
    region_name: str,
    sources: list[ReleaseSource] | None,
    bbox: tuple[float, float, float, float] | None,
    path: Path,
    region_key: str | None = None,
    loop_config: dict | None = None,
):
    """运行清单 run_manifest.json — web 任务控制台的数据契约.

    控制台 (web_console) 用这份清单渲染: 区域元信息、热点、架次摘要、
    观测统计、风窗口. 网格场本体走 /api/field (NetCDF → JSON).
    """
    from .river_flux import REFERENCES, get_flux

    from .entity_graph import observation_source

    meta = dist.meta or {}
    plan_meta = plan.meta or {}
    n_drones = len({s.drone_id for s in plan.sorties})
    # 溯源标注 (轮次/来源) 由写方给出 — 控制台不再按 drone_id 自行推算
    round_of_drone = {int(s.drone_id): s.round for s in plan.sorties}
    total_detected = sum(o.count for o in observations)

    # 文献塑料通量上下文 (W2): 区域级物理单位, 无数据时如实置 null
    flux = get_flux(region_key) if region_key else None
    flux_block = None
    if flux is not None:
        flux_block = {
            "river": flux.river,
            "lebreton_2017_t_yr": flux.lebreton_2017_t_yr,
            "lebreton_2017_rank": flux.lebreton_2017_rank,
            "meijer_2021_t_yr": flux.meijer_2021_t_yr,
            "meijer_2021_rank": flux.meijer_2021_rank,
            "note": flux.note,
            "references": REFERENCES,
        }

    manifest = {
        "schema": "flotsam.run-manifest/v1",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "region": {
            "key": plan_meta.get("region", meta.get("region", "")),
            "name": region_name,
            "bbox": list(bbox) if bbox is not None else None,
            "flux": flux_block,
        },
        "forcing": {
            "current_source": meta.get(
                "current_source", plan_meta.get("current_source", "")
            ),
            "wind_source": meta.get("wind_source", plan_meta.get("wind_source", "")),
            "stokes_source": meta.get(
                "stokes_source", plan_meta.get("stokes_source", "")
            ),
            "river_source": meta.get("river_source", plan_meta.get("river_source", "")),
        },
        "sources": [
            {
                "label": s.label,
                "lon": float(s.lon),
                "lat": float(s.lat),
                "strength": float(s.strength),
                "n_particles": int(s.n_particles),
            }
            for s in (sources or [])
        ],
        "summary": {
            "total_estimated": float(total_estimated),
            "total_detected": int(total_detected),
            "n_observations": len(observations),
            "n_sorties": plan.n_sorties,
            "n_drones": n_drones,
            "total_distance_km": float(plan.total_distance_km),
            "coverage_percent": float(coverage),
            "n_rounds": plan_meta.get("n_rounds"),
            # 时长的权威在 external_validation.SCORED_HORIZON_H (控制台读它,
            # 不再自带一份 48 的硬编码)
            "scored_horizon_h": float(SCORED_HORIZON_H),
        },
        "hotspots": hotspots,
        "wind_windows": [
            {
                "t_start": w.t_start,
                "t_end": w.t_end,
                "start_iso": pd.Timestamp(w.t_start, unit="s").isoformat() + "Z",
                "end_iso": pd.Timestamp(w.t_end, unit="s").isoformat() + "Z",
                "max_wind_ms": float(w.max_wind_ms),
            }
            for w in plan.wind_windows
        ],
        "sorties": [
            {
                "drone_id": int(s.drone_id),
                "t_start": s.t_start,
                "t_end": s.t_end,
                "duration_h": float(s.duration_h),
                "distance_km": float(s.distance_km),
                "n_waypoints": len(s.waypoints),
                "n_observations": sum(
                    1 for o in observations if o.drone_id == s.drone_id
                ),
            }
            for s in plan.sorties
        ],
        "observations": [
            {
                "t": float(o.t),
                "lon": float(o.lon),
                "lat": float(o.lat),
                "count": int(o.count),
                "confidence": float(o.confidence),
                "drone_id": int(o.drone_id),
                # 溯源: 轮次取自该架次的 sortie.round (CA4), 来源类别取自
                # entity_graph.observation_source — 都是写方的事实, 不是读方的猜测
                "round": round_of_drone.get(int(o.drone_id)),
                "source": observation_source(int(o.drone_id)),
            }
            for o in observations
        ],
    }
    # 闭环配置 (AX): 同化器/目标选择器/仿真虚警率 — 归档运行必须能从
    # 产物自证"这次跑的是什么配置", 否则事后审计只能靠指纹重建
    if loop_config is not None:
        manifest["loop_config"] = loop_config
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _setup_cjk_font():
    """为 matplotlib 选中一个可用的中文字体, 避免中文渲染成方框.

    按优先级探测常见 CJK 字体 (macOS / Linux / Windows), 找到即用;
    全部缺失时退回默认字体 (中文显示为方框, 但不报错).
    """
    import matplotlib
    from matplotlib import font_manager

    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti TC",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


def _render_map(
    dist: DistributionField,
    plan: MissionPlan,
    observations: list[Observation],
    hotspots: list[dict],
    path: Path,
    region_name: str,
):
    """渲染分布场地图: 密度热力 + 置信度 + 航迹 + 观测点 + 热点标注."""
    import matplotlib

    matplotlib.use("Agg")
    _setup_cjk_font()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#8b949e", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.set_xlabel("Longitude (°E)", color="#8b949e", fontsize=9)
        ax.set_ylabel("Latitude (°N)", color="#8b949e", fontsize=9)

    lon_mesh, lat_mesh = np.meshgrid(dist.lon, dist.lat)

    # ---- 左图: 密度场 + 航迹 + 观测 ----
    ax = axes[0]
    dens = np.ma.masked_where(dist.density <= 0, dist.density)
    im = ax.pcolormesh(
        lon_mesh,
        lat_mesh,
        dens,
        norm=LogNorm(vmin=max(dens.min(), 1e-4), vmax=dens.max()),
        cmap="inferno",
        shading="auto",
    )
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("Relative density (log)", color="#8b949e", fontsize=8)
    cb.ax.yaxis.set_tick_params(color="#8b949e", labelcolor="#8b949e")
    # 纯文本对数刻度 (1e-4 而非 mathtext 10^-4), 避免 CJK 字体缺 U+2212 警告
    from matplotlib.ticker import FuncFormatter

    cb.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, p: f"{v:.0e}" if v > 0 else "")
    )

    # 航迹 (每架次一条线)
    for s in plan.sorties:
        xs = [w.lon for w in s.waypoints]
        ys = [w.lat for w in s.waypoints]
        ax.plot(xs, ys, "-", color="#58a6ff", lw=1.2, alpha=0.85)
        ax.plot(xs[0], ys[0], "^", color="#58a6ff", ms=7)  # 基地出发

    # 观测点
    if observations:
        ax.scatter(
            [o.lon for o in observations],
            [o.lat for o in observations],
            s=[8 + 4 * min(o.count, 8) for o in observations],
            c="#00e5a8",
            alpha=0.75,
            edgecolors="none",
            label=f"观测 ({len(observations)})",
        )

    # 热点标注
    for h in hotspots[:3]:
        ax.annotate(
            f"#{h['rank']}",
            (h["lon"], h["lat"]),
            color="white",
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="bottom",
            xytext=(0, 6),
            textcoords="offset points",
        )

    ax.set_title(f"塑料分布场（后验）— {region_name}", color="#e6edf3", fontsize=11)

    # ---- 右图: 置信度 ----
    ax = axes[1]
    im2 = ax.pcolormesh(
        lon_mesh,
        lat_mesh,
        dist.confidence,
        cmap="viridis",
        vmin=0,
        vmax=1,
        shading="auto",
    )
    cb2 = fig.colorbar(im2, ax=ax, shrink=0.75, pad=0.02)
    cb2.set_label("Confidence", color="#8b949e", fontsize=8)
    cb2.ax.yaxis.set_tick_params(color="#8b949e", labelcolor="#8b949e")
    ax.set_title("观测置信度（低置信区 = 下一轮目标）", color="#e6edf3", fontsize=11)

    fig.suptitle(
        "Flotsam Agentic Pipeline — 区域污染分布场",
        color="#e6edf3",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def manifest_from_plan(plan, region_name: str = "目标海域") -> dict:
    """仅由任务计划推出的运行清单 (旧归档兜底, 单一契约所有者在 Python 侧).

    背景: 早期归档没有 run_manifest.json. 控制台曾经自带一份 JS 版清单形状
    (synthesizeManifest) 去补, 等于把契约维护在两种语言里. 现在由本模块
    (run-manifest 契约的所有者) 按同一字段名产出, 读方只消费 JSON.

    Args:
        plan: MissionPlan (含 sorties / wind_windows / meta)
        region_name: 展示用区域名 (计划里没有时用默认)

    Returns:
        run-manifest 形状的 dict, 带 "synthesized": True 标记 (诚实边界:
        本清单没有观测/热点/覆盖率, 这些字段为 None 而非 0, 读方不得当真).
    """
    plan_meta = plan.meta or {}
    sorties = list(plan.sorties)
    return {
        "schema": "flotsam.run-manifest/v1",
        "synthesized": True,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "region": {
            "key": plan_meta.get("region", ""),
            "name": region_name,
            "bbox": None,
            "flux": None,
        },
        "forcing": {},
        "sources": [],
        "summary": {
            "total_estimated": None,
            "total_detected": None,
            "n_observations": None,
            "n_sorties": plan.n_sorties,
            "n_drones": len({s.drone_id for s in sorties}),
            "total_distance_km": float(plan.total_distance_km),
            "coverage_percent": None,
            "n_rounds": plan_meta.get("n_rounds"),
        },
        "hotspots": [],
        "wind_windows": [
            {
                "t_start": w.t_start,
                "t_end": w.t_end,
                "start_iso": pd.Timestamp(w.t_start, unit="s").isoformat() + "Z",
                "end_iso": pd.Timestamp(w.t_end, unit="s").isoformat() + "Z",
                "max_wind_ms": float(w.max_wind_ms),
            }
            for w in plan.wind_windows
        ],
        "sorties": [
            {
                "drone_id": int(s.drone_id),
                "t_start": s.t_start,
                "t_end": s.t_end,
                "duration_h": float(s.duration_h),
                "distance_km": float(s.distance_km),
                "n_waypoints": len(s.waypoints),
                "n_observations": None,
                "round": s.round,
            }
            for s in sorties
        ],
        "observations": [],
    }


def _render_markdown(
    dist,
    plan,
    observations,
    hotspots,
    coverage,
    total_estimated,
    region_name,
    region_key: str | None = None,
) -> str:
    from .river_flux import REFERENCES, get_flux, primary_flux_t_yr

    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    n_obs = len(observations)
    total_detected = sum(o.count for o in observations)
    n_drones = len({s.drone_id for s in plan.sorties})
    total_dist = plan.total_distance_km

    lines = [
        f"# 区域塑料污染分布场报告 — {region_name}",
        "",
        f"> 生成时间：{now} ｜ 生成工具：Flotsam Agentic Pipeline v0.2",
        "",
        "![分布场地图](distribution_map.png)",
        "",
        "## 执行摘要",
        "",
        f"- **估计塑料聚集总量**：{total_estimated:.0f}（相对单位）",
        f"- **无人机出动**：{n_drones} 架次，总航程 {total_dist:.1f} km",
        f"- **有效观测**：{n_obs} 次，累计检出 {total_detected} 处聚集",
        f"- **高概率区观测覆盖率**：{coverage:.1f}%",
        "",
    ]

    # ---- 河流塑料输入上下文 (W2, 文献可溯源) ----
    flux_t = primary_flux_t_yr(region_key) if region_key else None
    flux = get_flux(region_key) if region_key else None
    if flux is not None:
        lines += ["## 河流塑料输入上下文", ""]
        if flux_t is not None:
            lines.append(
                f"- **{flux.river}** 塑料入海通量文献估计：" f"**{flux_t:,.0f} 吨/年**"
            )
            if flux.lebreton_2017_t_yr is not None:
                lines.append(
                    f"  - Lebreton et al. 2017：{flux.lebreton_2017_t_yr:,.0f} 吨/年"
                    f"（全球第 {flux.lebreton_2017_rank} 位）"
                )
            if flux.meijer_2021_t_yr is not None:
                lines.append(
                    f"  - Meijer et al. 2021：{flux.meijer_2021_t_yr:,.0f} 吨/年"
                )
        else:
            lines.append(
                f"- **{flux.river}** 未进入 Lebreton 2017 / Meijer 2021 的全球"
                "通量 Top 榜，无可引用的文献数值（不编造）"
            )
        if flux.note:
            lines.append(f"- 口径说明：{flux.note}")
        lines += [
            "- 注：本报告的分布场为**相对概率**（归一化），文献通量仅作物理"
            "规模上下文；区域内子释放源的分配比例为工程假设",
            f"- 数据来源：{REFERENCES}",
            "",
        ]

    lines += [
        "## 热点区域（Top {}）".format(len(hotspots)),
        "",
        "| 排名 | 经度 | 纬度 | 相对密度 | 置信度 |",
        "|---|---|---|---|---|",
    ]
    for h in hotspots:
        lines.append(
            f"| {h['rank']} | {h['lon']:.3f}°E | {h['lat']:.3f}°N "
            f"| {h['density']:.4f} | {h['confidence']:.2f} |"
        )

    lines += [
        "",
        "## 任务执行明细",
        "",
        "| 无人机 | 航点数 | 航程 (km) | 时长 (h) | 观测数 |",
        "|---|---|---|---|---|",
    ]
    for s in plan.sorties:
        n_obs_s = sum(1 for o in observations if o.drone_id == s.drone_id)
        lines.append(
            f"| #{s.drone_id} | {len(s.waypoints)} | {s.distance_km:.1f} "
            f"| {s.duration_h:.2f} | {n_obs_s} |"
        )

    lines += [
        "",
        "## 风窗口",
        "",
    ]
    for w in plan.wind_windows:
        ws = pd.Timestamp(w.t_start, unit="s").strftime("%m-%d %H:%M")
        we = pd.Timestamp(w.t_end, unit="s").strftime("%m-%d %H:%M")
        lines.append(f"- {ws} → {we}（窗口内最大风速 {w.max_wind_ms:.1f} m/s）")

    lines += [
        "",
        "## 建议",
        "",
        f"- 高概率区仍有 {100 - coverage:.0f}% 未被观测覆盖，建议下一轮巡航优先瞄准低置信度高密度区",
        "- 热点区域建议安排拦截/清理资源",
        "- 本报告基于仿真观测；接入真实无人机后置信度将反映实际海况",
        "",
        "---",
        "*数据契约与管线设计见 `docs/agentic_pipeline_architecture.md`*",
    ]
    return "\n".join(lines)
