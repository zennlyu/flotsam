"""
⑤b report_pdf — 运行汇报 PDF (蓝图风格, 可离线分发)
====================================================

把一个归档运行目录 (run_manifest.json + distribution_field.nc +
recovery_plan.json + evolution.nc[可选]) 渲染成 SpaceX 科技蓝图风格的
PDF 汇报 — 北极星目标中"可参考、可汇报"的离线载体.

风格与 web_console 一致: 深海军蓝底 (#050a14)、细青等值线 (#53c8f0)、
等宽字体、无重阴影. 全部线图 (contour), 不画 raster 热力图.

依赖: 仅 matplotlib (PdfPages) + pypdf 仅用于测试断言页数.
中文渲染用系统 CJK 字体回退链 (Arial Unicode MS / Heiti TC).

诚实边界: 与 pollution_report.md 相同 — 观测为仿真, 精度继承预测子系统
(区域尺度 ~15-25km, 可靠窗口 24-48h).

设计参考: docs/agentic_pipeline_architecture.md §2.⑤
"""

from __future__ import annotations

import datetime as _dt
import json
import warnings
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

# ---- 蓝图调色板 (与 web_console/static/console.css 同源) ----
BG = "#050a14"
PANEL = "#0a1424"
CYAN = "#53c8f0"
CYAN_DIM = "#24405f"
AMBER = "#f0b429"
GREEN = "#3ddc97"
GRID = "#16283f"
INK = "#c8d6e5"
INK_DIM = "#7a8ca3"
LINE = "#16283f"

MONO = "DejaVu Sans Mono"
CJK_FALLBACK = ["Arial Unicode MS", "Heiti TC", "Songti SC", "DejaVu Sans"]

# 打包的 CJK 字体 (OFL Noto Sans SC 子集, 覆盖报告全部中文字汇,
# 见 flotsam_pipeline/fonts/OFL.txt) — 保证无系统中文字体的机器
# (如 Linux 服务器) 也能正确渲染中文.
BUNDLED_CJK_PATH = Path(__file__).parent / "fonts" / "NotoSansSC-Subset.otf"

_bundled_family: str | None = None


def _register_bundled_cjk() -> str | None:
    """注册打包字体并返回其家族名 (文件缺失/损坏时返回 None, 走系统回退)."""
    global _bundled_family
    if _bundled_family is not None:
        return _bundled_family or None
    try:
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(BUNDLED_CJK_PATH))
        from fontTools.ttLib import TTFont

        f = TTFont(BUNDLED_CJK_PATH)
        family = f["name"].getDebugName(1) or "Noto Sans SC"
        _bundled_family = family
        return family
    except Exception:
        _bundled_family = ""  # 标记已尝试, 不再重试
        return None


# A4 横向 (英寸)
PAGE_W, PAGE_H = 11.69, 8.27


def blueprint_rc(*, mono: bool = False, bundled_first: bool = True) -> dict:
    """Blueprint-style PDF rcParams: the single source for both report builders.

    NOTE: this file's CJK characters are what the bundled font subset is measured
    against (font_subset.collect_vocab scans it), so keep new prose here in ASCII.

    Args:
        mono: also give monospace a CJK fallback chain (watershed KPI labels).
        bundled_first: whether the bundled Noto subset is preferred. Both
            reports prefer it for cross-platform consistency; the bundled
            subset is rebuilt from the union of their vocabulary, so a machine
            without CJK system fonts still renders without missing glyphs.
    """
    sans = list(CJK_FALLBACK)
    bundled = _register_bundled_cjk()
    if bundled:
        if bundled_first:
            sans.insert(0, bundled)  # 打包字体优先 → 跨平台一致渲染
        else:
            sans.append(bundled)
    cfg = {
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": LINE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_DIM,
        "ytick.color": INK_DIM,
        "grid.color": GRID,
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "pdf.fonttype": 42,  # TrueType 嵌入, 便于后续编辑
    }
    if mono:
        cfg["font.monospace"] = [MONO, *sans]
    return cfg


def _rc() -> dict:
    """渲染期 rcParams (作用域内生效, 不污染全局)."""
    return blueprint_rc()


def _load_run_data(run_dir: Path) -> dict:
    """读取运行目录的全部汇报输入. 缺 manifest 则抛 FileNotFoundError."""
    manifest_p = run_dir / "run_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"{run_dir} 缺少 run_manifest.json")
    data: dict = {
        "manifest": json.loads(manifest_p.read_text("utf-8")),
        "recovery": None,
        "field": None,
        "evolution": None,
    }
    rec_p = run_dir / "recovery_plan.json"
    if rec_p.exists():
        data["recovery"] = json.loads(rec_p.read_text("utf-8"))

    field_p = run_dir / "distribution_field.nc"
    if field_p.exists():
        import xarray as xr

        ds = xr.open_dataset(field_p)
        data["field"] = {
            "lon": np.asarray(ds["lon"].values, dtype=np.float64),
            "lat": np.asarray(ds["lat"].values, dtype=np.float64),
            "density": np.asarray(ds["plastic_density"].values, dtype=np.float64),
            "confidence": np.asarray(ds["confidence"].values, dtype=np.float64),
        }
        ds.close()

    evo_p = run_dir / "evolution.nc"
    if evo_p.exists():
        import xarray as xr

        ds = xr.open_dataset(evo_p, decode_times=False)
        data["evolution"] = {
            "lon": np.asarray(ds["lon"].values, dtype=np.float64),
            "lat": np.asarray(ds["lat"].values, dtype=np.float64),
            "time_h": np.asarray(ds["time"].values, dtype=np.float64),
            "prob": np.asarray(ds["probability"].values, dtype=np.float64),
        }
        ds.close()

    # 投放实验回收记录 (Wave AF, 可选 — 仅真实投放实验回填后存在)
    rr_p = run_dir / "recovery_records.json"
    if rr_p.exists():
        try:
            data["recovery_records"] = json.loads(rr_p.read_text("utf-8"))
        except (json.JSONDecodeError, OSError):
            data["recovery_records"] = None  # 损坏文件跳过, 不阻塞报告
    else:
        data["recovery_records"] = None
    return data


def _fmt_lon(lon: float) -> str:
    return f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"


def _fmt_lat(lat: float) -> str:
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}"


def _density_levels(values: np.ndarray, n: int = 8) -> list[float]:
    """对数间隔等值层级 (与 web_console densityLevels 同规则)."""
    vmax = float(np.nanmax(values)) if values.size else 0.0
    if vmax <= 0:
        return []
    vmin = vmax * 1e-3
    return [vmin * (vmax / vmin) ** (i / (n - 1)) for i in range(n)]


def _blueprint_frame(ax, title: str, sub: str = ""):
    """图表面板: 细边框 + 左上角标题 (蓝图标注风格)."""
    for s in ax.spines.values():
        s.set_color(LINE)
        s.set_linewidth(0.8)
    ax.set_title(title, loc="left", color=CYAN, fontsize=9, family=MONO, pad=8)
    if sub:
        ax.text(
            1.0,
            1.02,
            sub,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=INK_DIM,
            fontsize=7,
            family=MONO,
        )


def _page_header(fig, region_name: str, run_key: str, page_label: str):
    """页眉: 项目名 + 区域 + 运行键 + 页标签."""
    fig.text(
        0.03,
        0.965,
        "FLOTSAM MISSION REPORT",
        color=CYAN,
        fontsize=11,
        family=MONO,
        weight="bold",
    )
    fig.text(
        0.03,
        0.935,
        f"{region_name}  ·  {run_key}",
        color=INK,
        fontsize=9,
        family=MONO,
    )
    fig.text(
        0.97,
        0.965,
        page_label,
        color=INK_DIM,
        fontsize=8,
        family=MONO,
        ha="right",
    )
    # 页眉分隔线
    fig.add_artist(
        Line2D(
            [0.03, 0.97],
            [0.925, 0.925],
            transform=fig.transFigure,
            color=LINE,
            linewidth=0.8,
        )
    )


def _page_footer(fig):
    """页脚: 诚实边界声明 (与 HANDOFF 口径一致)."""
    fig.text(
        0.03,
        0.02,
        "预测精度 ~15-25 km (区域尺度) · 可靠窗口 24-48h · 观测为仿真 "
        "(接入真实无人机后置信度反映实际海况) · 分布场为相对单位",
        color=INK_DIM,
        fontsize=6.5,
        family=MONO,
    )
    fig.text(
        0.97,
        0.02,
        "flotsam.run-manifest/v1",
        color=INK_DIM,
        fontsize=6.5,
        family=MONO,
        ha="right",
    )


def _text_table(
    ax, headers: list[str], rows: list[list[str]], aligns: list[str] | None = None
):
    """蓝图风格文本表格: 细横线分隔, 等宽字体."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(rows) + 1
    if n <= 1:
        ax.text(0, 0.5, "—", color=INK_DIM, fontsize=8, family=MONO)
        return
    row_h = 1.0 / n
    ncols = len(headers)
    aligns = aligns or ["l"] * ncols
    # 列 x 位置: 均分
    xs = [i / ncols for i in range(ncols)]

    def draw_row(cells, y, color, weight="normal"):
        for x, cell, al in zip(xs, cells, aligns):
            ax.text(
                x + 0.01,
                y,
                str(cell),
                color=color,
                fontsize=7.5,
                family=MONO,
                weight=weight,
                va="center",
                ha={"l": "left", "r": "right", "c": "center"}[al],
            )

    y = 1 - row_h / 2
    draw_row(headers, y, CYAN, weight="bold")
    ax.add_artist(
        Line2D(
            [0, 1],
            [1 - row_h, 1 - row_h],
            transform=ax.transAxes,
            color=LINE,
            linewidth=0.8,
        )
    )
    for i, row in enumerate(rows):
        y = 1 - row_h * (i + 1.5)
        draw_row(row, y, INK)


# ============================================================
# 页面渲染
# ============================================================
def _page_summary(fig, data: dict, run_key: str, page_label: str):
    m = data["manifest"]
    region = m.get("region") or {}
    _page_header(fig, region.get("name", "—"), run_key, page_label)

    # ---- 左: MISSION SUMMARY 统计块 ----
    ax = fig.add_axes([0.03, 0.30, 0.44, 0.58])
    ax.axis("off")
    _blueprint_frame(ax, "MISSION SUMMARY 任务摘要")
    s = m.get("summary") or {}
    stats = [
        (
            "ESTIMATED TOTAL 估计总量",
            (
                f"{s.get('total_estimated'):.0f}"
                if s.get("total_estimated") is not None
                else "—"
            ),
        ),
        ("OBSERVATIONS 观测", str(s.get("n_observations", "—"))),
        ("SORTIES 架次", str(s.get("n_sorties", "—"))),
        (
            "FLIGHT DIST 总航程",
            (
                f"{s.get('total_distance_km'):.0f} km"
                if s.get("total_distance_km") is not None
                else "—"
            ),
        ),
        (
            "COVERAGE 覆盖率",
            (
                f"{s.get('coverage_percent'):.1f}%"
                if s.get("coverage_percent") is not None
                else "—"
            ),
        ),
        ("ADAPTIVE ROUNDS 轮次", str(s.get("n_rounds", "—"))),
    ]
    for i, (label, val) in enumerate(stats):
        col, row = i % 2, i // 2
        x, y = 0.04 + col * 0.5, 0.86 - row * 0.30
        ax.text(x, y, val, color=CYAN, fontsize=17, family=MONO, weight="bold")
        ax.text(x, y - 0.10, label, color=INK_DIM, fontsize=7, family=MONO)

    # 强迫源 badges
    f = m.get("forcing") or {}
    badges = []
    if f.get("current_source"):
        badges.append(f"CURRENT:{f['current_source'].upper()}")
    if f.get("wind_source"):
        badges.append(f"WIND:{f['wind_source'].upper()}")
    if f.get("stokes_source") and f["stokes_source"] != "off":
        badges.append("STOKES")
    if f.get("river_source") and f["river_source"] != "static":
        badges.append("RIVER:DYN")
    if badges:
        ax.text(0.04, 0.02, " · ".join(badges), color=INK_DIM, fontsize=7, family=MONO)

    # ---- 右上: HOTSPOTS ----
    ax = fig.add_axes([0.52, 0.56, 0.45, 0.32])
    _blueprint_frame(ax, "HOTSPOTS 热点 Top5")
    rows = [
        [
            f"#{h.get('rank', i + 1)}",
            f"{_fmt_lon(h['lon'])} {_fmt_lat(h['lat'])}",
            f"{h.get('density', 0):.4f}",
            f"{h.get('confidence', 0):.2f}",
        ]
        for i, h in enumerate((m.get("hotspots") or [])[:5])
    ]
    _text_table(
        ax, ["#", "POSITION", "DENSITY", "CONF"], rows, aligns=["l", "l", "r", "r"]
    )

    # ---- 右中: SORTIES ----
    ax = fig.add_axes([0.52, 0.30, 0.45, 0.22])
    _blueprint_frame(ax, "SORTIES 架次明细")
    rows = [
        [
            f"UAV-{so.get('drone_id', i):02d}",
            f"{so.get('distance_km', 0):.0f}",
            f"{so.get('duration_h', 0):.2f}",
            str(so.get("n_observations", "—")),
        ]
        for i, so in enumerate(m.get("sorties") or [])
    ]
    _text_table(ax, ["DRONE", "KM", "H", "OBS"], rows, aligns=["l", "r", "r", "r"])

    # ---- 底部: RECOVERY + WIND ----
    rec = data.get("recovery")
    ax = fig.add_axes([0.03, 0.07, 0.60, 0.18])
    _blueprint_frame(ax, "PASSIVE RECOVERY 被动回收规划")
    if rec and rec.get("zones"):
        rows = [
            [
                f"R{z.get('zone_id', i)}",
                f"{_fmt_lon(z['lon'])} {_fmt_lat(z['lat'])}",
                f"→ {_fmt_lon(z.get('intercept_lon', z['lon']))}",
                f"{z.get('mass_fraction', 0) * 100:.1f}%",
                f"{z.get('drift_km', 0):.1f} km",
            ]
            for i, z in enumerate(rec["zones"][:5])
        ]
        _text_table(
            ax,
            ["ZONE", "CENTROID", "INTERCEPT", "MASS", "DRIFT"],
            rows,
            aligns=["l", "l", "l", "r", "r"],
        )
    else:
        ax.text(
            0.01,
            0.4,
            "无已确认回收区 (旧版运行或置信不足)",
            color=INK_DIM,
            fontsize=8,
            family=MONO,
        )

    ax = fig.add_axes([0.66, 0.07, 0.31, 0.18])
    _blueprint_frame(ax, "WIND WINDOWS 风窗口")
    rows = []
    for w in (m.get("wind_windows") or [])[:3]:
        t0 = _dt.datetime.fromtimestamp(w["t_start"], _dt.timezone.utc)
        t1 = _dt.datetime.fromtimestamp(w["t_end"], _dt.timezone.utc)
        rows.append(
            [f"{t0:%m-%d %H:%M}→{t1:%H:%M}Z", f"≤{w.get('max_wind_ms', 0):.1f}m/s"]
        )
    _text_table(ax, ["WINDOW (UTC)", "MAX"], rows, aligns=["l", "r"])
    _page_footer(fig)


def _contour_map(
    ax, lon, lat, density, confidence=None, title="", sources=(), hotspots=(), zones=()
):
    """单幅蓝图地图: 密度等值线 (实线青) + 置信度 (虚线琥珀) + 标记."""
    levels = _density_levels(density)
    if levels:
        # 主线稿加粗: 隔一层 1.2, 其余 0.8 (mpl 3.10 无 cs.collections,
        # 用逐层 linewidth 列表实现)
        widths = [1.2 if i % 2 == 1 else 0.8 for i in range(len(levels))]
        ax.contour(lon, lat, density, levels=levels, colors=CYAN, linewidths=widths)
    if confidence is not None:
        ax.contour(
            lon,
            lat,
            confidence,
            levels=[0.25, 0.5, 0.75],
            colors=AMBER,
            linewidths=0.7,
            linestyles="dashed",
        )
    # 经纬网格
    ax.grid(True, linewidth=0.5, alpha=0.6)
    # 标记
    for src in sources:
        ax.plot(
            src["lon"],
            src["lat"],
            marker="s",
            ms=4,
            color=CYAN,
            markeredgecolor=CYAN,
            markerfacecolor="none",
        )
    for h in hotspots:
        ax.plot(
            h["lon"],
            h["lat"],
            marker="o",
            ms=7,
            fillstyle="none",
            markeredgecolor=CYAN,
            markeredgewidth=0.9,
        )
        ax.annotate(
            str(h.get("rank", "")),
            (h["lon"], h["lat"]),
            color=CYAN,
            fontsize=6,
            family=MONO,
            ha="center",
            va="center",
        )
    for z in zones:
        ax.add_patch(
            Circle(
                (z["lon"], z["lat"]),
                0.12,
                fill=False,
                edgecolor=GREEN,
                linestyle="dashed",
                linewidth=0.9,
            )
        )
        ax.plot(
            z.get("intercept_lon", z["lon"]),
            z.get("intercept_lat", z["lat"]),
            marker="D",
            ms=4,
            color=GREEN,
            markerfacecolor="none",
            markeredgecolor=GREEN,
        )
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6, length=2)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_family(MONO)
    _blueprint_frame(ax, title)


def _page_field(fig, data: dict, run_key: str, page_label: str):
    m = data["manifest"]
    region = m.get("region") or {}
    _page_header(fig, region.get("name", "—"), run_key, page_label)
    f = data["field"]
    ax = fig.add_axes([0.05, 0.09, 0.90, 0.80])
    _contour_map(
        ax,
        f["lon"],
        f["lat"],
        f["density"],
        f["confidence"],
        title="POSTERIOR DISTRIBUTION FIELD 后验分布场 "
        "(实线=密度 对数间隔 · 虚线=置信度)",
        sources=m.get("sources") or [],
        hotspots=(m.get("hotspots") or [])[:5],
        zones=(data.get("recovery") or {}).get("zones") or [],
    )
    _page_footer(fig)


def _page_evolution(fig, data: dict, run_key: str, page_label: str):
    m = data["manifest"]
    region = m.get("region") or {}
    evo = data["evolution"]
    _page_header(fig, region.get("name", "—"), run_key, page_label)
    nt = len(evo["time_h"])
    ncols = min(4, nt)
    nrows = int(np.ceil(nt / ncols))
    for k in range(nt):
        r, c = divmod(k, ncols)
        ax = fig.add_axes(
            [
                0.04 + c * 0.235,
                0.86 - (r + 1) * (0.78 / nrows) + 0.04,
                0.215,
                0.78 / nrows - 0.05,
            ]
        )
        frame = evo["prob"][k]
        levels = _density_levels(frame, n=4)
        if levels:
            ax.contour(
                evo["lon"],
                evo["lat"],
                frame,
                levels=levels,
                colors=CYAN,
                linewidths=0.7,
            )
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=5, length=1.5)
        _blueprint_frame(ax, f"t+{evo['time_h'][k]:.0f}h")
    fig.text(
        0.03,
        0.90,
        "FORECAST EVOLUTION 预测演化 — 给定流场下的拉格朗日粒子概率场快照 "
        "(预测, 非观测; 每帧各自归一化)",
        color=INK_DIM,
        fontsize=7,
        family=MONO,
    )
    _page_footer(fig)


def _page_recovery(fig, data: dict, run_key: str, page_label: str):
    """被动回收规划页 — 回收区地图 (漂移箭头) + 分区清单 + 已确认质量."""
    m = data["manifest"]
    region = m.get("region") or {}
    rec = data.get("recovery") or {}
    zones = rec.get("zones") or []
    _page_header(fig, region.get("name", "—"), run_key, page_label)

    # ---- 左: 回收区地图 (暗色密度底图 + 回收区圈 + 质心→拦截点漂移箭头) ----
    ax = fig.add_axes([0.04, 0.10, 0.57, 0.76])
    f = data["field"]
    if f is not None:
        levels = _density_levels(f["density"])
        if levels:
            ax.contour(
                f["lon"],
                f["lat"],
                f["density"],
                levels=levels,
                colors=CYAN_DIM,
                linewidths=0.7,
            )  # 暗化背景
    for src in m.get("sources") or []:
        ax.plot(
            src["lon"],
            src["lat"],
            marker="s",
            ms=4,
            color=CYAN,
            markeredgecolor=CYAN,
            markerfacecolor="none",
        )
    for z in zones:
        ax.add_patch(
            Circle(
                (z["lon"], z["lat"]),
                0.12,
                fill=False,
                edgecolor=GREEN,
                linestyle="dashed",
                linewidth=1.0,
            )
        )
        ax.annotate(
            f"R{z.get('zone_id', '')}",
            (z["lon"], z["lat"]),
            color=GREEN,
            fontsize=7,
            family=MONO,
            ha="center",
            va="center",
        )
        ix = z.get("intercept_lon", z["lon"])
        iy = z.get("intercept_lat", z["lat"])
        if (ix, iy) != (z["lon"], z["lat"]):
            ax.annotate(
                "",
                xy=(ix, iy),
                xytext=(z["lon"], z["lat"]),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9),
            )
        ax.plot(
            ix,
            iy,
            marker="D",
            ms=5,
            color=GREEN,
            markerfacecolor="none",
            markeredgecolor=GREEN,
        )
    ax.grid(True, linewidth=0.5, alpha=0.6)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6, length=2)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_family(MONO)
    _blueprint_frame(
        ax,
        "RECOVERY ZONES & INTERCEPTS 回收区与下游拦截点 "
        "(绿圈=回收区 · 箭头=沿流场漂移到拦截点)",
    )

    # ---- 右上: 分区清单 ----
    ax = fig.add_axes([0.65, 0.36, 0.32, 0.50])
    _blueprint_frame(ax, "ZONE MANIFEST 回收区清单")
    rows = [
        [
            f"R{z.get('zone_id', i)}",
            f"{_fmt_lon(z['lon'])} {_fmt_lat(z['lat'])}",
            f"{z.get('mass_fraction', 0) * 100:.1f}%",
            f"{z.get('confidence', 0):.2f}",
            f"{z.get('drift_km', 0):.0f}km",
        ]
        for i, z in enumerate(zones)
    ]
    _text_table(
        ax,
        ["ZONE", "CENTROID", "MASS", "CONF", "DRIFT"],
        rows,
        aligns=["l", "l", "r", "r", "r"],
    )

    # ---- 右下: 已确认质量份额 ----
    ax = fig.add_axes([0.65, 0.10, 0.32, 0.20])
    ax.axis("off")
    _blueprint_frame(ax, "CONFIRMED MASS 已确认质量份额")
    cmf = rec.get("confirmed_mass_fraction")
    ax.text(
        0.04,
        0.42,
        f"{cmf * 100:.0f}%" if cmf is not None else "—",
        color=GREEN,
        fontsize=20,
        family=MONO,
        weight="bold",
    )
    ax.text(
        0.04,
        0.08,
        f"{len(zones)} zones · 仅置信≥阈值格参与",
        color=INK_DIM,
        fontsize=7,
        family=MONO,
    )

    # ---- 诚实边界 ----
    fig.text(
        0.04,
        0.055,
        "被动回收为规划建议, 不控制真实装置 · 拦截点沿同一套流场前向平流 "
        "(horizon 见 recovery_plan.json meta) · 精度继承预测子系统 "
        "~15-25km · 未确认区不投入回收资源",
        color=INK_DIM,
        fontsize=6.5,
        family=MONO,
    )
    _page_footer(fig)


# ============================================================
# 入口
# ============================================================
def _page_field_recovery(fig, data: dict, run_key: str, page_label: str):
    """投放实验回收记录页 (Wave AF) — 回收位置图 + 分类别回收率 + 记录清单.

    仅当运行目录含 recovery_records.json (真实投放实验回填) 时出现。
    """
    m = data["manifest"]
    region = m.get("region") or {}
    rr = data.get("recovery_records") or {}
    records = rr.get("records") or []
    _page_header(fig, region.get("name", "—"), run_key, page_label)

    # ---- 左: 投放/回收位置图 ----
    ax = fig.add_axes([0.04, 0.10, 0.55, 0.76])
    f = data["field"]
    if f is not None:
        levels = _density_levels(f["density"])
        if levels:
            ax.contour(
                f["lon"],
                f["lat"],
                f["density"],
                levels=levels,
                colors=CYAN_DIM,
                linewidths=0.7,
            )
    for r in records:
        ax.plot(
            r["release_lon"],
            r["release_lat"],
            marker="^",
            ms=5,
            color=AMBER,
            markerfacecolor="none",
            markeredgecolor=AMBER,
        )
        if r.get("recovery_lon") is not None:
            color = GREEN if r["recovery_type"] == "intercepted" else CYAN
            ax.plot(
                r["recovery_lon"],
                r["recovery_lat"],
                marker="o",
                ms=5,
                color=color,
                markerfacecolor="none",
                markeredgecolor=color,
            )
            ax.annotate(
                "",
                xy=(r["recovery_lon"], r["recovery_lat"]),
                xytext=(r["release_lon"], r["release_lat"]),
                arrowprops=dict(arrowstyle="->", color=INK_DIM, lw=0.6, alpha=0.6),
            )
    ax.grid(True, linewidth=0.5, alpha=0.6)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6, length=2)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_family(MONO)
    _blueprint_frame(
        ax,
        "FIELD RECOVERY 投放-回收位置 (▲投放 · ●拦截回收 · ●蓝=搁浅捡拾)",
    )

    # ---- 右上: 分类别回收率 ----
    from .recovery_records import recovery_rate_by_class, RecoveryRecord

    try:
        recs = [RecoveryRecord(**r) for r in records]
        rates = recovery_rate_by_class(recs)
    except (TypeError, ValueError):
        rates = {
            "_overall": {
                "n_deployed": len(records),
                "n_recovered": 0,
                "n_lost": 0,
                "rate": 0.0,
            }
        }
    ax = fig.add_axes([0.63, 0.42, 0.34, 0.44])
    _blueprint_frame(ax, "RECOVERY RATE 分类别回收率")
    rows = [
        [
            cls,
            f"{v['n_recovered']}/{v['n_deployed']}",
            f"{v['rate'] * 100:.0f}%",
            f"{v['n_lost']}",
        ]
        for cls, v in rates.items()
        if cls != "_overall"
    ]
    ov = rates["_overall"]
    rows.append(
        [
            "TOTAL",
            f"{ov['n_recovered']}/{ov['n_deployed']}",
            f"{ov['rate'] * 100:.0f}%",
            f"{ov['n_lost']}",
        ]
    )
    _text_table(
        ax, ["CLASS", "RECOVERED", "RATE", "LOST"], rows, aligns=["l", "r", "r", "r"]
    )

    # ---- 右下: 记录清单 (前 12 条) ----
    ax = fig.add_axes([0.63, 0.10, 0.34, 0.28])
    _blueprint_frame(ax, "RECORDS 回收记录 (前 12 条)")
    rows = [
        [
            str(r.get("object_id", ""))[:10],
            str(r.get("particle_class", ""))[:8],
            str(r.get("recovery_type", ""))[:12],
            f"{r['mass_g']:.0f}g" if r.get("mass_g") is not None else "—",
        ]
        for r in records[:12]
    ]
    _text_table(ax, ["ID", "CLASS", "TYPE", "MASS"], rows, aligns=["l", "l", "l", "r"])

    # ---- 诚实边界 ----
    fig.text(
        0.04,
        0.055,
        "回收记录为真实投放实验回填数据 (flotsam.recovery-records/v1) · "
        "命中率/显著性须用 recovery_records.prediction_hit_rate 配合同期"
        "概率场另行计算 · 丢失件不进回收率分子",
        color=INK_DIM,
        fontsize=6.5,
        family=MONO,
    )
    _page_footer(fig)


def render_run_pdf(
    run_dir: str | Path, out_path: str | Path | None = None, run_key: str | None = None
) -> Path:
    """渲染一个运行目录为蓝图风格 PDF.

    Args:
        run_dir: 含 run_manifest.json 的运行目录
        out_path: 输出路径; 默认 run_dir/report.pdf
        run_key: 页眉显示的运行键; 默认取目录名

    Returns:
        生成的 PDF 路径
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    run_dir = Path(run_dir)
    data = _load_run_data(run_dir)
    out_path = Path(out_path) if out_path else run_dir / "report.pdf"
    run_key = run_key or run_dir.name
    region_name = (data["manifest"].get("region") or {}).get("name", "—")

    # CJK 字形由回退字体渲染; 主字体缺字形的 UserWarning 是噪声, 抑制
    with (
        warnings.catch_warnings(),
        plt.rc_context(blueprint_rc()),
        PdfPages(out_path) as pdf,
    ):
        warnings.filterwarnings("ignore", message="Glyph .* missing")

        # 页面序列: 摘要 → 分布场 → 演化 → 被动回收 (按数据可用性裁剪,
        # 页码动态编号, 保证 "NN / LABEL" 与实际页序一致)
        pages: list[tuple[str, callable]] = [("SUMMARY", _page_summary)]
        if data["field"] is not None:
            pages.append(("DISTRIBUTION FIELD", _page_field))
        if data["evolution"] is not None:
            pages.append(("FORECAST EVOLUTION", _page_evolution))
        rec = data.get("recovery")
        if rec and rec.get("zones"):
            pages.append(("PASSIVE RECOVERY", _page_recovery))
        if data.get("recovery_records"):
            pages.append(("FIELD RECOVERY", _page_field_recovery))

        for idx, (label, renderer) in enumerate(pages, start=1):
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            renderer(fig, data, run_key, f"{idx:02d} / {label}")
            pdf.savefig(fig)
            plt.close(fig)

        d = pdf.infodict()
        d["Title"] = f"Flotsam Mission Report — {region_name}"
        d["Author"] = "Flotsam Agentic Pipeline"
        d["Subject"] = "Regional plastic distribution field report"

    return out_path
