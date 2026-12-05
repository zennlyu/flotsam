"""
flotsam_watershed.report_pdf — 流域清扫蓝图风离线 PDF 汇报生成器
===================================================================

把归档运行目录 (console_bundle.json) 渲染成与 Mission Console /
flotsam_pipeline.report_pdf 风格统一的 A4 横向 SpaceX 科技蓝图风 PDF:
- Page 01 / SUMMARY: 核心 KPI、四策略同预算入河削减对比、48h 降雨/出流对比、诚实边界
- Page 02 / WATERSHED: DEM 底图 + 风险先验轮廓 + 1D 河网 + 乡道 + 工单与多趟路线 + 3D 核销表
- Page 03 / RESERVOIR (当存在 lake 时): 下游水库风生流粒子分布 + 库湾 USV 拦截热点

零新增运行时依赖: 仅使用 matplotlib PdfPages; 字体复用系统 CJK 回退链与
flotsam_pipeline 打包字体.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle

from flotsam_pipeline.report_pdf import (
    AMBER,
    BG,
    CYAN,
    CYAN_DIM,
    GREEN,
    GRID,
    INK,
    INK_DIM,
    LINE,
    MONO,
    PAGE_H,
    PAGE_W,
    PANEL,
    _register_bundled_cjk,
)

RED = "#ff5c6c"


def _watershed_rc() -> dict:
    """流域 PDF 专用 rcParams: 为 sans 与 monospace 同时配置 CJK 回退链, 零缺字警告."""
    sans = ["Arial Unicode MS", "PingFang SC", "Heiti TC", "Songti SC"]
    bundled = _register_bundled_cjk()
    if bundled:
        sans.append(bundled)
    sans.append("DejaVu Sans")
    mono_chain = [MONO, "Arial Unicode MS", "PingFang SC", "Heiti TC", "Songti SC"]
    if bundled:
        mono_chain.append(bundled)
    return {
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
        "font.monospace": mono_chain,
        "pdf.fonttype": 42,
    }


def _header(fig, page_num: str, label: str, title: str, subtitle: str) -> None:
    fig.text(
        0.04,
        0.955,
        f"FLOTSAM-WATERSHED // {page_num} / {label}",
        color=CYAN,
        fontsize=9,
        fontfamily=MONO,
        weight="bold",
    )
    fig.text(0.04, 0.922, title, color="#ffffff", fontsize=15, weight="bold")
    fig.text(0.04, 0.896, subtitle, color=INK_DIM, fontsize=8.5)
    ax_line = fig.add_axes([0.04, 0.882, 0.92, 0.002])
    ax_line.set_axis_off()
    ax_line.axhline(0.5, color=CYAN_DIM, lw=0.8)


def _footer(fig, run_key: str) -> None:
    fig.text(
        0.04,
        0.022,
        f"RUN: {run_key}  |  MATURITY: B/C SYNTHETIC OR IMPORTED DEMO  |  MASS-CONSERVING L1+L2+L2.5",
        color=INK_DIM,
        fontsize=7.5,
        fontfamily=MONO,
    )


def _render_page_summary(pdf: PdfPages, bundle: dict, run_key: str) -> None:
    s = bundle["summary"]
    p = s["perception"]
    strats = s["strategies"]
    joint = strats["joint_milp_cvrp"]
    storm = bundle["storm"]

    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    _header(
        fig,
        "01",
        "SUMMARY",
        f"{bundle['watershed']['name']} — 暴雨清扫与拦截决策汇报",
        f"预算上限 ¥{s['budget_limit']:,.0f}  ·  L1 误差 {s['physics_checks']['l1_mass_balance_err_t']:.1e} t  ·  L2 误差 {s['physics_checks']['l2_mass_balance_err_t']:.1e} t",
    )

    # 1. KPI 卡片
    kpis = [
        (
            "入河塑料削减率",
            f"{joint['river_reduction_pct']:.1f}%",
            f"导出 {joint['post_plan_river_export_t']:.2f}t / 基线 {joint['baseline_river_export_t']:.2f}t",
            GREEN,
        ),
        (
            "抗大棚误报抑制",
            f"{p['n_false_confirmed_context']} 误派",
            f"全局对照 {p['n_false_confirmed_naive_global']} 误派 (真堆 {p['n_true_confirmed']}/{p['n_true_sites']})",
            CYAN,
        ),
        (
            "实际经费执行",
            f"¥{joint['total_cost']:,.0f}",
            f"陆清 {joint['local_mass_cleared_t']:.1f}t ({joint['n_land_orders']}处) + 河拦 {joint['n_interceptions']}道",
            "#ffffff",
        ),
        (
            "复飞 3D 核销",
            f"{s['verification']['n_passed']}/{s['verification']['n_checked']} 通过",
            f"拦截造假 {s['verification']['n_flagged_fraud']} 起并退单重清",
            AMBER,
        ),
    ]
    for i, (k_lbl, k_val, k_sub, col) in enumerate(kpis):
        x0 = 0.04 + i * 0.235
        ax_k = fig.add_axes([x0, 0.72, 0.215, 0.13])
        ax_k.set_facecolor(PANEL)
        for sp in ax_k.spines.values():
            sp.set_color(CYAN_DIM)
            sp.set_linewidth(0.8)
        ax_k.set_xticks([])
        ax_k.set_yticks([])
        ax_k.text(
            0.08, 0.74, k_lbl, color=INK_DIM, fontsize=8.5, transform=ax_k.transAxes
        )
        ax_k.text(
            0.08,
            0.38,
            k_val,
            color=col,
            fontsize=17,
            weight="bold",
            transform=ax_k.transAxes,
        )
        ax_k.text(
            0.08, 0.12, k_sub, color=INK_DIM, fontsize=7.5, transform=ax_k.transAxes
        )

    # 2. 四策略对比柱状图
    ax_bar = fig.add_axes([0.06, 0.18, 0.41, 0.46])
    ax_bar.set_facecolor(PANEL)
    order_keys = [
        ("no_action", "0. 无干预基线", INK_DIM),
        ("end_of_pipe_only", "1. 纯末端河口拦污", AMBER),
        ("naive_land_greedy", "2. 传统大堆优先陆清", CYAN),
        ("joint_milp_cvrp", "3. 源-汇联合 MILP+CVRP", GREEN),
    ]
    y_pos = np.arange(len(order_keys))
    vals = [strats[k]["river_reduction_pct"] for k, _, _ in order_keys]
    cols = [c for _, _, c in order_keys]
    ax_bar.barh(y_pos, vals, color=cols, height=0.52, edgecolor=BG)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([lbl for _, lbl, _ in order_keys], fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, max(100.0, max(vals) * 1.18))
    ax_bar.set_xlabel("入河塑料总量削减率 (%)", fontsize=9)
    ax_bar.set_title(
        "同预算四策略公平对抗 (L2 时域河网统一核算)",
        fontsize=10,
        color="#ffffff",
        pad=10,
    )
    ax_bar.grid(axis="x", alpha=0.45)
    for yi, (k, _, _) in zip(y_pos, order_keys):
        st = strats[k]
        ax_bar.text(
            st["river_reduction_pct"] + 1.5,
            yi,
            f"{st['river_reduction_pct']:.1f}%  (¥{st['total_cost']:,.0f}, U={st['utility_score']:.0f})",
            va="center",
            fontsize=8,
            fontfamily=MONO,
            color=INK,
        )

    # 3. 48h 暴雨与河口出流时序图
    ax_ts = fig.add_axes([0.55, 0.18, 0.41, 0.46])
    ax_ts.set_facecolor(PANEL)
    t_h = np.asarray(storm["times_h"], dtype=float)
    rain = np.asarray(storm["precip_mm_h"], dtype=float)
    base_q = np.asarray(storm["baseline_outlet_t"], dtype=float)
    joint_q = np.asarray(storm["joint_outlet_t"], dtype=float)

    ax_rain = ax_ts.twinx()
    ax_rain.bar(t_h, rain, width=0.75, color=CYAN, alpha=0.18, label="降雨 (mm/h)")
    ax_rain.set_ylabel("小时降雨 (mm/h)", color=CYAN_DIM, fontsize=8)
    ax_rain.tick_params(axis="y", colors=INK_DIM, labelsize=8)
    ax_rain.set_ylim(0, max(10.0, float(rain.max()) * 1.6))

    ax_ts.plot(
        t_h, base_q, color=RED, lw=1.8, linestyle="--", label="无干预河口导出 (t/h)"
    )
    ax_ts.plot(t_h, joint_q, color=GREEN, lw=2.2, label="源-汇联合后导出 (t/h)")
    ax_ts.fill_between(t_h, joint_q, base_q, color=GREEN, alpha=0.12)
    ax_ts.set_xlabel("预报时间 (h)", fontsize=9)
    ax_ts.set_ylabel("总出口塑料出流 (t/h)", fontsize=9)
    ax_ts.set_title("48h 暴雨脉冲与河口削峰效果", fontsize=10, color="#ffffff", pad=10)
    ax_ts.grid(True, alpha=0.4)
    ax_ts.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=CYAN_DIM)

    fig.text(
        0.04,
        0.075,
        "诚实边界: 本报告基于确定性标杆/导入流域与文献先验参数计算，检验机制收益与质量守恒；真实县域业务化前须用实测巡飞标注与河道示踪记录校准参数。",
        color=AMBER,
        fontsize=8,
    )
    _footer(fig, run_key)
    pdf.savefig(fig)
    plt.close(fig)


def _render_page_watershed(pdf: PdfPages, bundle: dict, run_key: str) -> None:
    ws = bundle["watershed"]
    jp = bundle["joint_plan"]
    verifs = {v["site_id"]: v for v in bundle["verifications"]["verifications"]}

    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    _header(
        fig,
        "02",
        "WATERSHED & CVRP",
        "陆域风险先验、河网拦截与多趟次清运调度图",
        f"格网 {len(ws['lat'])}×{len(ws['lon'])}  ·  提取河段 {len(ws['reaches'])} 条  ·  工单 {len(jp['land_orders'])} 处  ·  拦截 {len(jp['interceptions'])} 道",
    )

    ax = fig.add_axes([0.05, 0.12, 0.50, 0.72])
    ax.set_facecolor(PANEL)
    lon = np.asarray(ws["lon"], dtype=float)
    lat = np.asarray(ws["lat"], dtype=float)
    dem = np.asarray(ws["dem_m"], dtype=float)
    prior = np.asarray(ws["prior_prob"], dtype=float)

    ax.contourf(lon, lat, dem, levels=12, cmap="Blues_r", alpha=0.32)
    ax.contour(
        lon,
        lat,
        prior,
        levels=[0.12, 0.22, 0.35],
        colors=[CYAN],
        linewidths=0.8,
        alpha=0.75,
    )

    # 乡道路网
    for e in ws["road_edges"]:
        ax.plot(
            [e["u_lon"], e["v_lon"]],
            [e["u_lat"], e["v_lat"]],
            color=INK_DIM if e["truck_accessible"] else AMBER,
            ls="-" if e["truck_accessible"] else "--",
            lw=0.9,
            alpha=0.55,
        )

    # 1D 河网
    for r in ws["reaches"]:
        cells = r["cells"]
        if len(cells) >= 2:
            rx = [lon[c] for _, c in cells]
            ry = [lat[rr] for rr, _ in cells]
            ax.plot(
                rx, ry, color=CYAN, lw=max(1.5, min(3.5, r["width_m"] / 6.0)), alpha=0.9
            )

    # 清运车路线
    route_cols = [GREEN, "#7dd3fc", "#f472b6"]
    for idx, rp in enumerate(bundle["route_polylines"]):
        coords = rp.get("coords") or []
        if len(coords) >= 2:
            xs = [pt[0] for pt in coords]
            ys = [pt[1] for pt in coords]
            ax.plot(
                xs,
                ys,
                color=route_cols[idx % len(route_cols)],
                lw=1.7,
                alpha=0.9,
                label=rp["unit_id"],
            )

    # 河道拦截菱形
    for it in jp["interceptions"]:
        ax.scatter(
            [it["lon"]],
            [it["lat"]],
            marker="D",
            s=75,
            color=AMBER,
            edgecolor=BG,
            zorder=6,
        )
        ax.text(
            it["lon"],
            it["lat"],
            f"  {it['reach_id']}",
            color=AMBER,
            fontsize=7.5,
            fontfamily=MONO,
        )

    # 堆点标记
    cleaned = {o["site_id"] for o in jp["land_orders"]}
    for s in bundle["survey"]["confirmed_sites"]:
        v = verifs.get(s["site_id"])
        if s["is_false_alarm"] or (v and not v["verified"]):
            col = RED
        elif s["site_id"] in cleaned:
            col = GREEN
        else:
            col = AMBER
        ax.scatter([s["lon"]], [s["lat"]], s=48, color=col, edgecolor=BG, zorder=7)

    ax.set_xlabel("经度 (°E)", fontsize=8.5)
    ax.set_ylabel("纬度 (°N)", fontsize=8.5)
    ax.set_title(
        "流域调度空间视图 (绿=工单 琥珀=拦截/未清 红=虚警/退单)",
        fontsize=9.5,
        color="#ffffff",
    )
    if bundle["route_polylines"]:
        ax.legend(loc="lower right", fontsize=7.5, facecolor=BG, edgecolor=CYAN_DIM)

    # 右侧工单与核销清单表
    ax_tbl = fig.add_axes([0.58, 0.12, 0.38, 0.72])
    ax_tbl.set_facecolor(PANEL)
    ax_tbl.set_xticks([])
    ax_tbl.set_yticks([])
    for sp in ax_tbl.spines.values():
        sp.set_color(CYAN_DIM)

    lines = ["[ 陆域抢险清扫工单 & 3D 核销 ]"]
    for o in jp["land_orders"][:10]:
        v = verifs.get(o["site_id"])
        tag = "PASS" if (v and v["verified"]) else ("FAIL" if v else "WAIT")
        lines.append(
            f"{o['site_id']:17s} {o['est_mass_t']:4.2f}t  esc={o['escape_risk']*100:4.0f}%  [{tag}]"
        )
    lines.append("")
    lines.append("[ 河道卡口拦截布设 ]")
    for it in jp["interceptions"]:
        lines.append(
            f"{it['reach_id']:12s} {it['device_type']:14s} -{it['expected_intercept_t']:.2f}t (¥{it['cost']:.0f})"
        )
    lines.append("")
    lines.append("[ 多趟次车队路径 ]")
    for rp in bundle["route_polylines"]:
        trips = " | ".join(" -> ".join(t) for t in rp["trips"])
        lines.append(
            f"{rp['unit_id']}: {rp['total_distance_km']:.1f}km ¥{rp['total_cost']:.0f}"
        )
        lines.append(f"  {trips}")

    ax_tbl.text(
        0.04,
        0.96,
        "\n".join(lines),
        va="top",
        ha="left",
        color=INK,
        fontsize=7.8,
        transform=ax_tbl.transAxes,
    )

    _footer(fig, run_key)
    pdf.savefig(fig)
    plt.close(fig)


def _render_page_lake(pdf: PdfPages, bundle: dict, run_key: str) -> None:
    lk = bundle.get("lake")
    if not lk:
        return
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    _header(
        fig,
        "03",
        "RESERVOIR FATE",
        f"{lk['name']} — 风生流与库湾富集预测 (L2.5)",
        f"末态漂浮 {lk['floating_fraction']*100:.1f}%  ·  岸线搁浅 {lk['beached_fraction']*100:.1f}%  ·  USV 热点 {len(lk['hotspots'])} 处",
    )

    ax = fig.add_axes([0.06, 0.14, 0.56, 0.70])
    ax.set_facecolor(BG)
    lon = np.asarray(lk["lon"], dtype=float)
    lat = np.asarray(lk["lat"], dtype=float)
    wmask = np.asarray(lk["water_mask"], dtype=float)
    ax.contourf(lon, lat, wmask, levels=[-0.5, 0.5, 1.5], colors=[PANEL, "#0d263a"])
    ax.contour(lon, lat, wmask, levels=[0.5], colors=[CYAN_DIM], linewidths=1.2)

    pts = lk.get("particles") or []
    fl_x = [p["lon"] for p in pts if p["state"] == 0]
    fl_y = [p["lat"] for p in pts if p["state"] == 0]
    bc_x = [p["lon"] for p in pts if p["state"] == 1]
    bc_y = [p["lat"] for p in pts if p["state"] == 1]
    if bc_x:
        ax.scatter(bc_x, bc_y, s=10, color=AMBER, alpha=0.72, label="搁浅/库湾聚集")
    if fl_x:
        ax.scatter(fl_x, fl_y, s=12, color=CYAN, alpha=0.85, label="水面漂浮")

    for h in lk["hotspots"]:
        circ = Circle(
            (h["lon"], h["lat"]), radius=0.0022, fill=False, edgecolor=GREEN, lw=1.6
        )
        ax.add_patch(circ)
        ax.text(
            h["lon"],
            h["lat"],
            f"  BAY#{h['hotspot_id']} ({h['mass_fraction']*100:.0f}%)",
            color=GREEN,
            fontsize=8.5,
            fontfamily=MONO,
        )

    usv = lk.get("usv_plan") or {}
    usv_routes = usv.get("routes") or []
    usv_cols = [GREEN, "#7dd3fc", "#f472b6"]
    for idx, ur in enumerate(usv_routes):
        pts_u = ur.get("waypoint_coords") or []
        if len(pts_u) >= 2:
            ax.plot(
                [p[0] for p in pts_u],
                [p[1] for p in pts_u],
                color=usv_cols[idx % len(usv_cols)],
                linewidth=1.5,
                linestyle="--",
                label=f"{ur['unit_id']} ({ur['total_mass_intercepted_t']:.2f}t)",
            )
    if usv_routes and usv.get("dock_lon") is not None:
        ax.scatter(
            [usv.get("dock_lon")],
            [usv.get("dock_lat")],
            s=48,
            marker="s",
            color="#ffffff",
            edgecolor=BG,
            zorder=5,
            label="USV 母港",
        )

    ax.set_xlabel("经度 (°E)", fontsize=8.5)
    ax.set_ylabel("纬度 (°N)", fontsize=8.5)
    ax.set_title(
        "流域出口塑料入湖演化与 USV 避障巡收航线", fontsize=10, color="#ffffff"
    )
    ax.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=CYAN_DIM)

    ax_info = fig.add_axes([0.66, 0.14, 0.30, 0.70])
    ax_info.set_facecolor(PANEL)
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    for sp in ax_info.spines.values():
        sp.set_color(CYAN_DIM)

    info_lines = [
        "[ 库湾无人船 USV 避障调度 ]",
        "",
        f"关联流域: {bundle['watershed']['watershed_id']}",
        f"漂浮占比: {lk['floating_fraction']*100:.1f}%",
        f"岸线搁浅: {lk['beached_fraction']*100:.1f}%",
    ]
    if usv:
        info_lines.extend(
            [
                f"入湖余量: {usv.get('inlet_mass_t', 0):.2f} t",
                f"USV 拦截: {usv.get('total_intercepted_t', 0):.2f} t ({usv.get('interception_pct', 0):.1f}%)",
                f"水面预算: RMB {usv.get('total_cost', 0):,.0f}",
                f"河口净出: {usv.get('estuary_residual_t', 0):.2f} t",
            ]
        )
    info_lines.append("")
    for h in lk["hotspots"]:
        info_lines.extend(
            [
                f"热点 #{h['hotspot_id']}:",
                f"  坐标: ({h['lon']:.5f}, {h['lat']:.5f})",
                f"  质量份额: {h['mass_fraction']*100:.1f}% ({h['n_particles']} 粒子)",
                f"  搁浅比例: {h['beached_fraction']*100:.1f}%",
                "",
            ]
        )
    ax_info.text(
        0.06,
        0.95,
        "\n".join(info_lines),
        va="top",
        ha="left",
        color=INK,
        fontsize=8.5,
        transform=ax_info.transAxes,
    )

    _footer(fig, run_key)
    pdf.savefig(fig)
    plt.close(fig)


def render_watershed_pdf(
    run_dir: str | Path,
    out_pdf: str | Path | None = None,
    *,
    run_key: str | None = None,
) -> Path:
    """将流域归档目录渲染为蓝图风离线 PDF 汇报."""
    rdir = Path(run_dir)
    bundle_file = rdir / "console_bundle.json"
    if not bundle_file.is_file():
        raise FileNotFoundError(f"missing console_bundle.json in {rdir}")
    bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
    out = Path(out_pdf) if out_pdf is not None else (rdir / "watershed_report.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    key = run_key or rdir.name

    with plt.rc_context(_watershed_rc()):
        with PdfPages(out) as pdf:
            _render_page_summary(pdf, bundle, key)
            _render_page_watershed(pdf, bundle, key)
            _render_page_lake(pdf, bundle, key)
    return out
