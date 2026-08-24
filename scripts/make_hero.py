#!/usr/bin/env python3
"""生成 README hero 图 (蓝图风格) — 基于真实 pipeline_output 产物.

数据源 (全部真实运行产物, 非合成):
- pipeline_output/evolution.nc  概率场演化 (长江口, 48h, 8 切片)
- pipeline_output/recovery_plan.json  回收区 (2 区, 确认质量份额 71.9%)
- pipeline_output/mission_plan.json   勘察架次 (10 架次, 1129 km)

输出: docs/assets/hero.png (1600x1000, 蓝图深蓝底)
诚实边界: 这是演示运行 (ECCO 样例场 + 气候态风) 的概率场, 非实时预报;
数字标注取自 run_manifest/recovery_plan 真实字段.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]

# ---- CJK 字体: PNG 是烘焙产物, 优先系统完整 CJK 字体 (打包子集字体
# 缺部分字形, 仅 PDF 跨平台场景需要; 与 report_pdf 的取舍相反) ----
from matplotlib import font_manager

_sans = ["Arial Unicode MS", "Heiti TC", "Hiragino Sans GB", "Songti SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = _sans
OUT = ROOT / "docs" / "assets" / "hero.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---- 蓝图配色 ----
BG = "#0a1628"
GRID = "#1e3a5f"
LINE = "#4fc3f7"
ACCENT = "#ffb74d"
TEXT = "#e3f2fd"
DIM = "#90a4ae"

ev = xr.open_dataset(ROOT / "pipeline_output" / "evolution.nc")
prob = ev["probability"].values  # (time, lat, lon)
lon = ev["lon"].values
lat = ev["lat"].values
rec = json.loads((ROOT / "pipeline_output" / "recovery_plan.json").read_text())
plan = json.loads((ROOT / "pipeline_output" / "mission_plan.json").read_text())
manifest = json.loads((ROOT / "pipeline_output" / "run_manifest.json").read_text())

fig = plt.figure(figsize=(16, 10), dpi=100)
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0.05, 0.08, 0.62, 0.82])
ax.set_facecolor(BG)

# 最终时刻概率场 (对数拉伸)
p_final = prob[-1]
levels = np.geomspace(max(p_final.max() * 1e-4, 1e-9), p_final.max(), 12)
cs = ax.contourf(
    lon, lat, np.clip(p_final, 1e-9, None), levels=levels, cmap="viridis", alpha=0.85
)
ax.contour(lon, lat, p_final, levels=levels, colors=LINE, linewidths=0.4, alpha=0.5)

# 回收区
for z in rec["zones"]:
    ax.plot(
        z["lon"],
        z["lat"],
        marker="X",
        markersize=16,
        markeredgecolor=ACCENT,
        markerfacecolor="none",
        markeredgewidth=2.5,
    )
    ax.annotate(
        f"回收区 {z['zone_id']}  {z['mass_fraction']*100:.0f}% 质量",
        xy=(z["lon"], z["lat"]),
        xytext=(12, -14),
        textcoords="offset points",
        color=ACCENT,
        fontsize=11,
        fontweight="bold",
    )
    if z.get("intercept_lon") is not None:
        ax.plot(
            [z["lon"], z["intercept_lon"]],
            [z["lat"], z["intercept_lat"]],
            color=ACCENT,
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
        )
        ax.plot(
            z["intercept_lon"],
            z["intercept_lat"],
            marker="o",
            markersize=6,
            color=ACCENT,
        )

# 勘察架次航迹 (取有 waypoint 的架次)
n_drawn = 0
for s in plan["sorties"]:
    wps = s.get("waypoints") or []
    if len(wps) >= 2:
        xs = [w["lon"] for w in wps]
        ys = [w["lat"] for w in wps]
        ax.plot(xs, ys, color=LINE, linewidth=1.0, alpha=0.55)
        n_drawn += 1

# 源
for src in manifest.get("sources", []):
    ax.plot(
        src["lon"],
        src["lat"],
        marker="^",
        markersize=9,
        markerfacecolor="#ef5350",
        markeredgecolor="white",
        markeredgewidth=0.6,
    )
    ax.annotate(
        src["label"],
        xy=(src["lon"], src["lat"]),
        xytext=(6, 6),
        textcoords="offset points",
        color="#ef9a9a",
        fontsize=9,
    )

ax.set_xlim(lon.min(), lon.max())
ax.set_ylim(lat.min(), lat.max())
ax.set_xlabel("经度 (°E)", color=DIM, fontsize=11)
ax.set_ylabel("纬度 (°N)", color=DIM, fontsize=11)
ax.tick_params(colors=DIM)
for spine in ax.spines.values():
    spine.set_color(GRID)
ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
ax.set_title(
    f"{manifest['region']['name']}  ·  48 h 漂移概率场 + 回收选址",
    color=TEXT,
    fontsize=15,
    loc="left",
    pad=12,
)

# ---- 右侧信息面板 ----
panel = fig.add_axes([0.70, 0.08, 0.27, 0.82])
panel.set_facecolor(BG)
panel.axis("off")
dt = json.loads((ROOT / "pipeline_output" / "decision_trace.json").read_text())
last = dt["rounds"][-1]
lines = [
    ("FLOTSAM", TEXT, 22, "bold"),
    ("predict → survey → assimilate → recover", DIM, 10, "normal"),
    ("", TEXT, 8, "normal"),
    ("闭环遥测", LINE, 12, "bold"),
    (f"决策轮次  {dt['n_rounds']}", TEXT, 11, "normal"),
    (f"勘察架次  {plan['n_sorties']}", TEXT, 11, "normal"),
    (f"总航程  {plan['total_distance_km']:.0f} km", TEXT, 11, "normal"),
    (f"质量覆盖  {last['mass_covered']*100:.0f}%", TEXT, 11, "normal"),
    (f"确认回收份额  {rec['confirmed_mass_fraction']*100:.1f}%", ACCENT, 11, "bold"),
    ("", TEXT, 8, "normal"),
    ("验证基线", LINE, 12, "bold"),
    ("75 条 NOAA 浮标 · 中位技巧 0.225", TEXT, 10, "normal"),
    ("windage 扫描 6 海域 × 6 档", TEXT, 10, "normal"),
    ("658 项回归测试 · 6/6 解析基准", TEXT, 10, "normal"),
    ("", TEXT, 8, "normal"),
    ("纯 NumPy · 无 GPU · 一键 Docker", DIM, 10, "normal"),
]
y = 0.97
for text, color, size, weight in lines:
    panel.text(
        0.02,
        y,
        text,
        color=color,
        fontsize=size,
        fontweight=weight,
        transform=panel.transAxes,
        va="top",
    )
    y -= 0.055 if text else 0.02

fig.savefig(OUT, facecolor=BG, dpi=100)
print(f"hero 图已生成: {OUT}  ({OUT.stat().st_size} bytes, 航迹 {n_drawn} 条)")
