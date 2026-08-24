#!/usr/bin/env python3
"""生成 30 秒演示 GIF — 真实预报演化动画 (非屏幕录制).

数据源: pipeline_output/evolution.nc (长江口 48h × 8 切片, 真实运行产物)
+ recovery_plan.json (回收区, 末段淡入).

动画语义: 概率场从 t+6h 演化到 t+48h (时间轴播放), 末段叠加回收选址,
对应 WOW_DEMO 路径 1 演示脚本的第 2/4 步. 屏幕录制版 (含反向溯源交互)
仍需人工补录 — 本 GIF 是数据驱动的等价动画, 诚实标注.

输出: docs/assets/demo_evolution.gif (~30s, 48 帧 × 625ms)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "demo_evolution.gif"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "Heiti TC",
    "Hiragino Sans GB",
    "Songti SC",
    "DejaVu Sans",
]

BG = "#0a1628"
GRID = "#1e3a5f"
LINE = "#4fc3f7"
ACCENT = "#ffb74d"
TEXT = "#e3f2fd"
DIM = "#90a4ae"

ev = xr.open_dataset(ROOT / "pipeline_output" / "evolution.nc")
P = ev["probability"].values  # (8, lat, lon)
T = ev["time"].values  # (8,) 小时
lon = ev["lon"].values
lat = ev["lat"].values
rec = json.loads((ROOT / "pipeline_output" / "recovery_plan.json").read_text())

N_SLICE = len(T)
SUB = 6  # 每相邻切片间插值帧数
N_FRAMES = (N_SLICE - 1) * SUB + 1 + 6  # +6 帧末段停留 (展示回收区)
FPS_MS = 625  # 48 帧 × 625ms ≈ 30s

pmax = float(np.nanmax(P))
levels = np.geomspace(max(pmax * 1e-4, 1e-9), pmax, 12)


def interp_field(k: int, frac: float) -> np.ndarray:
    """第 k 与 k+1 切片间的线性插值场 (frac∈[0,1])."""
    if k >= N_SLICE - 1:
        return P[-1]
    return (1.0 - frac) * P[k] + frac * P[k + 1]


def hour_at(frame: int) -> float:
    if frame < (N_SLICE - 1) * SUB:
        k, r = divmod(frame, SUB)
        return float(T[k] + (T[k + 1] - T[k]) * r / SUB)
    return float(T[-1])


frames = []
for f in range(N_FRAMES):
    fig = plt.figure(figsize=(12.8, 8.0), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.07, 0.10, 0.86, 0.78])
    ax.set_facecolor(BG)

    k, r = divmod(min(f, (N_SLICE - 1) * SUB), SUB)
    field = interp_field(k, r / SUB)

    ax.contourf(
        lon, lat, np.clip(field, 1e-9, None), levels=levels, cmap="viridis", alpha=0.85
    )
    ax.contour(lon, lat, field, levels=levels, colors=LINE, linewidths=0.4, alpha=0.5)

    # 回收区: 最后 1/4 帧程淡入
    appear = f >= N_FRAMES * 0.75
    alpha = 1.0 if appear else 0.0
    if appear:
        for z in rec["zones"]:
            ax.plot(
                z["lon"],
                z["lat"],
                marker="X",
                markersize=15,
                markeredgecolor=ACCENT,
                markerfacecolor="none",
                markeredgewidth=2.5,
                alpha=alpha,
            )
            ax.annotate(
                f"回收区 {z['zone_id']}",
                xy=(z["lon"], z["lat"]),
                xytext=(10, -14),
                textcoords="offset points",
                color=ACCENT,
                fontsize=11,
                fontweight="bold",
                alpha=alpha,
            )

    hr = hour_at(f)
    ax.set_title(
        f"长江口—杭州湾海域 · 漂移概率场演化   t + {hr:.0f} h",
        color=TEXT,
        fontsize=14,
        loc="left",
        pad=10,
    )
    ax.set_xlim(lon.min(), lon.max())
    ax.set_ylim(lat.min(), lat.max())
    ax.set_xlabel("经度 (°E)", color=DIM, fontsize=10)
    ax.set_ylabel("纬度 (°N)", color=DIM, fontsize=10)
    ax.tick_params(colors=DIM, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)

    # 时间轴进度条
    prog = fig.add_axes([0.07, 0.045, 0.86, 0.018])
    prog.set_facecolor(GRID)
    prog.add_patch(plt.Rectangle((0, 0), hr / T[-1], 1, color=LINE))
    prog.set_xlim(0, 1)
    prog.set_ylim(0, 1)
    prog.axis("off")
    fig.text(
        0.07,
        0.015,
        "FLOTSAM · predict → survey → assimilate → recover",
        color=DIM,
        fontsize=9,
    )
    fig.text(
        0.93, 0.015, f"t+{hr:.0f}h / {T[-1]:.0f}h", color=DIM, fontsize=9, ha="right"
    )

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    frames.append(buf)
    plt.close(fig)

from PIL import Image

imgs = [
    Image.fromarray(b)
    .convert("RGB")
    .quantize(colors=128, method=Image.Quantize.FASTOCTREE)
    for b in frames
]
imgs[0].save(
    OUT, save_all=True, append_images=imgs[1:], duration=FPS_MS, loop=0, optimize=True
)
print(f"GIF 已生成: {OUT}  ({OUT.stat().st_size} bytes, {N_FRAMES} 帧 × {FPS_MS}ms)")
