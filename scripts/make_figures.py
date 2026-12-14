#!/usr/bin/env python3
"""Generate the academic-style figures used in README.md / README_zh.md / docs.

Reproducible by design: every plotted number is either read from a committed
report/artifact under ``pipeline_output/`` or transcribed from one (source is
noted at the call site).  Outputs are PNG at 200-280 dpi, sized for the width
at which GitHub renders a README (~900 px).

Usage
-----
    python scripts/make_figures.py            # all figures
    python scripts/make_figures.py banner     # a single figure by name

The architecture plate and the banner are schematic/typographic.  The
validation, windage and beaching panels are redrawn from the numbers in
``pipeline_output/validation_campaign_report.md``,
``pipeline_output/windage_sweep_report.md`` and
``pipeline_output/beaching_validation_report.md``; each panel's docstring
repeats the source so a reader can check it against the report.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def _package_version() -> str:
    """Read the single version authority without importing the heavy package."""
    src = (ROOT / "flotsam_pipeline" / "_version.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', src)
    if not m:
        raise SystemExit("cannot find __version__ in flotsam_pipeline/_version.py")
    return m.group(1)


# ---------------------------------------------------------------- style ----
PAPER = "#FBFAF6"
INK = "#26313B"
MUTED = "#6F6A5E"
NAVY = "#26456E"
TEAL = "#2F6E7A"
RUST = "#A5493A"
OCHRE = "#A8812F"
GRAY = "#7A7568"
LINE = "#B9B09C"
BOX_EDGE = "#C9C1AF"
BOX_FILL = "#FFFFFF"
LANE_FILL = "#F3EEE2"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#8A8578",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.bbox": "tight",
        "savefig.dpi": 260,
        "figure.facecolor": PAPER,
    }
)


def _save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / name
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


# ---------------------------------------------------------------- banner ----
# Motif: observed 24/48/72 h median skill for three regions (docs/VALIDATION.md
# §1 lead-time table).  Drawn as an unlabelled sparkline behind the wordmark.
def make_banner() -> None:
    fig = plt.figure(figsize=(8.0, 1.62), facecolor=PAPER)
    ax = fig.add_axes([0.615, 0.08, 0.35, 0.82])
    ax.set_facecolor(PAPER)
    hours = np.array([24, 48, 72])
    series = [
        ([0.558, 0.639, 0.681], TEAL),  # Kuroshio extension, n=4
        ([0.277, 0.131, -0.078], NAVY),  # Gulf Stream, n=29
        ([0.313, 0.082, -0.016], RUST),  # US East Shelf, n=11
    ]
    ax.axvspan(24, 48, color="#3F7C78", alpha=0.07, lw=0, zorder=0)
    ax.axhline(0, color=LINE, lw=0.6, zorder=1)
    for ys, color in series:
        ax.plot(
            hours,
            ys,
            color=color,
            lw=1.4,
            marker="o",
            ms=2.6,
            mfc=color,
            mec=PAPER,
            mew=0.4,
            zorder=3,
        )
    ax.set_xlim(20, 78)
    ax.set_ylim(-0.22, 0.78)
    ax.axis("off")
    ax.text(
        36,
        -0.27,
        "analysed lead time (h)",
        fontsize=5.2,
        color="#5C8B87",
        ha="center",
        va="top",
        style="italic",
    )

    fig.text(
        0.055,
        0.795,
        "FLOTSAM",
        fontsize=31,
        color=NAVY,
        fontweight="bold",
        va="center",
        ha="left",
    )
    fig.text(
        0.058,
        0.565,
        "Predict where marine debris drifts.",
        fontsize=11.2,
        color=INK,
        va="center",
        ha="left",
        style="italic",
    )
    fig.text(
        0.058,
        0.375,
        "Lagrangian drift forecasting   ·   Bayesian survey assimilation   ·   "
        "passive recovery siting",
        fontsize=7.4,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        0.058,
        0.19,
        f"Open source (MIT)   ·   NumPy kernel, no GPU   ·   v{_package_version()}",
        fontsize=6.6,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.add_artist(
        plt.Line2D(
            [0.055, 0.155],
            [0.655, 0.655],
            color=RUST,
            lw=1.1,
            transform=fig.transFigure,
        )
    )
    _save(fig, "banner.png")


# ---------------------------------------------------------- architecture ----
def _box(ax, x, y, w, h, title, body=None, fs=7.6, body_fs=6.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1.0",
            facecolor=BOX_FILL,
            edgecolor=BOX_EDGE,
            linewidth=0.55,
            zorder=3,
        )
    )
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.27,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            color=MUTED,
            zorder=4,
            linespacing=1.35,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            zorder=4,
        )


def _arrow(ax, p1, p2, color=NAVY, lw=0.75, rad=0.0, ms=6):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            color=color,
            linewidth=lw,
            mutation_scale=ms,
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
            shrinkA=0.5,
            shrinkB=0.5,
        )
    )


def make_architecture() -> None:
    fig = plt.figure(figsize=(8.0, 3.25), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    lanes = [
        (1.2, 43.4, "FORECAST"),
        (46.4, 24.0, "SURVEY & ASSIMILATE"),
        (72.6, 25.8, "DELIVER"),
    ]
    for x, w, label in lanes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.6),
                w,
                34.6,
                boxstyle="round,pad=0,rounding_size=1.2",
                facecolor=LANE_FILL,
                edgecolor="none",
                zorder=0,
            )
        )
        ax.text(
            x + 1.0,
            34.6,
            label,
            ha="left",
            va="center",
            fontsize=6.8,
            color=RUST,
            fontweight="bold",
            zorder=5,
        )

    # forcing
    _box(
        ax,
        3.0,
        22.0,
        13.4,
        8.2,
        "Forcing fields",
        "HYCOM · ERA5 · Stokes\nrivers · sample field",
        fs=8.0,
        body_fs=6.6,
    )
    _box(
        ax,
        19.0,
        20.0,
        13.2,
        12.2,
        "Drift kernel",
        "2-D advection\n+ diffusion\nNumPy (no GPU)\nOpenCL upstream",
        fs=8.0,
        body_fs=6.6,
    )
    _arrow(ax, (16.4, 26.1), (19.0, 26.1), lw=0.9)
    _box(
        ax,
        34.6,
        22.4,
        8.8,
        7.4,
        "Drift-\nprobability\nfield",
        "ensemble",
        fs=7.4,
        body_fs=6.2,
    )
    _arrow(ax, (32.2, 26.1), (34.6, 26.1), lw=0.9)

    # survey and assimilation loop
    _box(
        ax,
        48.4,
        24.4,
        10.4,
        7.2,
        "Survey planner",
        "EIG targets\nwind windows",
        fs=7.4,
        body_fs=6.2,
    )
    _box(
        ax,
        48.4,
        14.0,
        10.4,
        7.2,
        "Survey /\nuploads",
        "drone sorties\nobservations v1",
        fs=7.4,
        body_fs=6.2,
    )
    _box(
        ax,
        48.4,
        3.6,
        10.4,
        7.2,
        "Bayesian\nassimilation",
        "log-odds posterior",
        fs=7.4,
        body_fs=6.2,
    )
    _arrow(ax, (43.4, 26.0), (48.4, 26.2), rad=-0.10, lw=0.9)
    _arrow(ax, (53.6, 24.4), (53.6, 21.2), color=TEAL, lw=0.8)
    _arrow(ax, (53.6, 14.0), (53.6, 10.8), color=TEAL, lw=0.8)
    _arrow(ax, (48.4, 5.2), (47.0, 5.2), color=TEAL, lw=0.8)
    _arrow(ax, (47.0, 5.2), (47.0, 29.2), color=TEAL, lw=0.8)
    _arrow(ax, (47.0, 29.2), (48.4, 29.2), color=TEAL, lw=0.8)
    ax.text(
        46.2,
        16.6,
        "adaptive loop",
        fontsize=6.0,
        color=TEAL,
        ha="center",
        va="center",
        style="italic",
        rotation=90,
    )

    # deliverables
    _box(
        ax,
        74.4,
        24.4,
        12.0,
        7.2,
        "Regional report",
        "MD · CF NetCDF · PDF",
        fs=7.6,
        body_fs=6.2,
    )
    _box(
        ax,
        74.4,
        14.0,
        12.0,
        7.2,
        "Recovery plan",
        "intercept siting · JSON",
        fs=7.6,
        body_fs=6.2,
    )
    _box(
        ax,
        74.4,
        3.6,
        12.0,
        7.2,
        "Decision trace",
        "per-round provenance",
        fs=7.6,
        body_fs=6.2,
    )
    _arrow(ax, (58.8, 6.6), (74.4, 7.2), rad=0.02, lw=0.8)
    _arrow(ax, (58.8, 8.0), (74.4, 17.6), rad=-0.10, lw=0.8)
    _arrow(ax, (58.8, 9.4), (74.4, 28.0), rad=-0.18, lw=0.8)

    fig.text(
        0.012,
        0.012,
        "No flight controller, onboard vision, or recovery hardware is included "
        "in this repository.",
        fontsize=6.4,
        color=MUTED,
        style="italic",
    )
    fig.text(
        0.988,
        0.012,
        "Drones are simulated; real observations can be uploaded instead.",
        fontsize=6.4,
        color=MUTED,
        style="italic",
        ha="right",
    )
    _save(fig, "fig_architecture.png")


# ------------------------------------------------------------ validation ---
# Source: pipeline_output/validation_campaign_report.md (24 h, 75 NOAA GDP
# drifters, HYCOM, currents only) and docs/VALIDATION.md §1 lead-time table.
def make_validation() -> None:
    regions = [  # (label, n, median skill)
        ("Kuroshio extension", 4, 0.558),
        ("US East shelf", 11, 0.313),
        ("Gulf Stream", 29, 0.277),
        ("N. Atlantic Drift", 13, 0.247),
        ("Agulhas Current", 3, 0.071),
        ("California Current", 15, -0.273),
    ]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.6, 2.75),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.42},
    )

    # (a) median skill by region
    labels = [r[0] for r in regions][::-1]
    n = [r[1] for r in regions][::-1]
    skill = [r[2] for r in regions][::-1]
    y = np.arange(len(labels))
    colors = [TEAL if s >= 0 else RUST for s in skill]
    a.axvline(0, color="#9C9585", lw=0.6)
    a.axvline(0.225, color=OCHRE, lw=0.7, ls=(0, (4, 2)), zorder=1)
    a.text(0.235, -0.72, "pooled median 0.23", fontsize=6.2, color=OCHRE, va="center")
    for yi, s, c in zip(y, skill, colors):
        a.plot([0, s], [yi, yi], color=c, lw=0.8, alpha=0.55, zorder=2)
        a.plot(s, yi, "o", ms=5.2, mfc=c, mec=PAPER, mew=0.5, zorder=3)
    a.set_yticks(y)
    a.set_yticklabels([f"{lb} ({nn})" for lb, nn in zip(labels, n)], fontsize=7.0)
    a.set_xlim(-0.42, 0.68)
    a.set_ylim(-1.0, len(labels) - 0.4)
    a.set_xlabel("median forecast skill (24 h)", fontsize=7.4, labelpad=2)
    a.set_title("(a)  Skill by sea area", fontsize=8.2, loc="left", pad=4)
    a.grid(axis="x", color="#E4DECF", lw=0.4)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.tick_params(length=2, width=0.45, labelsize=7.0)

    # (b) lead-time decay
    hours = [24, 48, 72]
    lead = [
        ("Kuroshio ext. (n=4)", [0.558, 0.639, 0.681], TEAL, "-"),
        ("US East Shelf (n=11)", [0.313, 0.082, -0.016], RUST, "-"),
        ("Gulf Stream (n=29)", [0.277, 0.131, -0.078], NAVY, "-"),
    ]
    b.axvspan(24, 48, color="#3F7C78", alpha=0.08, lw=0, zorder=0)
    b.axhline(0, color="#9C9585", lw=0.6, zorder=1)
    for label, ys, color, ls in lead:
        b.plot(
            hours,
            ys,
            ls=ls,
            color=color,
            lw=1.1,
            marker="o",
            ms=3.6,
            mfc="white",
            mec=color,
            mew=0.9,
            label=label,
            zorder=3,
        )
    b.text(
        36,
        0.74,
        "operational window",
        fontsize=6.2,
        color="#4F807B",
        ha="center",
        style="italic",
    )
    b.set_xlim(18, 78)
    b.set_ylim(-0.16, 0.86)
    b.set_xticks(hours)
    b.set_xticklabels(["24", "48", "72"])
    b.set_xlabel("forecast lead time (h)", fontsize=7.4, labelpad=2)
    b.set_ylabel("median forecast skill", fontsize=7.4, labelpad=2)
    b.set_title("(b)  Skill decay with lead time", fontsize=8.2, loc="left", pad=4)
    b.legend(
        frameon=False,
        fontsize=6.4,
        handlelength=1.6,
        handletextpad=0.5,
        labelspacing=0.3,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.02),
    )
    b.grid(axis="y", color="#E4DECF", lw=0.4)
    b.set_axisbelow(True)
    for side in ("top", "right"):
        b.spines[side].set_visible(False)
    b.tick_params(length=2, width=0.45, labelsize=7.0)
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.23, top=0.88)
    _save(fig, "fig_validation.png")


# --------------------------------------------------------------- windage ---
# Source: pipeline_output/windage_sweep_report.md — 6 seas x 6 windage levels,
# 24 h, ERA5 wind, median skill; pooled row at the bottom of that report.
def make_windage() -> None:
    windage = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    rows = [
        ("Kuroshio ext. (n=4)", [0.557, 0.501, 0.446, 0.331, 0.217, -0.014], "#2F6E7A"),
        ("Gulf Stream (n=29)", [0.287, 0.265, 0.250, 0.215, 0.073, -0.260], "#26456E"),
        (
            "North Atlantic (n=13)",
            [0.249, 0.290, 0.317, 0.312, 0.120, -0.491],
            "#7A5C8E",
        ),
        ("Agulhas (n=3)", [0.068, 0.013, -0.042, -0.146, -0.200, -0.170], "#A8812F"),
        ("US East Shelf (n=11)", [0.302, 0.266, 0.231, 0.196, 0.192, 0.057], "#A5493A"),
        (
            "California (n=15)",
            [-0.271, -0.379, -0.655, -1.323, -1.995, -3.579],
            "#6F6A5E",
        ),
    ]
    pooled = [0.224, 0.225, 0.178, 0.003, -0.083, -0.423]

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.axhline(0, color="#9C9585", lw=0.6, zorder=1)
    for label, ys, color in rows:
        ax.plot(
            windage,
            ys,
            color=color,
            lw=0.85,
            alpha=0.85,
            marker="o",
            ms=2.4,
            mfc=color,
            mec=PAPER,
            mew=0.35,
            label=label,
            zorder=2,
        )
    ax.plot(
        windage,
        pooled,
        color=INK,
        lw=1.8,
        marker="s",
        ms=3.2,
        mfc=INK,
        mec=PAPER,
        mew=0.5,
        label="pooled (n=75)",
        zorder=4,
    )
    ax.axvspan(0.0, 0.5, color="#3F7C78", alpha=0.08, lw=0)
    ax.set_ylim(-4.0, 0.78)
    ax.set_xlim(-0.15, 5.35)
    ax.set_xticks(windage)
    ax.set_xticklabels(["0", "0.5", "1", "2", "3", "5"])
    ax.set_xlabel("windage (% of 10 m wind speed)", fontsize=7.4, labelpad=2)
    ax.set_ylabel("median forecast skill (24 h)", fontsize=7.4, labelpad=2)
    ax.grid(axis="y", color="#E4DECF", lw=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.45, labelsize=7.0)
    ax.legend(
        frameon=False,
        fontsize=6.2,
        ncols=2,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=0.9,
        labelspacing=0.28,
        loc="lower left",
    )
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.19, top=0.97)
    _save(fig, "fig_windage.png")


# -------------------------------------------------------------- beaching ---
# Source: pipeline_output/beaching_validation_report.md — 12 OSPAR beaches,
# Southern North Sea 2024, 1200 particles advected 336 h; Spearman rho = -0.113
# (p = 0.727).  The figure makes the honest negative result legible.
def make_beaching() -> None:
    beaches = [
        ("NL004", 27, 158),
        ("DE001", 12, 226),
        ("DE008", 12, 16),
        ("NL001", 10, 340),
        ("DE005", 8, 10),
        ("DE003", 7, 133),
        ("DE009", 6, 68),
        ("DE002", 4, 83),
        ("NL002", 4, 123),
        ("NL003", 4, 56),
        ("DE007", 2, 362),
        ("DE006", 0, 201),
    ]
    fig, ax = plt.subplots(figsize=(4.1, 3.0))
    xs = np.array([b[1] for b in beaches], dtype=float)
    ys = np.array([b[2] for b in beaches], dtype=float)
    ax.axhline(ys.mean(), color="#D8D1BF", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.plot(xs, ys, "o", ms=6.4, mfc=NAVY, mec=PAPER, mew=0.8, alpha=0.9, zorder=3)
    offsets = {"NL003": (7, -8), "NL002": (6, 4), "DE009": (5, 4), "DE002": (6, 3)}
    for name, x, y in beaches:
        ax.annotate(
            name,
            (x, y),
            xytext=offsets.get(name, (5, 2)),
            textcoords="offset points",
            fontsize=6.0,
            color=MUTED,
        )
    ax.annotate(
        "ρ = −0.11   p = 0.73 (n = 12)",
        xy=(0.985, 0.97),
        xycoords="axes fraction",
        fontsize=6.8,
        color=RUST,
        va="top",
        ha="right",
    )
    ax.annotate(
        "not significant: a uniform offshore\nsource cannot rank the observed\n"
        "beach-litter stock",
        xy=(0.985, 0.885),
        xycoords="axes fraction",
        fontsize=5.9,
        color=MUTED,
        va="top",
        ha="right",
        linespacing=1.4,
    )
    ax.set_xlim(-1.4, 30)
    ax.set_ylim(-12, 402)
    ax.set_xlabel("modelled particles beached (of 1 200)", fontsize=7.2, labelpad=2)
    ax.set_ylabel("observed plastic items / 100 m", fontsize=7.2, labelpad=2)
    ax.grid(color="#E4DECF", lw=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.45, labelsize=7.0)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.20, top=0.96)
    _save(fig, "fig_beaching.png")


FIGURES = {
    "banner": make_banner,
    "architecture": make_architecture,
    "validation": make_validation,
    "windage": make_windage,
    "beaching": make_beaching,
}


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        FIGURES[name]()
