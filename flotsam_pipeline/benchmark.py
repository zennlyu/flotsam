"""
benchmark — 漂移预测标准验证基准
==================================

用解析解已知的标准流场验证 advect_2d 内核 + 概率场预测的精度,
产出可复现、社区可核验的评分报告 (ROADMAP Phase 4 benchmark 项).

标准案例 (每个都有封闭解析解):
    1. uniform_flow    均匀流 → 位移 = u·T, v·T (平流精度)
    2. circular_flow   刚体旋转 → 半径守恒 (曲线轨迹精度)
    3. pure_diffusion  静水 + 扩散 → σ² = 2KT (扩散精度)
    4. windage_drift   均匀流 + 恒定风 → 位移 = (u + windage·u_w)·T
    5. stokes_drift    均匀流 + 恒定 Stokes → 位移 = (u + u_s)·T
    6. batched_release 分批释放 → 晚释放粒子位移更短 (时变释放正确性)

运行:
    python -m flotsam_pipeline.benchmark
输出: 各案例指标 + PASS/FAIL 评分表 (markdown)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import CurrentField2D, advect_2d  # noqa: E402

START = np.datetime64("2000-01-01")
START_S = float(START.astype("datetime64[s]").astype(np.float64))


def _make_field(u_fn, v_fn, lon=(120, 125, 51), lat=(29, 34, 51), n_time=5):
    """构造合成流场 CurrentField2D. u_fn/v_fn: fn(lon_grid, lat_grid) -> 2D."""
    lon = np.linspace(*lon)
    lat = np.linspace(*lat)
    LON, LAT = np.meshgrid(lon, lat)
    U = u_fn(LON, LAT)
    V = v_fn(LON, LAT)
    times = pd.date_range("2000-01-01", periods=n_time, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], n_time, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], n_time, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def _release(lons, lats, release_times=None):
    n = len(lons)
    if release_times is None:
        rd = np.full(n, START.astype("datetime64[s]"))
    else:
        rd = (
            pd.to_datetime(np.asarray(release_times), unit="s")
            .to_numpy()
            .astype("datetime64[s]")
        )
    return xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": ("p_id", rd),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )


def _km_per_deg_lat():
    return 111.32


def case_uniform_flow():
    """均匀流: 位移应精确等于 u·T, v·T."""
    u0, v0 = 0.3, 0.1  # m/s
    field = _make_field(
        lambda LON, LAT: np.full_like(LON, u0), lambda LON, LAT: np.full_like(LAT, v0)
    )
    T = 24 * 3600  # 24h
    dt = 1800.0
    n_steps = int(T / dt)
    p0 = _release([122.0] * 50, [31.0] * 50)
    out = advect_2d(
        field, p0, START_S, dt, n_steps, save_every=n_steps, eddy_diffusivity=0.0
    )
    # 解析位移 (度)
    dlon = u0 * T / (_km_per_deg_lat() * 1e3 * np.cos(np.deg2rad(31.0)))
    dlat = v0 * T / (_km_per_deg_lat() * 1e3)
    err_lon = (
        np.abs(out.lon.values[:, -1] - (122.0 + dlon))
        * _km_per_deg_lat()
        * np.cos(np.deg2rad(31.0))
    )
    err_lat = np.abs(out.lat.values[:, -1] - (31.0 + dlat)) * _km_per_deg_lat()
    err_km = float(np.hypot(err_lon, err_lat).max())
    return {
        "name": "uniform_flow",
        "metric": "max position error",
        "value": err_km,
        "unit": "km",
        "threshold": 0.5,
        "pass": err_km < 0.5,
    }


def case_circular_flow():
    """刚体旋转: 粒子半径应守恒."""
    xc, yc, omega = 122.5, 31.5, 2 * np.pi / (5 * 24 * 3600)  # 5 天一圈
    km_lon = _km_per_deg_lat() * np.cos(np.deg2rad(yc))

    def u_fn(LON, LAT):
        return -omega * (LAT - yc) * _km_per_deg_lat() * 1e3  # m/s

    def v_fn(LON, LAT):
        return omega * (LON - xc) * km_lon * 1e3

    field = _make_field(u_fn, v_fn)
    r0_km = 50.0
    n = 36
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lons = xc + (r0_km / km_lon) * np.cos(theta)
    lats = yc + (r0_km / _km_per_deg_lat()) * np.sin(theta)
    T = 2.5 * 24 * 3600  # 半圈
    dt = 900.0
    n_steps = int(T / dt)
    p0 = _release(lons, lats)
    out = advect_2d(
        field, p0, START_S, dt, n_steps, save_every=n_steps, eddy_diffusivity=0.0
    )
    flon, flat = out.lon.values[:, -1], out.lat.values[:, -1]
    r_final = np.hypot((flon - xc) * km_lon, (flat - yc) * _km_per_deg_lat())
    rel_err = float(np.abs(r_final - r0_km).mean() / r0_km * 100)
    return {
        "name": "circular_flow",
        "metric": "mean radius drift",
        "value": rel_err,
        "unit": "%",
        "threshold": 5.0,
        "pass": rel_err < 5.0,
    }


def case_pure_diffusion():
    """静水 + 扩散: 散布 σ² = 2KT."""
    K = 50.0  # m²/s (放大以便短时可见)
    field = _make_field(
        lambda LON, LAT: np.zeros_like(LON), lambda LON, LAT: np.zeros_like(LAT)
    )
    T = 12 * 3600
    dt = 600.0
    n_steps = int(T / dt)
    n = 2000
    p0 = _release(np.full(n, 122.5), np.full(n, 31.5))
    out = advect_2d(
        field, p0, START_S, dt, n_steps, save_every=n_steps, eddy_diffusivity=K, seed=7
    )
    flon, flat = out.lon.values[:, -1], out.lat.values[:, -1]
    km_lon = _km_per_deg_lat() * np.cos(np.deg2rad(31.5))
    dx = (flon - 122.5) * km_lon * 1e3  # m
    dy = (flat - 31.5) * _km_per_deg_lat() * 1e3
    sigma_measured = float(np.sqrt((dx**2 + dy**2).mean() / 2))  # 每维 σ
    sigma_theory = float(np.sqrt(2 * K * T))
    rel_err = abs(sigma_measured - sigma_theory) / sigma_theory * 100
    return {
        "name": "pure_diffusion",
        "metric": "σ error vs √(2KT)",
        "value": rel_err,
        "unit": "%",
        "threshold": 15.0,
        "pass": rel_err < 15.0,
    }


def case_windage_drift():
    """均匀流 + 恒定风: 位移 = (u + windage·u_w)·T."""
    u0, windage, u_wind = 0.2, 0.03, 8.0
    field = _make_field(
        lambda LON, LAT: np.full_like(LON, u0), lambda LON, LAT: np.zeros_like(LAT)
    )

    def wind_fn(lat, lon, t):
        return np.full_like(np.atleast_1d(lat), u_wind), np.zeros_like(
            np.atleast_1d(lat)
        )

    T = 12 * 3600
    dt = 900.0
    n_steps = int(T / dt)
    p0 = _release([122.0] * 30, [31.0] * 30)
    out = advect_2d(
        field,
        p0,
        START_S,
        dt,
        n_steps,
        save_every=n_steps,
        eddy_diffusivity=0.0,
        windage=windage,
        wind_uv_fn=wind_fn,
    )
    u_eff = u0 + windage * u_wind
    dlon = u_eff * T / (_km_per_deg_lat() * 1e3 * np.cos(np.deg2rad(31.0)))
    err_km = float(
        (
            np.abs(out.lon.values[:, -1] - (122.0 + dlon))
            * _km_per_deg_lat()
            * np.cos(np.deg2rad(31.0))
        ).max()
    )
    return {
        "name": "windage_drift",
        "metric": "max position error",
        "value": err_km,
        "unit": "km",
        "threshold": 0.5,
        "pass": err_km < 0.5,
    }


def case_stokes_drift():
    """均匀流 + 恒定 Stokes: 位移 = (u + u_s)·T."""
    u0, u_stokes = 0.2, 0.05
    field = _make_field(
        lambda LON, LAT: np.full_like(LON, u0), lambda LON, LAT: np.zeros_like(LAT)
    )

    def stokes_fn(lat, lon, t):
        return np.full_like(np.atleast_1d(lat), u_stokes), np.zeros_like(
            np.atleast_1d(lat)
        )

    T = 12 * 3600
    dt = 900.0
    n_steps = int(T / dt)
    p0 = _release([122.0] * 30, [31.0] * 30)
    out = advect_2d(
        field,
        p0,
        START_S,
        dt,
        n_steps,
        save_every=n_steps,
        eddy_diffusivity=0.0,
        stokes_uv_fn=stokes_fn,
    )
    u_eff = u0 + u_stokes
    dlon = u_eff * T / (_km_per_deg_lat() * 1e3 * np.cos(np.deg2rad(31.0)))
    err_km = float(
        (
            np.abs(out.lon.values[:, -1] - (122.0 + dlon))
            * _km_per_deg_lat()
            * np.cos(np.deg2rad(31.0))
        ).max()
    )
    return {
        "name": "stokes_drift",
        "metric": "max position error",
        "value": err_km,
        "unit": "km",
        "threshold": 0.5,
        "pass": err_km < 0.5,
    }


def case_batched_release():
    """分批释放: 晚释放粒子位移应更短 (时变释放正确性)."""
    u0 = 0.3
    field = _make_field(
        lambda LON, LAT: np.full_like(LON, u0), lambda LON, LAT: np.zeros_like(LAT)
    )
    T = 12 * 3600
    dt = 900.0
    n_steps = int(T / dt)
    # 一半粒子 t=0 释放, 一半 t=6h 释放
    n = 40
    rel = np.concatenate(
        [np.full(n // 2, START_S), np.full(n // 2, START_S + 6 * 3600)]
    )
    p0 = _release(np.full(n, 122.0), np.full(n, 31.0), release_times=rel)
    out = advect_2d(
        field, p0, START_S, dt, n_steps, save_every=n_steps, eddy_diffusivity=0.0
    )
    disp = (
        (out.lon.values[:, -1] - 122.0) * _km_per_deg_lat() * np.cos(np.deg2rad(31.0))
    )
    early, late = disp[: n // 2].mean(), disp[n // 2 :].mean()
    # 晚释放应少走约一半 (6h vs 12h)
    ratio = late / early if early > 0 else 0
    ok = 0.35 < ratio < 0.65  # 期望 ~0.5
    return {
        "name": "batched_release",
        "metric": "late/early displacement ratio",
        "value": ratio,
        "unit": "(expect ~0.5)",
        "threshold": 0.65,
        "pass": ok,
    }


CASES = [
    case_uniform_flow,
    case_circular_flow,
    case_pure_diffusion,
    case_windage_drift,
    case_stokes_drift,
    case_batched_release,
]


def run_benchmark() -> list[dict]:
    """运行全部标准案例, 返回评分列表."""
    results = []
    for case in CASES:
        try:
            results.append(case())
        except Exception as e:  # noqa: BLE001
            results.append(
                {
                    "name": case.__name__.replace("case_", ""),
                    "metric": "ERROR",
                    "value": str(e)[:60],
                    "unit": "",
                    "threshold": 0,
                    "pass": False,
                }
            )
    return results


def render_scorecard(results: list[dict]) -> str:
    """评分表 → markdown."""
    lines = [
        "# Flotsam 漂移预测验证基准",
        "",
        f"> 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} ｜ 内核：numpy_advector (Taylor-2)",
        "",
        "| 案例 | 指标 | 数值 | 阈值 | 结果 |",
        "|---|---|---|---|---|",
    ]
    n_pass = 0
    for r in results:
        status = "✅ PASS" if r["pass"] else "❌ FAIL"
        n_pass += int(r["pass"])
        val = (
            f"{r['value']:.4f}"
            if isinstance(r["value"], (int, float))
            else str(r["value"])
        )
        lines.append(
            f"| {r['name']} | {r['metric']} | {val} {r['unit']} | {r['threshold']} | {status} |"
        )
    lines += ["", f"**总分: {n_pass}/{len(results)} 通过**", ""]
    return "\n".join(lines)


def main():
    print("=" * 60)
    print("Flotsam 漂移预测验证基准")
    print("=" * 60)
    results = run_benchmark()
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        val = (
            f"{r['value']:.4f}"
            if isinstance(r["value"], (int, float))
            else str(r["value"])
        )
        print(f"  [{status}] {r['name']}: {r['metric']} = {val} {r['unit']}")
    n_pass = sum(r["pass"] for r in results)
    print("=" * 60)
    print(f"总分: {n_pass}/{len(results)} 通过")
    print("=" * 60)

    # 写评分报告
    out_dir = Path(__file__).parent.parent / "pipeline_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_scorecard(results)
    (out_dir / "benchmark_scorecard.md").write_text(md, encoding="utf-8")
    print(f"评分报告: {out_dir / 'benchmark_scorecard.md'}")


if __name__ == "__main__":
    main()
