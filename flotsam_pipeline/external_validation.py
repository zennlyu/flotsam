"""
external_validation — 用漂流浮标轨迹验证漂移预测
===================================================

解析解基准 (benchmark.py) 验证内核数学正确性; 本模块验证**整条预测栈在
真实海洋中的精度**: 从浮标释放点出发跑预测, 与浮标实际漂移轨迹对比.

核心指标 (漂移预测文献标准):
    separation_distance(t) = |预测位置(t) - 观测位置(t)|  (km)
    skill(t) = 1 - separation / baseline
    baseline = 浮标实际漂移距离 (即"预测=原地不动"的朴素基线)
    skill > 0 = 优于不动; skill → 1 = 完美命中

数据源 (可插拔, 同一 DrifterTrack 契约):
    - ErddapDrifterSource: NOAA/AOML 全球漂流浮标计划 (GDP) 6h 插值质控
      数据, ERDDAP tabledap. 需网络且端点可达 (部分网络环境被 WAF 拦截).
    - SyntheticDrifterSource: 合成孪生实验 — 用同一内核 + 独立随机种子 +
      微扰 forcing 生成"真实"轨迹. 离线可复现, 验证管线接线与评分机制,
      并给出真实浮标可用前的精度基线.

运行:
    python -m flotsam_pipeline.external_validation [--source synthetic|erddap]
输出: pipeline_output/validation_report.md
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

WEB_DEMO_DIR = Path(__file__).parent.parent / "web_demo"
if str(WEB_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DEMO_DIR))

from numpy_advector import CurrentField2D, advect_2d  # noqa: E402

AOML_ERDDAP = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.json"
)


# ============================================================
# 数据契约
# ============================================================
@dataclass
class DrifterTrack:
    """一条漂流浮标轨迹."""

    drifter_id: str
    time: np.ndarray  # unix seconds, 升序
    lon: np.ndarray  # 度
    lat: np.ndarray  # 度
    meta: dict = field(default_factory=dict)

    @property
    def t_start(self) -> float:
        return float(self.time[0])

    @property
    def t_end(self) -> float:
        return float(self.time[-1])

    def position_at(self, t: float) -> tuple[float, float]:
        """线性插值取时刻 t 的位置 (lon, lat)."""
        lon = float(np.interp(t, self.time, self.lon))
        lat = float(np.interp(t, self.time, self.lat))
        return lon, lat


@dataclass
class ValidationResult:
    """单条浮标的验证结果."""

    drifter_id: str
    forecast_h: float
    separation_km: float  # 预测 vs 观测的分离距离
    baseline_km: float  # 朴素基线 (原地不动) 的误差 = 实际漂移距离
    skill: float  # 1 - separation/baseline
    predicted: tuple[float, float]  # (lon, lat)
    observed: tuple[float, float]


# ============================================================
# 评分
# ============================================================
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(2 * R * np.arcsin(np.sqrt(a)))


def score_prediction(
    track: DrifterTrack,
    predicted: tuple[float, float],
    forecast_h: float,
) -> ValidationResult:
    """分离距离 + 技巧评分.

    baseline = 浮标在 forecast_h 内的实际漂移距离 (预测"原地不动"的误差),
    skill = 1 - separation / baseline. baseline 为 0 (浮标没动) 时
    skill 定义为 1 - separation (km 惩罚).
    """
    t_eval = track.t_start + forecast_h * 3600
    t_eval = min(t_eval, track.t_end)
    obs_lon, obs_lat = track.position_at(t_eval)
    sep = haversine_km(obs_lat, obs_lon, predicted[1], predicted[0])
    base = haversine_km(track.lat[0], track.lon[0], obs_lat, obs_lon)
    if base > 1e-6:
        skill = 1.0 - sep / base
    else:
        skill = 1.0 - sep
    return ValidationResult(
        drifter_id=track.drifter_id,
        forecast_h=forecast_h,
        separation_km=sep,
        baseline_km=base,
        skill=skill,
        predicted=predicted,
        observed=(obs_lon, obs_lat),
    )


# ============================================================
# 预测: 从释放点出发的单粒子确定性预测
# ============================================================
def predict_endpoint(
    field: CurrentField2D,
    lon0: float,
    lat0: float,
    t_start: float,
    duration_h: float,
    wind_uv_fn=None,
    windage: float = 0.0,
    stokes_uv_fn=None,
    dt_s: float = 1800.0,
) -> tuple[float, float]:
    """单粒子确定性漂移预测 → 终点 (lon, lat). 无扩散 (预测取期望轨迹)."""
    n_steps = int(duration_h * 3600 / dt_s)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", np.array([lon0], dtype=np.float64)),
            "lat": ("p_id", np.array([lat0], dtype=np.float64)),
            "release_date": (
                "p_id",
                np.array([pd.Timestamp(t_start, unit="s").to_datetime64()]),
            ),
        },
        coords={"p_id": np.array([0], dtype=np.int64)},
    )
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=t_start,
        dt=dt_s,
        num_timesteps=n_steps,
        save_every=n_steps,
        advection_scheme="taylor2",
        eddy_diffusivity=0.0,  # 确定性预测: 无随机扩散
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
        stokes_uv_fn=stokes_uv_fn,
    )
    return float(out.lon.values[0, -1]), float(out.lat.values[0, -1])


# ============================================================
# 数据源 1: 合成孪生实验 (离线可复现)
# ============================================================
def make_synthetic_drifters(
    field: CurrentField2D,
    n_drifters: int = 8,
    duration_h: float = 48.0,
    lon_range: tuple[float, float] = (121.5, 123.5),
    lat_range: tuple[float, float] = (30.0, 32.5),
    wind_uv_fn=None,
    windage: float = 0.02,
    eddy_diffusivity: float = 10.0,
    seed: int = 77,
) -> list[DrifterTrack]:
    """用同一内核 + 独立种子 + 扩散生成"真实"浮标轨迹 (孪生实验).

    验证场景: 预测用确定性轨迹 (无扩散), "真实"含随机扩散与独立 RNG —
    模拟真实世界中模型无法捕捉的次网格过程. 分离距离的下界即扩散散布.
    """
    rng = np.random.default_rng(seed)
    start_unix = float(field.time[0])
    tracks = []
    n_steps = int(duration_h * 3600 / 1800.0)
    save_every = 4  # 每 2h 存一个点

    lons = rng.uniform(*lon_range, n_drifters)
    lats = rng.uniform(*lat_range, n_drifters)
    # 只保留海里的释放点
    in_ocean = field.in_ocean_2d(lons, lats)
    lons, lats = lons[in_ocean], lats[in_ocean]
    n = len(lons)
    if n == 0:
        return []

    p0 = xr.Dataset(
        {
            "lon": ("p_id", lons.astype(np.float64)),
            "lat": ("p_id", lats.astype(np.float64)),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(start_unix, unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=start_unix,
        dt=1800.0,
        num_timesteps=n_steps,
        save_every=save_every,
        advection_scheme="taylor2",
        eddy_diffusivity=eddy_diffusivity,
        seed=seed + 1000,  # 独立种子 — 预测端不知道这个随机实现
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )
    times = start_unix + np.arange(out.lon.shape[1]) * 1800.0 * save_every
    for i in range(n):
        ok = ~np.isnan(out.lon.values[i])
        if ok.sum() < 3:
            continue
        tracks.append(
            DrifterTrack(
                drifter_id=f"twin-{i:03d}",
                time=times[ok],
                lon=out.lon.values[i][ok],
                lat=out.lat.values[i][ok],
                meta={"synthetic": True},
            )
        )
    return tracks


# ============================================================
# 数据源 2: 真实 GDP 浮标 (ERDDAP)
# ============================================================
def fetch_gdp_drifters(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    start_unix: float,
    end_unix: float,
    min_track_points: int = 20,
    timeout_s: float = 60.0,
    url: str = AOML_ERDDAP,
) -> list[DrifterTrack]:
    """从 AOML GDP ERDDAP 拉取区域 + 时间窗内的浮标轨迹.

    time 为 days since 1970-01-01 (GDP 约定). 按浮标 ID 分组为轨迹.

    Raises:
        RuntimeError: 网络不可用 (部分网络环境 WAF 拦截 ERDDAP 查询)
    """
    import json
    import urllib.request

    d0 = start_unix / 86400.0
    d1 = end_unix / 86400.0
    q = (
        "ID,time,latitude,longitude"
        f"&latitude>=({lat_min})&latitude<=({lat_max})"
        f"&longitude>=({lon_min})&longitude<=({lon_max})"
        f"&time>=({d0:.1f})&time<=({d1:.1f})"
    )
    full_url = f"{url}?{q}"
    try:
        with urllib.request.urlopen(full_url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"GDP ERDDAP 查询失败: {e}") from e

    rows = payload.get("table", {}).get("rows", [])
    if not rows:
        return []

    # 按 ID 分组
    by_id: dict[str, list] = {}
    for r in rows:
        by_id.setdefault(str(r[0]), []).append(r)

    tracks = []
    for did, pts in by_id.items():
        pts.sort(key=lambda r: r[1])
        t = np.array([p[1] * 86400.0 for p in pts])  # days → unix
        lat = np.array([p[2] for p in pts], dtype=np.float64)
        lon = np.array([p[3] for p in pts], dtype=np.float64)
        ok = np.isfinite(lat) & np.isfinite(lon)
        t, lat, lon = t[ok], lat[ok], lon[ok]
        if len(t) >= min_track_points:
            tracks.append(
                DrifterTrack(drifter_id=did, time=t, lon=lon, lat=lat, meta={"source": "GDP"})
            )
    return tracks


# ============================================================
# 验证编排
# ============================================================
def validate_against_drifters(
    field: CurrentField2D,
    tracks: list[DrifterTrack],
    forecast_h: float = 24.0,
    wind_uv_fn=None,
    windage: float = 0.02,
    stokes_uv_fn=None,
) -> list[ValidationResult]:
    """对每条浮标: 从释放点跑预测 → 与 forecast_h 后的实际位置对比."""
    results = []
    for track in tracks:
        if track.t_end - track.t_start < forecast_h * 3600:
            continue  # 轨迹不够长
        try:
            pred = predict_endpoint(
                field,
                track.lon[0],
                track.lat[0],
                track.t_start,
                forecast_h,
                wind_uv_fn=wind_uv_fn,
                windage=windage,
                stokes_uv_fn=stokes_uv_fn,
            )
        except Exception:  # noqa: BLE001 - 单条失败不影响整体
            continue
        if not (np.isfinite(pred[0]) and np.isfinite(pred[1])):
            continue
        results.append(score_prediction(track, pred, forecast_h))
    return results


def render_validation_report(
    results: list[ValidationResult],
    source_name: str,
    region: str = "",
) -> str:
    """验证结果 → markdown 报告."""
    lines = [
        "# 漂移预测外部验证报告",
        "",
        f"> 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        f" ｜ 数据源：{source_name} ｜ 区域：{region or '—'}",
        "",
    ]
    if not results:
        lines.append("**无有效验证样本** (浮标轨迹不足或预测失败)")
        return "\n".join(lines)

    seps = np.array([r.separation_km for r in results])
    skills = np.array([r.skill for r in results])
    lines += [
        "## 汇总",
        "",
        f"- 验证浮标数：**{len(results)}**",
        f"- 平均分离距离：**{seps.mean():.1f} km**（中位 {np.median(seps):.1f} km）",
        f"- 平均技巧评分：**{skills.mean():.3f}**（>0 优于不动基线, 1=完美）",
        f"- 技巧 > 0 的比例：{(skills > 0).mean() * 100:.0f}%",
        "",
        "## 逐浮标明细",
        "",
        "| 浮标 | 预报时长 | 分离距离 (km) | 基线 (km) | 技巧 |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x.skill):
        lines.append(
            f"| {r.drifter_id} | {r.forecast_h:.0f}h | {r.separation_km:.1f} "
            f"| {r.baseline_km:.1f} | {r.skill:.3f} |"
        )
    lines += [
        "",
        "---",
        "*技巧评分 = 1 − 分离距离/实际漂移距离; 基线为'预测原地不动'的误差.*",
    ]
    return "\n".join(lines)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="漂移预测外部验证")
    parser.add_argument(
        "--source",
        choices=["synthetic", "erddap"],
        default="synthetic",
        help="浮标数据源: synthetic=合成孪生(离线), erddap=真实GDP浮标(需网络)",
    )
    parser.add_argument("--forecast-h", type=float, default=24.0)
    args = parser.parse_args()

    from .hycom_currents import load_current_field

    print("=" * 60)
    print("Flotsam 漂移预测外部验证")
    print("=" * 60)

    bbox = (121.0, 125.0, 29.5, 33.0)
    field, current_source = load_current_field(
        source="hycom",
        bbox=bbox,
        duration_h=96.0,
        cache_dir=Path(__file__).parent.parent / "simulation_output" / "hycom_cache",
        verbose=True,
    )
    start_unix = float(field.time[0])
    print(f"[0] 流场 ({current_source}): 起始 {np.datetime64(int(start_unix), 's')}")

    if args.source == "synthetic":
        tracks = make_synthetic_drifters(field, n_drifters=12, duration_h=48.0)
        source_name = "合成孪生实验 (同内核+独立种子+扩散)"
    else:
        try:
            tracks = fetch_gdp_drifters(
                *bbox, start_unix - 3 * 86400, start_unix + 3 * 86400
            )
            source_name = "NOAA/AOML GDP 真实浮标"
        except RuntimeError as e:
            print(f"[warn] GDP 浮标不可用 ({e}), 降级合成孪生")
            tracks = make_synthetic_drifters(field, n_drifters=12, duration_h=48.0)
            source_name = "合成孪生实验 (GDP 不可用降级)"
    print(f"[1] 浮标轨迹: {len(tracks)} 条 ({source_name})")

    results = validate_against_drifters(
        field, tracks, forecast_h=args.forecast_h
    )
    print(f"[2] 有效验证: {len(results)} 条")
    for r in results:
        print(
            f"    {r.drifter_id}: 分离 {r.separation_km:.1f} km, "
            f"基线 {r.baseline_km:.1f} km, 技巧 {r.skill:.3f}"
        )

    if results:
        seps = np.array([r.separation_km for r in results])
        skills = np.array([r.skill for r in results])
        print(
            f"[3] 平均分离 {seps.mean():.1f} km, 平均技巧 {skills.mean():.3f}"
        )

    out_dir = Path(__file__).parent.parent / "pipeline_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_validation_report(results, source_name, "长江口—杭州湾")
    (out_dir / "validation_report.md").write_text(md, encoding="utf-8")
    print(f"[4] 报告: {out_dir / 'validation_report.md'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
