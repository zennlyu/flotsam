"""pipeline 测试共用的合成数据构造器 (从 test_pipeline.py 拆出)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from flotsam_pipeline.evolution import ProbabilityEvolution, save_evolution_nc
from flotsam_pipeline.models import (
    DistributionField,
    Observation,
    ProbabilityField,
    ReleaseSource,
)
from flotsam_pipeline.external_validation import ValidationResult
from flotsam_pipeline.numpy_advector import CurrentField2D

START = np.datetime64("2000-01-01")
START_S = START.astype("datetime64[s]").astype(np.float64)


def make_current_field(u_const=0.3, v_const=0.1):
    """合成均匀流场 (0.3 m/s 东 + 0.1 m/s 北)."""
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    U = np.full((len(lat), len(lon)), u_const)
    V = np.full_like(U, v_const)
    times = pd.date_range("2000-01-01", periods=5, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], 5, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], 5, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def make_prob_field():
    """手工构造一个小概率场 (不跑粒子)."""
    lon = np.linspace(121, 124, 31)
    lat = np.linspace(30, 33, 31)
    prob = np.zeros((31, 31))
    prob[15, 15] = 0.5  # 主热点
    prob[16, 15] = 0.2
    prob[5, 25] = 0.3  # 次热点 (远处)
    prob /= prob.sum()
    return ProbabilityField(
        lon=lon, lat=lat, prob=prob, uncertainty=np.zeros_like(prob)
    )


def _make_pdf_run_dir(
    tmp_path, with_evolution=True, with_field=True, with_recovery_zones=True
):
    """构造一个含全部汇报输入的最小运行目录."""
    import json

    import xarray as xr

    d = tmp_path / "pdf-run"
    d.mkdir(parents=True)
    manifest = {
        "schema": "flotsam.run-manifest/v1",
        "region": {"key": "pdf", "name": "PDF测试海域", "bbox": [121, 123, 31, 33]},
        "forcing": {"current_source": "hycom", "wind_source": "era5"},
        "sources": [{"label": "河口A", "lon": 121.5, "lat": 31.5}],
        "summary": {
            "total_estimated": 100.0,
            "total_detected": 90,
            "n_observations": 20,
            "n_sorties": 2,
            "n_drones": 2,
            "total_distance_km": 250.0,
            "coverage_percent": 95.0,
            "n_rounds": 3,
        },
        "hotspots": [
            {"rank": 1, "lon": 122.0, "lat": 32.0, "density": 0.4, "confidence": 0.8},
            {"rank": 2, "lon": 121.8, "lat": 31.8, "density": 0.2, "confidence": 0.8},
        ],
        "wind_windows": [
            {"t_start": START_S, "t_end": START_S + 86400, "max_wind_ms": 5.0},
        ],
        "sorties": [
            {
                "drone_id": 0,
                "t_start": START_S,
                "t_end": START_S + 3600,
                "duration_h": 1.0,
                "distance_km": 120.0,
                "n_waypoints": 5,
                "n_observations": 12,
            },
        ],
        "observations": [],
    }
    (d / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    lon = np.linspace(121, 123, 21)
    lat = np.linspace(31, 33, 21)
    if with_field:
        density = np.zeros((21, 21))
        density[10, 10] = 0.5
        density[12, 8] = 0.2
        conf = np.full((21, 21), 0.3)
        conf[10, 10] = 0.8
        ds = xr.Dataset(
            {
                "plastic_density": (["lat", "lon"], density),
                "confidence": (["lat", "lon"], conf),
            },
            coords={"lon": lon, "lat": lat},
        )
        ds.to_netcdf(d / "distribution_field.nc")

    (d / "recovery_plan.json").write_text(
        json.dumps(
            {
                "schema": "flotsam.recovery-plan/v1",
                "region": "PDF测试海域",
                "n_zones": 1 if with_recovery_zones else 0,
                "confirmed_mass_fraction": 0.7 if with_recovery_zones else 0.0,
                "zones": (
                    [
                        {
                            "zone_id": 0,
                            "lon": 122.0,
                            "lat": 32.0,
                            "mass_fraction": 0.7,
                            "confidence": 0.8,
                            "n_cells": 3,
                            "intercept_lon": 122.3,
                            "intercept_lat": 32.0,
                            "drift_km": 15.0,
                            "horizon_h": 24.0,
                        }
                    ]
                    if with_recovery_zones
                    else []
                ),
                "meta": {},
            }
        ),
        encoding="utf-8",
    )

    if with_evolution:
        from flotsam_pipeline.evolution import ProbabilityEvolution, save_evolution_nc

        prob = np.zeros((2, 21, 21))
        prob[0, 10, 10] = 1.0
        prob[1, 11, 11] = 1.0
        evo = ProbabilityEvolution(
            lon=lon,
            lat=lat,
            time_h=np.array([6.0, 12.0]),
            prob=prob,
            meta={"duration_h": 12.0, "slice_h": 6.0},
        )
        save_evolution_nc(evo, d / "evolution.nc", region_name="PDF测试海域")
    return d


def _sample_observations():
    """三条乱序观测 (回放后应按时间升序)."""
    return [
        Observation(
            t=START_S + 3600, lon=122.5, lat=31.2, count=5, confidence=0.9, drone_id=0
        ),
        Observation(
            t=START_S + 1800, lon=122.1, lat=31.0, count=2, confidence=0.7, drone_id=1
        ),
        Observation(
            t=START_S + 5400, lon=122.8, lat=31.5, count=8, confidence=1.0, drone_id=0
        ),
    ]


def coast_field(u_const: float = 0.05, n_periods: int = 3):
    """合成海岸流场: lon>123 视为陆地 (NaN), 其余为常量东向流.

    四个归趋测试类 (class_fate / dynamic_basins / fate_stats / …) 原先各写
    一份完全相同的 _coast_field; 改为共用这一个. 陆地格用 NaN 表达
    ("最近格是陆地" 的内核语义), 不是 0 值.
    """
    lon = np.linspace(120, 125, 51)
    lat = np.linspace(29, 34, 51)
    u = np.full((len(lat), len(lon)), u_const)
    v = np.zeros_like(u)
    land = lon > 123.0
    u[:, land] = np.nan
    v[:, land] = np.nan
    times = pd.date_range("2000-01-01", periods=n_periods, freq="D").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(u[:, :, None], n_periods, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(v[:, :, None], n_periods, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def uniform_field(u: float = 0.10, n_hours: int = 48):
    """合成均匀东向流场 (61x41 网格, 2024-06-01 起逐小时) — 拖伞/深海战役测试共用."""
    lon = np.linspace(120.0, 126.0, 61)
    lat = np.linspace(29.0, 33.0, 41)
    times = pd.date_range("2024-06-01", periods=n_hours, freq="h").values
    lon_grid, _ = np.meshgrid(lon, lat)
    shape = np.repeat(lon_grid[:, :, None], n_hours, axis=2)
    ds = xr.Dataset(
        {
            "U": (("lat", "lon", "time"), np.full_like(shape, u)),
            "V": (("lat", "lon", "time"), np.zeros_like(shape)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def distribution_field(lon, lat, confidence: float = 0.1, meta=None):
    """单格质量的极简后验场 (逐格归趋/同化测试共用)."""
    nlat, nlon = len(lat), len(lon)
    density = np.zeros((nlat, nlon))
    density[nlat // 2, nlon // 2] = 1.0
    return DistributionField(
        lon=lon,
        lat=lat,
        density=density,
        confidence=np.full((nlat, nlon), confidence),
        meta=meta or {},
    )


def validation_result(drifter_id, skill: float, separation_km: float = 10.0):
    """单条浮标对照结果 (技能评分测试共用)."""
    return ValidationResult(
        drifter_id=drifter_id,
        forecast_h=24.0,
        separation_km=separation_km,
        baseline_km=20.0,
        skill=skill,
        predicted=(122.0, 31.0),
        observed=(122.1, 31.0),
    )


def recovery_twin_kwargs():
    """回收孪生实验的公共参数集 (BS/BN 两波次测试共用)."""
    return dict(
        region_key="yangtze",
        duration_h=24.0,
        rounds=3,
        n_drones=4,
        horizon_h=12.0,
        radii_km=(10.0,),
        n_truth=8000,
        n_random=20,
        truth_source_offset_deg=(0.3, -0.2),
        exploration=True,
        false_alarm_robust_explore=True,
        return_artifacts=True,
        verbose=False,
    )


def sample_current_field(tmp_path, monkeypatch):
    """生成合成样例场并设为 ECCO 入口, 返回 (区域 bbox 内) 的 CurrentField2D.

    两个验证波次的测试原先各写一份 (一个类方法 + 一个模块函数), 逐字相同.
    """
    from flotsam_pipeline.hycom_currents import load_current_field
    from flotsam_pipeline.regions import get_region
    from flotsam_pipeline.sample_data import generate_sample_data

    sample_nc = tmp_path / "sample.nc"
    generate_sample_data(sample_nc, verbose=False)
    monkeypatch.setenv("FLOTSAM_ECCO_NC", str(sample_nc))
    region = get_region("yangtze")
    field, _ = load_current_field(source="ecco", bbox=region.bbox)
    return field


def patch_targets():
    """双假设区块场: dist + (2, 10, 10) 假设栈 + 全水掩码 (A/B 相距 ~55km)."""
    lon = np.round(np.arange(121.0, 122.0, 0.1), 6)
    lat = np.round(np.arange(30.0, 31.0, 0.1), 6)
    dist = distribution_field(lon, lat, confidence=0.1)
    stack = np.zeros((2, 10, 10))
    for yi, xi in [(2, 2), (2, 3), (3, 2), (3, 3)]:
        stack[0, yi, xi] = 1.0
    for yi, xi in [(7, 7), (7, 8), (8, 7), (8, 8)]:
        stack[1, yi, xi] = 1.0
    water = np.ones((10, 10), dtype=bool)
    return dist, stack, water
