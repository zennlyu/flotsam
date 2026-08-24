"""
preflight — 区域预检: 校验区域定义 + 探测数据源可用性
======================================================

在跑完整管线前快速回答两个问题:
1. 区域定义合法吗? (bbox/源/基地的几何一致性)
2. 各数据源现在可用吗? (HYCOM/ERA5/Stokes/降水/ECCO)

用法:
    python -m flotsam_pipeline.run_pipeline --region pearl --check

数据源探测是轻量级的 (短时间窗/小范围拉取), 失败不影响判定 —
管线本身对每个源都有降级路径, 预检只是提前告知.
"""

from __future__ import annotations

import time
from pathlib import Path

from .regions import RegionSpec

REPO_ROOT = Path(__file__).parent.parent


def validate_region(region: RegionSpec) -> list[str]:
    """校验区域定义的几何一致性.

    Returns:
        错误信息列表 (空 = 合法)
    """
    errors = []
    lon_min, lon_max, lat_min, lat_max = region.bbox
    if not (-180 <= lon_min < lon_max <= 180):
        errors.append(f"bbox 经度范围非法: [{lon_min}, {lon_max}]")
    if not (-90 <= lat_min < lat_max <= 90):
        errors.append(f"bbox 纬度范围非法: [{lat_min}, {lat_max}]")
    if not region.sources:
        errors.append("至少需要一个释放源")
    for s in region.sources:
        if not (lon_min <= s.lon <= lon_max and lat_min <= s.lat <= lat_max):
            errors.append(f"源 {s.label!r} ({s.lon}, {s.lat}) 不在 bbox 内")
        if s.n_particles <= 0:
            errors.append(f"源 {s.label!r}: n_particles 必须 > 0")
        if s.strength <= 0:
            errors.append(f"源 {s.label!r}: strength 必须 > 0")
    if not (
        lon_min <= region.base_lon <= lon_max and lat_min <= region.base_lat <= lat_max
    ):
        errors.append(f"基地 ({region.base_lon}, {region.base_lat}) 不在 bbox 内")
    return errors


def _probe(fn) -> tuple[bool, str]:
    """执行一个探测函数, 捕获异常, 返回 (ok, 描述). fn 返回描述字符串."""
    t0 = time.time()
    try:
        detail = fn()
        return True, f"{detail} ({time.time() - t0:.1f}s)"
    except Exception as e:  # noqa: BLE001 - 探测失败是预期内的结果
        return False, f"{type(e).__name__}: {e}"


def preflight_region(region: RegionSpec) -> bool:
    """对一个区域做完整预检, 打印结果.

    Returns:
        True = 区域定义合法且至少一个流场源可用 (管线可跑)
    """
    print("=" * 60)
    print(f"区域预检 — {region.name} ({region.key})")
    print("=" * 60)

    # ---- 1. 区域定义 ----
    errors = validate_region(region)
    if errors:
        print("[定义] ✗ 区域定义非法:")
        for e in errors:
            print(f"    - {e}")
        return False
    lon_min, lon_max, lat_min, lat_max = region.bbox
    print(
        f"[定义] ✓ bbox [{lon_min:.2f},{lon_max:.2f}]×[{lat_min:.2f},{lat_max:.2f}], "
        f"{len(region.sources)} 个源, 基地 ({region.base_lon:.2f}, {region.base_lat:.2f})"
    )

    now = time.time()
    clon, clat = region.center
    results: dict[str, tuple[bool, str]] = {}

    # ---- 2. 流场: HYCOM (近实时) ----
    from .hycom_currents import fetch_hycom_currents

    def probe_hycom():
        fetch_hycom_currents(
            lon_min, lon_max, lat_min, lat_max, duration_h=3.0, use_cache=False
        )
        return "HYCOM 1/12° 可达"

    results["流场 HYCOM"] = _probe(probe_hycom)

    # ---- 3. 流场: ECCO (离线回退) ----
    ecco_nc = REPO_ROOT / "simulation_output" / "aligned_currents_2d.nc"
    results["流场 ECCO (离线)"] = (
        ecco_nc.exists(),
        str(ecco_nc) if ecco_nc.exists() else "未找到 aligned_currents_2d.nc",
    )

    # ---- 4. 风场: ERA5 (Open-Meteo) ----
    # get_wind_uv_fn 失败会静默降级气候态, 所以看返回的 source 判定
    from .wind import get_wind_uv_fn

    def probe_era5():
        _, src = get_wind_uv_fn(clat, clon, now, now + 6 * 3600, source="era5")
        if src != "era5":
            raise RuntimeError(f"ERA5 不可用, 降级为 {src}")
        return "ERA5 可达"

    results["风场 ERA5"] = _probe(probe_era5)

    # ---- 5. Stokes: Open-Meteo Marine ----
    from .stokes_drift import fetch_stokes_drift

    def probe_stokes():
        fetch_stokes_drift(
            clat, clon, now, now + 6 * 3600, radius_deg=0.5, step_deg=0.5
        )
        return "Marine 波浪可达"

    results["Stokes 波浪"] = _probe(probe_stokes)

    # ---- 6. 降水: Open-Meteo ----
    from .river_forcing import fetch_precipitation

    def probe_precip():
        fetch_precipitation(clat, clon, now - 24 * 3600, now)
        return "降水数据可达"

    results["河流降水"] = _probe(probe_precip)

    # ---- 汇总 ----
    print("-" * 60)
    currents_ok = False
    for name, (ok, detail) in results.items():
        mark = "✓" if ok else "✗"
        print(f"[{name}] {mark} {detail}")
        if name.startswith("流场") and ok:
            currents_ok = True

    print("-" * 60)
    if currents_ok:
        print("✅ 预检通过: 区域定义合法, 至少一个流场源可用, 管线可运行")
        degraded = [n for n, (ok, _) in results.items() if not ok]
        if degraded:
            print(f"   (以下源不可用, 管线将自动降级: {', '.join(degraded)})")
    else:
        print("❌ 预检失败: 无可用流场源 (HYCOM 不可达且无 ECCO 离线文件)")
    return currents_ok
