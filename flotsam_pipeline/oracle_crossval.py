"""
oracle_crossval — 独立后端交叉验证骨架 (AH4)
==============================================

目的: 用**另一个独立实现**的粒子追踪器在同一流场上积分同源释放点,
量化 Flotsam numpy 内核的积分器/插值实现误差. 这是
`docs/ecosystem_evaluation.md` P0 "Parcels 验证 oracle" 的落地.

两种模式:

1. **dt-convergence (离线, 始终可用)** — 同一内核以 dt 与 dt/n 两次
   积分同一组带抖动初始位置的无扩散粒子, 终点分离即时间离散化误差.
   Taylor-2 在光滑场上应呈二阶收敛 (加密 3x 分离显著缩小).

2. **parcels (需 pip install parcels)** — 从 CurrentField2D 存储的
   网格数组重建 xarray Dataset -> parcels FieldSet -> AdvectionRK4
   积分同源粒子. RK4 阶数高于本内核的 Taylor-2, 作为参考解.
   探针实测 (12 h, 50 粒子, 合成场): dt=1800 s 中位分离
   0.09-0.12 km; dt=600 s 收敛到 0.02-0.04 km.

诚实边界:
- 本模块度量的是**实现一致性** (scheme + 插值), 不是物理正确性;
  物理技巧仍以 GDP 浮标验证战役为准;
- 合成场上的分离数值不能直接外推到真实流场 (涡旋/急流处会更大);
- parcels 桥接要求场为规则 A-grid、无 NaN 陆地掩码的合成/对齐数据;
  含陆地的真实 HYCOM 场需先做海洋掩码对齐 (后续 Wave).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

_EARTH_RADIUS_KM = 6371.0088


def integrate_endpoints(
    field,
    release: tuple[float, float],
    t0: float,
    duration_h: float,
    dt_s: float,
    n_particles: int = 50,
    seed: int = 42,
    jitter_km: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """单源释放 n 个无扩散粒子, 返回终点 (lon, lat) 数组.

    初始位置共享一组由 seed 决定的高斯抖动 (jitter_km 量级),
    保证不同积分器/步长比较时起点严格一致, 分离不含初始差异.
    无扩散/windage/Stokes -> 轨迹确定论, 可复现.
    """
    from numpy_advector import advect_2d

    rng = np.random.default_rng(seed)
    dlon = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)
    dlat = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)
    num_steps = max(1, int(round(duration_h * 3600.0 / dt_s)))
    p0 = xr.Dataset(
        {
            "lon": ("p_id", release[0] + dlon),
            "lat": ("p_id", release[1] + dlat),
            "release_date": (
                "p_id",
                np.full(n_particles, pd.Timestamp(t0, unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n_particles, dtype=np.int64)},
    )
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=t0,
        dt=dt_s,
        num_timesteps=num_steps,
        save_every=num_steps,
        advection_scheme="taylor2",
        seed=seed,
    )
    return out.lon.values[:, -1], out.lat.values[:, -1]


def separation_km(
    lon_a: np.ndarray,
    lat_a: np.ndarray,
    lon_b: np.ndarray,
    lat_b: np.ndarray,
) -> np.ndarray:
    """逐粒子大圆距离 (km), 输入为度."""
    la1, lo1, la2, lo2 = (
        np.deg2rad(np.asarray(a, dtype=np.float64))
        for a in (lat_a, lon_a, lat_b, lon_b)
    )
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(
        np.sqrt(
            np.sin((la2 - la1) / 2.0) ** 2
            + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2.0) ** 2
        )
    )


# ---------------------------------------------------------------- parcels


def parcels_available() -> bool:
    """检测 parcels 是否可导入 (不触发任何网络/编译)."""
    try:
        import parcels  # noqa: F401

        return True
    except ImportError:
        return False


def parcels_endpoints(
    field,
    release: tuple[float, float],
    t0: float,
    duration_h: float,
    dt_s: float,
    n_particles: int = 50,
    seed: int = 42,
    jitter_km: float = 0.1,
):
    """用 Parcels AdvectionRK4 积分同源粒子 (参考解).

    从 CurrentField2D 的存储数组重建规则 A-grid FieldSet.
    与 integrate_endpoints 共享同一抖动起点序列 (同 seed 同公式),
    分离为纯积分器/插值实现差异.

    Raises:
        ImportError: parcels 未安装 (调用方应降级 dt-convergence 模式).
    """
    import parcels

    rng = np.random.default_rng(seed)
    dlon = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)
    dlat = rng.normal(0.0, jitter_km / 1000.0 / 1.11, n_particles)

    ds = xr.Dataset(
        {
            "U": (("time", "lat", "lon"), field.U),
            "V": (("time", "lat", "lon"), field.V),
        },
        coords={
            "time": pd.to_datetime(field.time, unit="s").values,
            "lat": field.lat,
            "lon": field.lon,
        },
    )
    fset = parcels.FieldSet.from_xarray_dataset(
        ds,
        {"U": "U", "V": "V"},
        dimensions={"time": "time", "lat": "lat", "lon": "lon"},
    )
    pset = parcels.ParticleSet.from_list(
        fieldset=fset,
        pclass=parcels.ScipyParticle,
        lon=(release[0] + dlon).tolist(),
        lat=(release[1] + dlat).tolist(),
        time=[pd.Timestamp(t0, unit="s").to_datetime64()] * n_particles,
    )
    # RK4 参考解; 场时间窗须覆盖整个积分时段 (越窗抛 TimeExtrapolationError)
    pset.execute(
        parcels.AdvectionRK4,
        runtime=pd.Timedelta(hours=duration_h),
        dt=pd.Timedelta(seconds=dt_s),
    )
    return np.asarray(pset.lon), np.asarray(pset.lat)


def run_oracle_check(
    field,
    release: tuple[float, float],
    t0: float | None = None,
    duration_h: float = 12.0,
    dt_s: float = 1800.0,
    refinement: int = 3,
    n_particles: int = 50,
    seed: int = 42,
    backend: str = "auto",
) -> dict:
    """顶层入口: 跑交叉验证, 返回机器可读结果 dict.

    backend="auto": parcels 可导入则跨模型对照, 否则降级
    dt-convergence (meta.backend_note 如实标注实际路径).
    backend="parcels": 强制 parcels, 未安装抛 ImportError.
    backend="dt-convergence": 只跑离线收敛模式.

    Returns keys: mode / separations_km_median / separations_km_max /
    n_refinement / n_particles / meta{backend_note, honest_boundary}.
    """
    if t0 is None:
        t0 = float(pd.Timestamp("2024-06-01").timestamp())

    use_parcels = (
        backend == "parcels" or (backend == "auto" and parcels_available())
    )
    if backend == "parcels" and not parcels_available():
        raise ImportError("backend='parcels' 但 parcels 未安装")

    lon_c, lat_c = integrate_endpoints(
        field, release, t0, duration_h, dt_s, n_particles=n_particles, seed=seed
    )

    if use_parcels:
        lon_r, lat_r = parcels_endpoints(
            field, release, t0, duration_h, dt_s,
            n_particles=n_particles, seed=seed,
        )
        mode = "parcels-crossmodel"
        note = (
            "reference = Parcels AdvectionRK4 (independent implementation); "
            "separation is scheme+interpolation implementation difference"
        )
    else:
        lon_r, lat_r = integrate_endpoints(
            field, release, t0, duration_h, dt_s / float(refinement),
            n_particles=n_particles, seed=seed,
        )
        mode = "dt-convergence"
        note = (
            f"reference = same kernel at dt/{refinement}; install "
            f"`pip install parcels` for the true cross-model oracle"
        )

    sep = separation_km(lon_c, lat_c, lon_r, lat_r)
    finite = sep[np.isfinite(sep)]
    return {
        "mode": mode,
        "n_refinement": refinement,
        "n_particles": n_particles,
        "duration_h": duration_h,
        "dt_s": dt_s,
        "separation_km_median": float(np.median(finite)) if len(finite) else float("nan"),
        "separation_km_max": float(np.max(finite)) if len(finite) else float("nan"),
        "meta": {
            "backend_note": note,
            "honest_boundary": (
                "measures implementation consistency (scheme+interpolation), "
                "not physics skill; synthetic-field numbers do not transfer "
                "to real eddy/jet fields"
            ),
        },
    }
