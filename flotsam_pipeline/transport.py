"""transport — move particle sets with the drift kernel (single implementation).

The recovery stack, the siting planner and the validation twins each needed the
same three primitives and each grew its own copy: build a particle dataset,
integrate it with `numpy_advector.advect_2d` at zero diffusion, and fall back
to the last valid fix for particles that beached or left the domain. The
sampling rule (density-weighted choice + half-cell jitter) was duplicated too,
with a comment in `recovery._sample_posterior` admitting it copied
`drone_simulator.GroundTruthField.from_probability_field`.

They live here now. The three callers keep their domain-specific adapters
(`(lon, lat)` tuples vs stacked endpoints vs a distribution object); the
numerics are written once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .numpy_advector import advect_2d

__all__ = ["advect_particles", "last_finite", "sample_density"]


def advect_particles(
    field,
    lons,
    lats,
    t_start: float,
    horizon_h: float,
    *,
    dt: float = 1800.0,
    windage: float = 0.0,
    wind_uv_fn=None,
    trajectories: bool = False,
):
    """Deterministic (zero-diffusivity) forward advection of a particle set.

    Args:
        field: `CurrentField2D` (the only kernel implementation).
        lons, lats: (n,) release positions in degrees.
        t_start: release time (unix seconds).
        horizon_h: integration horizon in hours.
        dt: integration step (s).
        windage: windage coefficient applied by the kernel.
        wind_uv_fn: optional wind function `fn(lat, lon, t) -> (u, v)`.
        trajectories: True -> full (n, T) track (interception is a process
            metric: passing within the radius at any time counts); False ->
            endpoints only (n, 1), which is all the siting/planning paths need.

    Returns:
        (lon, lat) arrays as emitted by the kernel: (n, T) or (n, 1).
    """
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    n = len(lons)
    p0 = xr.Dataset(
        {
            "lon": ("p_id", lons),
            "lat": ("p_id", lats),
            "release_date": (
                "p_id",
                np.full(n, pd.Timestamp(int(t_start), unit="s").to_datetime64()),
            ),
        },
        coords={"p_id": np.arange(n, dtype=np.int64)},
    )
    num_steps = max(1, int(horizon_h * 3600 / dt))
    out = advect_2d(
        field=field,
        p0=p0,
        start_time=float(t_start),
        dt=dt,
        num_timesteps=num_steps,
        save_every=1 if trajectories else num_steps,
        eddy_diffusivity=0.0,  # 确定性输运; 扩散展宽由捕获半径扫描吸收
        seed=0,
        windage=windage,
        wind_uv_fn=wind_uv_fn,
    )
    return out.lon.values, out.lat.values


def last_finite(lon_arr, lat_arr, fallback_lon=None, fallback_lat=None):
    """Endpoints of an (n, T) track, NaN/beached particles fall back to the
    last valid fix (or to the release position when the whole track is NaN).

    Returns:
        (end_lon, end_lat), each of shape (n,).
    """
    lon_arr = np.asarray(lon_arr)
    lat_arr = np.asarray(lat_arr)
    n = lon_arr.shape[0]
    end_lon = np.empty(n)
    end_lat = np.empty(n)
    for i in range(n):
        lo, la = float(lon_arr[i, -1]), float(lat_arr[i, -1])
        if np.isnan(lo) or np.isnan(la):
            valid = ~np.isnan(lon_arr[i]) & ~np.isnan(lat_arr[i])
            if valid.any():
                j = int(np.where(valid)[0][-1])
                lo, la = float(lon_arr[i, j]), float(lat_arr[i, j])
            else:
                if fallback_lon is None or fallback_lat is None:
                    raise ValueError(
                        "track fully NaN and no fallback position was provided"
                    )
                lo, la = float(fallback_lon[i]), float(fallback_lat[i])
        end_lon[i], end_lat[i] = lo, la
    return end_lon, end_lat


def sample_density(density, lon_axis, lat_axis, n_particles: int, seed: int, res=None):
    """Draw particles from a 2-D density field on a lon/lat grid.

    Density-weighted choice of cells, then uniform jitter within ±half a cell.
    Callers that sample a prior (`GroundTruthField.from_probability_field`) and
    a posterior (`recovery._sample_posterior`) must use the same rule, otherwise
    the twin experiment compares two sampling schemes instead of two fields.

    Args:
        density: (nlat, nlon) non-negative weights.
        lon_axis, lat_axis: cell-centre coordinates (degrees).
        n_particles: sample size.
        seed: RNG seed (deterministic per call).
        res: cell size (deg); defaults to the median lon spacing, then 0.1.

    Returns:
        (lons, lats) of shape (n_particles,). Empty density -> the caller's
        "nothing to sample" signal is a zero sum, so an all-zero field raises.
    """
    flat = np.asarray(density, dtype=np.float64).ravel()
    total = float(flat.sum())
    if total <= 0:
        raise ValueError("density field is empty (sum == 0)")
    lon_axis = np.asarray(lon_axis, dtype=np.float64)
    lat_axis = np.asarray(lat_axis, dtype=np.float64)
    if res is None and len(lon_axis) > 1:
        res = float(np.median(np.diff(lon_axis)))
    res = float(res) if res else 0.1
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), size=n_particles, p=flat / total)
    yi, xi = np.divmod(idx, len(lon_axis))
    lons = lon_axis[xi] + rng.uniform(-res / 2, res / 2, n_particles)
    lats = lat_axis[yi] + rng.uniform(-res / 2, res / 2, n_particles)
    return lons, lats
