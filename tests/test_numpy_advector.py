"""Tests for the GPU-free NumPy port of the ADVECT 2D kernel.

Covers: coordinate transforms, RNG, uniform-flow advection, circular-flow
radius conservation (Taylor2 vs Euler), no-beaching boundaries, eddy
diffusion, determinism, and release-date handling.

These tests require no OpenCL runtime and no data files.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent.parent))

from flotsam_pipeline.numpy_advector import (  # noqa: E402
    CurrentField2D,
    XorshiftRNG,
    advect_2d,
    constrain_longitude,
    degrees_lat_to_meters,
    degrees_lon_to_meters,
    meters_to_degrees_lat,
    meters_to_degrees_lon,
)

START = np.datetime64("2000-01-01")
START_S = START.astype("datetime64[s]").astype(np.float64)


# ============================================================
# helpers
# ============================================================
def make_field(U, V, lon, lat, n_time=2):
    """Build a CurrentField2D from 2D U/V arrays (lat, lon)."""
    times = pd.date_range("2000-01-01", periods=n_time, freq="h").values
    ds = xr.Dataset(
        {
            "U": (["lat", "lon", "time"], np.repeat(U[:, :, None], n_time, axis=2)),
            "V": (["lat", "lon", "time"], np.repeat(V[:, :, None], n_time, axis=2)),
        },
        coords={"lon": lon, "lat": lat, "time": times},
    )
    return CurrentField2D(ds)


def make_p0(lons, lats, release=None):
    n = len(lons)
    if release is None:
        release = [START] * n
    return xr.Dataset(
        {
            "lon": ("p_id", np.asarray(lons, dtype=np.float64)),
            "lat": ("p_id", np.asarray(lats, dtype=np.float64)),
            "release_date": ("p_id", np.asarray(release, dtype="datetime64[s]")),
        },
        coords={"p_id": np.arange(n)},
    )


def circular_field(nx=20):
    """Unit-magnitude counter-clockwise circular flow around the origin
    (same construction as the upstream OpenCL integration test)."""
    lon = np.linspace(-0.02, 0.02, nx * 2)
    lat = np.linspace(-0.01, 0.01, nx)
    LON, LAT = np.meshgrid(lon, lat)
    mag = np.sqrt(LON**2 + LAT**2)
    U = np.divide(-LAT, mag, out=np.zeros_like(LON), where=mag != 0)
    V = np.divide(LON, mag, out=np.zeros_like(LON), where=mag != 0)
    return make_field(U, V, lon, lat)


# ============================================================
# coordinate transforms (geography.cl port)
# ============================================================
class TestCoordinateTransforms:
    @pytest.mark.parametrize("lat", [-60.0, -1.0, 0.0, 23.5, 60.0])
    def test_lon_roundtrip(self, lat):
        lat_arr = np.array([lat])
        dx_deg = np.array([0.5])
        dx_m = degrees_lon_to_meters(dx_deg, lat_arr)
        back = meters_to_degrees_lon(dx_m, lat_arr)
        np.testing.assert_allclose(back, dx_deg, rtol=1e-10)

    @pytest.mark.parametrize("lat", [-60.0, 0.0, 60.0])
    def test_lat_roundtrip(self, lat):
        lat_arr = np.array([lat])
        dy_deg = np.array([0.5])
        dy_m = degrees_lat_to_meters(dy_deg, lat_arr)
        back = meters_to_degrees_lat(dy_m, lat_arr)
        np.testing.assert_allclose(back, dy_deg, rtol=1e-10)

    def test_one_degree_lon_at_equator_is_about_111km(self):
        m = degrees_lon_to_meters(np.array([1.0]), np.array([0.0]))[0]
        assert 110_000 < m < 112_000

    def test_constrain_longitude_wraps(self):
        lon = np.array([181.0, 360.0, 541.0, -181.0, 0.0, 180.0])
        out = constrain_longitude(lon)
        # Note: 180 maps to -180 (same meridian) — matches the upstream
        # OpenCL constrain_longitude_to_valid_domain behavior exactly.
        np.testing.assert_allclose(out, [-179.0, 0.0, -179.0, 179.0, 0.0, -180.0])


# ============================================================
# RNG (random.cl port)
# ============================================================
class TestXorshiftRNG:
    def test_deterministic_given_same_seed(self):
        a, b = XorshiftRNG(100, seed=7), XorshiftRNG(100, seed=7)
        for _ in range(10):
            np.testing.assert_array_equal(a.random(), b.random())

    def test_different_seeds_diverge(self):
        a, b = XorshiftRNG(100, seed=1), XorshiftRNG(100, seed=2)
        assert not np.allclose(a.random(), b.random())

    def test_uniform_in_unit_interval(self):
        r = XorshiftRNG(1000, seed=42)
        for _ in range(100):
            x = r.random()
            assert np.all(x >= 0) and np.all(x <= 1)

    def test_normal_moments(self):
        r = XorshiftRNG(200_000, seed=42)
        x = r.random_normal(0.0, 1.0)
        assert abs(x.mean()) < 0.02
        np.testing.assert_allclose(x.std(), 1.0, atol=0.05)


# ============================================================
# advection
# ============================================================
class TestUniformFlow:
    def test_eastward_drift(self):
        """Constant 0.5 m/s eastward flow → predictable zonal displacement."""
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        U = np.full((len(lat), len(lon)), 0.5)
        V = np.zeros_like(U)
        field = make_field(U, V, lon, lat)

        p0 = make_p0([5.0], [0.0])
        dt, n = 60.0, 100
        out = advect_2d(
            field,
            p0,
            START_S,
            dt=dt,
            num_timesteps=n,
            save_every=n,
            advection_scheme="taylor2",
        )

        expected_dx_m = 0.5 * dt * n  # 3000 m
        expected_dlon = meters_to_degrees_lon(
            np.array([expected_dx_m]), np.array([0.0])
        )[0]
        final_lon = out.lon.values[0, -1]
        np.testing.assert_allclose(final_lon, 5.0 + expected_dlon, rtol=1e-3)
        np.testing.assert_allclose(out.lat.values[0, -1], 0.0, atol=1e-12)

    def test_euler_and_taylor2_agree_in_uniform_flow(self):
        """In a spatially uniform, steady field both schemes are exact."""
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        U = np.full((len(lat), len(lon)), 0.3)
        V = np.full_like(U, -0.2)
        field = make_field(U, V, lon, lat)
        p0 = make_p0([5.0], [0.0])

        outs = [
            advect_2d(
                field,
                p0,
                START_S,
                dt=60.0,
                num_timesteps=50,
                save_every=50,
                advection_scheme=scheme,
            )
            for scheme in ("eulerian", "taylor2")
        ]
        np.testing.assert_allclose(outs[0].lon.values, outs[1].lon.values, rtol=1e-6)
        np.testing.assert_allclose(outs[0].lat.values, outs[1].lat.values, rtol=1e-6)


class TestCircularFlow:
    """NumPy analog of the upstream OpenCL test_circular_drift integration test."""

    def test_taylor2_stays_on_circle_euler_spirals_out(self):
        field = circular_field()
        initial_radius = 0.005
        p0 = make_p0([0.0], [initial_radius])

        dt, n = 30.0, 720  # 6 hours, same as upstream
        euler = advect_2d(
            field,
            p0,
            START_S,
            dt=dt,
            num_timesteps=n,
            save_every=1,
            advection_scheme="eulerian",
        )
        taylor = advect_2d(
            field,
            p0,
            START_S,
            dt=dt,
            num_timesteps=n,
            save_every=1,
            advection_scheme="taylor2",
        )

        r_taylor = np.sqrt(taylor.lon.values[0] ** 2 + taylor.lat.values[0] ** 2)
        r_euler = np.sqrt(euler.lon.values[0] ** 2 + euler.lat.values[0] ** 2)

        # Taylor2 conserves radius on average (upstream tolerance: 5%)
        np.testing.assert_allclose(r_taylor.mean(), initial_radius, rtol=0.05)
        # Euler spirals outward
        assert r_euler[-1] > initial_radius * 1.5


class TestNoBeaching:
    def test_particle_pushed_into_land_stays_in_ocean(self):
        """East half of the domain is land (NaN). A particle driven eastward
        must never end up on a land cell."""
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(0, 5, 11)
        U = np.full((len(lat), len(lon)), 1.0)
        V = np.zeros_like(U)
        U[:, lon > 5] = np.nan  # land east of lon=5
        V[:, lon > 5] = np.nan
        field = make_field(U, V, lon, lat)

        # start close to the coast so the particle actually reaches it
        p0 = make_p0([4.9], [2.5])
        out = advect_2d(
            field,
            p0,
            START_S,
            dt=300.0,
            num_timesteps=200,
            save_every=10,
            advection_scheme="taylor2",
        )

        final_lon = out.lon.values[0, -1]
        final_lat = out.lat.values[0, -1]
        assert field.in_ocean_2d(np.array([final_lon]), np.array([final_lat]))[0]
        # and it should have been stopped near the coastline, not teleported
        assert final_lon <= 5.5


class TestEddyDiffusion:
    def test_zero_diffusivity_gives_no_spread(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        field = make_field(np.zeros((21, 21)), np.zeros((21, 21)), lon, lat)
        p0 = make_p0([5.0] * 50, [0.0] * 50)
        out = advect_2d(
            field,
            p0,
            START_S,
            dt=60.0,
            num_timesteps=50,
            save_every=50,
            eddy_diffusivity=0.0,
        )
        np.testing.assert_allclose(out.lon.values[:, -1], 5.0, atol=1e-12)

    def test_diffusivity_spreads_ensemble(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        field = make_field(np.zeros((21, 21)), np.zeros((21, 21)), lon, lat)
        p0 = make_p0([5.0] * 200, [0.0] * 200)
        out = advect_2d(
            field,
            p0,
            START_S,
            dt=60.0,
            num_timesteps=100,
            save_every=100,
            eddy_diffusivity=50.0,
            seed=123,
        )
        final = out.lon.values[:, -1]
        assert final.std() > 0
        # ensemble center stays near the release point (unbiased walk)
        np.testing.assert_allclose(final.mean(), 5.0, atol=0.05)

    def test_same_seed_is_reproducible(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        field = make_field(np.zeros((21, 21)), np.zeros((21, 21)), lon, lat)
        p0 = make_p0([5.0] * 20, [0.0] * 20)
        kwargs = dict(num_timesteps=50, save_every=50, eddy_diffusivity=100.0, seed=999)
        a = advect_2d(field, p0, START_S, dt=60.0, **kwargs)
        b = advect_2d(field, p0, START_S, dt=60.0, **kwargs)
        np.testing.assert_array_equal(a.lon.values, b.lon.values)
        np.testing.assert_array_equal(a.lat.values, b.lat.values)


class TestReleaseDate:
    def test_unreleased_particle_does_not_move(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        U = np.full((21, 21), 0.5)
        field = make_field(U, np.zeros((21, 21)), lon, lat)
        # released after the simulation window ends
        late = START + np.timedelta64(1, "D")
        p0 = make_p0([5.0], [0.0], release=[late])
        out = advect_2d(
            field,
            p0,
            START_S,
            dt=60.0,
            num_timesteps=50,
            save_every=10,
        )
        np.testing.assert_allclose(out.lon.values[0], 5.0, atol=1e-12)
        np.testing.assert_allclose(out.lat.values[0], 0.0, atol=1e-12)


class TestInputValidation:
    def test_invalid_scheme_raises(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        field = make_field(np.zeros((21, 21)), np.zeros((21, 21)), lon, lat)
        p0 = make_p0([5.0], [0.0])
        with pytest.raises(ValueError):
            advect_2d(
                field,
                p0,
                START_S,
                dt=60.0,
                num_timesteps=1,
                save_every=1,
                advection_scheme="rk4",
            )

    def test_invalid_interpolation_raises(self):
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.zeros((21, 21, 2))),
                "V": (["lat", "lon", "time"], np.zeros((21, 21, 2))),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": pd.date_range("2000-01-01", periods=2, freq="h").values,
            },
        )
        with pytest.raises(ValueError):
            CurrentField2D(ds, interpolation="cubic")


# ============================================================
# bilinear interpolation (W1)
# ============================================================
class TestBilinearSampling:
    """NaN-aware bilinear space + linear time interpolation of sample_uv."""

    def test_uniform_field_exact(self):
        """Constant field: bilinear sampling is exact everywhere."""
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        field = make_field(np.full((21, 21), 0.5), np.full((21, 21), -0.3), lon, lat)
        x = np.array([2.37, 5.0, 9.99])
        y = np.array([-1.13, 0.0, 4.98])
        t = np.full(3, START_S)
        U, V = field.sample_uv(x, y, t)
        np.testing.assert_allclose(U, 0.5, atol=1e-12)
        np.testing.assert_allclose(V, -0.3, atol=1e-12)

    def test_linear_shear_field_exact(self):
        """u = a·lon + b is linear in space: bilinear reproduces it exactly."""
        lon = np.linspace(0, 10, 21)
        lat = np.linspace(-5, 5, 21)
        LON, LAT = np.meshgrid(lon, lat)
        U = 0.1 * LON + 0.05 * LAT - 0.2  # bilinear in (lon, lat)
        V = -0.02 * LON + 0.3
        field = make_field(U, V, lon, lat)
        x = np.array([1.23, 4.56, 7.89])
        y = np.array([-2.5, 0.7, 3.3])
        t = np.full(3, START_S)
        Us, Vs = field.sample_uv(x, y, t)
        np.testing.assert_allclose(Us, 0.1 * x + 0.05 * y - 0.2, atol=1e-10)
        np.testing.assert_allclose(Vs, -0.02 * x + 0.3, atol=1e-10)

    def test_time_interpolation_exact(self):
        """Linear-in-time field: midpoint sampling is exact."""
        lon = np.linspace(0, 10, 11)
        lat = np.linspace(-5, 5, 11)
        times = pd.date_range("2000-01-01", periods=2, freq="h").values
        U0 = np.full((11, 11), 1.0)
        U1 = np.full((11, 11), 3.0)  # linear ramp 1 → 3 over 1 h
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.stack([U0, U1], axis=2)),
                "V": (["lat", "lon", "time"], np.zeros((11, 11, 2))),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        x = np.array([5.0, 5.0, 5.0])
        y = np.zeros(3)
        t = np.array([START_S, START_S + 1800.0, START_S + 3600.0])
        U, _ = field.sample_uv(x, y, t)
        np.testing.assert_allclose(U, [1.0, 2.0, 3.0], atol=1e-12)

    def test_time_clamped_outside_range(self):
        """Times outside the field range clamp to the boundary values."""
        lon = np.linspace(0, 10, 11)
        lat = np.linspace(-5, 5, 11)
        times = pd.date_range("2000-01-01", periods=2, freq="h").values
        ds = xr.Dataset(
            {
                "U": (
                    ["lat", "lon", "time"],
                    np.stack([np.full((11, 11), 1.0), np.full((11, 11), 3.0)], axis=2),
                ),
                "V": (["lat", "lon", "time"], np.zeros((11, 11, 2))),
            },
            coords={"lon": lon, "lat": lat, "time": times},
        )
        field = CurrentField2D(ds)
        x = np.array([5.0, 5.0])
        y = np.zeros(2)
        t = np.array([START_S - 7200.0, START_S + 7200.0])
        U, _ = field.sample_uv(x, y, t)
        np.testing.assert_allclose(U, [1.0, 3.0], atol=1e-12)

    def test_nan_corner_renormalized(self):
        """A NaN corner must not dilute the result: weights renormalize over
        the valid corners only (coastline-aware sampling)."""
        lon = np.array([0.0, 1.0, 2.0])
        lat = np.array([0.0, 1.0, 2.0])
        # NaN at (lon=0, lat=1); everything else 4.0
        U = np.full((3, 3), 4.0)
        U[1, 0] = np.nan
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], U[:, :, None]),
                "V": (["lat", "lon", "time"], np.zeros((3, 3, 1))),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": np.array([START], dtype="datetime64[s]"),
            },
        )
        field = CurrentField2D(ds)
        # Sample at the center of the cell whose (lon=0, lat=1) corner is NaN:
        # corners (0,1)=NaN, (1,1)=4, (0,2)=4, (1,2)=4. With renormalization the
        # result is exactly 4.0; without it (naive sum) it would be 3.0.
        x = np.array([0.5])
        y = np.array([1.5])
        t = np.array([START_S])
        Uout, _ = field.sample_uv(x, y, t)
        np.testing.assert_allclose(Uout, [4.0], atol=1e-12)

    def test_all_nan_returns_zero(self):
        """All-NaN neighborhood → NaN → zero_nans → 0 (upstream semantics)."""
        lon = np.array([0.0, 1.0, 2.0])
        lat = np.array([0.0, 1.0, 2.0])
        U = np.full((3, 3), np.nan)
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], U[:, :, None]),
                "V": (["lat", "lon", "time"], np.zeros((3, 3, 1))),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": np.array([START], dtype="datetime64[s]"),
            },
        )
        field = CurrentField2D(ds)
        Uout, Vout = field.sample_uv(
            np.array([1.0]), np.array([1.0]), np.array([START_S])
        )
        np.testing.assert_allclose(Uout, [0.0])
        np.testing.assert_allclose(Vout, [0.0])

    def test_circular_longitude_wrap(self):
        """Sampling across the ±180° seam on a circular grid is continuous."""
        # circular grid: lon = [-180, -90, 0, 90] with spacing 90 wraps to -180
        lon = np.array([-180.0, -90.0, 0.0, 90.0])
        lat = np.array([-1.0, 0.0, 1.0])
        # u = 1 at lon=-180, u = 3 at lon=-90 → midpoint lon=-135 → 2.0
        U = np.tile(np.array([1.0, 3.0, 1.0, 3.0]), (3, 1))
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], U[:, :, None]),
                "V": (["lat", "lon", "time"], np.zeros((3, 4, 1))),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": np.array([START], dtype="datetime64[s]"),
            },
        )
        field = CurrentField2D(ds)
        assert field.x_is_circular
        # x=90.5: 0.5° east of lon=90 (u=3), cell wraps toward lon=-180 (u=1)
        # x=179.5: 0.5° west of the seam, close to lon=-180 (u=1)
        x = np.array([90.5, 179.5])
        y = np.zeros(2)
        t = np.full(2, START_S)
        Uout, _ = field.sample_uv(x, y, t)
        np.testing.assert_allclose(Uout[0], 3.0 + (1.0 - 3.0) * 0.5 / 90.0, atol=1e-12)
        np.testing.assert_allclose(Uout[1], 1.0 + (3.0 - 1.0) * 0.5 / 90.0, atol=1e-12)

    def test_bilinear_beats_nearest_in_shear(self):
        """In a linear shear field sampled off-grid, bilinear is exact while
        nearest-neighbor carries up to half-a-cell error (A/B comparison)."""
        lon = np.linspace(0, 10, 11)  # 1° cells
        lat = np.linspace(-5, 5, 11)
        LON, LAT = np.meshgrid(lon, lat)
        U = 0.2 * LON  # strong zonal gradient
        V = np.zeros_like(U)
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], U[:, :, None]),
                "V": (["lat", "lon", "time"], V[:, :, None]),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": np.array([START], dtype="datetime64[s]"),
            },
        )
        bil = CurrentField2D(ds, interpolation="bilinear")
        near = CurrentField2D(ds, interpolation="nearest")
        x = np.array([2.49, 5.01, 7.51])  # deliberately off-grid
        y = np.zeros(3)
        t = np.full(3, START_S)
        Ub, _ = bil.sample_uv(x, y, t)
        Un, _ = near.sample_uv(x, y, t)
        truth = 0.2 * x
        np.testing.assert_allclose(Ub, truth, atol=1e-10)  # bilinear exact
        assert np.max(np.abs(Un - truth)) > 0.05  # nearest has real error

    def test_circular_flow_radius_bilinear_vs_nearest(self):
        """Taylor2 on the circular field: bilinear radius drift ≤ nearest."""

        def run(interp):
            field = circular_field()
            field.interpolation = interp
            p0 = make_p0([0.0], [0.005])
            out = advect_2d(
                field,
                p0,
                START_S,
                dt=60.0,
                num_timesteps=200,
                save_every=200,
                advection_scheme="taylor2",
            )
            return np.hypot(out.lon.values[0, -1], out.lat.values[0, -1])

        r_bil = run("bilinear")
        r_near = run("nearest")
        # both conserve radius reasonably; bilinear must not be worse
        assert abs(r_bil - 0.005) <= abs(r_near - 0.005) + 1e-6

    def test_single_time_step_field(self):
        """A field with a single time slice still samples (no time interp)."""
        lon = np.linspace(0, 10, 11)
        lat = np.linspace(-5, 5, 11)
        ds = xr.Dataset(
            {
                "U": (["lat", "lon", "time"], np.full((11, 11, 1), 0.7)),
                "V": (["lat", "lon", "time"], np.zeros((11, 11, 1))),
            },
            coords={
                "lon": lon,
                "lat": lat,
                "time": np.array([START], dtype="datetime64[s]"),
            },
        )
        field = CurrentField2D(ds)
        U, _ = field.sample_uv(np.array([3.3]), np.array([1.1]), np.array([START_S]))
        np.testing.assert_allclose(U, [0.7], atol=1e-12)
