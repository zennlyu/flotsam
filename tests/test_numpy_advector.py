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

sys.path.insert(0, str(Path(__file__).parent.parent / "web_demo"))

from numpy_advector import (  # noqa: E402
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
