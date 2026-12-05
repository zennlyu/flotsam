# RFC 0001: Weather Data API

- **Status**: Accepted (retroactive — documents the shipped v0.1+ design)
- **Date**: 2026-08-16
- **Author**: Zenn
- **Implementation**: `flotsam_pipeline/wind_era5.py`, `flotsam_pipeline/wind_climate.py`

## Summary

Define how Flotsam obtains wind forcing: a single function signature
`wind_uv_fn(lat, lon, t) -> (u_ms, v_ms)` that any wind source implements,
plus the provider choice (Open-Meteo ERA5 for now) and the offline fallback
(analytic climatological wind).

## Motivation

The NumPy kernel takes wind as a callable, not a dataset, so that:

1. Demos run with **zero downloads** (climatological model).
2. Real forecasts slot in without touching the advection code.
3. Future providers (CDS API, local GRIB files, CMEMS) are drop-in.

## Design

### The signature

```python
def wind_uv_fn(lat: np.ndarray, lon: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Return eastward/northward 10 m wind (m/s) at positions and unix time t."""
```

`t` is unix seconds. Providers that are time-independent (climatology)
accept and ignore it — this keeps the kernel call site uniform:
`wu, wv = wind_uv_fn(yi, xi, ti)`.

### Providers

| Provider | Module | Source | Registration | License note |
|---|---|---|---|---|
| Climatological | `flotsam_pipeline/wind_climate.py` | analytic trade/westerly/polar model | none | — |
| ERA5 | `flotsam_pipeline/wind_era5.py` | Open-Meteo Archive API (0.25°, hourly) | none | **non-commercial free tier only** |

`fetch_era5_wind(lat, lon, start_unix, end_unix, radius_deg, step_deg)`
downloads a small grid around the release point once, then
`make_era5_wind_fn` wraps it with bilinear space + linear time interpolation.
Grid-once/function-many avoids per-step HTTP calls.

### Selection and fallback

`/simulate` accepts `wind_source: "climate" | "era5"`. On any network or
parse failure the endpoint falls back to climatology and reports
`wind_fallback: true` in the response — a demo must never hard-fail on
weather.

## Consequences

- **Commercial use** of the ERA5 path requires either an ECMWF CDS API
  license or a switch to `cdsapi` with the user's own key; Open-Meteo's free
  tier is explicitly non-commercial. This is documented in the README.
- Grid-once download bounds spatial extent (`radius_deg`); long simulations
  drifting far outside the grid extrapolate from edge cells. Acceptable for
  demo scale; a future provider should tile on demand.
- Windage coupling (fraction of wind speed transferred to the particle,
  1–5% per Lebreton et al. 2018) stays in the kernel, not the provider —
  providers always return raw 10 m wind.

## Future work

- `cdsapi` provider for licensed/commercial ERA5 access.
- CMEMS wind + Stokes drift provider (see `docs/ecosystem_evaluation.md`).
- GRIB-file provider for offline/air-gapped use.
