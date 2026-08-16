# Flotsam Web Demo

Interactive marine debris drift prediction: click a point on the map, and
watch 500 simulated particles trace their drift paths over 19 days.

Backend: FastAPI · Frontend: Leaflet + Canvas (no build step) · Kernel:
pure NumPy port of the ADVECT 2D OpenCL kernel.

## Run it

```bash
# from the repository root
pip install -r web_demo/requirements.txt

# 1. Build the aligned current field (one-time, ~a few minutes)
#    Requires ECCO data in ../ocean data/unmasked/ — see the "Data" section
#    in the root README. Output: ../simulation_output/aligned_currents_2d.nc
python web_demo/run_pipeline.py

# 2. Start the server
cd web_demo/web
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000.

## Files

| File | Purpose |
|---|---|
| `numpy_advector.py` | GPU-free NumPy port of the ADVECT 2D kernel (Taylor-2 advection, eddy diffusion, no-beaching boundaries) |
| `run_pipeline.py` | End-to-end pipeline: ECCO EVEL/NVEL → time-aligned 2D current field → single-particle verification plot |
| `verify_numpy_advector.py` | Correctness checks for the NumPy kernel (rotating-field test + real-data end-to-end) |
| `web/app.py` | FastAPI backend: `POST /simulate` (500 particles × 19 days), `GET /api/data_info`, static frontend hosting |
| `web/wind_climate.py` | Analytic climatological wind approximation (trade winds / westerlies / polar easterlies) — no wind-field download needed for demos |
| `web/wind_era5.py` | **Real ERA5 wind** via Open-Meteo Archive API (zero-registration). Bilinear space + linear time interpolation over a small grid around the release point |
| `web/static/` | Leaflet map + Canvas trajectory animation (vanilla JS) |

## Wind forcing: climate vs ERA5

The `/simulate` endpoint accepts a `wind_source` field:

- `"climate"` (default) — analytic climatological approximation. Zero
  dependencies, never fails, ~74 ms per run.
- `"era5"` — real ECMWF ERA5 reanalysis wind (0.25°, hourly) fetched from
  [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), no API
  key needed. Falls back to `climate` automatically if the network call fails
  (reported via `sim_config.wind_fallback`). ~450 ms per run.

> ⚠️ Open-Meteo is free for **non-commercial** use. For commercial
> deployments, switch to `cdsapi` (see `docs/ecosystem_evaluation.md` §2).

## API

```
POST /simulate
  body: {"lat": 31.2, "lon": 122.5, "windage": 0.03, "wind_source": "era5"}
  → 500 particle trajectories (19 days, daily positions)

GET /api/data_info
  → dataset time range, grid resolution, ocean coverage
```

Simulation parameters (in `web/app.py`): 500 particles, Taylor-2 advection
scheme, fixed `seed=42` for reproducibility.

## Notes

- The demo loads the aligned current field once at startup (singleton);
  restart the server after regenerating the data.
- Wind forcing uses the climatological approximation with 1%–5% windage
  (Lebreton et al. 2018), not real wind fields — adequate for demos, not
  for research-grade prediction.
